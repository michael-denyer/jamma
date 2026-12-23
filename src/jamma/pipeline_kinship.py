"""The ``-gk`` path: compute a kinship matrix and write it to disk.

Split out of ``pipeline.py`` because ``-gk`` is a different program from
``-lmm``. It shares nothing with the association pipeline but the config and
the startup banner, it is reached only from ``jamma.cli``, and it returns a
``KinshipResult`` rather than a ``PipelineResult``.
"""

from __future__ import annotations

import math
import time
from functools import partial
from pathlib import Path
from typing import Literal

from loguru import logger

from jamma.core import memory
from jamma.io.snp_list import resolve_snp_list_file
from jamma.kinship import (
    compute_kinship_streaming,
    compute_loco_kinship_streaming,
    write_kinship_matrix,
    write_loco_kinship_matrices,
)
from jamma.kinship.io import warn_if_loco_family_exceeds_disk
from jamma.lmm.analysed_kinship import AnalysedKinship
from jamma.lmm.eigen import eigendecompose_kinship, plan_eigen_driver_for_machine
from jamma.lmm.eigen_io import write_eigen_files
from jamma.pipeline_banner import log_dataset_banner
from jamma.pipeline_config import KinshipResult, PipelineConfig
from jamma.pipeline_samples import load_analysed_samples

__all__ = ["compute_kinship"]


def _require_eigen_budget(
    n_samples: int, n_analysed: int, budget_gb: float | None
) -> None:
    """Refuse a budget that the ``-eigen`` step will exceed, before computing K.

    Free RAM is left to that step's own gates, because it can change while the
    kinship is computed and the budget cannot.
    """
    plan = plan_eigen_driver_for_machine(
        n_analysed, math.inf, budget_gb=budget_gb, inplace_blocker=None
    )
    solve = f"eigendecomposition of {n_analysed:,}x{n_analysed:,} kinship matrix"
    steps = [(plan.required_gb, solve)]
    if n_analysed != n_samples:
        subset_gb = memory.array_gb(n_samples, n_samples)
        subset_gb += memory.array_gb(n_analysed, n_analysed)
        steps.append((subset_gb, "analysed kinship submatrix"))
    required_gb, step = max(steps)
    memory.require(required_gb, math.inf, step, budget_gb=budget_gb)


@memory.budget_includes_process()
def compute_kinship(config: PipelineConfig, mode: Literal[1, 2]) -> KinshipResult:
    """Compute and write the kinship matrix (the ``-gk`` path).

    Orchestrates kinship computation end-to-end so the CLI is a thin shell,
    as ``PipelineRunner.run`` is for the ``-lmm`` path. Honours ``config.loco``
    (writes per-chromosome LOCO matrices), ``config.write_eigen``
    (eigendecomposes and writes the eigen files), and ``config.ksnps_file``
    (restricts the SNPs used). The flag-combination guards are checked here,
    before anything is read from disk, so a direct caller gets the same
    errors the CLI does. ``weight_file`` with ``write_eigen`` is refused here
    alone: the CLI drops ``-widv`` under ``-gk`` with a warning.

    Args:
        config: Pipeline configuration. Only the kinship knobs are read.
        mode: Kinship mode — 1 (centered) or 2 (standardized). Both stream.

    Returns:
        A KinshipResult with the written paths, dimensions, and timing.

    Raises:
        ValueError: If ``mode`` is not 1 or 2, if ``config.loco`` is
            combined with ``mode == 2`` or with ``config.write_eigen``, or if
            ``config.weight_file`` is combined with ``config.write_eigen``.
        FileNotFoundError: If a genotype file does not exist.
    """
    if mode not in (1, 2):
        raise ValueError(f"invalid kinship mode {mode}. Use -gk 1 or -gk 2.")
    if config.loco and config.write_eigen:
        raise ValueError(
            "-eigen not supported with -gk -loco mode. "
            "Use -lmm -loco -eigen to write per-chromosome eigen files."
        )
    if config.weight_file is not None and config.write_eigen:
        raise ValueError(
            "-widv (individual weights) is not supported with -gk -eigen. "
            "GEMMA weights eigen files only when it decomposes a supplied "
            "kinship: write the kinship with -gk, then call "
            "gwas(kinship_file=..., weight_file=..., write_eigen=True), "
            "the -lmm 1 -k <kinship> -widv <weights> -eigen run."
        )
    if config.loco and mode == 2:
        raise ValueError(
            "-gk 2 (standardized) is not supported with -loco. "
            "LOCO kinship uses centered mode (-gk 1). "
            "Use 'jamma -gk 2 -bfile X' without -loco for standardized kinship."
        )

    genotypes = config.genotypes()
    dataset = genotypes.open()
    n_samples = dataset.n_samples
    n_snps = dataset.n_variants

    samples = load_analysed_samples(config, n_samples)
    filter_samples = samples.filter_indices
    log_dataset_banner(
        n_total=n_samples,
        n_analyzed=samples.basis.analyzed_sample_count,
        n_snps=n_snps,
        n_covariates=samples.n_covariates,
        n_phenotypes=len(config.phenotype_columns),
    )

    ksnps_indices = resolve_snp_list_file(
        config.ksnps_file, dataset.variants.rs, "-ksnps"
    )

    t_kinship = time.perf_counter()

    if config.loco:
        genotype_file = genotypes.files()[0][0]
        logger.info(f"Computing LOCO kinship matrices from {genotype_file}")
        loco_stream = compute_loco_kinship_streaming(
            dataset,
            maf_threshold=config.maf,
            miss_threshold=config.miss,
            check_memory=config.check_memory,
            show_progress=config.show_progress,
            ksnps_indices=ksnps_indices,
            filter_sample_indices=filter_samples,
            mem_budget=config.mem_budget,
            consumer_gb=0.0,
            collect_stats=False,
            info_threshold=config.info_threshold,
        )
        warn_if_loco_family_exceeds_disk(
            config.output_dir,
            n_samples=n_samples,
            n_chromosomes=len(dataset.partitions),
            legacy_text=config.legacy_text,
        )
        written_paths = write_loco_kinship_matrices(
            loco_stream,
            output_dir=config.output_dir,
            prefix=config.output_prefix,
            legacy_text=config.legacy_text,
        )
        kinship_s = time.perf_counter() - t_kinship
        logger.info(
            f"Wrote {len(written_paths)} LOCO kinship matrices in {kinship_s:.2f}s"
        )
        return KinshipResult(
            kinship_paths=written_paths,
            eigen_paths=None,
            n_samples=n_samples,
            n_snps=n_snps,
            mode=mode,
            is_loco=True,
            kinship_s=kinship_s,
        )

    if config.write_eigen and config.check_memory:
        _require_eigen_budget(
            n_samples, samples.basis.analyzed_sample_count, config.mem_budget
        )

    logger.info(f"Filtering: MAF >= {config.maf}, missing rate <= {config.miss}")

    if mode == 1:
        logger.info("Computing centered kinship matrix (streaming)")
    else:
        logger.info("Computing standardized kinship matrix (streaming)")
    K = compute_kinship_streaming(
        dataset,
        maf_threshold=config.maf,
        miss_threshold=config.miss,
        check_memory=config.check_memory,
        show_progress=config.show_progress,
        ksnps_indices=ksnps_indices,
        filter_sample_indices=filter_samples,
        mode="centered" if mode == 1 else "standardized",
        mem_budget=config.mem_budget,
        info_threshold=config.info_threshold,
    )

    kinship_s = time.perf_counter() - t_kinship

    kinship_ext = "cXX.txt" if mode == 1 else "sXX.txt"
    kinship_base = config.output_dir / f"{config.output_prefix}.{kinship_ext}"
    kinship_path = write_kinship_matrix(K, kinship_base, legacy_text=config.legacy_text)
    logger.info(f"Kinship matrix written to {kinship_path}")
    n_out = K.shape[0]

    eigen_paths: tuple[Path, Path] | None = None
    if config.write_eigen:
        if filter_samples is not None and config.check_memory:
            memory.require(
                K.nbytes / 1e9
                + memory.array_gb(len(filter_samples), len(filter_samples)),
                memory.available_ram_gb(),
                "analysed kinship submatrix",
                budget_gb=config.mem_budget,
            )
        analysed = AnalysedKinship(K, samples.basis)
        del K
        eigenvalues, eigenvectors = analysed.decompose(
            partial(
                eigendecompose_kinship,
                check_memory=config.check_memory,
                mem_budget=config.mem_budget,
                show_progress=config.show_progress,
            )
        )
        d_path, u_path = write_eigen_files(
            eigenvalues,
            eigenvectors,
            config.output_dir,
            config.output_prefix,
            sample_digest=dataset.samples.basis_digest(samples.basis.positions),
            legacy_text=config.legacy_text,
        )
        eigen_paths = (d_path, u_path)
        logger.info(f"Eigenvalues written to {d_path}")
        logger.info(f"Eigenvectors written to {u_path}")

    return KinshipResult(
        kinship_paths=[kinship_path],
        eigen_paths=eigen_paths,
        n_samples=n_out,
        n_snps=n_snps,
        mode=mode,
        is_loco=False,
        kinship_s=kinship_s,
    )
