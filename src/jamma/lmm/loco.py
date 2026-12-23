"""LOCO LMM orchestrator.

Runs leave-one-chromosome-out LMM association by looping over chromosomes:
for each chromosome c, eigendecompose K_loco_c, run LMM on chromosome c's
SNPs using that eigendecomposition, discard K_loco_c.

Memory profile (sequential processing):
    At any point holds S_full (n^2*8) from the LOCO kinship generator,
    plus one K_loco (n^2*8) during eigendecomp, plus LMM working set.
    Each K_loco is discarded after eigendecomp.

With ``JAMMA_LOCO_WORKERS`` above one, ``plan_loco_workers`` lets that many
chromosomes eigendecompose at once, each on its own copy of K_loco, while
the association pass stays sequential and in chromosome order.

``LocoConfig`` lives in ``loco_config`` and is re-exported here, so ``from
jamma.lmm.loco import LocoConfig`` keeps working. Where the eigenpairs come
from (cache or compute), and every file the cache involves, is
``loco_eigen.eigen_pairs_for``'s business.
"""

from __future__ import annotations

import contextlib
import gc
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from loguru import logger

from jamma.core import memory
from jamma.genotype.dataset import GenotypeDataset
from jamma.genotype.snp_filter import validate_snp_indices
from jamma.genotype.snp_stats import SnpStats
from jamma.lmm.assoc_output import AssocResult, IncrementalAssocWriter
from jamma.lmm.association_plan import KinshipShape, plan_association
from jamma.lmm.loco_config import DEFAULT_LOCO_CONFIG, LocoConfig, LocoRun
from jamma.lmm.loco_eigen import eigen_pairs_for
from jamma.lmm.prepare_common import AnalysedPhenotype, EigenPairs
from jamma.lmm.runner_numpy import (
    LOCO_LABELS,
    LmmRunSpec,
    run_single,
)
from jamma.lmm.schema import (
    DEFAULT_LMM_CONFIG,
    MODE_SPECS,
    ChunkRunStats,
    LmmConfig,
    LmmRunResult,
)
from jamma.utils import chr_sort_key

__all__ = [
    "DEFAULT_LOCO_CONFIG",
    "LocoConfig",
    "LocoRun",
    "plan_loco_run",
    "run_lmm_loco",
    "run_loco",
]


@memory.budget_includes_process()
def run_lmm_loco(
    dataset: GenotypeDataset,
    phenotypes: np.ndarray,
    covariates: np.ndarray | None = None,
    config: LmmConfig = DEFAULT_LMM_CONFIG,
    loco: LocoConfig = DEFAULT_LOCO_CONFIG,
    output_path: Path | None = None,
) -> LmmRunResult:
    """Run LOCO LMM association: per-chromosome eigendecomp and association.

    For each chromosome:
    1. Compute K_loco (kinship excluding that chromosome) via streaming
    2. Optionally save K_loco to disk
    3. Subset K_loco to valid samples, delete original
    4. Eigendecompose K_loco_valid, optionally write eigen cache
    5. Run LMM association on that chromosome's SNPs
    6. Write results to shared output file

    An ``eigen_dir`` alone enables read-only reuse. Set ``cache_eigen=True``
    to also save missing requested pairs or ``False`` to bypass the cache.
    Explicit ``write_eigen=True`` always rebuilds the complete cache.

    Args:
        dataset: The genotypes; for a PLINK prefix pass
            ``GenotypeDataset.open_plink(prefix)``.
        phenotypes: Phenotype vector (n_samples_total,) with NaN for missing.
        covariates: Covariate matrix (n_samples_total, n_cvt) or None.
        config: Numerical settings shared with every other runner — MAF and
            missingness thresholds, lambda bounds and grid, test type,
            memory check and progress. See :class:`LmmConfig`.
        loco: LOCO-only settings — kinship and eigen output, SNP restriction,
            chunk width, text vs binary artifacts. See :class:`LocoConfig`.
        output_path: Path for incremental result writing, or None for in-memory.

    Returns:
        LmmRunResult with associations in biological chromosome order
        (1-22, X, Y, XY, MT). Associations list is empty if output_path
        is set (results written to disk).

    Raises:
        ValueError: If fewer than two chromosomes are present, or if no
            samples have valid phenotypes. Invalid lmm_mode and write_eigen
            without eigen_dir are rejected earlier, when LmmConfig and
            LocoConfig are constructed.
        OSError: If the cache filesystem lacks space for the requested
            writes or an input or output operation fails.
    """
    samples = AnalysedPhenotype.from_inputs(phenotypes, covariates)
    return run_loco(plan_loco_run(dataset, samples, config, loco), output_path)


def plan_loco_run(
    dataset: GenotypeDataset,
    samples: AnalysedPhenotype,
    config: LmmConfig,
    loco: LocoConfig,
) -> LocoRun:
    """Resolve one LOCO run: its association plan and its kinship shape.

    ``run_lmm_loco`` and ``PipelineRunner`` both plan here, so the memory quote
    and the run read the same ``loco`` settings.

    Raises:
        ValueError: If a SNP index falls outside the dataset.
    """
    n_snps = dataset.n_variants
    validate_snp_indices(loco.snps_indices, n_snps)
    execution = plan_association(
        samples.n_samples,
        n_snps,
        config=config,
        backend="loco",
        stats_panel_size=None if loco.snps_indices is None else len(loco.snps_indices),
        largest_partition=dataset.largest_partition_size(
            None if loco.write_eigen else loco.snps_indices
        ),
        n_cvt=samples.n_cvt,
        n_input_samples=dataset.n_samples,
        max_chunk_size=loco.col_chunk_size,
        genotype_encoding=dataset.encoding,
    )
    kinship = KinshipShape.resolve(
        samples.n_samples,
        dataset.n_samples,
        loaded=False,
        saved=loco.kinship_output_dir is not None,
    )
    return LocoRun(dataset, samples, config, loco, replace(execution, kinship=kinship))


def _stats_partition(columns: np.ndarray, stats: SnpStats, total: int) -> np.ndarray:
    """Return local positions while SnpStats keeps the original dosage columns."""
    if stats.n_snps == total:
        return columns
    panel = stats.global_indices
    assert panel is not None
    positions = np.searchsorted(panel, columns)
    np.minimum(positions, len(panel) - 1, out=positions)
    return positions[panel[positions] == columns]


def run_loco(run: LocoRun, output_path: Path | None) -> LmmRunResult:
    """Run LOCO association for a run ``plan_loco_run`` resolved.

    Args:
        run: The resolved run. Every chromosome shares its association plan;
            the body narrows the chunk plan to that chromosome's filtered SNP
            count.
        output_path: Path for incremental result writing, or None for in-memory.

    Returns:
        See ``run_lmm_loco``.

    Raises:
        ValueError: If fewer than two chromosomes are present.
    """
    config, loco, dataset = run.config, run.loco, run.dataset
    show_progress = config.show_progress
    start_time = time.perf_counter()

    n_samples_total = dataset.n_samples
    n_snps_total = dataset.n_variants

    partitions = dataset.partitions
    chromosomes = {
        chr_name: partitions[chr_name]
        for chr_name in sorted(partitions, key=chr_sort_key)
    }
    unique_chrs = list(chromosomes)

    if len(unique_chrs) < 2:
        raise ValueError(
            "LOCO requires SNPs on multiple chromosomes. "
            f"Found only {len(unique_chrs)} chromosome(s): {unique_chrs}"
        )

    logger.info("LOCO backend: numpy")

    if show_progress:
        logger.info("Performing LOCO LMM Association Test")
        logger.info(f"  Total individuals: {n_samples_total:,}")
        logger.info(f"  Total SNPs: {n_snps_total:,}")
        logger.info(f"  Chromosomes: {len(unique_chrs)}")
        n_filtered_samples = n_samples_total - run.samples.n_samples
        logger.info(
            f"  Analyzed individuals: {run.samples.n_samples:,} "
            f"({n_filtered_samples} filtered)"
        )

    execution = run.execution
    spec = LmmRunSpec(
        config=replace(config, show_progress=False),
        execution=execution,
        snps_indices=loco.snps_indices,
        info_threshold=loco.info_threshold,
        labels=LOCO_LABELS,
    )

    if output_path is None and n_snps_total > 100_000:
        logger.warning(
            f"LOCO in-memory mode with {n_snps_total:,} total SNPs. Results will "
            f"accumulate in memory. Provide output_path to stream results to disk."
        )

    all_results: list[AssocResult] = []

    with contextlib.ExitStack() as stack:
        writer = None
        if output_path is not None:
            writer = stack.enter_context(
                IncrementalAssocWriter(output_path, MODE_SPECS[config.lmm_mode])
            )
        destination = all_results if writer is None else writer

        source = eigen_pairs_for(run, chromosomes)

        first_chr_pve: float | None = None
        first_chr_pve_se: float | None = None
        total_processed = 0
        total_rotation_s = 0.0
        total_compute_s = 0.0
        total_write_s = 0.0

        stack.callback(source.pairs.close)
        for chr_name, eigenvalues_np, U in source.pairs:
            stats = source.snp_stats
            chr_snp_indices = _stats_partition(
                chromosomes[chr_name], stats, n_snps_total
            )
            logger.debug(
                f"  chr {chr_name}: numpy backend, {len(chr_snp_indices)} SNPs"
            )

            chr_result = run_single(
                dataset,
                replace(
                    spec,
                    execution=source.execution,
                    compute_pve=first_chr_pve is None,
                    partition=chr_snp_indices,
                    labels=replace(
                        spec.labels,
                        progress_label=f"LOCO chr {chr_name} association",
                    ),
                ),
                run.samples,
                EigenPairs(eigenvalues_np, U),
                destination,
                stats=stats,
            )
            total_processed += chr_result.timing.processed
            total_rotation_s += chr_result.timing.rotation_s
            total_compute_s += chr_result.timing.compute_s
            total_write_s += chr_result.timing.result_write_s
            chr_pve, chr_pve_se = chr_result.pve, chr_result.pve_se

            if first_chr_pve is None and chr_pve is not None:
                if chr_name != unique_chrs[0]:
                    logger.info(
                        f"PVE computed from chromosome {chr_name} "
                        f"(earlier chromosomes had no SNPs to test)"
                    )
                first_chr_pve = chr_pve
                first_chr_pve_se = chr_pve_se

            del eigenvalues_np, U
            gc.collect()

        if first_chr_pve is None:
            logger.warning(
                "PVE could not be computed: all chromosomes had all SNPs "
                "filtered. Check MAF/missingness thresholds."
            )

    if show_progress:
        if writer is not None:
            logger.info(f"Wrote {writer.count:,} results to {output_path}")

        elapsed = time.perf_counter() - start_time
        pve_str = f", pve={first_chr_pve:.6f}" if first_chr_pve is not None else ""
        se_str = (
            f", se(pve)={first_chr_pve_se:.6g}" if first_chr_pve_se is not None else ""
        )
        logger.info(
            f"LOCO LMM Association completed in {elapsed:.2f}s{pve_str}{se_str}"
        )

    return LmmRunResult(
        associations=all_results,
        n_tested=len(all_results) if writer is None else writer.count,
        pve=first_chr_pve,
        pve_se=first_chr_pve_se,
        timing=ChunkRunStats(
            processed=total_processed,
            rotation_s=total_rotation_s,
            compute_s=total_compute_s,
            result_write_s=total_write_s,
        ),
    )
