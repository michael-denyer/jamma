"""Shared NumPy LMM run body and the in-memory batch runner.

One body: ``run_association`` runs a bounded phenotype group over prepared
genotypes and one rotated basis. The pipeline calls it once per group.
``run_single`` runs one phenotype as a group of one: it prepares genotypes,
decomposes the kinship when needed, and hands the body one run. The batch and
streaming entries and every LOCO chromosome go through ``run_single``.
"""

from __future__ import annotations

import contextlib
import gc
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import starmap
from pathlib import Path
from typing import NamedTuple

import numpy as np
from loguru import logger

from jamma.core import memory
from jamma.core.memory_snapshot import log_memory_snapshot
from jamma.genotype.dataset import GenotypeDataset, GenotypeEncoding, dosage_order
from jamma.genotype.snp_stats import SnpFilterSpec, SnpSelection, SnpStats
from jamma.genotype.variants import SnpInfoRecord, SnpMeta
from jamma.lmm.assoc_output import (
    AssocResult,
    ChunkSink,
    IncrementalAssocWriter,
    make_result_list_sink,
    make_writer_sink,
)
from jamma.lmm.association_plan import (
    DEFAULT_STATS_CHUNK,
    ExecutableAssociationPlan,
    plan_association,
)
from jamma.lmm.chunk_runner_numpy import (
    PhenotypeChunkJob,
    RawLmmChunk,
    run_lmm_chunk_source_numpy_group,
)
from jamma.lmm.eigen import storage_gb
from jamma.lmm.genotype_source import (
    PreparedGenotypes,
    SampleBasis,
    bind_prepared_genotypes,
)
from jamma.lmm.prepare_common import (
    AnalysedPhenotype,
    EigenInput,
    RotatedBasis,
    _build_covariate_matrix,
    _eigendecompose_or_reuse,
    check_eigen_input,
    fit_null,
    parse_eigen_input,
    rotate_basis,
)
from jamma.lmm.schema import (
    DEFAULT_LMM_CONFIG,
    MODE_SPECS,
    LmmConfig,
    LmmRunResult,
    ModeSpec,
)
from jamma.utils.atomic_publish import staged_outputs


@dataclass(frozen=True, slots=True)
class RunLabels:
    """How one runner names itself in the log and the progress bar."""

    banner: str
    label: str
    progress_label: str = "LMM association"
    lambda_warning_prefix: str = ""
    stats_progress_label: str | None = None


BATCH_LABELS = RunLabels(banner="NumPy batch", label="lmm_numpy")
STREAMING_LABELS = RunLabels(
    banner="NumPy streaming",
    label="lmm_numpy_streaming",
    progress_label="LMM association (streaming)",
    stats_progress_label="Computing SNP statistics",
)
LOCO_LABELS = RunLabels(
    banner="NumPy LOCO", label="lmm_loco", lambda_warning_prefix="LOCO "
)


@dataclass(frozen=True, slots=True)
class LmmRunSpec:
    """Everything one association run decides before it reads a genotype.

    Attributes:
        config: Thresholds, lambda bounds and grid, test type, progress.
        execution: Mode, dispatch, and conservative association geometry.
        snps_indices: Global indices restricting the tested SNP set, or
            None. Joins the MAF, missingness and HWE filters in the body,
            so every source applies the restriction at the same layer.
        hwe_threshold: HWE p-value threshold; 0.0 disables the filter.
        info_threshold: Minimum imputation INFO; 0.0 disables the filter.
        compute_pve: Whether to run the null-REML PVE estimate.
        labels: The runner's banner and progress-bar wording.
    """

    config: LmmConfig
    execution: ExecutableAssociationPlan
    snps_indices: np.ndarray | None = None
    hwe_threshold: float = 0.0
    info_threshold: float = 0.0
    compute_pve: bool = True
    labels: RunLabels = BATCH_LABELS
    partition: np.ndarray | None = None

    @property
    def snp_filters(self) -> SnpFilterSpec:
        """The MAF, missingness, SNP-list, INFO, HWE and r2 filters of this run."""
        return SnpFilterSpec(
            maf_threshold=self.config.maf_threshold,
            miss_threshold=self.config.miss_threshold,
            restrict_indices=self.snps_indices,
            partition=self.partition,
            hwe_threshold=self.hwe_threshold,
            restrict_label="SNP list filter",
            info_threshold=self.info_threshold,
            r2_threshold=self.config.r2_threshold,
        )

    @property
    def stats_progress(self) -> str | None:
        """The statistics-pass progress label, or None when progress is off."""
        return self.labels.stats_progress_label if self.config.show_progress else None


AssocDestination = Path | IncrementalAssocWriter | list[AssocResult]
"""Where one phenotype's rows go: a file this run opens, a caller-owned
writer it appends to, or a list it collects in memory."""


@dataclass(frozen=True, slots=True)
class PhenotypeRun:
    """One phenotype over the analysed samples and its result destination."""

    phenotypes: np.ndarray
    destination: AssocDestination


class GroupedLmmRunResult(NamedTuple):
    """Phenotype results plus the group's foreground chunk preparation and wait."""

    results: tuple[LmmRunResult, ...]
    rotation_s: float


def prepare_genotypes(
    dataset: GenotypeDataset,
    samples: SampleBasis,
    filters: SnpFilterSpec,
    *,
    covariates: np.ndarray | None = None,
    stats: SnpStats | None = None,
    stats_block_size: int = DEFAULT_STATS_CHUNK,
    progress: str | None = None,
) -> PreparedGenotypes:
    """Measure (or accept) SNP statistics, filter them, bind the chunk stream.

    Args:
        dataset: The genotypes; ``samples`` indexes its rows.
        samples: The analysed rows.
        filters: MAF, missingness, SNP-list, INFO, HWE and r2 filters.
        covariates: Covariate matrix over the analysed rows, for the r2
            filter. None or an intercept alone skips that filter.
        stats: Statistics already measured over ``samples`` in the kinship
            pass. Otherwise read statistics, limiting BED reads to the
            requested columns when a SNP list is present.
        stats_block_size: Variants per read in the statistics pass.
        progress: Statistics-pass progress-bar label, or None for no bar.

    Returns:
        The filtered selection and a chunk stream of its float64 dosages over
        the analysed rows.

    Raises:
        ValueError: If ``samples`` does not index the dataset's rows, or
            ``filters`` sets an INFO threshold on genotypes without INFO.
    """
    if samples.source_row_count != dataset.n_samples:
        raise ValueError(
            "sample basis row count must match the dataset rows: "
            f"got {samples.source_row_count} and {dataset.n_samples}"
        )
    if filters.info_threshold > 0 and not dataset.encoding.supports_info:
        raise ValueError(
            f"an INFO threshold needs genotype probabilities; "
            f"{dataset.encoding.value} genotypes have no INFO"
        )
    rows = None if samples.is_all_samples else samples.positions
    if stats is None:
        stats = dataset.stats(
            rows,
            columns=filters.restrict_indices if dataset.guarantees_hard_calls else None,
            hwe=filters.hwe_threshold > 0,
            block_size=stats_block_size,
            progress=progress,
        )
    if stats.n_unexpected > 0 and filters.partition is None:
        logger.warning(
            f"Genotype validation: {stats.n_unexpected} values outside "
            "expected range {0, 1, 2, NaN}"
        )

    def _iter_chunks(selection: SnpSelection, chunk_size: int) -> Iterator[RawLmmChunk]:
        order = dosage_order()
        for block in dataset.blocks(chunk_size, columns=selection.indices):
            yield RawLmmChunk(
                np.asarray(block.dosages(rows), order=order), block.start, block.end
            )

    return bind_prepared_genotypes(
        snp_meta=dataset.variants,
        stats=stats,
        filters=filters,
        sample_basis=samples,
        chunk_source=_iter_chunks,
        covariates=covariates,
    )


def _chunk_sink(
    destination: AssocDestination,
    stack: contextlib.ExitStack,
    mode: ModeSpec,
    genotypes: PreparedGenotypes,
    staged: dict[Path, Path],
) -> ChunkSink:
    if isinstance(destination, list):
        return make_result_list_sink(destination, mode, genotypes)
    if isinstance(destination, Path):
        writer = IncrementalAssocWriter(staged[destination], mode)
        writer.partial_path = destination.with_name(f"{destination.name}.partial")
        destination = stack.enter_context(writer)
    return make_writer_sink(destination, genotypes)


def run_association(
    genotypes: PreparedGenotypes,
    spec: LmmRunSpec,
    basis: RotatedBasis,
    runs: Sequence[PhenotypeRun],
    *,
    staged: dict[Path, Path] | None = None,
) -> GroupedLmmRunResult:
    """Run a bounded phenotype group through one genotype chunk stream.

    Every run shares ``basis``. A ``Path`` destination receives a header even
    when no SNP passed filtering; a caller-owned writer or list is left alone.

    Returns:
        One result per run, in order. ``associations`` is the destination list
        for an in-memory run and empty otherwise.
    """
    if not runs:
        raise ValueError("at least one prepared phenotype run is required")
    if len(runs) > spec.execution.phenotype_group_size:
        raise ValueError(
            "phenotype group exceeds the execution plan's priced capacity: "
            f"got {len(runs)}, limit {spec.execution.phenotype_group_size}"
        )

    config = spec.config
    mode = MODE_SPECS[config.lmm_mode]
    with contextlib.ExitStack() as stack:
        if staged is None:
            paths = [r.destination for r in runs if isinstance(r.destination, Path)]
            staged = stack.enter_context(staged_outputs(paths))
        fits = ()
        if genotypes.n_filtered:
            fits = tuple(
                fit_null(basis, run.phenotypes, config, compute_pve=spec.compute_pve)
                for run in runs
            )
        sinks = tuple(
            _chunk_sink(run.destination, stack, mode, genotypes, staged) for run in runs
        )
        if genotypes.n_filtered == 0:
            return GroupedLmmRunResult(
                tuple(LmmRunResult(associations=[], n_tested=0) for _ in runs),
                rotation_s=0.0,
            )
        jobs = tuple(starmap(PhenotypeChunkJob, zip(fits, sinks, strict=True)))
        grouped = run_lmm_chunk_source_numpy_group(
            genotypes=genotypes,
            basis=basis,
            jobs=jobs,
            config=config,
            dispatch=spec.execution.dispatch,
            chunks=spec.execution.conservative_chunks.narrow(genotypes.n_filtered),
            workspace=spec.execution.workspace,
            progress_label=spec.labels.progress_label,
            lambda_warning_prefix=spec.labels.lambda_warning_prefix,
        )

    results = tuple(
        LmmRunResult(
            associations=run.destination if isinstance(run.destination, list) else [],
            n_tested=timing.processed,
            pve=fit.pve,
            pve_se=fit.pve_se,
            timing=timing,
        )
        for run, fit, timing in zip(runs, fits, grouped.phenotypes, strict=True)
    )
    return GroupedLmmRunResult(results=results, rotation_s=grouped.rotation_s)


def run_single(
    dataset: GenotypeDataset,
    spec: LmmRunSpec,
    samples: AnalysedPhenotype,
    eigen_input: EigenInput,
    destination: AssocDestination,
    *,
    stats: SnpStats | None = None,
    held_gb: float = 0.0,
) -> LmmRunResult:
    """Run one phenotype as a group of one.

    SNP statistics run before the eigendecomposition, and the decomposition is
    skipped when every SNP is filtered out.

    Args:
        dataset: The genotypes whose rows ``samples.valid_mask`` indexes.
        spec: The run's policy.
        samples: The phenotype and covariates over the analysed samples.
        eigen_input: Kinship over every row, consumed by the eigendecomposition,
            or eigenpairs over the analysed samples.
        destination: Output file, caller-owned writer, or in-memory list.
        stats: Statistics already measured over the analysed rows. LOCO
            filters the current partition directly from these shared arrays.
        held_gb: Resident genotypes the caller keeps beside the solve.

    Returns:
        LmmRunResult whose timing includes foreground chunk preparation and wait.
    """
    config = spec.config
    labels = spec.labels
    show_progress = config.show_progress
    start_time = time.perf_counter()
    n_snps = dataset.n_variants if spec.partition is None else len(spec.partition)

    if show_progress:
        logger.info(f"Performing LMM Association Test ({labels.banner})")
        logger.info(f"  Total individuals: {samples.valid_mask.shape[0]:,}")
        logger.info(f"  Total SNPs: {n_snps:,}")
        logger.info(f"  Lambda range: [{config.l_min:.2e}, {config.l_max:.2e}]")

    W, _n_cvt = _build_covariate_matrix(samples.covariates, samples.n_samples)
    t_stats_start = time.perf_counter()
    genotypes = prepare_genotypes(
        dataset,
        SampleBasis.from_mask(samples.valid_mask),
        spec.snp_filters,
        covariates=W,
        stats=stats,
        stats_block_size=spec.execution.stats_block_size,
        progress=spec.stats_progress,
    )

    if genotypes.n_filtered == 0:
        logger.warning(
            f"All {n_snps} SNPs filtered out (MAF>{config.maf_threshold}, "
            f"miss<{config.miss_threshold}, covariate r2<={config.r2_threshold}). "
            f"No association tests to run. Consider relaxing these thresholds."
        )
        if isinstance(destination, Path):
            with IncrementalAssocWriter(destination, MODE_SPECS[config.lmm_mode]):
                pass
        return LmmRunResult(associations=[], n_tested=0)
    t_stats_end = time.perf_counter()

    t_eigen_start = time.perf_counter()
    eigenvalues, U = _eigendecompose_or_reuse(
        eigen_input,
        genotypes.sample_basis,
        show_progress,
        labels.label,
        check_memory=config.check_memory,
        mem_budget=config.mem_budget,
        held_gb=held_gb,
    )
    del eigen_input
    basis = rotate_basis(eigenvalues, U, W)
    gc.collect()
    t_eigen_end = time.perf_counter()

    grouped = run_association(
        genotypes, spec, basis, (PhenotypeRun(samples.phenotypes, destination),)
    )
    result = grouped.results[0]
    timing = replace(result.timing, rotation_s=grouped.rotation_s)

    if show_progress:
        log_memory_snapshot(f"{labels.label}:after_association")
        elapsed = time.perf_counter() - start_time
        t_stats = t_stats_end - t_stats_start
        t_eigen = t_eigen_end - t_eigen_start
        accounted = (
            t_stats
            + t_eigen
            + timing.rotation_s
            + timing.compute_s
            + timing.result_write_s
        )
        logger.info("Timing breakdown:")
        logger.info(f"  SNP statistics:      {t_stats:.2f}s")
        logger.info(f"  Setup (eigen+null):  {t_eigen:.2f}s")
        logger.info(f"  Chunk prep and wait: {timing.rotation_s:.2f}s")
        logger.info(f"  NumPy compute:       {timing.compute_s:.2f}s")
        logger.info(f"  Result write:        {timing.result_write_s:.2f}s")
        logger.info("  ----")
        logger.info(f"  Accounted:           {accounted:.2f}s")
        logger.info(f"  Total:               {elapsed:.2f}s")
        if isinstance(destination, Path):
            logger.info(f"Wrote {result.n_tested:,} results to {destination}")
        logger.info(f"LMM Association completed in {elapsed:.2f}s")

    return replace(result, timing=timing)


def run_lmm_association_numpy(
    genotypes: np.ndarray,
    phenotypes: np.ndarray,
    kinship: np.ndarray | None,
    snp_info: Sequence[SnpInfoRecord] | SnpMeta,
    covariates: np.ndarray | None = None,
    eigenvalues: np.ndarray | None = None,
    eigenvectors: np.ndarray | None = None,
    config: LmmConfig = DEFAULT_LMM_CONFIG,
    output_path: Path | None = None,
    hwe_threshold: float = 0.0,
    max_chunk_size: int | None = None,
) -> LmmRunResult:
    """Run LMM association tests using pure-NumPy batch processing.

    Processes SNPs in memory-bounded chunks using BLAS-backed NumPy
    operations. Input genotypes must fit in memory; for disk streaming
    use run_lmm_association_numpy_streaming.

    Args:
        genotypes: Genotype matrix (n_samples, n_snps) with values 0, 1, 2.
        phenotypes: Phenotype vector (n_samples,).
        kinship: Kinship matrix (n_samples, n_samples) or None when
            pre-computed eigenvalues/eigenvectors are provided. Consumed:
            cut to the analysed samples and centred in place, then
            overwritten by the eigendecomposition (zeroed on the NumPy
            fallback), and left read-only so that a second run refuses it.
            Must be writeable; pass kinship.copy() to keep the original
            matrix.
        snp_info: SnpMeta, or a list of dicts with keys chr, rs, pos, a1, a0
            for the public batch API.
        covariates: Covariate matrix (n_samples, n_cvt) or None for
            intercept-only.
        eigenvalues: Pre-computed eigenvalues (sorted ascending) or None.
        eigenvectors: Pre-computed eigenvectors or None.
        config: LmmConfig with thresholds, lambda bounds, test type,
            memory check and progress settings.
        output_path: Path for per-chunk disk streaming. When set, results
            are written incrementally and the returned LmmRunResult has
            empty associations, with n_tested counting the SNPs written.
        hwe_threshold: HWE p-value threshold; SNPs with p < threshold are
            removed. 0.0 disables HWE filtering (default).
        max_chunk_size: Optional cap on association-pass chunk width.

    Returns:
        LmmRunResult with per-SNP associations, n_tested, and PVE from the
        null model. When output_path is set, associations is empty and the
        results are on disk.

    Raises:
        MemoryError: If check_memory=True and insufficient memory.
        ValueError: If a phenotype is infinite, only one of eigenvalues and
            eigenvectors is provided, or no valid samples remain after filtering.
    """
    n_input_samples, n_snps = genotypes.shape
    samples = AnalysedPhenotype.from_inputs(phenotypes, covariates)
    n_samples = samples.n_samples
    execution = plan_association(
        n_samples,
        n_snps,
        config=config,
        backend="numpy",
        n_cvt=samples.n_cvt,
        n_input_samples=n_input_samples,
        max_chunk_size=max_chunk_size,
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
        include_hwe=hwe_threshold > 0,
        resident_gb=memory.resident_array_gb(genotypes)
        + memory.resident_array_gb(eigenvectors),
    )
    if config.check_memory:
        quote = execution.price(eigen=None)
        available_gb = memory.available_ram_gb()
        logger.info(
            f"LMM memory: estimated {quote.association_gb:.1f}GB, "
            f"available {available_gb:.1f}GB"
        )
        execution.require(
            quote,
            available_gb=available_gb,
            operation=f"LMM workflow with {n_samples:,} samples x {n_snps:,} SNPs",
        )

    snp_meta = (
        snp_info if isinstance(snp_info, SnpMeta) else SnpMeta.from_dicts(snp_info)
    )
    return run_single(
        GenotypeDataset.from_matrix(genotypes, snp_meta),
        LmmRunSpec(config=config, execution=execution, hwe_threshold=hwe_threshold),
        samples,
        check_eigen_input(
            parse_eigen_input(kinship, eigenvalues, eigenvectors), samples.valid_mask
        ),
        output_path if output_path is not None else [],
        held_gb=storage_gb(genotypes)[1],
    )
