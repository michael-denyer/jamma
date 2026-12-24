"""LOCO (Leave-One-Chromosome-Out) kinship computation.

LOCO kinship is computed via the subtraction approach:

    K_loco_c = (S_full - S_c) / (p - p_c)

where S_full is the unscaled full kinship numerator, S_c is the contribution
from chromosome c, and p / p_c are the filtered SNP counts overall and on
chromosome c. This avoids redundant per-chromosome computation.

The first pass shares ``filtered_kinship_chunks`` with standard kinship and
accumulates S_full and S_chr from its chunks. It also records the per-SNP
statistics and filtered counts. When every
per-chromosome accumulator fits in memory alongside S_full, that one pass
suffices. Otherwise chromosomes are processed in batches across several
passes, with S_full computed once (in the first batch) and reused by every
later batch.
"""

from __future__ import annotations

import gc
import time
from collections.abc import Iterator, Set
from dataclasses import dataclass
from itertools import takewhile
from typing import NamedTuple

import numpy as np
from loguru import logger

from jamma.core import memory
from jamma.core.memory import array_gb
from jamma.core.progress import progress_iterator
from jamma.core.thread_pool import map_blocks, row_blocks
from jamma.genotype.dataset import GenotypeDataset
from jamma.genotype.snp_filter import validate_snp_indices
from jamma.genotype.snp_stats import SnpStats
from jamma.kinship.accumulation import (
    accumulate_kinship,
    new_accumulator,
    symmetrize_kinship,
    validate_valid_indices,
)
from jamma.kinship.memory import dsyrk_scratch_gb, kinship_chunk_gb
from jamma.kinship.stream import (
    KinshipSnpFilter,
    SnpStatsSink,
    center_filtered_dosages,
    filtered_kinship_chunks,
    ksnps_restriction,
)
from jamma.utils import chr_sort_key


@dataclass(slots=True)
class LocoKinshipStream:
    """Consume-once stream of ``(chr_name, K_loco)`` LOCO matrices plus pass-1 stats.

    Wraps the generator ``compute_loco_kinship_streaming`` builds internally.
    Iterating it drives disk reads and dsyrk accumulation lazily, chromosome by
    chromosome; each yielded ``K_loco`` aliases one shared ``(n, n)`` buffer that is
    overwritten on the next advance (LOCO-03, no per-chromosome allocation). Consume
    it exactly once, in order — the contract a bare generator always had. Do not call
    ``list()``/``dict()`` on it directly; use ``materialize()``, which copies each
    matrix, or you get N references to the same final buffer.

    ``snp_stats`` holds the first pass's statistics over every SNP, on the
    filtering rows (``filter_sample_indices``, or every BED row). The LOCO
    association pass reuses them. Output row selection does not change them.
    The first pass ends before the first matrix is yielded, so they are
    readable from then on.
    """

    _matrices: Iterator[tuple[str, np.ndarray]]
    _stats: SnpStatsSink | None

    @property
    def snp_stats(self) -> SnpStats:
        """First-pass statistics; raises RuntimeError before the first yield."""
        if self._stats is None:
            raise RuntimeError("LOCO SNP statistics were not requested")
        if self._stats.stats is None:
            raise RuntimeError(
                "LOCO SNP statistics are complete only once the first kinship "
                "pass has yielded its first matrix"
            )
        return self._stats.stats

    def __iter__(self) -> Iterator[tuple[str, np.ndarray]]:
        return self._matrices

    def materialize(self) -> dict[str, np.ndarray]:
        """Drain the stream into a chr->matrix dict, copying each matrix.

        Test and diagnostic convenience. Production callers (the write path and the
        eigendecomposition path) never call this; both consume the stream once, in
        order, without collecting it. The per-chromosome buffer aliasing that governs
        live iteration does not apply to the copies, so the dict is safe to hold.
        """
        return {chr_name: K.copy() for chr_name, K in self}


def _form_loco_matrix(
    S_full: np.ndarray, S_chr: np.ndarray | None, p_loco: int, out: np.ndarray
) -> None:
    """Write ``(S_full - S_chr) / p_loco`` to ``out``; None subtracts nothing."""

    def form(rows: slice) -> None:
        if S_chr is None:
            np.divide(S_full[rows], p_loco, out=out[rows])
        else:
            np.subtract(S_full[rows], S_chr[rows], out=out[rows])
            out[rows] /= p_loco

    map_blocks(form, row_blocks(len(S_full)))


def _yield_loco_matrices(
    S_full_np: np.ndarray,
    S_chr: dict[str, np.ndarray],
    batch_chrs: list[str],
    n_chr_filtered: dict[str, int],
    n_filtered: int,
    K_loco_buf: np.ndarray,
) -> Iterator[tuple[str, np.ndarray]]:
    """Compute and yield LOCO kinship matrices from S_full and per-chr accumulators.

    Each yielded matrix IS the shared ``K_loco_buf``, overwritten on the next
    iteration (LOCO-03: no per-chromosome allocation). This is the consume-once
    contract ``LocoKinshipStream`` documents; consumers that need every matrix at
    once go through ``LocoKinshipStream.materialize()``, which copies.

    Yields:
        (chr_name, K_loco) pairs in ``batch_chrs`` order.

    Raises:
        ValueError: If all filtered SNPs are on a single chromosome.
    """
    for chr_name in batch_chrs:
        p_chr = n_chr_filtered[chr_name]
        p_loco = n_filtered - p_chr

        if p_loco == 0:
            raise ValueError(
                f"Cannot compute LOCO kinship: all {n_filtered} filtered SNPs "
                f"are on chromosome '{chr_name}'."
            )

        _form_loco_matrix(
            S_full_np, S_chr.pop(chr_name) if p_chr else None, p_loco, K_loco_buf
        )
        logger.debug(
            f"LOCO chr {chr_name}: {p_chr} SNPs excluded, {p_loco} SNPs retained"
        )
        yield (chr_name, K_loco_buf)


def _replay_columns(
    dataset: GenotypeDataset,
    stats: SnpStats,
    snp_filter: KinshipSnpFilter,
    chr_subset: list[str],
    chunk_size: int,
    progress: str | None,
) -> Iterator[np.ndarray]:
    """Read only this batch's passing BED columns in their original blocks.

    Rebuild the mask from the first pass's stats one block at a time. This
    keeps each chromosome's DSYRK boundaries without a second genome-wide
    index. BED has no INFO filter.
    """
    offsets = range(0, dataset.n_variants, chunk_size)
    starts = (
        progress_iterator(offsets, total=len(offsets), desc=progress)
        if progress is not None
        else iter(offsets)
    )
    chromosomes = dataset.variants.chr
    for start in starts:
        in_batch = np.isin(chromosomes[start : start + chunk_size], chr_subset)
        if not in_batch.any():
            continue
        cols = start + np.flatnonzero(in_batch)
        keep = snp_filter.keep_before_info(
            stats.col_means[cols],
            stats.miss_counts[cols],
            stats.col_vars[cols],
            stats.n_samples,
            cols,
        )
        if keep.any():
            yield cols[keep]


def _replay_bed_chunks(
    dataset: GenotypeDataset,
    stats: SnpStats,
    snp_filter: KinshipSnpFilter,
    chr_subset: list[str],
    chunk_size: int,
    output_rows: np.ndarray | None,
    progress: str | None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Center each passing BED group without merging adjacent updates."""
    columns = _replay_columns(
        dataset, stats, snp_filter, chr_subset, chunk_size, progress
    )
    for block in dataset.replay_blocks(columns, chunk_size):
        cols = block.columns
        X = center_filtered_dosages(
            dataset,
            block.dosages(),
            stats.col_means[cols] if snp_filter.filter_rows is None else None,
        )
        if output_rows is not None:
            X = X[output_rows, :]
        yield X, cols
        del X, block


def _accumulate_pass(
    chunks: Iterator[tuple[np.ndarray, np.ndarray]],
    chromosomes: np.ndarray,
    chr_subset: set[str],
    S_full: np.ndarray | None,
    n_out: int,
    n_chr_filtered: dict[str, int] | None,
) -> dict[str, np.ndarray]:
    """Accumulate one pass of chunks into S_full and the S_chr of ``chr_subset``.

    An S_chr is allocated on the first chunk that carries its chromosome, so a
    chromosome whose SNPs are all filtered out never costs an accumulator.
    When ``n_chr_filtered`` is given, the pass also counts kept SNPs per
    chromosome into it. Every matrix the pass accumulated is symmetric when it
    returns: the updates fill lower triangles, mirrored once here.
    """
    S_chr: dict[str, np.ndarray] = {}
    for X, global_idx in chunks:
        if S_full is not None:
            accumulate_kinship(S_full, X)
        chunk_chrs = chromosomes[global_idx]
        present, counts = np.unique(chunk_chrs, return_counts=True)
        if n_chr_filtered is not None:
            for chr_name, count in zip(present.tolist(), counts.tolist(), strict=True):
                n_chr_filtered[chr_name] += count
        for chr_name in chr_subset.intersection(present.tolist()):
            if chr_name not in S_chr:
                S_chr[chr_name] = new_accumulator(n_out)
            accumulate_kinship(S_chr[chr_name], X[:, chunk_chrs == chr_name])
        del X
    if S_full is not None:
        symmetrize_kinship(S_full)
    for accumulated in S_chr.values():
        symmetrize_kinship(accumulated)
    return S_chr


class LocoRetainedSet(NamedTuple):
    """What the LOCO kinship stream keeps live while its consumer works.

    Attributes:
        matrix_gb: One ``n_mat x n_mat`` accumulator: S_full, K_loco_buf, or
            one S_chr.
        chunk_buffer_gb: The working space for reading and preprocessing one
            ``chunk_size``-SNP chunk over every input sample, plus DSYRK and
            mirror scratch for ``n_mat`` output rows.
        solves_in_buffer: A lone eigen worker decomposes K_loco_buf itself,
            not a copy of it or a cut from it.
    """

    matrix_gb: float
    chunk_buffer_gb: float
    statistics_gb: float = 0.0
    solves_in_buffer: bool = False

    @property
    def while_consuming_gb(self) -> float:
        """S_full, K_loco_buf, one S_chr, and the accumulation working space."""
        return 3 * self.matrix_gb + self.chunk_buffer_gb + self.statistics_gb

    @property
    def beside_lone_solve_gb(self) -> float:
        """What stays live beside one solve, whose own peak counts its input.

        A solve in K_loco_buf starts once S_chr is subtracted into it and the
        accumulation space is freed, which leaves S_full and the statistics.
        """
        if self.solves_in_buffer:
            return self.matrix_gb + self.statistics_gb
        return self.while_consuming_gb

    def lone_consumer_gb(self, solve_gb: float, association_gb: float) -> float:
        """What one worker's solve and association add to ``while_consuming_gb``.

        Association is charged beside K_loco_buf even after a solve in it:
        DSYEVR returns a new matrix, and a cached eigenpair is read while the
        buffer holds the next kinship.
        """
        if not self.solves_in_buffer:
            return max(solve_gb, association_gb)
        peak_gb = self.beside_lone_solve_gb + max(
            solve_gb, self.matrix_gb + association_gb
        )
        return max(0.0, peak_gb - self.while_consuming_gb)


def loco_retained_set(
    n_mat: int,
    n_samples: int,
    chunk_size: int,
    *,
    n_snps: int,
    collect_stats: bool = True,
) -> LocoRetainedSet:
    """Size the retained set for ``n_mat``-order matrices over ``n_samples`` inputs."""
    return LocoRetainedSet(
        array_gb(n_mat, n_mat),
        kinship_chunk_gb(n_samples, chunk_size) + dsyrk_scratch_gb(n_mat),
        array_gb(5 if collect_stats else 1, n_snps),
    )


class _LocoPassPlan(NamedTuple):
    """Chromosomes per disk pass for streaming LOCO kinship.

    Attributes:
        batch_size: Chromosomes accumulated per disk pass.
        single_pass: One pass covers every chromosome that has SNPs.
        required_gb: Peak for this batch size: the retained set, the
            consumer, and ``batch_size - 1`` further S_chr accumulators.
    """

    batch_size: int
    single_pass: bool
    required_gb: float


def plan_loco_passes(
    retained: LocoRetainedSet,
    consumer_gb: float,
    n_chr_with_snps: int,
    available_gb: float,
    *,
    budget_gb: float | None,
    max_batch_chrs: int | None,
) -> _LocoPassPlan:
    """Pick the chromosomes-per-pass batch size that fits both ceilings.

    Pure sizing math (no I/O), so it can be unit-tested at scale. A pass
    holds S_full, K_loco_buf, the disk buffer, and one S_chr per chromosome
    in the batch, with ``consumer_gb`` reserved for the eigen or association
    work that runs while the stream is live. The batch is the largest count
    whose peak fits ``memory.headroom_gb`` and ``memory.budget_headroom_gb``,
    capped by ``max_batch_chrs`` and ``n_chr_with_snps``, and never
    below one chromosome; the caller gates that floor. A single-pass run is
    ``batch_size == n_chr_with_snps``, one batch covering every chromosome.

    Both headrooms take the margin of the requirement, the same margin
    ``memory.admits`` applies to the batch they produce, so the two agree
    except at an exact tie, which the final ``admits`` check settles.

    Args:
        retained: The stream's live matrices and disk buffer.
        consumer_gb: What the downstream eigen and association work adds to
            the retained set at its peak.
        n_chr_with_snps: Chromosomes that take an accumulator slot
            (``_batch_chromosomes``).
        available_gb: Free RAM in GB (the caller reads psutil once).
        budget_gb: User-set ceiling in GB, or None for no ceiling.
        max_batch_chrs: Cap on chromosomes per pass, or None.

    Returns:
        The batch size, whether it is a single pass, and its peak.
    """
    fixed_gb = retained.while_consuming_gb - retained.matrix_gb + consumer_gb
    capacity_gb = memory.headroom_gb(available_gb)
    if budget_gb is not None:
        capacity_gb = min(capacity_gb, memory.budget_headroom_gb(budget_gb))
    batch_size = min(
        n_chr_with_snps, max(1, int((capacity_gb - fixed_gb) / retained.matrix_gb))
    )
    if max_batch_chrs is not None:
        batch_size = min(batch_size, max_batch_chrs)
    if batch_size > 1 and not memory.admits(
        fixed_gb + batch_size * retained.matrix_gb,
        available_gb=available_gb,
        budget_gb=budget_gb,
    ):
        batch_size -= 1
    return _LocoPassPlan(
        batch_size=batch_size,
        single_pass=n_chr_with_snps <= batch_size,
        required_gb=fixed_gb + batch_size * retained.matrix_gb,
    )


def _batch_chromosomes(
    chrs: list[str], n_chr_filtered: dict[str, int], batch_size: int
) -> list[list[str]]:
    """Split ``chrs`` into passes of at most ``batch_size`` accumulator slots.

    The pass plan counts on each chromosome's S_chr being spent before its
    solve. A chromosome without SNPs has none to spend, so one that opens the
    first pass takes a slot, and every other one follows a chromosome that has.
    """
    batches: list[list[str]] = [[]]
    slots = 0
    for chr_name in chrs:
        if n_chr_filtered[chr_name] > 0:
            if slots == batch_size:
                batches.append([])
                slots = 0
            slots += 1
        elif not batches[-1]:
            slots = 1
        batches[-1].append(chr_name)
    return batches


def compute_loco_kinship_streaming(
    dataset: GenotypeDataset,
    chunk_size: int = 10_000,
    maf_threshold: float = 0.0,
    miss_threshold: float = 1.0,
    check_memory: bool = True,
    show_progress: bool = True,
    ksnps_indices: np.ndarray | None = None,
    valid_indices: np.ndarray | None = None,
    mem_budget: float | None = None,
    *,
    filter_sample_indices: np.ndarray | None = None,
    output_chromosomes: Set[str] | None = None,
    collect_stats: bool = True,
    _max_batch_chrs: int | None = None,
    consumer_gb: float,
    info_threshold: float = 0.0,
) -> LocoKinshipStream:
    """Compute LOCO kinship matrices from disk-streamed genotypes.

    See the module docstring for the subtraction algorithm. The first pass
    accumulates S_full and the first batch's S_chr, and records the per-SNP
    statistics and filtered counts. Later passes accumulate only their
    batch's S_chr, reading only its surviving columns for BED input.
    The filter is not known before the first pass, so
    ``plan_loco_passes`` sizes batches against the requested chromosomes the
    BIM (and -ksnps) leaves SNPs on, and picks one pass when all of them fit
    alongside S_full. An S_chr is allocated only for a chromosome that keeps
    SNPs. The ValueErrors below surface on the first advance of the stream.

    Args:
        dataset: The genotypes, opened once by the caller. Chromosomes come
            from ``dataset.partitions``.
        chunk_size: Number of SNPs per chunk (default 10,000).
        maf_threshold: Minimum MAF for SNP inclusion (default 0.0 = no filter).
        miss_threshold: Maximum missing rate (default 1.0 = no filter).
        check_memory: If True (default), check available memory before allocation.
        show_progress: If True (default), show progress bar during iteration.
        ksnps_indices: Pre-resolved column indices for -ksnps restriction, or None.
        valid_indices: Row indices (into the full n_samples axis) to retain before
            accumulation. When provided, each yielded K_loco has shape
            (n_valid, n_valid) where n_valid = len(valid_indices), eliminating
            the post-hoc np.ix_ copy. When None, K_loco has shape
            (n_samples, n_samples) (default).
        mem_budget: User-set ceiling in GB, or None for no ceiling. A second
            capacity beside physical RAM: the batch planner sizes the
            chromosome batch against the smaller of the two, and the gate
            before pass 1 vetoes the run when it does not cover the
            retained set plus ``consumer_gb`` (``memory.admits``).
        filter_sample_indices: Samples used for SNP filtering, or None for all
            BED samples. Independent of output rows and full-population centering.
        output_chromosomes: Emit a matrix for each of these chromosomes in
            biological order (default all). Only their per-chromosome sums
            are needed. S_full, its count and SNP statistics remain genome-wide.
        _max_batch_chrs: Cap on chromosomes per pass, applied on top of the
            memory-based batch size. Tests use it to exercise multi-pass
            without mocking psutil.
        consumer_gb: What the downstream eigen and association work adds to
            the retained set at its peak. The gate and the batch planner both
            reserve it.
        collect_stats: Expose SNP statistics for association. Kinship-only
            callers can omit the sink unless BED replay or validation needs it.
        info_threshold: Minimum imputation INFO over the filtering rows,
            kept at INFO >= threshold (default 0.0 = no filter). The
            first-pass statistics carry every SNP's INFO either way.

    Returns:
        A consume-once LocoKinshipStream. Iterate it for (chr_name, K_loco) pairs,
        where chr_name is the chromosome being excluded and K_loco has shape
        (n_valid, n_valid) when valid_indices is provided, else
        (n_samples, n_samples). Read ``.snp_stats`` for the first pass's
        statistics over the filtering rows, once the first matrix is yielded.
        Centering always uses all BED samples; valid_indices selects matrix
        rows only. Each yielded matrix aliases a shared
        buffer overwritten on the next advance, so consume it before advancing, or call
        ``.materialize()`` to collect independent copies.

    Raises:
        MemoryError: If check_memory=True and the retained set (S_full,
            K_loco_buf, one S_chr, accumulation space) plus ``consumer_gb`` does
            not fit available RAM or ``mem_budget``.
        ValueError: If no SNPs pass filtering, if all filtered SNPs are on
            a single chromosome, or if ``info_threshold`` > 0 on genotypes
            without INFO.
    """
    start_time = time.perf_counter()

    n_samples = dataset.n_samples
    n_snps = dataset.n_variants

    if valid_indices is not None:
        validate_valid_indices(valid_indices, n_samples)
    if filter_sample_indices is not None:
        validate_valid_indices(filter_sample_indices, n_samples)

    output_chrs = sorted(dataset.partitions, key=chr_sort_key)
    if output_chromosomes is not None:
        output_chrs = [c for c in output_chrs if c in output_chromosomes]

    n_mat = len(valid_indices) if valid_indices is not None else n_samples
    logger.info("Computing LOCO Kinship (streaming)")
    logger.info(
        f"  Individuals: {n_mat:,}"
        + (f" (filtered from {n_samples:,})" if n_mat != n_samples else "")
    )
    logger.info(f"  SNPs: {n_snps:,}")
    logger.info(f"  LOCO matrices: {len(output_chrs)}")
    logger.info(f"  Chunk size: {chunk_size:,}")

    ksnps_indices = validate_snp_indices(ksnps_indices, n_snps, "-ksnps", kinship=True)
    snp_filter = KinshipSnpFilter(
        maf_threshold,
        miss_threshold,
        ksnps_restriction(ksnps_indices, n_snps),
        filter_sample_indices,
        info_threshold,
    )
    restriction = snp_filter.restriction
    n_chr_candidates = {
        c: len(dataset.partitions[c])
        if restriction is None
        else int(np.count_nonzero(restriction[dataset.partitions[c]]))
        for c in output_chrs
    }
    n_chr_planned = sum(
        1 for i, count in enumerate(n_chr_candidates.values()) if count > 0 or i == 0
    )

    available_gb = memory.available_ram_gb()
    need_stats = collect_stats or (
        dataset.encoding.validates_hard_calls and not dataset.guarantees_hard_calls
    )
    while True:
        retained = loco_retained_set(
            n_mat,
            n_samples,
            min(chunk_size, n_snps),
            n_snps=n_snps,
            collect_stats=need_stats,
        )
        plan = plan_loco_passes(
            retained,
            consumer_gb,
            n_chr_planned,
            available_gb,
            budget_gb=mem_budget,
            max_batch_chrs=_max_batch_chrs,
        )
        if need_stats or plan.single_pass or not dataset.guarantees_hard_calls:
            break
        need_stats = True
    if check_memory:
        memory.require(
            retained.while_consuming_gb + consumer_gb,
            available_gb,
            "LOCO working set (3 matrices + accumulation working space "
            f"{retained.while_consuming_gb:.1f}GB, {consumer_gb:.1f}GB more to "
            "solve and associate)",
            budget_gb=mem_budget,
        )
        memory.require(
            plan.required_gb,
            memory.available_ram_gb(),
            "LOCO kinship",
            budget_gb=mem_budget,
        )

    if mem_budget is not None:
        logger.info(f"  Memory budget: {mem_budget:.1f}GB")

    batch_size = plan.batch_size
    first_batch = _batch_chromosomes(output_chrs, n_chr_candidates, batch_size)[0]
    stats_sink = SnpStatsSink.for_snps(n_snps) if need_stats else None

    if plan.single_pass and plan.required_gb > 10:
        logger.info(
            f"LOCO streaming: single-pass ({plan.required_gb:.1f}GB for "
            f"up to {n_chr_planned} chromosomes)"
        )
    elif not plan.single_pass:
        single_pass_gb = (
            retained.while_consuming_gb
            + consumer_gb
            + (n_chr_planned - 1) * retained.matrix_gb
        )
        logger.warning(
            f"LOCO streaming: multi-pass mode ({batch_size} chromosomes/pass). "
            f"Single-pass would need {single_pass_gb:.1f}GB, "
            f"available {available_gb:.1f}GB."
        )

    passes = _LocoPasses(
        dataset, snp_filter, chunk_size, valid_indices, show_progress, n_mat, stats_sink
    )
    return LocoKinshipStream(
        _matrices=passes.matrices(
            plan, first_batch, output_chrs, ksnps_indices, start_time
        ),
        _stats=stats_sink if collect_stats else None,
    )


def _validate_loco_counts(
    n_chr_filtered: dict[str, int],
    output_chrs: list[str],
    n_snps: int,
    ksnps_indices: np.ndarray | None,
    stats_sink: SnpStatsSink | None,
) -> tuple[int, int]:
    """Validate across the whole genome before publishing any requested matrix."""
    stats = stats_sink.stats if stats_sink else None
    if stats is not None and stats.n_unexpected > 0:
        logger.warning(
            f"LOCO kinship genotype validation: {stats.n_unexpected} values "
            "outside expected range {0, 1, 2, NaN}"
        )
    n_filtered = sum(n_chr_filtered.values())
    for chromosome, count in n_chr_filtered.items():
        if count == n_filtered:
            raise ValueError(
                f"Cannot compute LOCO kinship: all {n_filtered} filtered SNPs "
                f"are on chromosome '{chromosome}'."
            )
    if ksnps_indices is not None:
        logger.info(
            f"Kinship SNP list: restricting to {len(ksnps_indices)} requested "
            f"SNPs ({n_filtered} retained after intersection)"
        )
    if n_filtered < n_snps:
        logger.info(
            f"LOCO kinship filtering: {n_filtered:,} SNPs retained, "
            f"{n_snps - n_filtered:,} removed (MAF/missing/monomorphic)"
        )
    chrs_without_snps = [c for c in output_chrs if n_chr_filtered[c] == 0]
    if chrs_without_snps:
        logger.warning(
            f"{len(chrs_without_snps)} chromosome(s) have 0 ksnps after "
            f"filtering: {chrs_without_snps}. LOCO will use full kinship for "
            "these (nothing to leave out)."
        )

    return n_filtered, len(chrs_without_snps)


@dataclass(frozen=True)
class _LocoPasses:
    """Own the source and statistics shared across streamed chromosome batches."""

    dataset: GenotypeDataset
    snp_filter: KinshipSnpFilter
    chunk_size: int
    valid_indices: np.ndarray | None
    show_progress: bool
    n_mat: int
    stats_sink: SnpStatsSink | None

    def accumulate(
        self,
        chr_subset: list[str],
        desc: str,
        *,
        S_full: np.ndarray | None,
        n_chr_filtered: dict[str, int] | None,
    ) -> dict[str, np.ndarray]:
        chromosomes = self.dataset.variants.chr
        chr_set = set(chr_subset)
        if S_full is None and self.dataset.guarantees_hard_calls:
            assert self.stats_sink is not None
            assert self.stats_sink.stats is not None
            chunks = _replay_bed_chunks(
                self.dataset,
                self.stats_sink.stats,
                self.snp_filter,
                chr_subset,
                self.chunk_size,
                self.valid_indices,
                desc if self.show_progress else None,
            )
        else:
            chunks = filtered_kinship_chunks(
                self.dataset,
                chunk_size=self.chunk_size,
                snp_filter=self.snp_filter,
                mode="centered",
                output_rows=self.valid_indices,
                show_progress=self.show_progress,
                desc=desc,
                stats_sink=self.stats_sink if S_full is not None else None,
                wanted=None
                if S_full is not None
                else lambda global_idx: not chr_set.isdisjoint(chromosomes[global_idx]),
            )
        return _accumulate_pass(
            chunks, chromosomes, chr_set, S_full, self.n_mat, n_chr_filtered
        )

    def matrices(
        self,
        plan: _LocoPassPlan,
        first_batch: list[str],
        output_chrs: list[str],
        ksnps_indices: np.ndarray | None,
        start_time: float,
    ) -> Iterator[tuple[str, np.ndarray]]:
        S_full = new_accumulator(self.n_mat)
        n_chr_filtered = dict.fromkeys(self.dataset.partitions, 0)
        S_chr = self.accumulate(
            first_batch,
            "LOCO: kinship accumulation"
            if plan.single_pass
            else f"LOCO: pass 1 (S_full + {len(first_batch)} chr)",
            S_full=S_full,
            n_chr_filtered=n_chr_filtered,
        )
        n_filtered, n_empty = _validate_loco_counts(
            n_chr_filtered,
            output_chrs,
            self.dataset.n_variants,
            ksnps_indices,
            self.stats_sink,
        )
        rest = output_chrs[len(first_batch) :]
        filtered_away = list(takewhile(lambda c: n_chr_filtered[c] == 0, rest))
        batches = [first_batch + filtered_away]
        rest = rest[len(filtered_away) :]
        if rest:
            batches += _batch_chromosomes(rest, n_chr_filtered, plan.batch_size)
        n_batches = len(batches)
        elapsed = time.perf_counter() - start_time
        logger.info(
            f"LOCO streaming accumulation complete in {elapsed:.2f}s, "
            f"computing {len(batches[0])} LOCO matrices"
            if n_batches == 1
            else f"LOCO: pass 1/{n_batches} accumulation complete in {elapsed:.2f}s"
        )

        K_loco_buf = np.empty_like(S_full)
        for i, batch_chrs in enumerate(batches):
            if i > 0:
                accumulated = [c for c in batch_chrs if n_chr_filtered[c] > 0]
                S_chr = self.accumulate(
                    accumulated,
                    f"LOCO: pass {i + 1}/{n_batches} ({len(accumulated)} chr)",
                    S_full=None,
                    n_chr_filtered=None,
                )
            yield from _yield_loco_matrices(
                S_full, S_chr, batch_chrs, n_chr_filtered, n_filtered, K_loco_buf
            )
            del S_chr
            gc.collect()

        if n_batches > 1:
            elapsed = time.perf_counter() - start_time
            logger.info(
                f"LOCO multi-pass complete in {elapsed:.2f}s, "
                f"{n_batches} passes over "
                f"{len(output_chrs) - n_empty} chromosomes"
            )
