"""Shared NumPy LMM chunk engine (orchestrator).

Owns the per-run chunk loop that the batch, disk-streaming, and LOCO NumPy
runners share. It consumes prepared genotypes, final dispatch, and chunk
geometry, drives the optional rotate/compute pipeline, imputes missing genotypes,
rotates via
``jlinalg.dgemm``, prepares Uab inputs, dispatches compute, and accumulates
per-chunk diagnostics. Callers provide one bound genotype session and a result
sink; everything after that boundary is owned here.

The kernel and the state it needs live in ``chunk_kernel``, chunk sizing in
``chunk_sizing``, and the overlapped driver in ``chunk_pipeline``; this module
wires them together.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from loguru import logger

from jamma import jlinalg
from jamma.core.progress import progress_iterator
from jamma.core.threading import (
    blas_thread_label,
    blas_threads,
    get_c_extension_thread_count,
)
from jamma.estimates import estimate_lmm_seconds
from jamma.lmm import accel
from jamma.lmm.assoc_output import ChunkSink
from jamma.lmm.chunk_kernel import Kernel, RunInvariants, make_kernel
from jamma.lmm.chunk_pipeline import _drive_pipeline, plan_thread_budget
from jamma.lmm.chunk_sizing import LmmChunkPlan
from jamma.lmm.dispatch import DispatchPath
from jamma.lmm.genotype_source import PreparedGenotypes
from jamma.lmm.impute import impute_missing_inplace
from jamma.lmm.pab import reset_p_yy_warned
from jamma.lmm.prepare_common import NullFit, RotatedBasis
from jamma.lmm.schema import ChunkRunStats, LmmConfig, ModeSpec
from jamma.lmm.workspace import WorkspaceSpec

LAMBDA_BOUND_TOL = 1e-3


def _count_lambda_boundary_hits(
    mode: ModeSpec,
    arrays: dict[str, np.ndarray],
    l_min: float,
    l_max: float,
) -> tuple[int, int]:
    """Count SNPs whose optimised lambdas sit at the lower and upper bound.

    Returns:
        Tuple of (n_at_lmin, n_at_lmax), counting distinct non-degenerate SNPs.
    """
    if not mode.lambda_keys:
        return 0, 0
    first = np.asarray(arrays[mode.lambda_keys[0]])
    at_lmin = np.zeros(first.shape, dtype=bool)
    at_lmax = np.zeros(first.shape, dtype=bool)
    valid = (
        ~np.isnan(np.asarray(arrays["logls"]))
        if "logls" in arrays
        else np.ones(first.shape, dtype=bool)
    )
    for key in mode.lambda_keys:
        lambdas = np.asarray(arrays[key])
        finite_valid = valid & np.isfinite(lambdas)
        at_lmin |= finite_valid & (lambdas / l_min < 1 + LAMBDA_BOUND_TOL)
        at_lmax |= finite_valid & (lambdas / l_max > 1 - LAMBDA_BOUND_TOL)
    return int(np.sum(at_lmin)), int(np.sum(at_lmax))


def _log_lambda_boundary_warning(
    n_at_lmin: int,
    n_at_lmax: int,
    l_min: float,
    l_max: float,
    prefix: str = "",
) -> None:
    """Emit a warning if any SNPs converged at lambda bounds.

    Args:
        n_at_lmin: Count of SNPs at lower bound.
        n_at_lmax: Count of SNPs at upper bound.
        l_min: Lower lambda bound.
        l_max: Upper lambda bound.
        prefix: Optional prefix for log message (e.g. "LOCO ").
    """
    if n_at_lmin > 0 or n_at_lmax > 0:
        parts = []
        if n_at_lmin > 0:
            parts.append(f"{n_at_lmin} SNPs at l_min={l_min:.1e}")
        if n_at_lmax > 0:
            parts.append(f"{n_at_lmax} SNPs at l_max={l_max:.1e}")
        logger.warning(f"{prefix}Lambda bound convergence: {', '.join(parts)}")


class LmmChunkRange(NamedTuple):
    """Contiguous half-open range in the filtered SNP coordinate space."""

    filtered_start: int
    filtered_end: int

    @property
    def length(self) -> int:
        return self.filtered_end - self.filtered_start

    def validate_next(self, expected_start: int, n_filtered: int) -> None:
        if self.filtered_start != expected_start:
            raise RuntimeError(
                "raw LMM chunks must be contiguous in filtered SNP order: "
                f"expected start {expected_start}, got {self.filtered_start}"
            )
        if self.filtered_end <= self.filtered_start:
            raise RuntimeError(
                "raw LMM chunks must be non-empty after empty chunks are skipped: "
                f"got [{self.filtered_start}, {self.filtered_end})"
            )
        if self.filtered_end > n_filtered:
            raise RuntimeError(
                "raw LMM chunk extends past filtered SNP count: "
                f"end {self.filtered_end}, n_filtered {n_filtered}"
            )


class RawLmmChunk(NamedTuple):
    """Raw genotype chunk handed to the shared NumPy LMM chunk runner.

    ``genotypes`` must be a mutable float64 array with shape
    ``(n_samples, filtered_end - filtered_start)``. Chunk ranges are in the
    filtered SNP coordinate space and must arrive contiguously.
    """

    genotypes: np.ndarray
    filtered_start: int
    filtered_end: int

    @property
    def filtered_range(self) -> LmmChunkRange:
        return LmmChunkRange(self.filtered_start, self.filtered_end)


class _PreparedLmmChunk(NamedTuple):
    """A rotated chunk ready for compute, tagged with its filtered SNP range.

    ``data`` is raw ``utg_t`` with shape ``(n_snps, n_samples)``. Every
    phenotype consumer sees this same rotation. A fallback consumer derives
    its phenotype-dependent Uab immediately before its sequential compute.
    """

    data: np.ndarray
    filtered_range: LmmChunkRange


@dataclass(slots=True)
class _PhenotypeConsumer:
    """One phenotype's kernel, sink, diagnostics, and timing."""

    inv: RunInvariants
    kernel: Kernel
    chunk_sink: ChunkSink
    processed: int = 0
    compute_s: float = 0.0
    result_write_s: float = 0.0
    nan_counts: dict[str, int] = field(default_factory=dict)
    n_at_lmin: int = 0
    n_at_lmax: int = 0

    def compute_and_write(self, prepared: _PreparedLmmChunk, omp_threads: int) -> None:
        chunk_range = prepared.filtered_range
        filtered_start = chunk_range.filtered_start
        actual_len = chunk_range.length
        if filtered_start != self.processed:
            raise RuntimeError(
                "prepared LMM chunks reached compute out of order: "
                f"expected start {self.processed}, got {filtered_start}"
            )

        t_compute_start = time.perf_counter()
        cr = self.kernel.compute_chunk(prepared.data, omp_threads, self.processed)
        self.compute_s += time.perf_counter() - t_compute_start

        t_write_start = time.perf_counter()
        chunk_arrays = {
            column.array_key: cr[column.array_key][:actual_len]
            for column in self.inv.mode.stat_columns
        }
        chunk_lmin, chunk_lmax = _count_lambda_boundary_hits(
            self.inv.mode, chunk_arrays, self.inv.l_min, self.inv.l_max
        )
        self.n_at_lmin += chunk_lmin
        self.n_at_lmax += chunk_lmax
        for key, arr in chunk_arrays.items():
            if arr.dtype.kind != "f":
                continue
            n_nan = int(np.count_nonzero(np.isnan(arr)))
            if n_nan > 0:
                self.nan_counts[key] = self.nan_counts.get(key, 0) + n_nan

        self.chunk_sink(chunk_arrays, filtered_start, chunk_range.filtered_end)
        self.processed += actual_len
        self.result_write_s += time.perf_counter() - t_write_start

    def finish(self, n_filtered: int, lambda_warning_prefix: str) -> ChunkRunStats:
        """Check every SNP was written, log diagnostics, and report timing."""
        if self.processed != n_filtered:
            raise RuntimeError(
                "Pre-allocated array size mismatch: wrote "
                f"{self.processed} results, expected {n_filtered}. "
                "This is an internal error; please report this issue with "
                "your dataset dimensions."
            )
        for key, n_nan in self.nan_counts.items():
            logger.warning(
                f"{n_nan}/{n_filtered} SNPs have NaN {key}; check for "
                "degenerate genotypes and kinship matrix quality"
            )
        _log_lambda_boundary_warning(
            self.n_at_lmin,
            self.n_at_lmax,
            self.inv.l_min,
            self.inv.l_max,
            prefix=lambda_warning_prefix,
        )
        return ChunkRunStats(
            processed=self.processed,
            compute_s=self.compute_s,
            result_write_s=self.result_write_s,
        )


class GroupedChunkRunStats(NamedTuple):
    """Per-phenotype compute/write timing plus one shared rotation timing."""

    phenotypes: tuple[ChunkRunStats, ...]
    rotation_s: float


class PhenotypeChunkJob(NamedTuple):
    """One phenotype's null fit and result destination in a shared chunk pass."""

    fit: NullFit
    chunk_sink: ChunkSink


class _ChunkEngine:
    """The chunk loop's state: its buffers, its thread split, its counters.

    ``prepare`` rotates each chunk and ``compute_and_write`` consumes it. Both
    share the buffers and counters here. The OpenMP allocation is fixed by the
    per-run thread plan before the pipeline starts.
    """

    def __init__(
        self,
        *,
        consumers: tuple[_PhenotypeConsumer, ...],
        U: np.ndarray,
        filtered_means: np.ndarray,
        raw_chunks: Iterator[RawLmmChunk],
        chunk_size: int,
        n_buffers: int,
        omp_threads: int,
    ) -> None:
        if not consumers:
            raise ValueError("chunk engine requires at least one phenotype consumer")
        self.consumers = consumers
        self.inv = consumers[0].inv
        self.U = U
        self.filtered_means = filtered_means
        self.raw_chunks = raw_chunks
        self.chunk_size = chunk_size

        self.omp_threads = omp_threads

        n_samples = self.inv.n_samples
        self.utg_bufs = [
            np.empty((chunk_size, n_samples), dtype=np.float64)
            for _ in range(n_buffers)
        ]

        self.chunk_counter = 0
        self.next_expected_start = 0

    def prepare(self) -> _PreparedLmmChunk | None:
        """Pull the next raw chunk, impute it, rotate it, and shape it for the kernel.

        Native jlinalg converts operands to C order. Pass the C-contiguous
        view of the dosages and let BLAS transpose only row-major input.

        Returns None once the source is exhausted. Runs on the background thread
        during a pipelined run, so it touches only its own buffers and counters.
        """
        raw = self._next_non_empty_chunk()
        if raw is None:
            return None

        chunk_range = raw.filtered_range
        chunk_range.validate_next(self.next_expected_start, self.inv.n_filtered)
        actual_len = chunk_range.length
        if raw.genotypes.shape != (self.inv.n_samples, actual_len):
            raise ValueError(
                "raw LMM chunk shape mismatch: expected "
                f"({self.inv.n_samples}, {actual_len}), got {raw.genotypes.shape}"
            )
        self.next_expected_start = chunk_range.filtered_end

        buf_idx = self.chunk_counter % len(self.utg_bufs)
        self.chunk_counter += 1

        impute_missing_inplace(
            raw.genotypes,
            self.filtered_means[chunk_range.filtered_start : chunk_range.filtered_end],
        )

        utg_out = self.utg_bufs[buf_idx][:actual_len, :]
        if raw.genotypes.flags.f_contiguous:
            utg_t = jlinalg.dgemm(raw.genotypes.T, self.U, out=utg_out)
        else:
            utg_t = jlinalg.dgemm(raw.genotypes, self.U, transa="T", out=utg_out)

        return _PreparedLmmChunk(utg_t, chunk_range)

    def _next_non_empty_chunk(self) -> RawLmmChunk | None:
        """Skip zero-length chunks, checking each keeps the contiguity contract."""
        raw = next(self.raw_chunks, None)
        while raw is not None and raw.filtered_end <= raw.filtered_start:
            empty_range = raw.filtered_range
            if empty_range.filtered_start != empty_range.filtered_end:
                raise RuntimeError(
                    "raw LMM chunk has an invalid empty range: "
                    f"[{empty_range.filtered_start}, {empty_range.filtered_end})"
                )
            if empty_range.filtered_start != self.next_expected_start:
                raise RuntimeError(
                    "empty raw LMM chunks must preserve contiguous order: "
                    f"expected {self.next_expected_start}, "
                    f"got {empty_range.filtered_start}"
                )
            raw = next(self.raw_chunks, None)
        return raw

    def compute_and_write(self, prepared: _PreparedLmmChunk) -> None:
        """Run one shared rotation through every phenotype consumer."""
        for consumer in self.consumers:
            consumer.compute_and_write(prepared, self.omp_threads)


def run_lmm_chunk_source_numpy_group(
    *,
    genotypes: PreparedGenotypes,
    basis: RotatedBasis,
    jobs: tuple[PhenotypeChunkJob, ...],
    config: LmmConfig,
    dispatch: DispatchPath,
    chunks: LmmChunkPlan,
    workspace: WorkspaceSpec,
    progress_label: str = "LMM association",
    lambda_warning_prefix: str = "",
) -> GroupedChunkRunStats:
    """Rotate each raw genotype chunk once for a bounded phenotype group.

    The prepared source owns aligned imputation means and raw chunks. This
    function consumes it with the selected dispatch and chunk geometry
    (``chunks``, already tightened to the filtered SNP count), then owns
    pipeline driving, eigen-rotation, Uab preparation, C/Python compute dispatch,
    diagnostics, and timing. Every phenotype shares ``basis`` and ``config``;
    a job carries only what differs per phenotype. The caller returns before
    this runs when no SNP passed filtering.

    A result field that is all NaN (e.g. a non-PSD kinship matrix, or a phenotype
    made degenerate by collinear covariates) is surfaced via ``logger.warning``
    per field, not raised: an all-NaN result is a legitimate GEMMA-equivalent
    outcome for degenerate inputs, and a fatal abort would be both wrong there and
    sensitive to platform floating-point (the NaN fraction can differ by BLAS).
    """
    if not jobs:
        raise ValueError("at least one phenotype chunk job is required")
    reset_p_yy_warned()

    n_samples = basis.n_samples
    n_filtered = genotypes.n_filtered
    show_progress = config.show_progress

    if genotypes.analyzed_sample_count != n_samples:
        raise ValueError(
            "prepared genotype sample count does not match prepared LMM run: "
            f"got {genotypes.analyzed_sample_count} and {n_samples}"
        )

    chunk_size = chunks.chunk_size
    n_chunks = chunks.n_chunks
    use_pipeline = chunks.use_pipeline

    if show_progress:
        logger.info(f"  Analyzed individuals: {n_samples:,}")
        logger.info(f"  Analyzed SNPs: {n_filtered:,}")
        if chunk_size < n_filtered:
            logger.info(
                f"  Processing in {n_chunks} chunks ({chunk_size:,} SNPs/chunk)"
            )

    threads = plan_thread_budget(
        n_samples=n_samples,
        omp_threads=get_c_extension_thread_count(dispatch.is_native, accel.HAS_OPENMP),
        max_omp_threads=workspace.max_threads,
        use_pipeline=use_pipeline,
    )
    compute_label = f"C-ext={threads.omp}" if dispatch.is_native else "compute=NumPy"
    rotation_label = blas_thread_label(threads.rotation, jlinalg.blas_backend)
    logger.info(f"Association threads: rotation={rotation_label} | {compute_label}")
    consumer_list = []
    for job in jobs:
        invariants = RunInvariants.build(dispatch, basis, job.fit, config, n_filtered)
        consumer_list.append(
            _PhenotypeConsumer(
                invariants,
                make_kernel(invariants, workspace),
                job.chunk_sink,
            )
        )
    consumers = tuple(consumer_list)

    engine = _ChunkEngine(
        consumers=consumers,
        U=basis.U,
        filtered_means=genotypes.imputation_means,
        raw_chunks=genotypes.chunks(chunk_size),
        chunk_size=chunk_size,
        n_buffers=chunks.n_buffers,
        omp_threads=threads.omp,
    )

    rotation_s = 0.0
    if use_pipeline:
        rotation_s += _drive_pipeline(
            engine,
            n_chunks=n_chunks,
            rotation_threads=threads.rotation,
            n_samples=n_samples,
            n_filtered=n_filtered,
            show_progress=show_progress,
            progress_label=progress_label,
        )
    else:
        if show_progress and n_chunks > 1:
            chunk_iterator = progress_iterator(
                iter(range(n_chunks)),
                total=n_chunks,
                desc=progress_label,
                initial_eta_seconds=estimate_lmm_seconds(n_samples, n_filtered),
            )
        else:
            chunk_iterator = range(n_chunks)

        for _chunk_idx in chunk_iterator:
            t_rot_start = time.perf_counter()
            with blas_threads(threads.rotation):
                prepared_chunk = engine.prepare()
            rotation_s += time.perf_counter() - t_rot_start
            if prepared_chunk is None:
                break
            engine.compute_and_write(prepared_chunk)

    return GroupedChunkRunStats(
        phenotypes=tuple(
            consumer.finish(n_filtered, lambda_warning_prefix)
            for consumer in engine.consumers
        ),
        rotation_s=rotation_s,
    )
