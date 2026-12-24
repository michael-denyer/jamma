"""Association policy selected once; its chunk plan is narrowed after SNP filtering."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Literal, get_args

from jamma.core import memory
from jamma.core.memory import array_gb, block_working_set_gb
from jamma.core.threading import get_c_extension_thread_count, is_blas_controllable
from jamma.genotype.dataset import GenotypeEncoding
from jamma.genotype.snp_stats import COVARIATE_BLOCK, HWE_BLOCK
from jamma.kinship.memory import estimate_kinship_memory
from jamma.lmm import accel
from jamma.lmm.chunk_sizing import (
    LmmChunkPlan,
    chunk_budget_bytes,
    lmm_extra_bytes_per_snp,
)
from jamma.lmm.dispatch import DispatchPath, select_dispatch_path
from jamma.lmm.eigen_plan import EigenDriverPlan
from jamma.lmm.schema import DEFAULT_LMM_CONFIG, LmmConfig
from jamma.lmm.workspace import WorkspaceSpec

ExecutionMode = Literal["batch", "streaming", "loco"]
BackendRequest = Literal["auto", "numpy", "numpy-streaming"]
VALID_BACKENDS: tuple[BackendRequest, ...] = get_args(BackendRequest)
Backend = BackendRequest | Literal["loco"]

DEFAULT_STATS_CHUNK = 10_000
_STATS_VECTORS = 5


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    """Public summary of the selected execution mode."""

    mode: ExecutionMode
    reason: str = field(compare=False)

    def __post_init__(self) -> None:
        if not self.reason:
            raise ValueError("ExecutionPlan.reason must be non-empty")

    @property
    def runner_name(self) -> str:
        """Return the runner label used in logs and telemetry."""
        return f"numpy-{self.mode}"


@dataclass(frozen=True, slots=True)
class MemoryPlan:
    """Memory quote for one already-selected association plan.

    One figure per phase of the run and their maximum. Pure: the gating call
    sites read ``available_gb`` once themselves and hand both figures to
    ``ExecutableAssociationPlan.require``.
    """

    total_peak_gb: float
    compute_chunk_size: int
    kinship_gb: float
    eigen_gb: float
    statistics_gb: float
    association_gb: float
    selection_gb: float = 0.0


@dataclass(frozen=True, slots=True)
class KinshipShape:
    """The kinship matrix a run materialises before its eigendecomposition.

    ``n_samples`` is the matrix order: the input sample count when the matrix
    is read from disk or saved (both happen at full size), else the analysed
    count. ``loaded`` means one square read replaces the accumulation pass
    over the genotypes.
    """

    n_samples: int
    loaded: bool

    @classmethod
    def resolve(
        cls, n_samples: int, n_input_samples: int, *, loaded: bool, saved: bool
    ) -> KinshipShape:
        """The input order when loaded or saved, else the analysed order."""
        return cls(n_input_samples if loaded or saved else n_samples, loaded)


@dataclass(frozen=True, slots=True)
class ExecutableAssociationPlan:
    """Selected mode, dispatch, conservative geometry, and memory policy.

    ``kinship`` is None when the run materialises no kinship matrix: the
    eigenpairs are provided, or a standalone runner already holds it.
    ``reuse_kinship_stats`` keeps five vectors (mean, missing count, variance,
    INFO and global index) from kinship through genotype preparation.
    ``stats_panel_size`` narrows a separate streaming read when the reader
    supports it. LOCO uses this width only when all eigenpairs hit.
    """

    summary: ExecutionPlan
    dispatch: DispatchPath
    conservative_chunks: LmmChunkPlan
    n_samples: int
    n_input_samples: int
    n_snps_before_filter: int
    n_cvt: int
    mem_budget_gb: float | None
    workspace: WorkspaceSpec
    genotype_encoding: GenotypeEncoding
    phenotype_group_size: int = 1
    kinship: KinshipShape | None = None
    stats_block_size: int = DEFAULT_STATS_CHUNK
    resident_gb: float = 0.0
    reuse_kinship_stats: bool = False
    stats_panel_size: int | None = None
    include_hwe: bool = False
    largest_partition: int | None = None

    def __post_init__(self) -> None:
        if self.phenotype_group_size < 1:
            raise ValueError("phenotype_group_size must be >= 1")

    @property
    def resolved_kinship(self) -> KinshipShape:
        """The kinship shape of a plan that materialises a kinship matrix."""
        if self.kinship is None:
            raise ValueError("this association plan materialises no kinship matrix")
        return self.kinship

    def _group_workspace_bytes(self) -> int:
        """Fixed bytes for all phenotype kernels live in one bounded group."""
        group_size = self.phenotype_group_size
        if not self.dispatch.is_native:
            kernel_bytes = self.workspace.fixed_bytes
        else:
            kernel_bytes = group_size * self.workspace.fixed_bytes
        if group_size == 1:
            return kernel_bytes

        rows = 3 + self.dispatch.invariant_rows(self.n_cvt)
        prepared_bytes = (group_size - 1) * rows * self.n_samples * 8
        return kernel_bytes + prepared_bytes

    def price(
        self, *, eigen: EigenDriverPlan | Literal["loco-cache"] | None
    ) -> MemoryPlan:
        """Price every phase of the run this plan describes; the peak is their max.

        ``eigen=None`` means no decomposition runs: the eigenpairs are
        provided, or the caller is sizing the association phase alone.
        A LOCO cache hit reads statistics before opening the first eigenpair.
        A factored eigen plan leaves SNP selection and association holding the
        eigenvectors as two matrices, and both figures say so.
        """
        chunks = self.conservative_chunks
        scoped = self
        if eigen == "loco-cache":
            if self.stats_panel_size is not None:
                scoped = replace(self, n_snps_before_filter=self.stats_panel_size)
            kinship_gb = eigen_gb = 0.0
            statistics_gb = scoped._statistics_scratch_gb()
        else:
            kinship_gb = (
                0.0 if self.kinship is None else self._kinship_phase_gb(self.kinship)
            )
            eigen_gb = 0.0 if eigen is None else eigen.required_gb
            statistics_gb = 0.0
            if self.summary.mode != "loco" and not self.reuse_kinship_stats:
                statistics_gb = self._statistics_phase_gb()
        selection_gb = scoped._selection_phase_gb()
        association_gb = self._association_phase_gb() + array_gb(4, self._population())
        if isinstance(eigen, EigenDriverPlan) and eigen.factored:
            selection_gb += array_gb(self.n_samples, self.n_samples)
            association_gb += self._factored_rotation_gb()
        if self.summary.mode == "loco":
            association_gb += scoped._statistics_vectors_gb()
        if self.reuse_kinship_stats:
            retained_gb = array_gb(_STATS_VECTORS, self.n_snps_before_filter)
            kinship_gb += retained_gb
            if eigen is not None:
                eigen_gb += retained_gb
            association_gb += retained_gb
        return MemoryPlan(
            total_peak_gb=max(
                kinship_gb, eigen_gb, statistics_gb, selection_gb, association_gb
            ),
            compute_chunk_size=chunks.chunk_size,
            kinship_gb=kinship_gb,
            eigen_gb=eigen_gb,
            statistics_gb=statistics_gb,
            selection_gb=selection_gb,
            association_gb=association_gb,
        )

    def require(
        self, quote: MemoryPlan, *, available_gb: float, operation: str
    ) -> None:
        """Raise ``MemoryError`` unless the quote's peak passes this plan's ceilings.

        Every gate on a whole association run comes here with a quote from
        ``price``, whose ``eigen`` argument and the plan's own kinship shape
        and mode select the phases the peak covers.
        """
        memory.require(
            quote.total_peak_gb,
            available_gb,
            operation,
            budget_gb=self.mem_budget_gb,
            resident_gb=self.resident_gb,
        )

    def _kinship_phase_gb(self, kinship: KinshipShape) -> float:
        """Peak while the kinship matrix is read or accumulated."""
        if kinship.loaded:
            phase_gb = array_gb(kinship.n_samples, kinship.n_samples)
        else:
            phase_gb = estimate_kinship_memory(
                n_input_samples=self.n_input_samples,
                n_output_samples=kinship.n_samples,
                n_snps=self.n_snps_before_filter,
                chunk_size=DEFAULT_STATS_CHUNK,
            )
        if kinship.n_samples != self.n_samples:
            phase_gb = max(
                phase_gb,
                array_gb(kinship.n_samples, kinship.n_samples)
                + array_gb(self.n_samples, self.n_samples),
            )
        return phase_gb

    def _variants_read(self) -> int:
        if (
            self.summary.mode == "streaming"
            and not self.reuse_kinship_stats
            and self.stats_panel_size is not None
        ):
            return self.stats_panel_size
        return self.n_snps_before_filter

    def _population(self) -> int:
        if self.summary.mode == "loco" and self.largest_partition is not None:
            return self.largest_partition
        return self._variants_read()

    def _statistics_vectors_gb(self) -> float:
        return array_gb(
            _STATS_VECTORS + (3 if self.include_hwe else 0), self._variants_read()
        )

    def _selection_phase_gb(self) -> float:
        """Price the all-pass bound while the complete statistics are still live.

        Four outputs, validated partition, selected positions, allele frequencies
        and a vector for masks also cover earlier restriction and QC scratch.
        HWE boxes three counts and a result per locus in bounded blocks. The
        covariate r2 filter reads the surviving dosages in bounded blocks.
        """
        population = self._population()
        scratch = array_gb(8, population)
        if self.include_hwe:
            scratch += array_gb(24, min(population, HWE_BLOCK))
        if self.n_cvt > 1:
            width = min(population, COVARIATE_BLOCK)
            scratch += array_gb(self.n_input_samples, width)
            scratch += self.genotype_encoding.block_overhead_gb(
                self.n_input_samples, self.n_samples, width
            )
        return self._held_gb() + self._statistics_vectors_gb() + scratch

    def _held_gb(self) -> float:
        held_gb = array_gb(self.n_samples, self.n_samples)
        if self.summary.mode == "batch":
            held_gb += array_gb(self.n_input_samples, self.n_snps_before_filter)
        return held_gb

    def _statistics_phase_gb(self) -> float:
        return self._held_gb() + self._statistics_scratch_gb()

    def _statistics_scratch_gb(self) -> float:
        """Statistics vectors plus the larger of the read and kernel scratch.

        The five result vectors span every variant in the pass. HWE adds
        three int64 genotype counts per variant. Only the read and kernel
        buffers shrink with the block width. Price the NumPy kernel even
        when the native kernel is available.
        """
        n = self.n_samples
        vectors_gb = self._statistics_vectors_gb()
        width = min(self.stats_block_size, self._variants_read())
        overhead_gb = self.genotype_encoding.block_overhead_gb(
            self.n_input_samples, n, width
        )
        read_gb = array_gb(self.n_input_samples, width) + overhead_gb
        return vectors_gb + max(read_gb, block_working_set_gb(n, width))

    def _factored_rotation_gb(self) -> float:
        """What factored eigenvectors add to association: a matrix and a buffer.

        The second (n, n) factor, and the one half-rotated chunk that sits
        between the two multiplies.
        """
        n = self.n_samples
        return array_gb(n, n) + array_gb(n, self.conservative_chunks.chunk_size)

    def _association_phase_gb(self) -> float:
        """Peak of the association pass at this chunk width and phenotype group.

        U, the held genotypes over every input sample, the read's overhead
        (decode buffers, or the analysed-row copy of a chunk), one UtG
        rotation buffer per engine buffer, one chunk of Uab/Iab, and the
        kernel workspace. Batch holds the whole genotype matrix; streaming
        and LOCO hold one raw chunk. Uab/Iab is counted once: ``_ChunkEngine``
        builds it in ``compute_and_write`` on the calling thread, one consumer
        at a time, while the pipelined ``prepare`` only fills the next
        rotation buffer.
        """
        chunks = self.conservative_chunks
        n = self.n_samples
        genotype_cols = (
            self.n_snps_before_filter
            if self.summary.mode == "batch"
            else chunks.chunk_size
        )
        uab_iab_bytes = chunks.chunk_size * lmm_extra_bytes_per_snp(
            n, self.n_cvt, self.dispatch
        )
        workspace_bytes = (
            self._group_workspace_bytes()
            + chunks.chunk_size * self.workspace.bytes_per_snp
        )
        read_width = min(chunks.chunk_size, self.n_snps_before_filter)
        overhead_gb = self.genotype_encoding.block_overhead_gb(
            self.n_input_samples, n, read_width
        )
        return (
            overhead_gb
            + array_gb(n, n)
            + array_gb(n, genotype_cols)
            + chunks.n_buffers * array_gb(n, chunks.chunk_size)
            + uab_iab_bytes / 1e9
            + array_gb(self.n_input_samples - n, genotype_cols)
            + workspace_bytes / 1e9
        )


def _quote_fits(plan: ExecutableAssociationPlan, *, available_gb: float) -> bool:
    """Apply the plan's ceilings to the association phase alone.

    Narrowing the chunk or the phenotype group moves only that phase. The
    kinship, eigen, and statistics figures are fixed by the sample counts,
    so the preflight gates them once on the whole quote.
    """
    return memory.admits(
        plan.price(eigen=None).association_gb,
        available_gb=available_gb,
        budget_gb=plan.mem_budget_gb,
        resident_gb=plan.resident_gb,
    )


def widest_chunks(
    plan: ExecutableAssociationPlan,
    fits: Callable[[ExecutableAssociationPlan], bool],
) -> ExecutableAssociationPlan:
    """Choose the widest chunk whose completed plan passes *fits*.

    Returns the one-SNP plan when nothing fits, for the caller's gate to refuse.
    """
    chunks = plan.conservative_chunks
    if fits(plan):
        return plan

    def candidate(width: int) -> ExecutableAssociationPlan:
        return replace(
            plan,
            conservative_chunks=chunks.cap_width(plan.n_snps_before_filter, width),
        )

    one = candidate(1)
    if not fits(one):
        # Preserve the unavoidable one-SNP quote for the final shared gate.
        return one

    upper = chunks.chunk_size
    low = 1
    widest = one
    while low <= upper:
        mid = (low + upper) // 2
        proposed = candidate(mid)
        if fits(proposed):
            widest = proposed
            low = mid + 1
        else:
            upper = mid - 1
    return widest


def _select_phenotype_group(
    plan: ExecutableAssociationPlan,
    *,
    n_phenotypes: int,
    available_gb: float,
) -> ExecutableAssociationPlan:
    """Preserve the widest feasible chunk, then fit the largest live group."""
    single = widest_chunks(
        replace(plan, phenotype_group_size=1),
        partial(_quote_fits, available_gb=available_gb),
    )
    if not _quote_fits(single, available_gb=available_gb) or n_phenotypes == 1:
        return single

    low = 1
    high = n_phenotypes
    largest = single
    while low <= high:
        mid = (low + high) // 2
        proposed = replace(single, phenotype_group_size=mid)
        if _quote_fits(proposed, available_gb=available_gb):
            largest = proposed
            low = mid + 1
        else:
            high = mid - 1
    return largest


def fit_standard_plan(
    plan: ExecutableAssociationPlan,
    *,
    eigen: EigenDriverPlan | None,
    available_gb: float,
    allow_streaming: bool,
) -> ExecutableAssociationPlan:
    """Bind the source and retention policy before searching legal widths.

    Try reuse first within each storage mode. If no policy fits, return
    the final quote for the usual memory error with the limiting phase.
    """
    modes = [plan.summary]
    if allow_streaming and plan.summary.mode == "batch":
        modes.append(ExecutionPlan("streaming", "Batch exceeds the memory budget"))
    policies = (True, False) if plan.reuse_kinship_stats else (False,)
    candidate = plan
    for mode in modes:
        for reuse in policies:
            candidate = replace(plan, summary=mode, reuse_kinship_stats=reuse)
            quote = candidate.price(eigen=eigen)
            fixed = max(
                quote.kinship_gb,
                quote.eigen_gb,
                quote.statistics_gb,
                quote.selection_gb,
            )
            if not memory.admits(
                fixed,
                available_gb=available_gb,
                budget_gb=plan.mem_budget_gb,
                resident_gb=plan.resident_gb,
            ):
                continue
            candidate = _select_phenotype_group(
                candidate,
                n_phenotypes=plan.phenotype_group_size,
                available_gb=available_gb,
            )
            if _quote_fits(candidate, available_gb=available_gb):
                return candidate
    return candidate


def plan_association(
    n_samples: int,
    n_snps: int,
    *,
    config: LmmConfig = DEFAULT_LMM_CONFIG,
    backend: Backend = "auto",
    n_cvt: int = 1,
    n_input_samples: int | None = None,
    n_phenotypes: int = 1,
    max_chunk_size: int | None = None,
    genotype_encoding: GenotypeEncoding,
    stats_block_size: int = DEFAULT_STATS_CHUNK,
    stats_panel_size: int | None = None,
    include_hwe: bool = False,
    resident_gb: float = 0.0,
    largest_partition: int | None = None,
    defer_sizing: bool = False,
) -> ExecutableAssociationPlan:
    """Select all association policy and conservative geometry once.

    Plans every public backend with either native compute or the real NumPy
    fallback. Streaming is a storage policy and remains available when the C
    extension is absent.

    ``genotype_encoding`` prices the reader's live buffers, including BGEN
    probabilities and decompression. ``stats_block_size`` is the statistics
    pass width, which the run reads from the plan; association narrowing does
    not change it. ``stats_panel_size`` is the number of BED variants requested
    for a separate streaming pass. ``include_hwe`` reserves genotype counts.

    ``backend="loco"`` runs the NumPy body per chromosome over disk-read
    chunks, so it is priced like streaming (one chunk plus the
    eigendecomposition), never like batch. ``n_snps`` is then the run total,
    and ``max_chunk_size`` should be the LOCO disk-read chunk width.
    """
    if backend not in (*VALID_BACKENDS, "loco"):
        raise ValueError(
            f"Unknown backend {backend!r}. Must be one of {VALID_BACKENDS} or 'loco'."
        )

    c_ext_available = accel.available()
    mode = config.lmm_mode
    mem_budget = config.mem_budget
    if n_input_samples is None:
        n_input_samples = n_samples
    if n_input_samples < n_samples:
        raise ValueError("n_input_samples must be >= analysed n_samples")
    if n_phenotypes < 1:
        raise ValueError("n_phenotypes must be >= 1")
    if backend == "loco" and n_phenotypes != 1:
        raise ValueError("LOCO supports one phenotype per execution plan")
    dispatch = select_dispatch_path(accel=c_ext_available, n_cvt=n_cvt)
    # The machine is read here, once, so the planner and the pricing stay pure.
    available_gb = memory.available_ram_gb()
    max_workspace_threads = get_c_extension_thread_count(
        c_ext_available, accel.HAS_THREADS
    )
    workspace = WorkspaceSpec.build(
        dispatch,
        mode,
        n_samples,
        n_input_samples,
        n_cvt,
        config.n_grid,
        config.n_refine,
        max_workspace_threads,
    )
    chunks = LmmChunkPlan.plan(
        n_samples,
        n_snps,
        n_cvt,
        dispatch,
        budget_bytes=chunk_budget_bytes(
            mem_budget, available_bytes=int(available_gb * 1e9)
        ),
        blas_controllable=is_blas_controllable(),
        max_chunk_size=max_chunk_size,
        output_bytes_per_snp=(
            workspace.bytes_per_snp + max(0, n_input_samples - n_samples) * 8
        ),
    )

    if backend == "loco":
        summary = ExecutionPlan("loco", "LOCO per-chromosome NumPy runs")
    elif backend == "numpy-streaming":
        summary = ExecutionPlan("streaming", "Explicit numpy-streaming request")
    elif backend == "numpy":
        summary = ExecutionPlan("batch", "NumPy backend explicitly requested")
    else:
        summary = ExecutionPlan("batch", "Evaluating NumPy batch capacity")

    plan = ExecutableAssociationPlan(
        summary=summary,
        dispatch=dispatch,
        conservative_chunks=chunks,
        n_samples=n_samples,
        n_input_samples=n_input_samples,
        n_snps_before_filter=n_snps,
        n_cvt=n_cvt,
        mem_budget_gb=mem_budget,
        workspace=workspace,
        genotype_encoding=genotype_encoding,
        stats_block_size=stats_block_size,
        stats_panel_size=stats_panel_size,
        include_hwe=include_hwe,
        largest_partition=largest_partition,
        resident_gb=resident_gb,
    )
    if backend == "auto":
        batch_gb = plan.price(eigen=None).association_gb
        capacity_gb = available_gb
        if mem_budget is not None:
            capacity_gb = min(available_gb, memory.budget_headroom_gb(mem_budget))
        if _quote_fits(plan, available_gb=available_gb):
            summary = ExecutionPlan(
                "batch", f"{batch_gb:.1f}GB fits in {capacity_gb:.1f}GB capacity"
            )
        else:
            summary = ExecutionPlan(
                "streaming",
                f"{batch_gb:.1f}GB exceeds {capacity_gb:.1f}GB capacity, "
                "using NumPy streaming",
            )
        plan = replace(plan, summary=summary)

    if defer_sizing:
        return replace(plan, phenotype_group_size=n_phenotypes)
    return _select_phenotype_group(
        plan,
        n_phenotypes=n_phenotypes,
        available_gb=available_gb,
    )
