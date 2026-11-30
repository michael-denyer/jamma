"""Behavior regressions for native workspace pricing and storage selection."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from jamma.core import memory
from jamma.genotype.dataset import GenotypeEncoding
from jamma.genotype.snp_stats import SnpSelection
from jamma.genotype.variants import SnpMeta
from jamma.lmm import association_plan
from jamma.lmm.association_plan import ExecutableAssociationPlan, ExecutionPlan
from jamma.lmm.chunk_sizing import LmmChunkPlan
from jamma.lmm.dispatch import DispatchPath
from jamma.lmm.genotype_source import PreparedGenotypes, SampleBasis
from jamma.lmm.prepare_common import rotate_basis
from jamma.lmm.runner_numpy import LmmRunSpec, PhenotypeRun, run_association
from jamma.lmm.schema import DEFAULT_LMM_CONFIG, LmmConfig
from jamma.lmm.workspace import WorkspaceSpec
from tests.support import requires_c

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize(
    ("dispatch", "n_cvt", "varying_rows", "iab_cells", "invariant_rows"),
    [
        (DispatchPath.NUMPY_FALLBACK, 1, 6, 18, 0),
        (DispatchPath.NUMPY_FALLBACK, 3, 15, 75, 0),
        (DispatchPath.FUSED, 1, 0, 0, 3),
        (DispatchPath.FUSED, 3, 0, 0, 10),
    ],
)
def test_dispatch_path_sizing_facts(
    dispatch: DispatchPath,
    n_cvt: int,
    varying_rows: int,
    iab_cells: int,
    invariant_rows: int,
) -> None:
    """Hand-derived counts from n_index(n_cvt) = (n_cvt + 3)(n_cvt + 2) / 2.

    n_index is 6 at n_cvt=1 and 15 at n_cvt=3.
    """
    assert dispatch.varying_rows(n_cvt) == varying_rows
    assert dispatch.iab_cells(n_cvt) == iab_cells
    assert dispatch.invariant_rows(n_cvt) == invariant_rows


@requires_c
def test_general_mode4_prices_known_thread_workspace() -> None:
    spec = WorkspaceSpec.build(DispatchPath.FUSED, 4, 1_000, 1_000, 100, 50, 20, 18)

    idx = 5_253
    known = (18 * 102 * 1_000 + 18 * 102 * idx + 5_151 * 1_000) * 8
    assert spec.fixed_bytes >= known


@requires_c
@pytest.mark.parametrize("n_cvt", [2, 5])
def test_general_lrt_adds_no_per_thread_sample_buffer(n_cvt: int) -> None:
    """The MLE search reads the SoA Uab columns the REML search already holds.

    Mode 4 runs REML, Score and LRT; mode 1 runs REML alone. Any per-thread
    difference would be a second copy of the SNP's Uab, n_index * n_samples
    doubles per thread.
    """
    from jamma.lmm import accel

    lib = accel.require()
    n_samples, n_grid, n_threads = 10_000, 50, 8
    reml = lib.workspace_sizes_c(n_samples, n_cvt, n_grid, 1, n_threads)
    reml_score_lrt = lib.workspace_sizes_c(n_samples, n_cvt, n_grid, 4, n_threads)

    assert reml_score_lrt[1] == reml[1]


@requires_c
def test_workspace_grid_resolution_changes_quote() -> None:
    low = WorkspaceSpec.build(DispatchPath.FUSED, 1, 2_000, 2_000, 4, 20, 20, 2)
    high = WorkspaceSpec.build(DispatchPath.FUSED, 1, 2_000, 2_000, 4, 80, 20, 2)

    assert high.fixed_bytes > low.fixed_bytes


def test_fallback_grid_prices_pab_and_tensordot_shapes() -> None:
    n_samples, n_cvt, n_grid = 1_000, 100, 80
    spec = WorkspaceSpec.build(
        DispatchPath.NUMPY_FALLBACK,
        4,
        n_samples,
        n_samples,
        n_cvt,
        n_grid,
        20,
        1,
    )
    idx = 5_253
    rows = 102
    known_per_snp = n_grid * (rows * idx + idx) * 8
    known_fixed = 2 * n_grid * n_samples * 8

    assert spec.fixed_bytes >= known_fixed
    assert spec.bytes_per_snp >= known_per_snp


def test_fallback_custom_grid_reduces_chunk_width(monkeypatch) -> None:
    monkeypatch.setattr(association_plan.accel, "available", lambda: False)
    monkeypatch.setattr(association_plan.memory, "available_ram_gb", lambda: 64.0)
    monkeypatch.setattr(association_plan, "is_blas_controllable", lambda: True)

    low = association_plan.plan_association(
        2_000,
        100_000,
        config=LmmConfig(n_grid=20),
        n_cvt=8,
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
    )
    high = association_plan.plan_association(
        2_000,
        100_000,
        config=LmmConfig(n_grid=200),
        n_cvt=8,
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
    )

    assert high.conservative_chunks.chunk_size < low.conservative_chunks.chunk_size


def test_phenotype_group_is_bounded_by_live_native_workspaces(monkeypatch) -> None:
    """Planner keeps only the largest phenotype group whose kernels fit."""
    monkeypatch.setattr(
        association_plan.memory, "fits", lambda need, have: need <= have
    )
    workspace = WorkspaceSpec(
        dispatch=DispatchPath.FUSED,
        lmm_mode=1,
        n_samples=10,
        n_input_samples=10,
        n_cvt=1,
        n_grid=50,
        n_refine=20,
        max_threads=1,
        persistent_bytes=1_000_000_000,
        per_thread_bytes=0,
        bytes_per_snp=40,
    )
    plan = ExecutableAssociationPlan(
        summary=ExecutionPlan("batch", "group pricing test"),
        dispatch=DispatchPath.FUSED,
        conservative_chunks=LmmChunkPlan(1, 1, False),
        n_samples=10,
        n_input_samples=10,
        n_snps_before_filter=1,
        n_cvt=1,
        mem_budget_gb=None,
        workspace=workspace,
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
    )

    grouped = association_plan._select_phenotype_group(
        plan, n_phenotypes=4, available_gb=2.5
    )

    assert grouped.phenotype_group_size == 2
    assert grouped.price(eigen=None).total_peak_gb <= 2.5
    assert (
        replace(grouped, phenotype_group_size=3).price(eigen=None).total_peak_gb > 2.5
    )


def test_phenotype_group_preserves_single_phenotype_chunk_width(monkeypatch) -> None:
    """Grouping yields before it shrinks the already feasible chunk width."""
    monkeypatch.setattr(
        association_plan.memory, "fits", lambda need, have: need <= have
    )
    workspace = WorkspaceSpec(
        dispatch=DispatchPath.FUSED,
        lmm_mode=1,
        n_samples=10,
        n_input_samples=10,
        n_cvt=1,
        n_grid=50,
        n_refine=20,
        max_threads=1,
        persistent_bytes=60_000_000,
        per_thread_bytes=0,
        bytes_per_snp=1_000_000,
    )
    plan = ExecutableAssociationPlan(
        summary=ExecutionPlan("batch", "group geometry test"),
        dispatch=DispatchPath.FUSED,
        conservative_chunks=LmmChunkPlan(100, 1, False),
        n_samples=10,
        n_input_samples=10,
        n_snps_before_filter=100,
        n_cvt=1,
        mem_budget_gb=None,
        workspace=workspace,
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
    )
    group_two = replace(plan, phenotype_group_size=2)
    group_three = replace(plan, phenotype_group_size=3)
    available_gb = (
        group_two.price(eigen=None).total_peak_gb
        + group_three.price(eigen=None).total_peak_gb
    ) / 2

    assert (
        replace(
            group_three,
            conservative_chunks=group_three.conservative_chunks.cap_width(100, 1),
        )
        .price(eigen=None)
        .total_peak_gb
        < available_gb
    )
    grouped = association_plan._select_phenotype_group(
        plan, n_phenotypes=3, available_gb=available_gb
    )
    assert grouped.phenotype_group_size == 2
    assert grouped.conservative_chunks.chunk_size == 100


def test_fallback_group_reuses_sequential_compute_scratch(monkeypatch) -> None:
    """Fallback grouping does not multiply scratch used one job at a time."""
    monkeypatch.setattr(association_plan.accel, "available", lambda: False)
    monkeypatch.setattr(association_plan.memory, "available_ram_gb", lambda: 4.0)
    monkeypatch.setattr(association_plan, "is_blas_controllable", lambda: True)

    single = association_plan.plan_association(
        1_000,
        10_000,
        config=LmmConfig(lmm_mode=4),
        n_cvt=4,
        n_phenotypes=1,
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
    )
    grouped = association_plan.plan_association(
        1_000,
        10_000,
        config=LmmConfig(lmm_mode=4),
        n_cvt=4,
        n_phenotypes=3,
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
    )

    assert grouped.phenotype_group_size == 3
    added = (
        grouped.price(eigen=None).total_peak_gb - single.price(eigen=None).total_peak_gb
    )
    assert added < 3 * grouped.workspace.fixed_bytes / 1e9


def test_grouped_runner_rejects_more_jobs_than_priced(monkeypatch, tmp_path) -> None:
    """The allocation boundary enforces the planner's live-kernel limit."""
    monkeypatch.setattr(association_plan.accel, "available", lambda: False)
    monkeypatch.setattr(association_plan.memory, "available_ram_gb", lambda: 4.0)
    monkeypatch.setattr(association_plan, "is_blas_controllable", lambda: True)
    execution = association_plan.plan_association(
        4, 1, n_phenotypes=1, genotype_encoding=GenotypeEncoding.HARD_CALLS
    )
    empty_int = np.array([], dtype=np.intp)
    empty_float = np.array([], dtype=np.float64)
    empty_str = np.array([], dtype=str)
    genotypes = PreparedGenotypes(
        snp_meta=SnpMeta(empty_str, empty_str, empty_int, empty_str, empty_str),
        selection=SnpSelection(
            empty_int,
            empty_int,
            np.array([], dtype=bool),
            empty_float,
            empty_int,
            empty_float,
        ),
        n_unexpected=0,
        analyzed_sample_count=4,
        sample_basis=SampleBasis(np.arange(4), 4),
        chunk_factory=lambda _size: iter(()),
    )
    runs = tuple(
        PhenotypeRun(np.arange(4, dtype=float), Path(tmp_path / f"{i}.txt"))
        for i in range(2)
    )

    with pytest.raises(ValueError, match=r"exceeds.*priced capacity"):
        run_association(
            genotypes,
            LmmRunSpec(config=DEFAULT_LMM_CONFIG, execution=execution),
            rotate_basis(np.ones(4), np.eye(4), np.ones((4, 1))),
            runs,
        )


def test_auto_uses_user_budget_and_allows_streaming_fallback(monkeypatch) -> None:
    monkeypatch.setattr(association_plan.accel, "available", lambda: False)
    monkeypatch.setattr(association_plan.memory, "available_ram_gb", lambda: 64.0)
    monkeypatch.setattr(association_plan, "is_blas_controllable", lambda: True)

    plan = association_plan.plan_association(
        50_000,
        500_000,
        config=LmmConfig(mem_budget=4.0),
        backend="auto",
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
    )

    assert plan.summary.mode == "streaming"
    assert plan.workspace.persistent_bytes == 40_001_536


def test_streaming_chunk_converges_on_full_quote_under_physical_ram(
    monkeypatch,
) -> None:
    monkeypatch.setattr(association_plan.accel, "available", lambda: False)
    monkeypatch.setattr(association_plan.memory, "available_ram_gb", lambda: 8.0)
    monkeypatch.setattr(association_plan, "is_blas_controllable", lambda: True)

    plan = association_plan.plan_association(
        2_000,
        1_000_000,
        config=LmmConfig(mem_budget=1_000.0),
        n_cvt=4,
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
    )
    quote = plan.price(eigen=None)

    assert plan.summary.mode == "streaming"
    assert plan.conservative_chunks.chunk_size < 200_000
    assert (
        plan.conservative_chunks.n_chunks
        == (1_000_000 + plan.conservative_chunks.chunk_size - 1)
        // plan.conservative_chunks.chunk_size
    )
    memory.require(
        quote.total_peak_gb,
        8.0,
        "planned fallback association",
        budget_gb=plan.mem_budget_gb,
    )
    wider_size = plan.conservative_chunks.chunk_size + 1
    wider_chunks = replace(
        plan.conservative_chunks,
        chunk_size=wider_size,
        n_chunks=(1_000_000 + wider_size - 1) // wider_size,
    )
    wider_quote = replace(plan, conservative_chunks=wider_chunks).price(eigen=None)
    with pytest.raises(MemoryError):
        memory.require(
            wider_quote.total_peak_gb,
            8.0,
            "one-SNP-wider fallback association",
            budget_gb=plan.mem_budget_gb,
        )


def test_streaming_chunk_converges_on_user_budget_below_ram(monkeypatch) -> None:
    monkeypatch.setattr(association_plan.accel, "available", lambda: False)
    monkeypatch.setattr(association_plan.memory, "available_ram_gb", lambda: 64.0)
    monkeypatch.setattr(association_plan, "is_blas_controllable", lambda: True)

    plan = association_plan.plan_association(
        2_000,
        1_000_000,
        config=LmmConfig(mem_budget=3.0),
        backend="numpy-streaming",
        n_cvt=4,
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
    )
    quote = plan.price(eigen=None)

    assert plan.conservative_chunks.chunk_size > 1
    assert quote.total_peak_gb <= 3.0
    memory.require(quote.total_peak_gb, 64.0, budget_gb=3.0)


@requires_c
def test_workspace_thread_capacity_is_explicit(monkeypatch) -> None:
    monkeypatch.setattr(association_plan.accel, "available", lambda: True)
    monkeypatch.setattr(association_plan.accel, "HAS_OPENMP", True)
    monkeypatch.setattr(association_plan.memory, "available_ram_gb", lambda: 64.0)
    monkeypatch.setattr(association_plan, "is_blas_controllable", lambda: True)
    monkeypatch.setattr(
        association_plan, "get_c_extension_thread_count", lambda *_args: 7
    )

    plan = association_plan.plan_association(
        1_000,
        2_000,
        config=LmmConfig(lmm_mode=4),
        n_cvt=3,
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
    )

    assert plan.workspace.max_threads == 7


@requires_c
def test_workspace_adds_the_python_reference_table_to_the_native_query() -> None:
    """Every figure but the persistent one is the native query's, unchanged.

    The persistent figure adds the reference recursion table the null model
    retains in Python: comb(n_cvt + 3, 3) entries at 384 bytes, which is
    176,851 x 384 at n_cvt=100.
    """
    from jamma.lmm import accel

    native = accel.require().workspace_sizes_c(1_000, 100, 50, 4, 18)
    spec = WorkspaceSpec.build(DispatchPath.FUSED, 4, 1_000, 1_000, 100, 50, 20, 18)

    assert spec.persistent_bytes - native[0] == 67_910_784
    assert native[1] == spec.per_thread_bytes


@requires_c
@pytest.mark.parametrize("n_cvt", [1, 2, 3])
@pytest.mark.parametrize("lmm_mode", [1, 2, 3, 4])
def test_native_sizing_query_prices_the_layout_the_creator_allocates(
    n_cvt: int, lmm_mode: int
) -> None:
    """The planner's quote and a created workspace come from one layout.

    Mode 3 searches no lambda, so neither family allocates the grid for it;
    a creator that did would hold more than the quote.
    """
    from jamma.lmm import accel

    lib = accel.require()
    n_samples, n_grid, n_threads = 40, 10, 3
    rows = n_cvt + 2
    n_inv = (n_cvt + 3) * rows // 2 - rows
    rng = np.random.default_rng(0)
    eigenvalues = np.linspace(0.5, 2.0, n_samples)
    invariant = rng.uniform(0.1, 1.0, (3 if n_cvt == 1 else n_inv, n_samples))
    utw = np.ascontiguousarray(rng.standard_normal((n_samples, n_cvt)))
    uty = rng.standard_normal(n_samples)
    null_model: dict[str, object] = {}
    if lmm_mode in (3, 4):
        null_model["hi_eval_null"] = 1.0 / (eigenvalues + 1.0)
    if lmm_mode in (2, 4):
        null_model["logl_H0"] = -50.0
    bracket = (n_samples, 1e-5, 1e5, n_grid, 5)
    workspace = lib.create_workspace_c(
        eigenvalues,
        invariant,
        utw,
        uty,
        *bracket,
        n_threads,
        n_cvt,
        lmm_mode=lmm_mode,
        **null_model,
    )

    assert lib._workspace_bytes_c(workspace) == lib.workspace_sizes_c(
        n_samples, n_cvt, n_grid, lmm_mode, n_threads
    )


@requires_c
@pytest.mark.parametrize("n_cvt", [2, 3])
def test_general_score_only_workspace_prices_no_lambda_grid(n_cvt: int) -> None:
    """Mode 3 drops the n_grid x n_samples grid and adds one null vector."""
    from jamma.lmm import accel

    lib = accel.require()
    n_samples, n_grid = 100_000, 50
    score, *_ = lib.workspace_sizes_c(n_samples, n_cvt, n_grid, 3, 1)
    wald, *_ = lib.workspace_sizes_c(n_samples, n_cvt, n_grid, 1, 1)
    assert wald - score >= (n_grid - 1) * n_samples * 8


@requires_c
def test_native_sizing_counts_retained_run_invariants() -> None:
    """The query includes Python arrays live beside each native workspace."""
    from jamma.lmm import accel

    n_samples = 100_000
    ncvt1_persistent, *_ = accel.require().workspace_sizes_c(n_samples, 1, 50, 1, 1)
    # eigenvalues, UtW, Uty, Hi_eval_null, and three invariant Uab rows.
    assert ncvt1_persistent >= 7 * n_samples * 8

    n_cvt = 100
    general_persistent, *_ = accel.require().workspace_sizes_c(
        n_samples, n_cvt, 50, 1, 1
    )
    rows = n_cvt + 2
    index = (n_cvt + 3) * rows // 2
    invariant_columns = index - rows
    # Original+owned eigenvalues, original+transposed UtW, Uty, Hi_eval_null,
    # and the retained invariant SoA.
    retained_doubles = (4 + 2 * n_cvt + invariant_columns) * n_samples
    assert general_persistent >= retained_doubles * 8


@requires_c
def test_native_sizing_query_counts_max_covariate_transport_and_rejects_beyond() -> (
    None
):
    from jamma.lmm import accel

    persistent, *_ = accel.require().workspace_sizes_c(1_000, 100, 50, 4, 18)
    entry_count = 101 * 102 * 103 // 6
    simultaneous_entry_copies = 2 * entry_count * 16
    assert persistent > simultaneous_entry_copies

    with pytest.raises(ValueError, match="invalid workspace sizing dimensions"):
        accel.require().workspace_sizes_c(1_000, 101, 50, 4, 18)


@requires_c
def test_native_quote_retains_python_reference_table_cost():
    import json
    import subprocess
    import sys

    script = """
import json
import tracemalloc
from jamma.lmm.pab import build_index_table
from jamma.lmm.dispatch import DispatchPath
from jamma.lmm.workspace import WorkspaceSpec
spec = WorkspaceSpec.build(DispatchPath.FUSED, 1, 128, 128, 100, 50, 20, 1)
tracemalloc.start()
table = build_index_table(100)
retained, _ = tracemalloc.get_traced_memory()
print(json.dumps({"quote": spec.fixed_bytes, "retained": retained}))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    measured = json.loads(result.stdout)
    assert measured["quote"] >= measured["retained"]


def test_mode2_numpy_fallback_prices_interior_score_refinement():
    """Mode 2 (LRT) runs _refine_reml_optima on NUMPY_FALLBACK just like Mode 1."""
    w1 = WorkspaceSpec.build(DispatchPath.NUMPY_FALLBACK, 1, 500, 500, 4, 50, 20, 1)
    w2 = WorkspaceSpec.build(DispatchPath.NUMPY_FALLBACK, 2, 500, 500, 4, 50, 20, 1)
    # Only 2 extra output columns (beta, se = 16 bytes/SNP) separate Mode 1 and 2
    assert w1.bytes_per_snp - w2.bytes_per_snp == 16


def test_streaming_runner_enforces_mem_budget_with_precomputed_eigen():
    """run_lmm_association_numpy_streaming enforces check_memory / mem_budget."""
    from jamma.genotype.dataset import GenotypeDataset
    from jamma.lmm.runner_numpy_streaming import run_lmm_association_numpy_streaming
    from tests.fixture_paths import SYNTHETIC
    from tests.support import require_fixture

    require_fixture(SYNTHETIC.bed, SYNTHETIC.bim, SYNTHETIC.fam)
    ds = GenotypeDataset.open_plink(SYNTHETIC.bfile)
    with pytest.raises(MemoryError, match="exceeds"):
        run_lmm_association_numpy_streaming(
            dataset=ds,
            phenotypes=np.linspace(-1.0, 1.0, ds.n_samples),
            eigenvalues=np.ones(ds.n_samples),
            eigenvectors=np.eye(ds.n_samples),
            config=LmmConfig(check_memory=True, mem_budget=1e-6, show_progress=False),
        )


def test_plan_loco_passes_respects_budget_on_float_rounding_tie():
    """plan_loco_passes backs off by 1 when float division overshoots budget_gb."""
    from jamma.kinship.loco import LocoRetainedSet, plan_loco_passes

    retained = LocoRetainedSet(matrix_gb=0.07, chunk_buffer_gb=0.0)
    # fixed = 0.14; (0.35 - 0.14) / 0.07 == 3.0000000000000004, while
    # 0.14 + 3 * 0.07 == 0.35000000000000003 > 0.35
    plan = plan_loco_passes(
        retained,
        consumer_gb=0.0,
        n_chr_with_snps=5,
        available_gb=100.0,
        budget_gb=0.35,
        max_batch_chrs=None,
    )
    assert plan.required_gb <= 0.35


def test_streaming_gate_credits_preallocated_eigenvectors(monkeypatch):
    from jamma.genotype.dataset import GenotypeDataset
    from jamma.lmm.runner_numpy_streaming import run_lmm_association_numpy_streaming
    from tests.fakes.memory import use_fake_psutil

    n = 300
    x = (np.arange(n, dtype=float) % 3)[:, None]
    meta = SnpMeta.from_dicts([{"chr": "1", "rs": "v", "pos": 1, "a0": "A", "a1": "G"}])
    dataset = GenotypeDataset.from_matrix(x, meta)
    config = LmmConfig(lmm_mode=3, show_progress=False)
    plan = association_plan.plan_association(
        n,
        1,
        config=config,
        backend="numpy-streaming",
        max_chunk_size=1,
        genotype_encoding=dataset.encoding,
        stats_block_size=1,
    )
    u = np.eye(n)
    peak = plan.price(eigen=None).total_peak_gb
    scratch = peak - u.nbytes / 1e9
    free = scratch + memory.margin_gb(scratch) + 0.00001
    assert not memory.fits(peak, free)
    use_fake_psutil(monkeypatch, available=free * 1e9)
    result = run_lmm_association_numpy_streaming(
        dataset,
        np.sin(np.arange(n)),
        eigenvalues=np.ones(n),
        eigenvectors=u,
        chunk_size=1,
        config=config,
    )
    assert result.n_tested == 1
