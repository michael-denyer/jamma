"""Focused contracts for executable association planning."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from jamma.genotype.dataset import GenotypeEncoding
from jamma.lmm.association_plan import (
    ExecutableAssociationPlan,
    ExecutionPlan,
    plan_association,
)
from jamma.lmm.chunk_sizing import LmmChunkPlan
from jamma.lmm.dispatch import DispatchPath
from jamma.lmm.workspace import WorkspaceSpec
from tests.support import requires_c

pytestmark = pytest.mark.tier0


def _workspace(dispatch: DispatchPath, n_cvt: int) -> WorkspaceSpec:
    return WorkspaceSpec.build(dispatch, 1, 1_000, 1_000, n_cvt, 50, 20, 1)


@pytest.mark.parametrize(
    "dispatch",
    [pytest.param(DispatchPath.FUSED, marks=requires_c), DispatchPath.NUMPY_FALLBACK],
)
def test_plan_is_frozen_and_tightening_returns_a_chunk_plan(
    dispatch: DispatchPath,
) -> None:
    conservative = LmmChunkPlan(100, 10, dispatch.is_native)
    plan = ExecutableAssociationPlan(
        summary=ExecutionPlan("batch", "test"),
        dispatch=dispatch,
        conservative_chunks=conservative,
        n_samples=1_000,
        n_input_samples=1_000,
        n_snps_before_filter=1_000,
        n_cvt=1,
        mem_budget_gb=None,
        workspace=_workspace(dispatch, 1),
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
    )
    tightened = plan.conservative_chunks.narrow(500)

    assert isinstance(tightened, LmmChunkPlan)
    with pytest.raises(FrozenInstanceError):
        plan.n_samples = 2_000  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize(
    "dispatch",
    [
        pytest.param(DispatchPath.FUSED, marks=requires_c),
        DispatchPath.NUMPY_FALLBACK,
    ],
)
def test_tightening_only_decreases_width_and_preserves_policy(
    dispatch: DispatchPath,
) -> None:
    plan = ExecutableAssociationPlan(
        summary=ExecutionPlan("streaming", "test"),
        dispatch=dispatch,
        conservative_chunks=LmmChunkPlan(100, 10, dispatch.is_native),
        n_samples=1_000,
        n_input_samples=1_000,
        n_snps_before_filter=1_000,
        n_cvt=2,
        mem_budget_gb=8.0,
        workspace=_workspace(dispatch, 2),
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
    )

    tightened = plan.conservative_chunks.narrow(250)

    assert plan.summary.mode == "streaming"
    assert plan.dispatch is dispatch
    assert tightened == LmmChunkPlan(100, 3, False)


def test_tightening_never_turns_pipeline_on() -> None:
    conservative = LmmChunkPlan(100, 20, False)

    tightened = conservative.narrow(1_500)

    assert tightened.chunk_size == 100
    assert tightened.n_chunks == 15
    assert not tightened.use_pipeline
    assert tightened.n_buffers == 1


def test_statistics_vectors_outlive_the_block_and_include_hwe_counts() -> None:
    def quote(snps: int, hwe: bool) -> float:
        plan = plan_association(
            100,
            snps,
            backend="numpy-streaming",
            genotype_encoding=GenotypeEncoding.HARD_CALLS,
            stats_block_size=100,
            include_hwe=hwe,
        )
        return plan.price(eigen=None).statistics_gb

    for hwe, vectors in [(False, 5), (True, 8)]:
        assert quote(2_000, hwe) - quote(1_000, hwe) == pytest.approx(
            1_000 * vectors * 8 / 1e9
        )


def test_restricted_statistics_quote_only_narrows_streaming_reads() -> None:
    def quote(backend, panel_size):
        return plan_association(
            100,
            50_000,
            backend=backend,
            genotype_encoding=GenotypeEncoding.HARD_CALLS,
            stats_panel_size=panel_size,
        ).price(eigen=None)

    panel = quote("numpy-streaming", 10)
    assert panel.statistics_gb == pytest.approx(
        (100 * 100 * 8 + 100 * 10 * 26 + 10 * 40) / 1e9
    )
    assert panel.statistics_gb < quote("numpy-streaming", None).statistics_gb
    batch = quote("numpy", 10)
    assert batch.statistics_gb == quote("numpy", None).statistics_gb
    assert batch.statistics_gb >= (100 * 50_000 * 8 + 50_000 * 40) / 1e9


def test_cached_loco_quotes_statistics_before_loading_eigenvectors() -> None:
    from dataclasses import replace

    from jamma.lmm.association_plan import KinshipShape

    plan = ExecutableAssociationPlan(
        summary=ExecutionPlan("loco", "per chromosome"),
        dispatch=DispatchPath.NUMPY_FALLBACK,
        conservative_chunks=LmmChunkPlan(10, 100, False),
        n_samples=1_000,
        n_input_samples=1_000,
        n_snps_before_filter=1_000,
        n_cvt=1,
        mem_budget_gb=None,
        workspace=_workspace(DispatchPath.NUMPY_FALLBACK, 1),
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
        kinship=KinshipShape(1_000, False),
    )
    cached = plan.price(eigen="loco-cache")
    streaming = replace(plan, summary=ExecutionPlan("streaming", "provided eigenpairs"))
    assert cached.kinship_gb == cached.eigen_gb == 0.0
    assert cached.statistics_gb == pytest.approx(
        streaming.price(eigen=None).statistics_gb - 1_000**2 * 8 / 1e9
    )
    assert cached.association_gb == plan.price(eigen=None).association_gb
    assert cached.total_peak_gb == max(cached.statistics_gb, cached.association_gb)
    panel = replace(plan, stats_panel_size=4, largest_partition=500)
    warm = panel.price(eigen="loco-cache")
    assert warm.statistics_gb == pytest.approx((1000 * 4 * 26 + 4 * 40) / 1e9)
    assert (
        warm.selection_gb
        < replace(panel, stats_panel_size=None).price(eigen="loco-cache").selection_gb
    )
    assert panel.price(eigen=None) == replace(panel, stats_panel_size=None).price(
        eigen=None
    )


def test_tightening_empty_plan_keeps_positive_width() -> None:
    tightened = LmmChunkPlan(100, 10, True).narrow(0)

    assert tightened == LmmChunkPlan(1, 0, False)
