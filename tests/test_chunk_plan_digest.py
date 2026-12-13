"""Bit-exactness lever for the chunk plan.

``LmmChunkPlan.plan`` and ``LmmChunkPlan.narrow`` decide every run's chunk
width, and under MKL two different chunk plans are not bit-identical in the
rotation's last bits, so a plan that drifts moves results in a way no
tolerance test sees. This pins the planner's answer over a grid of shapes,
dispatch paths, budgets, caps, and both BLAS-controllability states as one
sha256 over the canonical table, the same way the kinship digest lever pins
``-gk``. A refactor that preserves the decision leaves the digest alone; a
policy change updates it deliberately, in the same commit as the measured
reason.

Regenerate the digest with ``uv run python tests/test_chunk_plan_digest.py``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import replace

import pytest

from jamma.lmm.chunk_sizing import LmmChunkPlan
from jamma.lmm.dispatch import DispatchPath
from jamma.lmm.schema import get_spec

pytestmark = pytest.mark.tier0

EXPECTED_DIGEST = "99dfbe9fe376660680842f76a3cb01ece884e9cd715a1b9d797ef8783f92ef47"
EXPECTED_ROWS = 5040

N_SAMPLES = (30, 1_410, 5_000, 10_000, 10_001, 30_000, 100_000)
N_SNPS = (100, 12_226, 500_000)
N_CVT = (1, 4)
DISPATCH = (DispatchPath.FUSED, DispatchPath.NUMPY_FALLBACK)
BUDGET_BYTES = (int(2e9), int(40e9), int(1e6))
MAX_CHUNK = (None, 1_000)
BLAS_CONTROLLABLE = (False, True)


def _row(plan: LmmChunkPlan) -> list[int | bool]:
    return [plan.chunk_size, plan.n_chunks, plan.n_buffers, plan.use_pipeline]


def plan_table() -> list[list]:
    """Every plan and its narrowings over the grid, in a fixed order."""
    rows: list[list] = []
    for (
        n_samples,
        n_snps,
        n_cvt,
        dispatch,
        budget,
        max_chunk,
        blas,
    ) in itertools.product(
        N_SAMPLES, N_SNPS, N_CVT, DISPATCH, BUDGET_BYTES, MAX_CHUNK, BLAS_CONTROLLABLE
    ):
        plan = LmmChunkPlan.plan(
            n_samples,
            n_snps,
            n_cvt,
            dispatch,
            budget_bytes=budget,
            blas_controllable=blas,
            max_chunk_size=max_chunk,
        )
        key = [n_samples, n_snps, n_cvt, dispatch.name, budget, max_chunk, blas]
        rows.append([*key, "plan", *_row(plan)])
        for n_filtered in (n_snps, n_snps // 2, 1, 0):
            rows.append([*key, f"narrow:{n_filtered}", *_row(plan.narrow(n_filtered))])
    return rows


def plan_digest(rows: list[list]) -> str:
    canonical = json.dumps(rows, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def test_chunk_plan_digest_is_unchanged() -> None:
    rows = plan_table()
    assert len(rows) == EXPECTED_ROWS
    assert plan_digest(rows) == EXPECTED_DIGEST, (
        "the chunk plan changed for at least one input; if that is deliberate, "
        "record the measurement and update EXPECTED_DIGEST via "
        "`uv run python tests/test_chunk_plan_digest.py`"
    )


@pytest.mark.parametrize(
    "n_samples, n_snps, dispatch, budget, blas, expected",
    [
        (1_410, 12_226, DispatchPath.FUSED, int(2e9), False, (765, 16, 2, True)),
        (1_410, 12_226, DispatchPath.FUSED, int(2e9), True, (12_226, 1, 1, False)),
        (30_000, 5_000, DispatchPath.FUSED, int(2e9), False, (5_000, 1, 1, False)),
        (
            1_410,
            12_226,
            DispatchPath.NUMPY_FALLBACK,
            int(2e9),
            False,
            (12_226, 1, 1, False),
        ),
        (100_000, 500_000, DispatchPath.FUSED, int(2e9), True, (1_250, 400, 2, True)),
        (1_410, 100, DispatchPath.FUSED, int(1e6), False, (100, 1, 1, False)),
    ],
)
def test_chunk_plan_spot_rows(n_samples, n_snps, dispatch, budget, blas, expected):
    plan = LmmChunkPlan.plan(
        n_samples, n_snps, 1, dispatch, budget_bytes=budget, blas_controllable=blas
    )
    assert tuple(_row(plan)) == expected


@pytest.mark.parametrize("controllable", [True, False])
@pytest.mark.parametrize(
    "budget, width, count",
    [
        (40_000_000_000, 49_997, 3),
        (40_001_999_999, 49_999, 3),
        (40_002_000_000, 50_000, 2),
    ],
)
def test_wald_chunk_limit_includes_output_bytes_at_two_chunk_boundary(
    controllable, budget, width, count
):
    """Five float64 Wald outputs put two 50k rotations just over the auto cap."""
    output_bytes = get_spec(1).output_bytes_per_snp
    plan = LmmChunkPlan.plan(
        100_000,
        100_000,
        6,
        DispatchPath.FUSED,
        budget_bytes=budget,
        output_bytes_per_snp=output_bytes,
        blas_controllable=controllable,
    )
    assert plan == LmmChunkPlan(width, count, False)
    assert plan.narrow(100_000) == plan
    assert plan.narrow(2 * width) == LmmChunkPlan(width, 2, False)
    per_snp = 100_000 * 8 + output_bytes
    assert width * per_snp <= budget < (width + 1) * per_snp


def test_narrow_only_decreases_width_and_only_switches_pipelining_off() -> None:
    plan = LmmChunkPlan(chunk_size=765, n_chunks=16, use_pipeline=True)

    assert plan.narrow(12_226) == plan
    assert plan.narrow(5_000) == LmmChunkPlan(765, 7, False)
    assert plan.narrow(1) == LmmChunkPlan(1, 1, False)
    assert plan.narrow(0) == LmmChunkPlan(1, 0, False)
    with pytest.raises(ValueError, match="n_filtered"):
        plan.narrow(-1)


if __name__ == "__main__":
    table = plan_table()
    print(f"rows={len(table)} digest={plan_digest(table)}")


def test_buffer_count_follows_pipelining_through_replace() -> None:
    """A pipelined plan always rotates into two buffers, however it was built."""
    plan = LmmChunkPlan(chunk_size=765, n_chunks=16, use_pipeline=True)

    assert plan.n_buffers == 2
    assert replace(plan, use_pipeline=False).n_buffers == 1
