"""Bit-exactness lever for the memory estimates and the memory gates.

Every memory estimate and every gate decision that decides whether a run
proceeds, which eigendecomposition driver runs, and how many LOCO passes
the kinship loop makes is pinned here as one sha256 over a canonical table,
the same way ``test_chunk_plan_digest.py`` pins the chunk planner. A
refactor that preserves the estimate and the decision leaves the digest
alone; a policy change (a different margin, a different inequality) updates
it deliberately, in the same commit as the measured reason.

The grid includes exact-tie rows (``required + margin == available``) so a
change to the strictness of any inequality shows up as a digest change.

The kinship phase budgets the dsyrk backend's scratch: the mirror's fixed
tiles on the native path, and a larger figure that grows with ``n`` on the
NumPy fallback. The table is always priced under the fallback so the digest
is the same on every machine, whichever backend it built.

The selection phase accounts for simultaneous statistics and outputs.
At two million passing SNPs the nine live vectors alone hold 144 MB
(test_selection_budget). LOCO now carries its five statistics vectors
through the pass and worker calculations.

Regenerate the digest with ``uv run python tests/test_memory_ledger_digest.py``.
Name the rows a change moved by running ``uv run python
scripts/dump_memory_ledger.py dump <file>`` at each commit and then ``diff``
on the two files.

Digest history. ``b2e9b37d``: the LOCO consumer reservation reached the
single-pass plan as well as the batched one, moving 1026 of the 2438 rows,
1008 tagged ``loco`` and 18 ``loco:tie``. Every one of them moved
``single_pass_gb``; 480 moved ``batch_size``, 232 of those to 0 and all 232
at ``n_chr`` 0; 134 flipped ``single_pass`` from False to True, 64 at
``n_chr`` 0 and 70 at ``n_chr`` 1; 126 moved ``min_required_gb``; and the 18
tie rows moved the ``available`` figure their tie is built from.
``eigendecomp_min_gb`` did not move in any row.

``405a6224``: 6144 ``price`` rows pin ``ExecutableAssociationPlan.price()``,
the quote every preflight gates on, which the table did not cover before.
The 2438 existing rows are unchanged.

``e85356a0``: ``price()`` became the only association quote. The 384
``streaming`` and 96 ``batch`` rows went with the ledger functions they
hashed. Of the 6144 ``price`` rows, the 2048 in batch mode moved
``association_gb`` down by exactly ``4 * n`` float64 (the eigenvalue and
three rotated-vector terms the old batch formula carried and streaming never
did), and ``total_peak_gb`` with it where association is the peak. Every
streaming and LOCO row, every kinship, eigen, and statistics cell, and every
gate, eigen-driver, and LOCO row is unchanged.

``c8a00ab6``: the LOCO rows lost two columns,
``min_required_gb`` and ``eigendecomp_min_gb``, when ``plan_loco_passes``
stopped reporting them; the row table was dumped before and after and
compared cell by cell: 2438 rows, 1026 LOCO rows each 12 columns before
and 10 after, 0 surviving cells changed. The single-pass column survives
as the ``required_gb`` of the plan an unlimited machine makes.

The eigen rows lost the ``pre_fallback_gb`` column when
``EigenDriverPlan`` started recording the reason for its choice instead of
the peak it fell back from; the table was dumped before and after and
compared cell by cell: 2438 rows, 684 eigen rows each 13 columns before and
12 after, 0 surviving cells changed, and the 1754 other rows identical.

``6aacdc05``: the n_cvt>=2 dispatch member merged into ``FUSED``, removing
its 2304 ``price`` rows, and the synthetic workspace folded its 10,000 transient
bytes into ``per_thread_bytes`` so ``fixed_bytes`` is unchanged. Of the
surviving 5798 rows, only the 1152 ``fused`` rows at phenotype group 3 moved,
in ``association_gb`` and ``total_peak_gb`` alone, each by exactly
``80,000 - 16 * n`` bytes: per-thread scratch is now per kernel, so the two
extra kernels add ``2 * 4 * 10,000``, and the null ``w`` row, no longer
retained, drops ``2 * n`` float64. Every other row is identical.

``01d40e01``: genotype reads are priced by one per-block model for every
encoding, after tracemalloc showed hard-call phases above their quote (PLINK
LOCO kinship 34.80 MB against 21.76 MB; the NumPy statistics kernel 1.38
input blocks against 1.00; a chunk read at the decoded block plus its
C-order analysed-row copy, 2.00 blocks with every row kept). 4098 of the
5030 rows moved, and each moved cell equals its new term exactly. The 1026
LOCO rows moved ``single_pass_gb`` by ``2.25`` chunk blocks, the kinship
working set replacing the one-block disk buffer; seven rows at 8 GB or less
moved ``batch_size`` and two flipped ``single_pass``. All 3072 ``price``
rows moved ``association_gb`` by one analysed-row chunk copy,
``8 * n * min(chunk, n_snps)`` bytes, and 2264 moved ``total_peak_gb`` with
it. The 1024 streaming rows also moved ``statistics_gb`` to U plus the
larger of the read (the decoded block and its analysed-row copy) and the
statistics working set, over ``min(10_000, n_snps)`` columns. No kinship,
eigen, gate, or eigen-driver row moved.

``ea29801c``: six resident-kinship driver rows cover the safety margin
at 50k and 100k samples. At 50k, 45.005 and 46.005 GB of free RAM admit
in-place DSYEVD where the old calculation selected DSYEVR. The original
5030 rows and the capped-margin decisions at 100k are identical.

LOCO now budgets the DSYRK update and closing mirror scratch. All 1026
LOCO rows price that scratch in the single-pass estimate, and two rows
change the selected batch or pass. The other 4010 rows are identical.

The separate statistics pass now charges five vectors across the whole
read. For six million unrestricted variants they need 240 MB, exceeding
a 200 MB budget the previous streaming estimate admitted. All 1024
streaming rows add 40 bytes per variant to statistics, moving 264 peaks.
All 1024 batch rows price the statistics pass alongside the held genotype
matrix and eigenvectors, moving 384 peaks. The other 2988 rows and every
association, kinship and eigen quote are unchanged.

``e0311fda``: the NumPy driver is priced on ``np.linalg.eigh``'s own peak.
NumPy copies K before it solves, so a 4,000-sample run held five matrices
against a quote of four. All 420 NumPy-driver rows moved ``required_gb``, each
by ``n * n + 2 * n`` float64: the copy, and the eigenvalues NumPy holds twice.
The other 4616 rows, every other driver's among them, are identical.

``54773c2d``: a budget must cover the margin and what the process held when the
run started, and the error names one that is enough. The 70 ``require`` rows
refused on their budget moved, in the message alone. No row changed verdict,
because no peak in the table lies within a margin below a budget. The other
4966 rows, every row without a budget among them, are identical.

``8c46060e``: the covariate r2 filter reads the SNPs that passed the other
filters, 1,000 at a time. All 1536 ``price`` rows with more than one covariate
column moved ``selection_gb`` by that block and its analysed-row copy, and 24 of
them, all LOCO at 1,410 samples, moved ``total_peak_gb`` by up to 11.2 MB. The
other 3500 rows are identical.
"""

from __future__ import annotations

import hashlib
import importlib
import itertools
import json
from unittest.mock import patch

import pytest

from jamma.core import memory
from jamma.core.memory import margin_gb
from jamma.genotype.dataset import GenotypeEncoding
from jamma.kinship.loco import loco_retained_set, plan_loco_passes
from jamma.lmm.association_plan import (
    ExecutableAssociationPlan,
    ExecutionPlan,
    KinshipShape,
)
from jamma.lmm.chunk_sizing import LmmChunkPlan
from jamma.lmm.dispatch import DispatchPath
from jamma.lmm.eigen_plan import dsyevr_peak_gb, plan_eigen_driver
from jamma.lmm.workspace import WorkspaceSpec

pytestmark = pytest.mark.tier0

EXPECTED_DIGEST = "8c46060e37aff1ea6a0c4ec1a83a0d543689a369e549f2a3048238832927b7ff"
EXPECTED_ROWS = 5036

N_SAMPLES = (30, 1_410, 5_000, 10_001, 50_000, 200_000)
CHUNK_SIZE = (10_000, 1_000)
N_CVT = (1, 4)

N_SNPS = (100, 500_000)

PEAKS_GB = (0.0, 0.5, 9.99, 50.0, 99.999, 100.0, 100.001, 1_000.0)
AVAILABLE_GB = (0.001, 1.0, 8.0, 40.0, 64.0, 110.0, 1_000.0)
BUDGET_GB = (None, 1.0, 64.0)
FLAGS = (False, True)
N_CHR = (0, 1, 22)
MAX_BATCH_CHRS = (None, 3)

PRICE_MODES = ("batch", "streaming", "loco")
PRICE_N_SAMPLES = (1_410, 200_000)
PRICE_EXTRA_INPUT = (0, 7)
PRICE_CHUNKS = ((765, 1), (765, 2), (20_000, 2))
PRICE_GROUP = (1, 3)
PRICE_KINSHIP = (None, (False, False), (True, False), (False, True))


def _f(x: float) -> str:
    return repr(float(x))


def _tie(required_gb: float) -> float:
    return required_gb + margin_gb(required_gb)


def _price_plan(
    dispatch, mode, n, extra, n_snps, chunk, buffers, n_cvt, group, kinship
) -> ExecutableAssociationPlan:
    """A plan with a fixed synthetic workspace, so no row reads the C sizers."""
    n_input = n + extra
    workspace = WorkspaceSpec(
        dispatch, 1, n, n_input, n_cvt, 50, 20, 4, 1_000_000, 110_000, 64
    )
    return ExecutableAssociationPlan(
        summary=ExecutionPlan(mode, "digest"),
        dispatch=dispatch,
        conservative_chunks=LmmChunkPlan(chunk, -(-n_snps // chunk), buffers > 1),
        n_samples=n,
        n_input_samples=n_input,
        n_snps_before_filter=n_snps,
        n_cvt=n_cvt,
        mem_budget_gb=None,
        workspace=workspace,
        phenotype_group_size=group,
        kinship=(
            None
            if kinship is None
            else KinshipShape.resolve(n, n_input, loaded=kinship[0], saved=kinship[1])
        ),
        genotype_encoding=GenotypeEncoding.HARD_CALLS,
    )


def _price_rows() -> list[list]:
    """``price()``, the quote every preflight gates on, over a grid of plans."""
    eigen = plan_eigen_driver(
        1_410,
        1e12,
        has_dsyevd=True,
        has_dsyevr=True,
        forced_numpy=False,
        inplace_blocker=None,
    )
    rows: list[list] = []
    grid = itertools.product(
        DispatchPath,
        PRICE_MODES,
        PRICE_N_SAMPLES,
        PRICE_EXTRA_INPUT,
        N_SNPS,
        PRICE_CHUNKS,
        N_CVT,
        PRICE_GROUP,
        PRICE_KINSHIP,
    )
    for dispatch, mode, n, extra, n_snps, (chunk, buffers), n_cvt, group, kin in grid:
        if buffers > 1 and not dispatch.is_native:
            continue
        plan = _price_plan(
            dispatch, mode, n, extra, n_snps, chunk, buffers, n_cvt, group, kin
        )
        for eigen_plan in (None, eigen):
            quote = plan.price(eigen=eigen_plan)
            rows.append(
                [
                    "price",
                    dispatch.value,
                    mode,
                    n,
                    extra,
                    n_snps,
                    chunk,
                    buffers,
                    n_cvt,
                    group,
                    kin,
                    eigen_plan is not None,
                    quote.compute_chunk_size,
                    _f(quote.kinship_gb),
                    _f(quote.eigen_gb),
                    _f(quote.statistics_gb),
                    _f(quote.selection_gb),
                    _f(quote.association_gb),
                    _f(quote.total_peak_gb),
                ]
            )
    return rows


def _gate_rows() -> list[list]:
    rows: list[list] = []
    for peak in PEAKS_GB:
        rows.append(["margin", _f(peak), _f(margin_gb(peak))])
    for required, available in itertools.product(PEAKS_GB, AVAILABLE_GB):
        rows.append(
            ["fits", _f(required), _f(available), memory.fits(required, available)]
        )
    for required in PEAKS_GB:
        tie = _tie(required)
        rows.append(["fits:tie", _f(required), _f(tie), memory.fits(required, tie)])
    for required, available, budget in itertools.product(
        PEAKS_GB, AVAILABLE_GB, BUDGET_GB
    ):
        rows.append(
            [
                "require",
                _f(required),
                _f(available),
                budget,
                _require_outcome(required, available, budget),
            ]
        )
    for required in PEAKS_GB:
        rows.append(
            [
                "require:tie",
                _f(required),
                _require_outcome(required, _tie(required), None),
            ]
        )
    return rows


def _require_outcome(required: float, available: float, budget: float | None) -> str:
    try:
        memory.require(required, available, "op", budget_gb=budget)
    except MemoryError as exc:
        return str(exc)
    return "ok"


def _eigen_driver_rows() -> list[list]:
    rows: list[list] = []
    for n, available, has_dsyevd, has_dsyevr, no_vendor, inplace in itertools.product(
        N_SAMPLES, AVAILABLE_GB, FLAGS, FLAGS, FLAGS, FLAGS
    ):
        rows.append(
            _eigen_driver_row(n, available, has_dsyevd, has_dsyevr, no_vendor, inplace)
        )
    for n, inplace in itertools.product(N_SAMPLES, FLAGS):
        probe = plan_eigen_driver(
            n,
            1e12,
            has_dsyevd=True,
            has_dsyevr=True,
            forced_numpy=False,
            inplace_blocker=None if inplace else "K is not C-contiguous",
        )
        rows.append(
            _eigen_driver_row(
                n, _tie(probe.required_gb), True, True, False, inplace, tag="eigen:tie"
            )
        )
    for n in (50_000, 100_000):
        resident = memory.array_gb(n, n)
        peak = plan_eigen_driver(
            n,
            1e12,
            has_dsyevd=True,
            has_dsyevr=True,
            forced_numpy=False,
            inplace_blocker=None,
        ).required_gb
        low, high = _tie(peak - resident), _tie(peak) - resident
        for available in sorted({low, (low + high) / 2, high, high + 0.001}):
            rows.append(
                _eigen_driver_row(
                    n,
                    available,
                    True,
                    True,
                    False,
                    True,
                    tag="eigen:resident",
                    resident_gb=resident,
                )
            )
    return rows


def _eigen_driver_row(
    n,
    available,
    has_dsyevd,
    has_dsyevr,
    no_vendor,
    inplace,
    tag="eigen",
    resident_gb=0.0,
):
    plan = plan_eigen_driver(
        n,
        available,
        has_dsyevd=has_dsyevd,
        has_dsyevr=has_dsyevr,
        forced_numpy=no_vendor,
        inplace_blocker=None if inplace else "K is not C-contiguous",
        resident_gb=resident_gb,
    )
    return [
        tag,
        n,
        _f(available),
        has_dsyevd,
        has_dsyevr,
        no_vendor,
        inplace,
        plan.driver,
        plan.use_inplace,
        plan.use_dsyevr,
        plan.no_vendor,
        _f(plan.required_gb),
    ]


def _loco_rows() -> list[list]:
    rows: list[list] = []
    for n_mat, n_chr, chunk, available, max_batch in itertools.product(
        N_SAMPLES, N_CHR, CHUNK_SIZE, AVAILABLE_GB, MAX_BATCH_CHRS
    ):
        for n_samples in (n_mat, n_mat + 7):
            rows.append(_loco_row(n_mat, n_samples, n_chr, chunk, available, max_batch))
    for n_mat, n_chr in itertools.product(N_SAMPLES, N_CHR):
        rows.append(
            _loco_row(
                n_mat,
                n_mat,
                n_chr,
                10_000,
                _tie(_single_pass_gb(n_mat, n_mat, n_chr, 10_000)),
                None,
                tag="loco:tie",
            )
        )
    return rows


def _loco_plan(n_mat, n_samples, n_chr, chunk, available, max_batch):
    return plan_loco_passes(
        loco_retained_set(n_mat, n_samples, chunk, n_snps=100_000),
        dsyevr_peak_gb(n_mat),
        n_chr,
        available,
        budget_gb=None,
        max_batch_chrs=max_batch,
    )


def _single_pass_gb(n_mat, n_samples, n_chr, chunk):
    """Peak of the plan an unlimited machine makes: one pass over every chromosome."""
    return _loco_plan(n_mat, n_samples, n_chr, chunk, 1e12, None).required_gb


def _loco_row(n_mat, n_samples, n_chr, chunk, available, max_batch, tag="loco"):
    plan = _loco_plan(n_mat, n_samples, n_chr, chunk, available, max_batch)
    return [
        tag,
        n_mat,
        n_samples,
        n_chr,
        chunk,
        _f(available),
        max_batch,
        plan.single_pass,
        plan.batch_size,
        _f(_single_pass_gb(n_mat, n_samples, n_chr, chunk)),
    ]


def ledger_table() -> list[list]:
    """Every estimate and gate decision over the grid, in a fixed order."""
    jlinalg = importlib.import_module("jamma.jlinalg")
    with patch.object(
        jlinalg,
        "_dsyrk_backend",
        jlinalg._dsyrk_operation.numpy_impl,
        # allow-patch: forces the dispatch fallback so the kinship rows price
        # the same scratch on every machine. _dsyrk_backend is resolved from
        # blas_has_dsyrk at import time, so toggling that flag would not
        # redirect dispatch.
    ):
        return [
            *_price_rows(),
            *_gate_rows(),
            *_eigen_driver_rows(),
            *_loco_rows(),
        ]


def ledger_digest(rows: list[list]) -> str:
    canonical = json.dumps(rows, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def test_memory_ledger_digest_is_unchanged() -> None:
    rows = ledger_table()
    assert len(rows) == EXPECTED_ROWS
    assert ledger_digest(rows) == EXPECTED_DIGEST, (
        "an estimate or a gate decision changed for at least one input; if "
        "that is deliberate, record the measurement and update EXPECTED_DIGEST "
        "via `uv run python tests/test_memory_ledger_digest.py`"
    )


if __name__ == "__main__":
    table = ledger_table()
    print(f"rows={len(table)} digest={ledger_digest(table)}")
