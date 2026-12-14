"""Observe MKL's native thread setting on worker threads.

The MKL gate reads NumPy's build record rather than what threadpoolctl
reports, so a threadpoolctl that stops detecting MKL fails these tests loudly.
"""

import threading

import numpy as np
import pytest
from threadpoolctl import ThreadpoolController

from jamma import jlinalg
from jamma.core.threading import local_mkl_threads
from jamma.lmm import chunk_pipeline
from jamma.lmm.eigen import eigendecompose_kinship_in_scope
from jamma.lmm.eigen_plan import EigenDriver, EigenDriverPlan, factored_peak_gb
from jamma.lmm.loco_workers import solve_eigen_pairs

pytestmark = pytest.mark.tier0

_requires_mkl = pytest.mark.skipif(
    "mkl"
    not in str(np.show_config("dicts")["Build Dependencies"]["blas"]["name"]).lower(),
    reason="needs NumPy built against MKL",
)
_requires_dsyrdb = pytest.mark.skipif(
    not jlinalg.blas_has_eigh_factored,
    reason="needs vendor DSYRDB, which only MKL ILP64 provides",
)


def _mkl_limits():
    mkl = ThreadpoolController().select(internal_api="mkl")
    return {pool["num_threads"] for pool in mkl.info()}


def _limits_on_fresh_thread():
    seen = []
    thread = threading.Thread(target=lambda: seen.append(_mkl_limits()))
    thread.start()
    thread.join()
    return seen[0]


@_requires_mkl
def test_local_limit_stays_on_its_own_thread():
    """A worker's limit must reach neither the caller nor an unlimited thread.

    Fails if threadpoolctl lists the per-thread setter but calls the
    process-wide one, or stops listing it while still limiting per thread.
    """
    default = _limits_on_fresh_thread()
    assert min(default) > 1, default
    before = _mkl_limits()
    held, release = threading.Event(), threading.Event()
    inside = []

    def worker():
        with local_mkl_threads(1):
            inside.append(_mkl_limits())
            held.set()
            release.wait(timeout=10)

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert held.wait(timeout=10)
        assert _mkl_limits() == before
        assert _limits_on_fresh_thread() == default
    finally:
        release.set()
        thread.join()
    assert inside == [{1}]


@_requires_dsyrdb
def test_factored_loco_worker_limits_native_mkl(monkeypatch):
    """Read the real MKL limit inside the worker just before vendor dispatch."""
    assert min(_limits_on_fresh_thread()) > 1
    caller = threading.get_ident()
    vendor = jlinalg.eigh_factored
    plan = EigenDriverPlan(EigenDriver.DSYRDB_FACTORED, factored_peak_gb(32), "LOCO")
    observed = []

    def observe(k):
        assert threading.get_ident() != caller
        observed.append(_mkl_limits())
        return vendor(k)

    def solve(k):
        return eigendecompose_kinship_in_scope(
            k, eigen_plan=plan, n_threads=1, show_progress=False
        )

    # allow-patch: read the worker's native MKL limit and run the real factored solve.
    monkeypatch.setattr(jlinalg, "eigh_factored", observe)
    before = _mkl_limits()
    inputs = [("1", np.eye(32)), ("2", np.eye(32))]
    pairs = list(solve_eigen_pairs(inputs, solve, workers=2, n_threads=1))
    assert len(pairs) == 2
    assert observed == [{1}, {1}]
    assert _mkl_limits() == before


class _LimitReadingEngine:
    """Yield ``n`` chunks, recording the thread and MKL limit each prepare sees."""

    def __init__(self, n: int):
        self._remaining = n
        self.seen: list[tuple[int, set[int]]] = []

    def prepare(self):
        self.seen.append((threading.get_ident(), _mkl_limits()))
        if not self._remaining:
            return None
        self._remaining -= 1
        return self._remaining

    def compute_and_write(self, chunk: int) -> None:
        pass


@_requires_mkl
def test_background_rotation_limits_native_mkl():
    """Read the real MKL limit on the executor that rotates the next chunk."""
    assert min(_limits_on_fresh_thread()) > 1
    caller = threading.get_ident()
    engine = _LimitReadingEngine(3)
    before = _mkl_limits()

    chunk_pipeline._drive_pipeline(
        engine,  # ty: ignore[invalid-argument-type]
        n_chunks=3,
        rotation_threads=1,
        n_samples=4,
        n_filtered=3,
        show_progress=False,
        progress_label="test",
    )

    threads = [ident for ident, _ in engine.seen]
    assert threads[0] == caller
    assert caller not in threads[1:]
    assert [limits for _, limits in engine.seen] == [{1}] * 4
    assert _mkl_limits() == before
