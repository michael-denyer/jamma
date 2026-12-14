"""Observe MKL's native thread setting on worker threads.

The MKL gate reads NumPy's build record rather than what threadpoolctl
reports, so a threadpoolctl that stops detecting MKL fails these tests loudly.
"""

import threading

import numpy as np
import pytest
from threadpoolctl import ThreadpoolController

from jamma import jlinalg
from jamma.core.threading import blas_threads, local_mkl_threads
from jamma.lmm.eigen import eigendecompose_kinship_in_scope
from jamma.lmm.eigen_plan import EigenDriver, EigenDriverPlan, factored_peak_gb
from jamma.lmm.loco_workers import solve_eigen_pairs
from tests.fakes.blas import observe_rotation_limits

pytestmark = [
    pytest.mark.tier0,
    pytest.mark.skipif(
        "mkl"
        not in str(
            np.show_config("dicts")["Build Dependencies"]["blas"]["name"]
        ).lower(),
        reason="needs NumPy built against MKL",
    ),
]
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


def _target():
    """Use a distinct limit where possible, including on a one-thread default."""
    default = _limits_on_fresh_thread()
    assert default
    if default == {1}:
        with blas_threads(2):
            if _mkl_limits() == {2}:
                return 2
    return 1


def test_local_limit_stays_on_its_own_thread():
    """A worker's limit must reach neither the caller nor an unlimited thread.

    Probe inheritance independently of the controller's symbol list. With
    a process-wide setter, the worker must leave the default alone. With
    a local setter, only the worker should see the requested limit.
    """
    target = _target()
    default = _limits_on_fresh_thread()
    before = _mkl_limits()
    with blas_threads(target):
        assert _mkl_limits() == {target}
        inherited = _limits_on_fresh_thread()
    expected = default if inherited == {target} else {target}
    held, release = threading.Event(), threading.Event()
    inside = []

    def worker():
        with local_mkl_threads(target):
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
    assert inside == [expected]


@_requires_dsyrdb
def test_factored_loco_worker_limits_native_mkl(monkeypatch):
    """Read the real MKL limit inside the worker just before vendor dispatch."""
    target = _target()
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
            k, eigen_plan=plan, n_threads=target, show_progress=False
        )

    # allow-patch: read the worker's native MKL limit and run the real factored solve.
    monkeypatch.setattr(jlinalg, "eigh_factored", observe)
    before = _mkl_limits()
    inputs = [("1", np.eye(32)), ("2", np.eye(32))]
    pairs = list(solve_eigen_pairs(inputs, solve, workers=2, n_threads=target))
    assert len(pairs) == 2
    assert observed == [{target}, {target}]
    assert _mkl_limits() == before


def test_background_rotation_limits_native_mkl():
    """Read the real MKL limit on the executor that rotates the next chunk."""
    target = _target()
    before = _mkl_limits()
    assert observe_rotation_limits(_mkl_limits, target) == [{target}] * 4
    assert _mkl_limits() == before
