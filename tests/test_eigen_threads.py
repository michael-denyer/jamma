"""Check BLAS limits where LAPACK actually runs, including worker threads."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import ThreadpoolController

from jamma import jlinalg
from jamma.core import threading as core_threading
from jamma.lmm.eigen import eigendecompose_kinship, eigendecompose_kinship_in_scope
from jamma.lmm.eigen_plan import EigenDriver, EigenDriverPlan, factored_peak_gb
from jamma.lmm.loco_workers import solve_eigen_pairs

pytestmark = pytest.mark.tier0


class _BlasPool:
    """A threadpoolctl library with either a shared or a thread-local limit."""

    user_api = "blas"

    def __init__(self, api: str, *, local: bool):
        self.internal_api = self.prefix = self.filepath = api
        self.check_symbols = ("MKL_Set_Num_Threads_Local",) if local else ()
        self.state = threading.local() if local else SimpleNamespace()
        self.changes = []

    def info(self, **kwargs):
        return {
            "user_api": "blas",
            "internal_api": self.internal_api,
            "num_threads": getattr(self.state, "limit", 8),
        }

    def set_num_threads(self, limit):
        self.changes.append((threading.get_ident(), limit))
        self.state.limit = limit


@pytest.mark.parametrize("local", [True, False], ids=["local-mkl", "global-mkl"])
@pytest.mark.parametrize("mode", ["progress", "inline", "loco"])
def test_solver_sees_limit_without_resetting_shared_pools(monkeypatch, local, mode):
    """Mixed MKL and pthreads OpenBLAS must not acquire competing global scopes."""
    mkl = _BlasPool("mkl", local=local)
    shared = _BlasPool("openblas", local=False)
    caller = threading.get_ident()

    def discover(controller):
        controller.lib_controllers = [mkl, shared]

    monkeypatch.setattr(ThreadpoolController, "__init__", discover)
    monkeypatch.setattr(core_threading, "is_blas_controllable", lambda: True)
    monkeypatch.setenv("JAMMA_BLAS_THREADS", "1")
    observed = []
    original = jlinalg.eigh

    def observe(*args, **kwargs):
        observed.append((mkl.info()["num_threads"], shared.info()["num_threads"]))
        return original(*args, **kwargs)

    # allow-patch: observe thread-local hardware settings at dispatch, then run LAPACK.
    monkeypatch.setattr(jlinalg, "eigh", observe)
    if mode == "loco":

        def solve(k):
            return eigendecompose_kinship_in_scope(k, show_progress=False, n_threads=1)

        pairs = list(
            solve_eigen_pairs(
                [("1", np.eye(4)), ("2", np.eye(4))], solve, workers=2, n_threads=1
            )
        )
        assert [name for name, _, _ in pairs] == ["1", "2"]
    else:
        eigendecompose_kinship(np.eye(4), show_progress=mode == "progress")

    assert observed == [(1, 1)] * (2 if mode == "loco" else 1)
    assert shared.changes == [(caller, 1), (caller, 8)]
    if not local:
        assert mkl.changes == shared.changes
    last_limit_by_thread = dict(mkl.changes)
    assert set(last_limit_by_thread.values()) == {8}


@pytest.mark.skipif(
    not jlinalg.blas_has_eigh_factored,
    reason="Vendor DSYRDB and DSTEDC are available on MKL ILP64",
)
def test_factored_loco_worker_limits_native_mkl(monkeypatch):
    """Read the real MKL limit inside the worker just before vendor dispatch."""
    caller = threading.get_ident()
    vendor = jlinalg.eigh_factored
    plan = EigenDriverPlan(EigenDriver.DSYRDB_FACTORED, factored_peak_gb(32), "LOCO")
    observed = []

    def mkl_limits():
        mkl = ThreadpoolController().select(internal_api="mkl")
        return {pool["num_threads"] for pool in mkl.info()}

    def observe(k):
        assert threading.get_ident() != caller
        observed.append(mkl_limits())
        return vendor(k)

    def solve(k):
        return eigendecompose_kinship_in_scope(
            k, eigen_plan=plan, n_threads=1, show_progress=False
        )

    # allow-patch: read the worker's native MKL limit and run the real factored solve.
    monkeypatch.setattr(jlinalg, "eigh_factored", observe)
    before = mkl_limits()
    inputs = [("1", np.eye(32)), ("2", np.eye(32))]
    pairs = list(solve_eigen_pairs(inputs, solve, workers=2, n_threads=1))
    assert len(pairs) == 2
    assert observed == [{1}, {1}]
    assert mkl_limits() == before
