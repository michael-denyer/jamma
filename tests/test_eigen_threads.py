"""Check BLAS limits where LAPACK actually runs, including worker threads."""

import threading

import numpy as np
import pytest

from jamma import jlinalg
from jamma.lmm.eigen import eigendecompose_kinship, eigendecompose_kinship_in_scope
from jamma.lmm.loco_workers import solve_eigen_pairs
from tests.fakes.blas import install_blas_pools

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize("local", [True, False], ids=["local-mkl", "global-mkl"])
@pytest.mark.parametrize("mode", ["progress", "inline", "loco"])
def test_solver_sees_limit_without_resetting_shared_pools(monkeypatch, local, mode):
    """Mixed MKL and pthreads OpenBLAS must not acquire competing global scopes."""
    mkl, shared = install_blas_pools(monkeypatch, local=local)
    caller = threading.get_ident()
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
