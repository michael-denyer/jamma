"""Observe MKL's native thread setting in concurrent factored LOCO solves."""

import threading

import numpy as np
import pytest
from threadpoolctl import ThreadpoolController

from jamma import jlinalg
from jamma.lmm.eigen import eigendecompose_kinship_in_scope
from jamma.lmm.eigen_plan import EigenDriver, EigenDriverPlan, factored_peak_gb
from jamma.lmm.loco_workers import solve_eigen_pairs

pytestmark = [
    pytest.mark.tier0,
    pytest.mark.skipif(
        not jlinalg.blas_has_eigh_factored,
        reason="Vendor DSYRDB and DSTEDC are available on MKL ILP64",
    ),
]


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
