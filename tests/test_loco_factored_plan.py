"""Choosing and pricing the two-factor eigen route for LOCO.

The route holds the eigenvectors as two (n, n) matrices through association
where the matrix route holds one, so the association quote grows by a matrix
and a half-rotated chunk. The solve itself peaks at three matrices either way.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from jamma.core import memory
from jamma.core.memory import array_gb
from jamma.genotype.dataset import GenotypeEncoding
from jamma.lmm.association_plan import (
    ExecutableAssociationPlan,
    KinshipShape,
    plan_association,
)
from jamma.lmm.eigen import plan_eigen_driver_for_machine
from jamma.lmm.eigen_plan import EigenDriver, EigenDriverPlan, plan_eigen_driver
from jamma.lmm.loco_config import LocoConfig
from jamma.lmm.loco_eigen import (
    FACTORED_MIN_SAMPLES,
    factored_rotation_pays,
    loco_retained_set_for,
    plan_loco_eigen_driver,
    plan_loco_solves,
)
from jamma.lmm.loco_workers import plan_loco_workers
from tests.fakes.jlinalg import FakeJlinalg, use_fake_jlinalg
from tests.support import requires_c

pytestmark = pytest.mark.tier0

_N = 20_000


def _plan(
    available_gb: float = 1e6,
    *,
    has_dsyevd: bool = True,
    has_dsyevr: bool = True,
    forced_numpy: bool = False,
    inplace_blocker: str | None = None,
    allow_factored: bool = True,
) -> EigenDriverPlan:
    return plan_eigen_driver(
        _N,
        available_gb,
        has_dsyevd=has_dsyevd,
        has_dsyevr=has_dsyevr,
        forced_numpy=forced_numpy,
        inplace_blocker=inplace_blocker,
        allow_factored=allow_factored,
    )


class TestDriverChoice:
    def test_factored_takes_the_place_of_in_place_dsyevd(self):
        plan = _plan()
        assert plan.driver is EigenDriver.DSYRDB_FACTORED
        assert plan.factored
        assert plan.overwrites_input
        assert not plan.use_inplace
        assert _plan(allow_factored=False).driver is EigenDriver.DSYEVD_INPLACE

    def test_solve_peaks_at_three_matrices_like_in_place_dsyevd(self):
        factored = _plan().required_gb
        in_place = _plan(allow_factored=False).required_gb
        assert factored == pytest.approx(3 * array_gb(_N, _N), rel=1e-3)
        assert factored == pytest.approx(in_place, rel=1e-3)

    @pytest.mark.parametrize(
        ("overrides", "driver"),
        [
            ({"inplace_blocker": "K is not C-contiguous"}, EigenDriver.DSYEVD),
            ({"has_dsyevd": False}, EigenDriver.DSYEVR),
            ({"forced_numpy": True}, EigenDriver.NUMPY),
            ({"has_dsyevd": False, "has_dsyevr": False}, EigenDriver.NUMPY),
        ],
    )
    def test_asking_never_overrides_what_the_host_or_the_input_allows(
        self, overrides, driver
    ):
        assert _plan(**overrides).driver is driver

    def test_falls_back_to_dsyevr_when_three_matrices_do_not_fit(self):
        plan = _plan(available_gb=2.5 * array_gb(_N, _N))
        assert plan.driver is EigenDriver.DSYEVR

    @pytest.mark.parametrize(
        ("has_factored", "n_samples", "expected"),
        [(1, 64, True), (0, 64, False), (1, 3, False)],
    )
    def test_machine_plan_needs_the_vendor_routines_and_four_samples(
        self, monkeypatch, has_factored, n_samples, expected
    ):
        use_fake_jlinalg(monkeypatch, FakeJlinalg(blas_has_eigh_factored=has_factored))
        plan = plan_eigen_driver_for_machine(
            n_samples, 64.0, budget_gb=None, inplace_blocker=None, allow_factored=True
        )
        assert plan.factored is expected

    def test_machine_plan_is_never_factored_unasked(self, monkeypatch):
        use_fake_jlinalg(monkeypatch, FakeJlinalg(blas_has_eigh_factored=1))
        plan = plan_eigen_driver_for_machine(
            64, 64.0, budget_gb=None, inplace_blocker=None
        )
        assert plan.driver is EigenDriver.DSYEVD_INPLACE


_FLOOR = FACTORED_MIN_SAMPLES


@pytest.mark.parametrize(
    ("largest", "pays"),
    [(0, True), (1, True), (_FLOOR // 2, True), (_FLOOR // 2 + 1, False)],
)
def test_factors_pay_up_to_half_as_many_snps_as_samples(largest, pays):
    chromosomes = {"1": np.arange(largest), "2": np.arange(min(largest, 3))}
    assert factored_rotation_pays(chromosomes, _FLOOR) is pays


@pytest.mark.parametrize(("n_samples", "pays"), [(_FLOOR - 1, False), (_FLOOR, True)])
def test_factors_pay_only_from_the_sample_floor(n_samples, pays):
    assert factored_rotation_pays({"1": np.arange(10)}, n_samples) is pays


def _loco_execution(
    monkeypatch, n_samples: int, *, n_cvt: int = 1
) -> ExecutableAssociationPlan:
    monkeypatch.setattr(memory, "available_ram_gb", lambda: 512.0)
    return replace(
        plan_association(
            n_samples,
            60_000,
            backend="loco",
            n_cvt=n_cvt,
            max_chunk_size=LocoConfig().col_chunk_size,
            genotype_encoding=GenotypeEncoding.HARD_CALLS,
        ),
        kinship=KinshipShape.resolve(n_samples, n_samples, loaded=False, saved=False),
    )


class TestAssociationQuote:
    def test_factored_plan_adds_a_matrix_and_a_half_rotated_chunk(self, monkeypatch):
        execution = _loco_execution(monkeypatch, _N)
        chunk = execution.conservative_chunks.chunk_size
        matrix = execution.price(eigen=_plan(allow_factored=False))
        factored = execution.price(eigen=_plan())

        assert execution.price(eigen=None).association_gb == matrix.association_gb
        assert factored.association_gb - matrix.association_gb == pytest.approx(
            array_gb(_N, _N) + array_gb(_N, chunk)
        )
        assert factored.eigen_gb == pytest.approx(matrix.eigen_gb, rel=1e-3)
        assert factored.total_peak_gb >= factored.association_gb

    def test_selection_holds_both_factors(self, monkeypatch):
        execution = _loco_execution(monkeypatch, _N, n_cvt=2)
        matrix = execution.price(eigen=_plan(allow_factored=False))
        factored = execution.price(eigen=_plan())
        assert factored.selection_gb - matrix.selection_gb == pytest.approx(
            array_gb(_N, _N)
        )

    def test_worker_plan_reserves_the_second_matrix(self, monkeypatch):
        execution = _loco_execution(monkeypatch, _N)
        retained = loco_retained_set_for(execution)

        def consumer_gb(eigen_plan: EigenDriverPlan) -> float:
            return plan_loco_workers(
                1,
                n_chr=22,
                cores=8,
                retained=retained,
                eigen_plan=eigen_plan,
                available_gb=512.0,
                budget_gb=None,
                association_gb=execution.price(eigen=eigen_plan).association_gb,
            ).consumer_gb

        factored, matrix = _plan(), _plan(allow_factored=False)
        association_gb = execution.price(eigen=factored).association_gb
        s_full_and_buffer_gb = 2 * retained.matrix_gb + retained.statistics_gb
        assert retained.while_consuming_gb + consumer_gb(factored) == pytest.approx(
            s_full_and_buffer_gb + association_gb
        )
        assert consumer_gb(factored) > consumer_gb(matrix)


class TestLocoPlan:
    def test_factored_when_the_second_matrix_fits(self, monkeypatch):
        use_fake_jlinalg(monkeypatch, FakeJlinalg(blas_has_eigh_factored=1))
        execution = _loco_execution(monkeypatch, 4_000)
        plan = plan_loco_eigen_driver(execution, 512.0, allow_factored=True)
        assert plan.driver is EigenDriver.DSYRDB_FACTORED

    def test_matrix_plan_when_only_the_second_matrix_does_not_fit(self, monkeypatch):
        """Free RAM sits midway between the two routes' margined peaks.

        Either raw peak would be the wrong place: under the NumPy fallback
        the association quote is large enough that the matrix route's 10%
        margin is wider than the gap between the two routes. At a few thousand
        samples the stream's chunk buffers would hide the second matrix.
        """
        use_fake_jlinalg(monkeypatch, FakeJlinalg(blas_has_eigh_factored=1))
        execution = _loco_execution(monkeypatch, _N)
        retained = loco_retained_set_for(execution)

        def peak_gb(eigen: EigenDriverPlan) -> float:
            association_gb = execution.price(eigen=eigen).association_gb
            return retained.while_consuming_gb + retained.lone_consumer_gb(
                eigen.required_gb, association_gb
            )

        unasked = plan_loco_eigen_driver(execution, 512.0)
        asked = plan_loco_eigen_driver(execution, 512.0, allow_factored=True)
        with_factors_gb, with_matrix_gb = peak_gb(asked), peak_gb(unasked)
        available_gb = (
            sum(gb + memory.margin_gb(gb) for gb in (with_matrix_gb, with_factors_gb))
            / 2
        )

        assert memory.admits(
            retained.beside_lone_solve_gb + asked.required_gb,
            available_gb=available_gb,
        ), "the factored solve itself must fit, or this tests the wrong branch"
        assert memory.admits(with_matrix_gb, available_gb=available_gb)
        assert not memory.admits(with_factors_gb, available_gb=available_gb)

        plan = plan_loco_eigen_driver(execution, available_gb, allow_factored=True)
        assert plan == plan_loco_eigen_driver(execution, available_gb)
        assert not plan.factored

    @requires_c
    def test_matrix_plan_when_the_covariate_filter_read_does_not_fit(self, monkeypatch):
        """A chunk of one SNP leaves the filter's read as the larger phase.

        At 20,000 samples the stream's chunk buffers would hide that read.
        """
        use_fake_jlinalg(monkeypatch, FakeJlinalg(blas_has_eigh_factored=1))
        execution = _loco_execution(monkeypatch, 100_000, n_cvt=2)
        execution = replace(
            execution,
            conservative_chunks=execution.conservative_chunks.cap_width(60_000, 1),
        )
        retained = loco_retained_set_for(execution)
        asked = plan_loco_eigen_driver(execution, 512.0, allow_factored=True)
        assert asked.factored
        quote = execution.price(eigen=asked)
        filter_gb, association_gb = (
            retained.while_consuming_gb
            + retained.lone_consumer_gb(asked.required_gb, phase_gb)
            for phase_gb in (quote.selection_gb, quote.association_gb)
        )
        assert filter_gb > association_gb
        available_gb = (
            sum(gb + memory.margin_gb(gb) for gb in (filter_gb, association_gb)) / 2
        )

        plan = plan_loco_eigen_driver(execution, available_gb, allow_factored=True)
        assert not plan.factored

    @requires_c
    def test_more_free_ram_never_turns_an_admitted_run_into_a_refused_one(
        self, monkeypatch
    ):
        """The stream's gate takes the margin on the whole peak, so the plan must.

        A margin on the solve alone picked DSYEVD in a band of free RAM where
        the gate refused it and would have admitted DSYEVR.
        """
        use_fake_jlinalg(monkeypatch, FakeJlinalg(blas_has_dsyevr=1))
        execution = _loco_execution(monkeypatch, 46_000)
        retained = loco_retained_set_for(execution)
        drivers, admitted = [], []
        for free_gb in np.linspace(3, 6, 400) * retained.matrix_gb:
            plan, workers = plan_loco_solves(
                execution, free_gb, requested=1, n_chr=22, cores=8
            )
            drivers.append(plan.driver)
            admitted.append(
                memory.admits(
                    retained.while_consuming_gb + workers.consumer_gb,
                    available_gb=free_gb,
                )
            )

        assert drivers[admitted.index(True)] is EigenDriver.DSYEVR
        assert drivers[-1] is EigenDriver.DSYEVD_INPLACE
        assert admitted == sorted(admitted)

    def test_just_above_the_inplace_threshold_the_plan_is_the_unasked_one(
        self, monkeypatch
    ):
        use_fake_jlinalg(
            monkeypatch, FakeJlinalg(blas_has_eigh_factored=1, blas_has_dsyevr=1)
        )
        execution = _loco_execution(monkeypatch, 30_000)
        low, high = 0.0, 512.0
        for _ in range(60):
            middle = (low + high) / 2
            inplace = plan_loco_eigen_driver(execution, middle).driver
            if inplace is EigenDriver.DSYEVD_INPLACE:
                high = middle
            else:
                low = middle

        assert plan_loco_eigen_driver(execution, low).driver is EigenDriver.DSYEVR
        unasked = plan_loco_eigen_driver(execution, high)
        assert unasked.driver is EigenDriver.DSYEVD_INPLACE
        assert plan_loco_eigen_driver(execution, high, allow_factored=True) == unasked

    def test_matrix_plan_on_a_host_without_the_vendor_routines(self, monkeypatch):
        use_fake_jlinalg(monkeypatch, FakeJlinalg(blas_has_eigh_factored=0))
        execution = _loco_execution(monkeypatch, 4_000)
        plan = plan_loco_eigen_driver(execution, 512.0, allow_factored=True)
        assert plan.driver is EigenDriver.DSYEVD_INPLACE
