"""Tests for eigendecomposition memory pre-flight check."""

import tracemalloc
from array import array
from typing import Any

import numpy as np
import pytest

from jamma.core.memory import budget_needed_gb
from jamma.jlinalg._eigh import EighStatus
from jamma.lmm.eigen import eigendecompose_kinship
from jamma.lmm.eigen_plan import (
    EigenDriver,
    EigenDriverPlan,
    _dsyevd_inplace_peak_gb,
    _dsyevd_peak_gb,
    _dsyevd_workspace_gb,
    _dsyevr_workspace_gb,
    dsyevr_peak_gb,
    plan_eigen_driver,
)
from tests.assoc_writer_helpers import _captured_warnings
from tests.fakes.jlinalg import FakeJlinalg, use_fake_jlinalg
from tests.fakes.memory import use_fake_psutil

pytestmark = pytest.mark.tier0


class TestPlanEigenDriver:
    """Tests for plan_eigen_driver — the shared driver-selection decision.

    This pure function is the single source of truth for the
    DSYEVD-inplace -> DSYEVD -> DSYEVR -> numpy choice the runtime path
    (eigendecompose_kinship) builds its plan from.
    """

    N = 100_000

    def test_inplace_when_ample_and_eligible(self):
        """Ample memory + in-place eligible K -> in-place DSYEVD."""
        plan = plan_eigen_driver(
            self.N,
            available_gb=1e6,
            has_dsyevd=True,
            has_dsyevr=True,
            forced_numpy=False,
            inplace_blocker=None,
        )
        assert plan.driver == "DSYEVD-inplace"
        assert plan.use_inplace is True
        assert plan.use_dsyevr is False
        assert plan.no_vendor is False
        assert plan.required_gb == pytest.approx(_dsyevd_inplace_peak_gb(self.N))

    def test_non_inplace_when_not_eligible(self):
        """Ample memory but K not in-place eligible -> non-inplace DSYEVD."""
        plan = plan_eigen_driver(
            self.N,
            available_gb=1e6,
            has_dsyevd=True,
            has_dsyevr=True,
            forced_numpy=False,
            inplace_blocker="K is not C-contiguous",
        )
        assert plan.driver == "DSYEVD"
        assert plan.use_inplace is False
        assert plan.required_gb == pytest.approx(_dsyevd_peak_gb(self.N))

    def test_dsyevr_fallback_when_inplace_wont_fit(self):
        """Memory below the in-place peak but above DSYEVR -> DSYEVR fallback."""
        available = (dsyevr_peak_gb(self.N) + _dsyevd_inplace_peak_gb(self.N)) / 2
        plan = plan_eigen_driver(
            self.N,
            available_gb=available,
            has_dsyevd=True,
            has_dsyevr=True,
            forced_numpy=False,
            inplace_blocker=None,
        )
        assert plan.driver == "DSYEVR"
        assert plan.use_dsyevr is True
        assert plan.use_inplace is False
        assert plan.required_gb == pytest.approx(dsyevr_peak_gb(self.N))
        assert plan.reason == (
            f"DSYEVD-inplace={_dsyevd_inplace_peak_gb(self.N):.1f}GB would not fit"
        )

    def test_no_dsyevr_stays_on_dsyevd_when_tight(self):
        """Tight memory, no DSYEVR available -> stay on DSYEVD (no fallback)."""
        available = dsyevr_peak_gb(self.N)
        plan = plan_eigen_driver(
            self.N,
            available_gb=available,
            has_dsyevd=True,
            has_dsyevr=False,
            forced_numpy=False,
            inplace_blocker=None,
        )
        assert plan.driver == "DSYEVD-inplace"
        assert plan.use_dsyevr is False
        assert plan.use_inplace is True

    def test_no_vendor_forces_numpy(self):
        plan = plan_eigen_driver(
            self.N,
            available_gb=1e6,
            has_dsyevd=True,
            has_dsyevr=True,
            forced_numpy=True,
            inplace_blocker=None,
        )
        assert plan.driver == "numpy"
        assert plan.no_vendor is True
        assert plan.use_inplace is False
        assert plan.use_dsyevr is False
        assert plan.required_gb == pytest.approx(5 * 80.0, rel=1e-3)

    def test_no_drivers_auto_numpy(self):
        """No vendor DSYEVD and no DSYEVR -> numpy fallback even if not forced."""
        plan = plan_eigen_driver(
            self.N,
            available_gb=1e6,
            has_dsyevd=False,
            has_dsyevr=False,
            forced_numpy=False,
            inplace_blocker=None,
        )
        assert plan.driver == "numpy"
        assert plan.no_vendor is True
        assert plan.required_gb == pytest.approx(5 * 80.0, rel=1e-3)

    def test_numpy_reason_separates_forced_from_absent_vendor(self):
        forced = plan_eigen_driver(
            self.N,
            available_gb=1e6,
            has_dsyevd=True,
            has_dsyevr=True,
            forced_numpy=True,
            inplace_blocker=None,
        )
        absent = plan_eigen_driver(
            self.N,
            available_gb=1e6,
            has_dsyevd=False,
            has_dsyevr=False,
            forced_numpy=False,
            inplace_blocker=None,
        )
        assert forced.describe(64.0).startswith("Eigendecomp memory (numpy): ")
        assert absent.describe(64.0).startswith("Eigendecomp memory (numpy): ")
        assert "JLINALG_NO_VENDOR_LAPACK set" in forced.reason
        assert "JLINALG_NO_VENDOR_LAPACK" not in absent.reason
        assert "no vendor DSYEVD or DSYEVR" in absent.reason

    def test_dsyevd_reason_carries_the_blocker(self):
        plan = plan_eigen_driver(
            self.N,
            available_gb=1e6,
            has_dsyevd=True,
            has_dsyevr=True,
            forced_numpy=False,
            inplace_blocker="K dtype is float32, not float64",
        )
        assert plan.driver == "DSYEVD"
        assert plan.describe(64.0) == (
            f"Eigendecomp memory (DSYEVD): estimated {plan.required_gb:.1f}GB, "
            "available 64.0GB (K dtype is float32, not float64; "
            f"DSYEVR fallback={dsyevr_peak_gb(self.N):.1f}GB)"
        )

    def test_dsyevr_only_when_no_dsyevd(self):
        """Only vendor DSYEVR available -> plan DSYEVR, not DSYEVD.

        jlinalg.eigh dispatches to DSYEVR directly when DSYEVD is absent, so the
        plan must label DSYEVR and reserve its (smaller) footprint — not report
        DSYEVD with the larger DSYEVD peak.
        """
        plan = plan_eigen_driver(
            self.N,
            available_gb=1e6,
            has_dsyevd=False,
            has_dsyevr=True,
            forced_numpy=False,
            inplace_blocker=None,
        )
        assert plan.driver == "DSYEVR"
        assert plan.use_dsyevr is True
        assert plan.use_inplace is False
        assert plan.no_vendor is False
        assert plan.required_gb == pytest.approx(dsyevr_peak_gb(self.N))

    def test_pure_function_is_deterministic(self):
        args: dict[str, Any] = {
            "has_dsyevd": True,
            "has_dsyevr": True,
            "forced_numpy": False,
            "inplace_blocker": None,
        }
        assert plan_eigen_driver(self.N, 1e6, **args) == plan_eigen_driver(
            self.N, 1e6, **args
        )


class TestDsyevdWorkspaceFormula:
    """Tests for _dsyevd_workspace_gb (LWORK + LIWORK upper bound)."""

    def test_known_value_1000(self):
        """Spot-check: n=1000 workspace matches hand-computed value."""
        n = 1000
        lwork_bytes = (1 + 6 * n + 2 * n * n) * 8
        liwork_bytes = (3 + 5 * n) * 8
        expected_gb = (lwork_bytes + liwork_bytes) / 1e9
        assert _dsyevd_workspace_gb(n) == pytest.approx(expected_gb, rel=1e-12)

    def test_scales_quadratically(self):
        """Workspace is dominated by 2n^2 term, so 2x n -> ~4x workspace."""
        ws_10k = _dsyevd_workspace_gb(10_000)
        ws_20k = _dsyevd_workspace_gb(20_000)
        ratio = ws_20k / ws_10k
        assert 3.9 < ratio < 4.1

    def test_liwork_uses_8_bytes(self):
        """LIWORK uses 8-byte integers (ILP64 upper bound), not 4-byte."""
        n = 100_000
        lwork_bytes = (1 + 6 * n + 2 * n * n) * 8
        liwork_4 = (3 + 5 * n) * 4
        liwork_8 = (3 + 5 * n) * 8
        ws_lp64 = (lwork_bytes + liwork_4) / 1e9
        ws_ilp64 = (lwork_bytes + liwork_8) / 1e9
        actual = _dsyevd_workspace_gb(n)
        assert actual == pytest.approx(ws_ilp64, rel=1e-12)
        assert actual > ws_lp64

    def test_zero_samples(self):
        """n=0 should return near-zero workspace."""
        ws = _dsyevd_workspace_gb(0)
        assert ws == pytest.approx(32 / 1e9, rel=1e-12)


class TestDsyevrWorkspaceFormula:
    """Tests for _dsyevr_workspace_gb (linear O(N) workspace)."""

    def test_known_value_125k(self):
        """125k samples: DSYEVR workspace should be ~0.036 GB."""
        ws = _dsyevr_workspace_gb(125_000)
        assert 0.034 < ws < 0.038

    def test_scales_linearly(self):
        """Workspace is O(N): 2x N -> ~2x workspace."""
        ws_10k = _dsyevr_workspace_gb(10_000)
        ws_20k = _dsyevr_workspace_gb(20_000)
        ratio = ws_20k / ws_10k
        assert 1.9 < ratio < 2.1

    def test_zero_samples(self):
        """n=0 should return minimal workspace (max(1, 0) = 1 for both terms)."""
        ws = _dsyevr_workspace_gb(0)
        assert ws == pytest.approx(16 / 1e9, rel=1e-12)


class TestEigendecompMemoryEstimate:
    """Tests for memory estimation function."""

    def test_estimate_100k_samples(self):
        """100k samples: K + U + DSYEVD workspace ~320GB."""
        n_samples = 100_000
        estimate = _dsyevd_peak_gb(n_samples)
        assert 315 < estimate < 325

    def test_per_driver_peaks(self):
        """Per-driver peak helpers return correct values."""
        n = 200_000
        assert 1275 < _dsyevd_peak_gb(n) < 1285
        assert 639 < dsyevr_peak_gb(n) < 641

    def test_estimate_scales_quadratically(self):
        """Memory scales quadratically (kinship term dominates workspace)."""
        est_10k = _dsyevd_peak_gb(10_000)
        est_20k = _dsyevd_peak_gb(20_000)
        ratio = est_20k / est_10k
        assert 3.9 < ratio < 4.1


class TestEigendecompPreflightCheck:
    """Tests for pre-flight memory check in eigendecompose_kinship."""

    def test_raises_memory_error_when_insufficient(self, monkeypatch):
        """Should raise MemoryError before LAPACK call when memory insufficient."""
        K = np.eye(100, dtype=np.float64)

        use_fake_psutil(monkeypatch, available=100, total=100, rss=10, vms=20)

        with pytest.raises(MemoryError) as exc_info:
            eigendecompose_kinship(K)

        error_msg = str(exc_info.value)
        assert "Insufficient memory" in error_msg
        assert "100" in error_msg or "100x100" in error_msg

    def test_succeeds_when_memory_sufficient(self, monkeypatch):
        """Should proceed when sufficient memory available."""
        K = np.eye(100, dtype=np.float64)

        use_fake_psutil(monkeypatch, available=1e12, total=1e12, rss=1e9, vms=2e9)

        eigenvalues, eigenvectors = eigendecompose_kinship(K)

        assert eigenvalues.shape == (100,)
        assert eigenvectors.shape == (100, 100)

    def test_error_message_includes_required_and_available(self, monkeypatch):
        """Error message should include required GB, available GB."""
        K = np.eye(1000, dtype=np.float64)

        use_fake_psutil(monkeypatch, available=1e6, total=1e6, rss=1e5, vms=2e5)

        with pytest.raises(MemoryError) as exc_info:
            eigendecompose_kinship(K)

        error_msg = str(exc_info.value)
        assert "GB" in error_msg
        has_need = "Need" in error_msg or "required" in error_msg.lower()
        assert has_need

    def test_jlinalg_eigh_returns_correct_results(self, monkeypatch):
        """jlinalg.eigh returns correct eigendecomp via eigendecompose_kinship."""
        n = 50
        rng = np.random.default_rng(42)
        A = rng.standard_normal((n, n))
        K = (A @ A.T) / n
        K_ref = K.copy()

        use_fake_psutil(monkeypatch, available=1e12, total=1e12, rss=1e9, vms=2e9)

        eigenvalues, eigenvectors = eigendecompose_kinship(K, check_memory=False)

        K_reconstructed = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        np.testing.assert_allclose(K_ref, K_reconstructed, rtol=1e-10, atol=1e-14)


class TestSymmetryThreshold:
    """Tests for EIGEN-04: symmetry check threshold is 1e-11."""

    def test_module_constant_value(self):
        """_SYMMETRY_ATOL is 1e-11."""
        from jamma.lmm.eigen import _SYMMETRY_ATOL

        assert _SYMMETRY_ATOL == 1e-11

    def test_passes_below_threshold(self, monkeypatch):
        """Matrix with max asymmetry 5e-12 passes without warning."""
        n = 50
        rng = np.random.default_rng(42)
        A = rng.standard_normal((n, n))
        K = (A @ A.T) / n
        K[0, 1] += 5e-12

        use_fake_psutil(monkeypatch, available=1e12, total=1e12, rss=1e9, vms=2e9)

        import warnings

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            eigendecompose_kinship(K.copy(), check_memory=False)
        sym_warnings = [x for x in w if "not symmetric" in str(x.message)]
        assert len(sym_warnings) == 0

    def test_warns_above_threshold(self, monkeypatch):
        """Matrix with max asymmetry 5e-11 triggers symmetry warning."""
        from loguru import logger

        n = 50
        rng = np.random.default_rng(42)
        A = rng.standard_normal((n, n))
        K = (A @ A.T) / n
        K[0, 1] += 5e-11

        captured_messages: list[str] = []
        handler_id = logger.add(
            lambda msg: captured_messages.append(msg),
            level="WARNING",
            format="{message}",
        )
        try:
            use_fake_psutil(monkeypatch, available=1e12, total=1e12, rss=1e9, vms=2e9)

            eigendecompose_kinship(K.copy(), check_memory=False)
        finally:
            logger.remove(handler_id)

        assert any("not symmetric" in m for m in captured_messages), (
            f"Expected 'not symmetric' warning from loguru, got: {captured_messages!r}"
        )


@pytest.mark.parametrize("n", [1500, 5000])
def test_symmetry_check_stays_inside_the_solver_quote(monkeypatch, n):
    """Checking K must not need more than the in-place solve that follows it.

    ``np.allclose(K, K.T)`` holds three further matrices, where in-place DSYEVD
    is quoted two.
    """
    K = np.eye(n)
    solved = (np.ones(n), K, EighStatus(driver_used="dsyevd"))
    use_fake_jlinalg(monkeypatch, FakeJlinalg(eigh_result=solved))
    tracemalloc.start()
    try:
        eigendecompose_kinship(K, check_memory=False)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < K.nbytes


def test_symmetry_check_reads_past_its_first_block_of_rows():
    K = np.eye(200)
    K[150, 100] = 0.1
    with _captured_warnings() as messages:
        eigendecompose_kinship(K, check_memory=False)

    assert any("not symmetric" in message for message in messages)


class TestDsyevdWorkspaceAccuracy:
    """Tests for EIGEN-05: DSYEVD workspace formula accuracy."""

    def test_formula_matches_lapack_documented_minimum(self):
        """_dsyevd_workspace_gb matches LAPACK DSYEVD documented LWORK for JOBZ='V'.

        LAPACK documentation: LWORK >= 2*N^2 + 6*N + 1 (float64)
                              LIWORK >= 3 + 5*N (integers)
        """
        for n in [100, 500, 1000, 5000]:
            lapack_lwork = 2 * n * n + 6 * n + 1
            lapack_liwork = 3 + 5 * n
            lapack_total_bytes = lapack_lwork * 8 + lapack_liwork * 8
            lapack_gb = lapack_total_bytes / 1e9
            actual_gb = _dsyevd_workspace_gb(n)
            assert actual_gb == pytest.approx(lapack_gb, rel=0.01), (
                f"n={n}: _dsyevd_workspace_gb={actual_gb:.6f}GB "
                f"vs LAPACK documented={lapack_gb:.6f}GB"
            )

    def test_peak_components_do_not_double_count(self):
        """_dsyevd_peak_gb = K + U + workspace. No overlap."""
        n = 10_000
        kinship_gb = n**2 * 8 / 1e9
        workspace_gb = _dsyevd_workspace_gb(n)
        peak = _dsyevd_peak_gb(n)
        assert peak == pytest.approx(2 * kinship_gb + workspace_gb, rel=0.01)

    @pytest.mark.parametrize("n", [100, 1000, 10_000])
    def test_workspace_is_within_10pct_of_formula(self, n):
        """Workspace formula is within 10% of 2*N^2*8 bytes (dominant term)."""
        dominant_term_gb = 2 * n * n * 8 / 1e9
        actual = _dsyevd_workspace_gb(n)
        assert actual >= dominant_term_gb, "Workspace must be >= dominant term"
        assert actual < dominant_term_gb * 1.1, (
            "Workspace must be < 110% of dominant term"
        )


@pytest.mark.tier0
class TestEigendecomposeKinshipLogsDriverThatRan:
    """The 'Eigendecomp: <driver>' log line names what ran, not what was planned.

    Guards the C1 fix: plan_eigen_driver picks a driver from memory and
    capability flags, but the log used to always name the planned driver
    even when jlinalg_eigh_c had no way to honour a DSYEVR plan and silently
    ran DSYEVD instead. Forcing the plan to DSYEVR and reading the driver
    jlinalg.eigh actually reports closes that gap.
    """

    def test_forced_dsyevr_plan_logs_dsyevr(self, monkeypatch):
        from loguru import logger

        from jamma.jlinalg import blas_has_dsyevr
        from jamma.lmm.eigen_plan import EigenDriver, EigenDriverPlan

        if not blas_has_dsyevr:
            pytest.skip("Vendor DSYEVR required to exercise the DSYEVR plan path")

        n = 64
        rng = np.random.default_rng(42)
        A = rng.standard_normal((n, n))
        K = np.ascontiguousarray(A @ A.T + np.eye(n), dtype=np.float64)

        forced_plan = EigenDriverPlan(
            driver=EigenDriver.DSYEVR, required_gb=0.001, reason="forced by test"
        )
        monkeypatch.setattr(
            "jamma.lmm.eigen.plan_eigen_driver", lambda *args, **kwargs: forced_plan
        )
        use_fake_psutil(monkeypatch, available=1e12, total=1e12, rss=1e9, vms=2e9)

        captured_messages: list[str] = []
        handler_id = logger.add(
            lambda msg: captured_messages.append(msg),
            level="INFO",
            format="{message}",
        )
        try:
            eigendecompose_kinship(K, check_memory=False)
        finally:
            logger.remove(handler_id)

        assert any("Eigendecomp: dsyevr" in m for m in captured_messages), (
            f"Expected an 'Eigendecomp: dsyevr' log line, got: {captured_messages}"
        )


@pytest.mark.tier0
class TestEigendecomposeKinshipLogsBlasThreadsThatApplied:
    """The 'Eigendecomp:' line prints a thread count only when the BLAS took it.

    ``blas_threads`` is a no-op on Accelerate, so the requested count used to
    be logged as if it ran while the solver sat on one core. When the BLAS is
    not controllable the line now says so and names the library instead.
    """

    @staticmethod
    def _eigendecomp_line() -> str:
        from loguru import logger

        rng = np.random.default_rng(7)
        A = rng.standard_normal((32, 32))
        K = np.ascontiguousarray(A @ A.T + np.eye(32), dtype=np.float64)

        captured: list[str] = []
        handler_id = logger.add(captured.append, level="INFO", format="{message}")
        try:
            eigendecompose_kinship(K, check_memory=False)
        finally:
            logger.remove(handler_id)
        lines = [m for m in captured if m.startswith("Eigendecomp: ")]
        assert len(lines) == 1, captured
        return lines[0].rstrip("\n")

    def test_uncontrollable_blas_names_the_library_not_a_count(self, monkeypatch):
        import jamma.jlinalg as jlinalg
        from jamma.core import threading as core_threading

        monkeypatch.setattr(core_threading, "is_blas_controllable", lambda: False)
        monkeypatch.setattr(core_threading, "threadpool_info", list)
        monkeypatch.setattr(jlinalg, "blas_backend", "Accelerate-ILP64")

        line = self._eigendecomp_line()
        assert line.endswith(", threads=uncontrolled (Accelerate)"), line

    def test_controllable_blas_logs_the_requested_count(self, monkeypatch):
        from jamma.core import threading as core_threading

        monkeypatch.setattr(core_threading, "is_blas_controllable", lambda: True)
        monkeypatch.setattr("jamma.lmm.eigen.get_blas_thread_count", lambda: 7)

        line = self._eigendecomp_line()
        assert line.endswith(", threads=7"), line


@pytest.mark.tier0
class TestEigendecomposeKinshipMemoryLineNamesTheDriver:
    @staticmethod
    def _memory_line(monkeypatch, *, has_dsyevd: bool, has_dsyevr: bool) -> str:
        from loguru import logger

        import jamma.jlinalg as jlinalg

        monkeypatch.setattr(jlinalg, "blas_has_dsyevd", has_dsyevd)
        monkeypatch.setattr(jlinalg, "blas_has_dsyevr", has_dsyevr)
        monkeypatch.delenv("JLINALG_NO_VENDOR_LAPACK", raising=False)
        use_fake_psutil(monkeypatch, available=64e9, total=64e9, rss=1e9, vms=2e9)

        rng = np.random.default_rng(11)
        A = rng.standard_normal((32, 32))
        K = np.ascontiguousarray(A @ A.T + np.eye(32), dtype=np.float64)

        captured: list[str] = []
        handler_id = logger.add(captured.append, level="INFO", format="{message}")
        try:
            eigendecompose_kinship(K, check_memory=False)
        finally:
            logger.remove(handler_id)
        lines = [m for m in captured if m.startswith("Eigendecomp memory (")]
        assert len(lines) == 1, captured
        return lines[0].rstrip("\n")

    def test_no_vendor_with_env_unset_names_numpy_and_absent_vendor(self, monkeypatch):
        line = self._memory_line(monkeypatch, has_dsyevd=False, has_dsyevr=False)
        assert line.startswith("Eigendecomp memory (numpy): "), line
        assert "JLINALG_NO_VENDOR_LAPACK" not in line, line
        assert "no vendor DSYEVD or DSYEVR" in line, line


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("available", "budget", "driver"),
    [
        (45.0, None, EigenDriver.DSYEVD_INPLACE),
        (44.0, None, EigenDriver.DSYEVR),
        (45.0, 65.0, EigenDriver.DSYEVR),
    ],
)
def test_driver_applies_ram_margin_to_unresident_peak(available, budget, driver):
    plan = plan_eigen_driver(
        50_000,
        available,
        has_dsyevd=True,
        has_dsyevr=True,
        forced_numpy=False,
        inplace_blocker=None,
        resident_gb=20.0,
        budget_gb=budget,
    )
    assert plan.driver is driver


@pytest.mark.tier0
def test_eigendecompose_does_not_double_count_resident_kinship(monkeypatch):
    """Resident K is credited, so live free RAM only needs required_gb - K.nbytes."""
    from jamma.core import memory
    from jamma.lmm.eigen import plan_eigen_driver_for_machine

    n = 200
    K = np.eye(n, dtype=np.float64)
    k_gb = K.nbytes / 1e9
    plan = plan_eigen_driver_for_machine(n, 64.0, budget_gb=None, inplace_blocker=None)
    incremental_gb = plan.required_gb - k_gb
    free_bytes = int((incremental_gb * 1.15) * 1e9)
    assert not memory.fits(plan.required_gb, free_bytes / 1e9)
    use_fake_psutil(
        monkeypatch, available=free_bytes, total=free_bytes * 2, rss=100, vms=200
    )

    evals, evecs = eigendecompose_kinship(
        K.copy(), check_memory=True, eigen_plan=plan, show_progress=False
    )
    assert evals.shape == (n,)
    assert evecs.shape == (n, n)


def test_runtime_plans_inplace_when_only_incremental_margin_fits(monkeypatch):
    from loguru import logger

    from jamma import jlinalg
    from jamma.core import memory

    n = 64
    k = np.eye(n)
    resident = k.nbytes / 1e9
    peak = _dsyevd_inplace_peak_gb(n)
    old_margin = memory.margin_gb(peak)
    incremental_margin = memory.margin_gb(peak - resident)
    use_fake_psutil(
        monkeypatch,
        available=(peak - resident + (old_margin + incremental_margin) / 2) * 1e9,
    )
    monkeypatch.setattr(jlinalg, "blas_has_dsyevd", True)
    monkeypatch.setattr(jlinalg, "blas_has_dsyevr", True)
    monkeypatch.delenv("JLINALG_NO_VENDOR_LAPACK", raising=False)
    messages = []
    handler = logger.add(messages.append, format="{message}")
    try:
        values, _ = eigendecompose_kinship(k, show_progress=False)
    finally:
        logger.remove(handler)
    assert any(
        line.startswith("Eigendecomp memory (DSYEVD-inplace)") for line in messages
    )
    np.testing.assert_allclose(values, 1.0)


def test_readonly_kinship_budget_includes_lapack_input_copy(monkeypatch):
    from jamma import jlinalg

    monkeypatch.setattr(jlinalg, "blas_has_dsyevd", False)
    monkeypatch.setattr(jlinalg, "blas_has_dsyevr", True)
    monkeypatch.delenv("JLINALG_NO_VENDOR_LAPACK", raising=False)
    k = np.eye(100)
    k.flags.writeable = False
    budget_gb = budget_needed_gb(dsyevr_peak_gb(100) + k.nbytes / 2e9)
    with pytest.raises(MemoryError, match="budget"):
        eigendecompose_kinship(k, mem_budget=budget_gb, show_progress=False)


def test_writable_memmap_is_not_counted_as_resident_ram(monkeypatch, tmp_path):
    from jamma.lmm.eigen import plan_eigen_driver_for_machine

    n = 200
    k = np.lib.format.open_memmap(tmp_path / "k.npy", mode="w+", shape=(n, n))
    k[:] = np.eye(n)
    k.flush()
    plan = plan_eigen_driver_for_machine(n, 64.0, budget_gb=None, inplace_blocker=None)
    free_gb = (plan.required_gb - k.nbytes / 1e9) * 1.15
    use_fake_psutil(monkeypatch, available=free_gb * 1e9)
    with pytest.raises(MemoryError, match="Insufficient memory"):
        eigendecompose_kinship(k, eigen_plan=plan, show_progress=False)


def test_broadcast_kinship_budget_counts_only_its_backing_storage():
    n = 32
    k = np.broadcast_to(np.array(1.0), (n, n))
    plan = EigenDriverPlan(EigenDriver.DSYEVD, _dsyevd_peak_gb(n), "copy input")
    budget_gb = budget_needed_gb(plan.required_gb + 8e-9)
    with pytest.warns(UserWarning, match="rank-deficient"):
        values, _ = eigendecompose_kinship(
            k, eigen_plan=plan, mem_budget=budget_gb, show_progress=False
        )
    assert values[-1] == pytest.approx(n)


@pytest.mark.parametrize(
    ("driver", "dtype"),
    [(EigenDriver.DSYEVD, "f8"), (EigenDriver.NUMPY, "f8"), (EigenDriver.NUMPY, "f4")],
)
def test_strided_kinship_owner_counts_toward_budget_but_is_resident(
    monkeypatch, driver, dtype
):
    n = 32
    owner = np.eye(2 * n, dtype=dtype)
    k = owner[::2, ::2]
    plan = EigenDriverPlan(driver, _dsyevd_peak_gb(n), "strided input")
    monkeypatch.setenv("JLINALG_NO_VENDOR_LAPACK", "1" if plan.no_vendor else "0")
    incremental = plan.required_gb
    if plan.no_vendor and dtype == "f8":
        incremental -= k.nbytes / 1e9
    enough_gb = budget_needed_gb(incremental + owner.nbytes / 1e9)
    use_fake_psutil(monkeypatch, available=incremental * 1.11e9)
    with pytest.raises(MemoryError, match="budget"):
        eigendecompose_kinship(
            k, eigen_plan=plan, mem_budget=enough_gb - 1e-9, show_progress=False
        )
    values, _ = eigendecompose_kinship(
        k, eigen_plan=plan, mem_budget=enough_gb + 1e-9, show_progress=False
    )
    np.testing.assert_allclose(values, 1.0)


@pytest.mark.parametrize(
    "buffer_kind",
    ["array", "array_slice", "bytearray", "frombuffer", "bytes", "stdlib_array"],
)
@pytest.mark.parametrize(
    ("driver", "dtype"),
    [(EigenDriver.DSYEVD, "f8"), (EigenDriver.NUMPY, "f8"), (EigenDriver.NUMPY, "f4")],
)
def test_buffer_owner_counts_toward_budget_but_is_resident(
    monkeypatch, buffer_kind, driver, dtype
):
    n = 4
    owner = np.eye(1000, dtype=dtype)
    if buffer_kind == "array":
        k = np.asarray(owner.data)[:n, :n]
    elif buffer_kind == "array_slice":
        k = np.asarray(owner[:n, :n].data)
    elif buffer_kind == "stdlib_array":
        buffer = array("d" if dtype == "f8" else "f")
        buffer.frombytes(owner.tobytes())
        k = np.asarray(memoryview(buffer)).reshape(owner.shape)[:n, :n]
    else:
        buffer = owner.tobytes()
        if buffer_kind in ("bytearray", "frombuffer"):
            buffer = bytearray(buffer)
        if buffer_kind == "frombuffer":
            k = np.frombuffer(buffer, dtype=dtype).reshape(owner.shape)[:n, :n]
        else:
            k = np.ndarray(owner.shape, dtype=dtype, buffer=buffer)[:n, :n]
    plan = EigenDriverPlan(driver, _dsyevd_peak_gb(n), "buffer input")
    monkeypatch.setenv("JLINALG_NO_VENDOR_LAPACK", "1" if plan.no_vendor else "0")
    incremental = plan.required_gb
    if plan.no_vendor and dtype == "f8":
        incremental -= k.nbytes / 1e9
    enough_gb = budget_needed_gb(incremental + owner.nbytes / 1e9)
    use_fake_psutil(monkeypatch, available=1e9)
    for budget in (0.001, enough_gb - 1e-9):
        with pytest.raises(MemoryError, match="budget"):
            eigendecompose_kinship(
                k, eigen_plan=plan, mem_budget=budget, show_progress=False
            )
    use_fake_psutil(monkeypatch, available=incremental * 1.11e9)
    values, _ = eigendecompose_kinship(
        k, eigen_plan=plan, mem_budget=enough_gb + 1e-9, show_progress=False
    )
    np.testing.assert_allclose(values, 1.0)


@pytest.mark.parametrize("through_memoryview", [False, True])
def test_mapped_buffer_counts_accessed_span_without_resident_credit(
    monkeypatch, tmp_path, through_memoryview
):
    n = 4
    owner = np.memmap(
        tmp_path / "kinship.raw", dtype="f8", mode="w+", shape=(1000, 1000)
    )
    owner[:n, :n] = np.eye(n)
    owner.flush()
    k = np.asarray(owner.data)[:n, :n] if through_memoryview else owner[:n, :n]
    plan = EigenDriverPlan(EigenDriver.NUMPY, _dsyevd_peak_gb(n), "mapped input")
    monkeypatch.setenv("JLINALG_NO_VENDOR_LAPACK", "1")
    low, high = np.lib.array_utils.byte_bounds(k)
    peak = plan.required_gb + (high - low - k.nbytes) / 1e9
    use_fake_psutil(monkeypatch, available=plan.required_gb * 1.11e9)
    with pytest.raises(MemoryError, match="Insufficient memory"):
        eigendecompose_kinship(k, eigen_plan=plan, show_progress=False)
    use_fake_psutil(monkeypatch, available=peak * 1.11e9)
    enough_gb = budget_needed_gb(peak)
    values, _ = eigendecompose_kinship(
        k, eigen_plan=plan, mem_budget=enough_gb + 1e-9, show_progress=False
    )
    np.testing.assert_allclose(values, 1.0)


@pytest.mark.skipif(
    np.lib.NumpyVersion(np.__version__) < "2.5.0",
    reason="NumPy before 2.5 allocates the eigh workspace outside tracemalloc",
)
@pytest.mark.parametrize("route", ["forced", "no_vendor"])
def test_numpy_solver_is_refused_a_budget_below_what_it_holds(monkeypatch, route):
    """``np.linalg.eigh`` copies its input, so it holds a matrix DSYEVD does not."""
    if route == "forced":
        monkeypatch.setenv("JLINALG_NO_VENDOR_LAPACK", "1")
    else:
        monkeypatch.delenv("JLINALG_NO_VENDOR_LAPACK", raising=False)
        use_fake_jlinalg(monkeypatch, FakeJlinalg(blas_has_dsyevd=0))
    use_fake_psutil(monkeypatch, available=64e9)
    n = 1000
    half_matrix = n * n * 8 / 2
    tracemalloc.start()
    try:
        eigendecompose_kinship(np.eye(n), show_progress=False)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    too_little = budget_needed_gb((peak - half_matrix) / 1e9)
    enough = budget_needed_gb((peak + half_matrix) / 1e9)
    with pytest.raises(MemoryError, match="budget"):
        eigendecompose_kinship(np.eye(n), mem_budget=too_little, show_progress=False)
    eigendecompose_kinship(np.eye(n), mem_budget=enough, show_progress=False)
