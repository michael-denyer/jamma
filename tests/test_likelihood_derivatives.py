"""Tests for REML second/third derivatives wrt lambda (the LogRL_dev2 family).

Covers ``calc_ppab`` (P''), ``calc_pppab`` (P'''), and
``reml_log_likelihood_dev2`` against GEMMA's exact algorithm. These are
the mathematical core for computing ``se(pve)`` via the delta method.

GEMMA function names use the suffix ``_dev2`` for the second derivative
of the log restricted likelihood; this file's symbols inherit that
naming, but the file itself is named for the *behavior* (derivatives)
rather than the GEMMA jargon.

GEMMA reference (mouse_hs1940_all.log.txt, intercept-only, n_cvt=1):
- 1410 of 1940 individuals analyzed, pve = 0.609672, se(pve) = 0.0327788

That log is the run whose kinship matrix is the one this file loads.
fixtures/lmm/mouse_hs1940.log.txt is a different run against a different
kinship matrix and reports se(pve) = 0.032753. The two are not
interchangeable.
"""

import mpmath
import numpy as np
import pytest

from jamma.genotype.dataset import GenotypeDataset
from jamma.io import read_fam_phenotypes
from jamma.kinship.io import read_kinship_matrix
from jamma.lmm.eigen import eigendecompose_kinship
from jamma.lmm.likelihood import (
    _golden_section_minimize,
    compute_null_model_lambda,
    compute_null_model_mle,
    mle_log_likelihood,
    reml_log_likelihood,
)
from jamma.lmm.pab import calc_pab, compute_Uab
from jamma.lmm.prepare_common import compute_and_log_pve, compute_valid_mask
from jamma.lmm.reml_score import null_likelihood_derivatives, refine_null_optimum
from tests.fixture_paths import MOUSE, SYNTHETIC
from tests.reference.likelihood import (
    calc_ppab,
    calc_pppab,
    reml_log_likelihood_dev2,
)
from tests.support import require_fixture

pytestmark = pytest.mark.tier1

GEMMA_SE_PVE = 0.0327788
GEMMA_N_ANALYZED = 1410


@pytest.fixture
def synthetic_null_model():
    """Load synthetic test data and compute null model quantities."""
    require_fixture(
        SYNTHETIC.bed,
        SYNTHETIC.fam,
        SYNTHETIC.kinship,
    )

    n_samples = GenotypeDataset.open_plink(SYNTHETIC.bfile).n_samples
    kinship = read_kinship_matrix(SYNTHETIC.kinship, n_samples=n_samples)
    phenotypes = read_fam_phenotypes(SYNTHETIC.fam)
    eigenvalues, U = eigendecompose_kinship(kinship)

    W = np.ones((n_samples, 1))
    UtW = U.T @ W
    Uty = U.T @ phenotypes
    n_cvt = 1

    lambda_remle, _logl = compute_null_model_lambda(eigenvalues, UtW, Uty, n_cvt)
    Uab = compute_Uab(UtW, Uty, Utx=None)

    return {
        "eigenvalues": eigenvalues,
        "UtW": UtW,
        "Uty": Uty,
        "Uab": Uab,
        "n_cvt": n_cvt,
        "lambda_remle": lambda_remle,
    }


@pytest.fixture
def mouse_null_model():
    """Load mouse_hs1940 data and compute null model quantities."""
    require_fixture(
        MOUSE.bed,
        MOUSE.fam,
        MOUSE.kinship,
    )

    n_samples = GenotypeDataset.open_plink(MOUSE.bfile).n_samples
    kinship = read_kinship_matrix(MOUSE.kinship, n_samples=n_samples)
    phenotypes = read_fam_phenotypes(MOUSE.fam)

    valid_mask = compute_valid_mask(phenotypes, None)
    n_samples = int(valid_mask.sum())
    assert n_samples == GEMMA_N_ANALYZED, (
        f"filtered to {n_samples} samples, GEMMA analyzed {GEMMA_N_ANALYZED}"
    )
    kinship = kinship[np.ix_(valid_mask, valid_mask)]
    phenotypes = phenotypes[valid_mask]

    eigenvalues, U = eigendecompose_kinship(kinship)

    W = np.ones((n_samples, 1))
    UtW = U.T @ W
    Uty = U.T @ phenotypes
    n_cvt = 1

    lambda_remle, _logl = compute_null_model_lambda(eigenvalues, UtW, Uty, n_cvt)
    Uab = compute_Uab(UtW, Uty, Utx=None)

    return {
        "eigenvalues": eigenvalues,
        "UtW": UtW,
        "Uty": Uty,
        "Uab": Uab,
        "n_cvt": n_cvt,
        "lambda_remle": lambda_remle,
        "n_samples": n_samples,
    }


class TestCalcPPab:
    """Tests for calc_ppab (second-order projected Pab)."""

    def test_row0_equals_hihieval_dot_uab(self, synthetic_null_model):
        """Row 0 of PPab is HiHi_eval @ Uab (base case, no recursion)."""
        data = synthetic_null_model
        eigenvalues = data["eigenvalues"]
        Uab = data["Uab"]
        n_cvt = data["n_cvt"]
        lam = data["lambda_remle"]

        Hi_eval = 1.0 / (lam * eigenvalues + 1.0)
        HiHi_eval = Hi_eval * Hi_eval

        Pab = calc_pab(n_cvt, Hi_eval, Uab)
        PPab = calc_ppab(n_cvt, HiHi_eval, Uab, Pab)

        expected_row0 = HiHi_eval @ Uab
        np.testing.assert_allclose(PPab[0, :], expected_row0, rtol=1e-12)

    def test_shape_ncvt1(self, synthetic_null_model):
        """For n_cvt=1: PPab shape is (3, 6)."""
        data = synthetic_null_model
        eigenvalues = data["eigenvalues"]
        Uab = data["Uab"]
        lam = data["lambda_remle"]

        Hi_eval = 1.0 / (lam * eigenvalues + 1.0)
        HiHi_eval = Hi_eval * Hi_eval

        Pab = calc_pab(1, Hi_eval, Uab)
        PPab = calc_ppab(1, HiHi_eval, Uab, Pab)

        assert PPab.shape == (3, 6)

    def test_shape_ncvt2(self):
        """For n_cvt=2: PPab shape is (4, 10)."""
        n = 50
        n_cvt = 2
        rng = np.random.default_rng(42)
        eigenvalues = rng.uniform(0.1, 2.0, size=n)
        lam = 1.5

        Hi_eval = 1.0 / (lam * eigenvalues + 1.0)
        HiHi_eval = Hi_eval * Hi_eval

        UtW = rng.standard_normal((n, 2))
        Uty = rng.standard_normal(n)
        Uab = compute_Uab(UtW, Uty, Utx=None)

        Pab = calc_pab(n_cvt, Hi_eval, Uab)
        PPab = calc_ppab(n_cvt, HiHi_eval, Uab, Pab)

        assert PPab.shape == (4, 10)

    def test_degenerate_psww_zero(self):
        """When Pab[p-1, ww] == 0, recursion uses ps2_ab unchanged."""
        n = 10
        n_cvt = 1
        UtW = np.zeros((n, 1))
        Uty = np.ones(n)
        Uab = compute_Uab(UtW, Uty, Utx=None)

        eigenvalues = np.ones(n)
        lam = 1.0
        Hi_eval = 1.0 / (lam * eigenvalues + 1.0)
        HiHi_eval = Hi_eval * Hi_eval

        Pab = calc_pab(n_cvt, Hi_eval, Uab)
        PPab = calc_ppab(n_cvt, HiHi_eval, Uab, Pab)

        assert PPab.shape == (3, 6)
        assert np.all(np.isfinite(PPab))


class TestCalcPPPab:
    """Tests for calc_pppab (third-order projected Pab)."""

    def test_row0_equals_hihihieval_dot_uab(self, synthetic_null_model):
        """Row 0 of PPPab is HiHiHi_eval @ Uab (base case)."""
        data = synthetic_null_model
        eigenvalues = data["eigenvalues"]
        Uab = data["Uab"]
        n_cvt = data["n_cvt"]
        lam = data["lambda_remle"]

        Hi_eval = 1.0 / (lam * eigenvalues + 1.0)
        HiHi_eval = Hi_eval * Hi_eval
        HiHiHi_eval = HiHi_eval * Hi_eval

        Pab = calc_pab(n_cvt, Hi_eval, Uab)
        PPab = calc_ppab(n_cvt, HiHi_eval, Uab, Pab)
        PPPab = calc_pppab(n_cvt, HiHiHi_eval, Uab, Pab, PPab)

        expected_row0 = HiHiHi_eval @ Uab
        np.testing.assert_allclose(PPPab[0, :], expected_row0, rtol=1e-12)

    def test_shape_ncvt1(self, synthetic_null_model):
        """For n_cvt=1: PPPab shape is (3, 6)."""
        data = synthetic_null_model
        eigenvalues = data["eigenvalues"]
        Uab = data["Uab"]
        lam = data["lambda_remle"]

        Hi_eval = 1.0 / (lam * eigenvalues + 1.0)
        HiHi_eval = Hi_eval * Hi_eval
        HiHiHi_eval = HiHi_eval * Hi_eval

        Pab = calc_pab(1, Hi_eval, Uab)
        PPab = calc_ppab(1, HiHi_eval, Uab, Pab)
        PPPab = calc_pppab(1, HiHiHi_eval, Uab, Pab, PPab)

        assert PPPab.shape == (3, 6)

    def test_accepts_pab_and_ppab(self, synthetic_null_model):
        """calc_pppab requires both Pab and PPab as inputs (dependency chain)."""
        data = synthetic_null_model
        eigenvalues = data["eigenvalues"]
        Uab = data["Uab"]
        n_cvt = data["n_cvt"]
        lam = data["lambda_remle"]

        Hi_eval = 1.0 / (lam * eigenvalues + 1.0)
        HiHi_eval = Hi_eval * Hi_eval
        HiHiHi_eval = HiHi_eval * Hi_eval

        Pab = calc_pab(n_cvt, Hi_eval, Uab)
        PPab = calc_ppab(n_cvt, HiHi_eval, Uab, Pab)
        PPPab = calc_pppab(n_cvt, HiHiHi_eval, Uab, Pab, PPab)

        assert PPPab is not None
        assert np.all(np.isfinite(PPPab))


class TestRemlLogLikelihoodDev2:
    """Tests for reml_log_likelihood_dev2 (REML second derivative)."""

    def test_returns_negative_at_optimum(self, synthetic_null_model):
        """Second derivative at REML optimum should be negative (maximum)."""
        data = synthetic_null_model
        dev2 = reml_log_likelihood_dev2(
            data["lambda_remle"], data["eigenvalues"], data["Uab"], data["n_cvt"]
        )
        assert dev2 < 0, f"Expected negative dev2 at REML optimum, got {dev2}"

    def test_se_pve_matches_gemma_mouse(self, mouse_null_model):
        """se(pve) derived from dev2 matches GEMMA's 0.0327788 within rtol=5e-4.

        The observed agreement is ~8.5e-5, consistent with the golden-section
        versus Brent lambda difference the delta method carries through. The
        tolerance is set tight enough to reject the se(pve) reported by the
        other, non-matching mouse_hs1940 log, which sits ~7.0e-4 away.
        """
        data = mouse_null_model
        lam = data["lambda_remle"]
        eigenvalues = data["eigenvalues"]
        n = data["n_samples"]

        dev2 = reml_log_likelihood_dev2(lam, eigenvalues, data["Uab"], data["n_cvt"])

        assert dev2 < 0, f"Expected negative dev2, got {dev2}"

        se_lambda = np.sqrt(-1.0 / dev2)
        trace_G = np.sum(eigenvalues) / n
        pve_se = trace_G / (trace_G * lam + 1.0) ** 2 * se_lambda

        np.testing.assert_allclose(
            pve_se,
            GEMMA_SE_PVE,
            rtol=5e-4,
            err_msg=f"se(pve)={pve_se:.7f} vs GEMMA={GEMMA_SE_PVE}",
        )

    @pytest.mark.parametrize("n_cvt", [1, 2, 3, 4])
    def test_matches_production_dev2(self, n_cvt):
        """GEMMA's LogRL_dev2 form and the production derivative agree."""
        n = 200
        rng = np.random.default_rng(42)
        eigenvalues = np.sort(rng.exponential(1.0, n))[::-1]
        UtW = rng.standard_normal((n, n_cvt))
        Uty = np.sqrt(eigenvalues) * rng.standard_normal(n) + rng.standard_normal(n)

        lam, _ = compute_null_model_lambda(eigenvalues, UtW, Uty, n_cvt)
        Uab = compute_Uab(UtW, Uty, Utx=None)

        np.testing.assert_allclose(
            reml_log_likelihood_dev2(lam, eigenvalues, Uab, n_cvt),
            null_likelihood_derivatives(lam, eigenvalues, Uab, n_cvt, reml=True)[1],
            rtol=1e-4,
        )

    def test_analytical_dev2_ncvt2_is_finite(self):
        """dev2 at a mid-range lambda is finite for n_cvt=2."""
        n = 100
        n_cvt = 2
        rng = np.random.default_rng(99)
        eigenvalues = rng.uniform(0.5, 3.0, size=n)
        UtW = rng.standard_normal((n, n_cvt))
        Uty = rng.standard_normal(n)
        Uab = compute_Uab(UtW, Uty, Utx=None)

        dev2 = reml_log_likelihood_dev2(0.5, eigenvalues, Uab, n_cvt)

        assert np.isfinite(dev2), f"Expected finite dev2, got {dev2}"

    def test_analytical_dev2_ncvt2_lambda_near_bounds(self):
        """n_cvt=2 with lambda near lower bound (1e-5) produces finite result."""
        n = 100
        n_cvt = 2
        rng = np.random.default_rng(77)
        eigenvalues = rng.uniform(0.5, 3.0, size=n)
        UtW = rng.standard_normal((n, n_cvt))
        Uty = rng.standard_normal(n)
        Uab = compute_Uab(UtW, Uty, Utx=None)

        dev2 = reml_log_likelihood_dev2(1e-5, eigenvalues, Uab, n_cvt)
        assert np.isfinite(dev2), f"dev2 should be finite at lambda=1e-5, got {dev2}"

    def test_dev2_negative_for_synthetic(self, synthetic_null_model):
        """dev2 negative for synthetic data too (confirming general behavior)."""
        data = synthetic_null_model
        dev2 = reml_log_likelihood_dev2(
            data["lambda_remle"], data["eigenvalues"], data["Uab"], data["n_cvt"]
        )
        assert dev2 < 0
        se_lambda = np.sqrt(-1.0 / dev2)
        assert se_lambda > 0
        assert np.isfinite(se_lambda)

    def test_dev2_matches_finite_differences(self, synthetic_null_model):
        """Analytical dev2 matches numerical second derivative of log-likelihood."""
        data = synthetic_null_model
        lam = data["lambda_remle"]
        eigenvalues = data["eigenvalues"]
        Uab = data["Uab"]
        n_cvt = data["n_cvt"]

        dev2_analytical = reml_log_likelihood_dev2(lam, eigenvalues, Uab, n_cvt)

        h = lam * 1e-3
        f_plus = reml_log_likelihood(lam + h, eigenvalues, Uab, n_cvt)
        f_center = reml_log_likelihood(lam, eigenvalues, Uab, n_cvt)
        f_minus = reml_log_likelihood(lam - h, eigenvalues, Uab, n_cvt)
        dev2_numerical = (f_plus - 2.0 * f_center + f_minus) / (h * h)

        np.testing.assert_allclose(
            dev2_analytical,
            dev2_numerical,
            rtol=1e-4,
            err_msg=(
                f"Analytical dev2={dev2_analytical:.8e} vs "
                f"numerical={dev2_numerical:.8e}"
            ),
        )

    def test_dev2_matches_finite_differences_mouse(self, mouse_null_model):
        """Finite-difference validation on mouse_hs1940 real data."""
        data = mouse_null_model
        lam = data["lambda_remle"]
        eigenvalues = data["eigenvalues"]
        Uab = data["Uab"]
        n_cvt = data["n_cvt"]

        dev2_analytical = reml_log_likelihood_dev2(lam, eigenvalues, Uab, n_cvt)

        h = lam * 1e-3
        f_plus = reml_log_likelihood(lam + h, eigenvalues, Uab, n_cvt)
        f_center = reml_log_likelihood(lam, eigenvalues, Uab, n_cvt)
        f_minus = reml_log_likelihood(lam - h, eigenvalues, Uab, n_cvt)
        dev2_numerical = (f_plus - 2.0 * f_center + f_minus) / (h * h)

        assert np.isfinite(dev2_analytical), f"analytical dev2={dev2_analytical}"
        assert np.isfinite(dev2_numerical), f"numerical dev2={dev2_numerical}"

        np.testing.assert_allclose(
            dev2_analytical,
            dev2_numerical,
            rtol=1e-4,
            err_msg=(
                f"Analytical dev2={dev2_analytical:.8e} vs "
                f"numerical={dev2_numerical:.8e}"
            ),
        )

    def test_dev2_nan_for_degenerate_pyy(self):
        """dev2 returns NaN when P_yy is degenerate (phenotype = covariates)."""
        n = 50
        n_cvt = 1
        rng = np.random.default_rng(77)
        eigenvalues = rng.uniform(0.1, 2.0, size=n)
        lam = 1.0

        UtW = rng.standard_normal((n, 1))
        Uty = UtW[:, 0] * 3.0
        Uab = compute_Uab(UtW, Uty, Utx=None)

        dev2 = reml_log_likelihood_dev2(lam, eigenvalues, Uab, n_cvt)
        assert np.isnan(dev2), f"Expected NaN for degenerate P_yy, got {dev2}"

    def test_dev2_nan_for_nonpositive_lambda(self):
        """dev2 returns NaN for lambda <= 0."""
        n = 50
        n_cvt = 1
        rng = np.random.default_rng(42)
        eigenvalues = rng.uniform(0.1, 2.0, size=n)
        UtW = rng.standard_normal((n, 1))
        Uty = rng.standard_normal(n)
        Uab = compute_Uab(UtW, Uty, Utx=None)

        assert np.isnan(reml_log_likelihood_dev2(0.0, eigenvalues, Uab, n_cvt))
        assert np.isnan(reml_log_likelihood_dev2(-1.0, eigenvalues, Uab, n_cvt))

    def test_dev2_finite_at_lambda_boundary(self, synthetic_null_model):
        """dev2 is finite at lambda=1e-5 (optimizer lower bound)."""
        data = synthetic_null_model
        eigenvalues = data["eigenvalues"]
        Uab = data["Uab"]
        n_cvt = data["n_cvt"]

        dev2 = reml_log_likelihood_dev2(1e-5, eigenvalues, Uab, n_cvt)
        assert np.isfinite(dev2), f"dev2 should be finite at lambda=1e-5, got {dev2}"

        if dev2 < 0:
            se_lambda = np.sqrt(-1.0 / dev2)
            assert np.isfinite(se_lambda)


class TestComputeAndLogPveMultiCvt:
    """Tests that compute_and_log_pve produces correct pve_se for n_cvt > 1."""

    @pytest.mark.parametrize("n_cvt", [2, 3, 4])
    def test_pve_se_finite_for_multi_cvt(self, n_cvt):
        """pve_se is finite and positive for multi-covariate models."""
        n = 200
        rng = np.random.default_rng(200)
        eigenvalues = rng.uniform(0.5, 3.0, size=n)
        UtW = rng.standard_normal((n, n_cvt))
        Uty = np.sqrt(eigenvalues) * rng.standard_normal(n) + rng.standard_normal(n)

        pve, pve_se = compute_and_log_pve(eigenvalues, UtW, Uty, n_cvt)

        assert 0 < pve < 1, f"pve={pve} out of range"
        if pve_se is not None:
            assert pve_se > 0, f"pve_se={pve_se} should be positive"
            assert np.isfinite(pve_se), f"pve_se={pve_se} should be finite"

    @pytest.mark.parametrize("n_cvt", [1, 2, 4])
    def test_pve_se_matches_direct_finite_diff(self, n_cvt):
        """compute_and_log_pve pve_se matches manual finite-difference computation."""
        n = 200
        rng = np.random.default_rng(200)
        eigenvalues = rng.uniform(0.5, 3.0, size=n)
        UtW = rng.standard_normal((n, n_cvt))
        Uty = np.sqrt(eigenvalues) * rng.standard_normal(n) + rng.standard_normal(n)

        _, pve_se = compute_and_log_pve(eigenvalues, UtW, Uty, n_cvt)

        lam, _ = compute_null_model_lambda(eigenvalues, UtW, Uty, n_cvt)
        Uab = compute_Uab(UtW, Uty, Utx=None)
        h = lam * 1e-3
        fp = reml_log_likelihood(lam + h, eigenvalues, Uab, n_cvt)
        fc = reml_log_likelihood(lam, eigenvalues, Uab, n_cvt)
        fm = reml_log_likelihood(lam - h, eigenvalues, Uab, n_cvt)
        dev2_check = (fp - 2.0 * fc + fm) / (h * h)

        if dev2_check < 0 and pve_se is not None:
            se_lam = np.sqrt(-1.0 / dev2_check)
            trace_G = np.sum(eigenvalues) / n
            denom = trace_G * lam + 1.0
            pve_se_check = trace_G / (denom * denom) * se_lam

            np.testing.assert_allclose(pve_se, pve_se_check, rtol=1e-2)


def _null_log_likelihood_in_mpmath(eigenvalues, UtW, Uty, *, reml):
    """Null log-likelihood as a function of lambda, up to a constant.

    Written from the GLS form in the eigenbasis, with no Pab recursion and no
    JAMMA code. Call it, and the function it returns, inside one ``workdps``.
    """
    values = [mpmath.mpf(float(v)) for v in eigenvalues]
    W = mpmath.matrix(UtW.tolist())
    y = mpmath.matrix(Uty.tolist())
    df = W.rows - W.cols if reml else W.rows

    def log_likelihood(ratio):
        Hi = mpmath.diag([1 / (1 + ratio * v) for v in values])
        information = W.T * Hi * W
        moment = W.T * Hi * y
        explained = moment.T * mpmath.lu_solve(information, moment)
        rss = (y.T * Hi * y)[0] - explained[0]
        logdet = mpmath.fsum(mpmath.log(1 + ratio * v) for v in values)
        if reml:
            logdet += mpmath.log(mpmath.det(information))
        return -(logdet + df * mpmath.log(rss)) / 2

    return log_likelihood


def _reml_curvature_at_60_digits(lam, eigenvalues, UtW, Uty):
    """Second derivative in lambda of the null REML log-likelihood."""
    with mpmath.workdps(60):
        log_likelihood = _null_log_likelihood_in_mpmath(
            eigenvalues, UtW, Uty, reml=True
        )
        return float(mpmath.diff(log_likelihood, mpmath.mpf(float(lam)), 2))


def _null_lambda_root_at_40_digits(eigenvalues, UtW, Uty, *, reml):
    """The lambda in [0.01, 100] where the null score changes sign."""
    with mpmath.workdps(40):
        log_likelihood = _null_log_likelihood_in_mpmath(
            eigenvalues, UtW, Uty, reml=reml
        )

        def score(log_lambda):
            return mpmath.diff(lambda x: log_likelihood(mpmath.exp(x)), log_lambda)

        bracket = (mpmath.log("0.01"), mpmath.log(100))
        root = mpmath.findroot(score, bracket, solver="anderson", tol=1e-50)
        return float(mpmath.exp(root))


def _null_study(seed, phenotype_scale, n_cvt, n=60):
    rng = np.random.default_rng(seed)
    eigenvalues = np.sort(rng.uniform(0.0, 2.0, n))
    UtW = rng.standard_normal((n, n_cvt))
    Uty = phenotype_scale(eigenvalues) * rng.standard_normal(n)
    return eigenvalues, UtW, Uty


def _kinship_aligned(eigenvalues):
    return np.sqrt(1 + 1.5 * eigenvalues)


def _kinship_opposed(strength):
    return lambda eigenvalues: 1 / np.sqrt(1 + strength * eigenvalues)


PVE_SE_STUDIES = {
    "interior": (3, _kinship_aligned, 2),
    "interior-intercept-only": (3, _kinship_aligned, 1),
    "interior-four-covariates": (2, _kinship_aligned, 4),
    "lower-bound-peak": (1, _kinship_aligned, 2),
    "lower-bound-convex": (1, _kinship_opposed(3.0), 2),
    "lower-bound-concave": (3, _kinship_opposed(0.3), 2),
}


class TestPveStandardError:
    """se(pve) is the delta method on the REML curvature at the null lambda."""

    def test_small_resolved_curvature_survives_a_change_of_units(self):
        eigenvalues, UtW, Uty = _null_study(17, _kinship_aligned, 1, n=12)
        eigenvalues *= 1e-10
        lam = 0.5
        expected = _reml_curvature_at_60_digits(lam, eigenvalues, UtW, Uty)
        _, actual = null_likelihood_derivatives(
            lam, eigenvalues, compute_Uab(UtW, Uty), 1, reml=True
        )
        assert 0 < abs(expected) < np.finfo(float).eps
        assert actual == pytest.approx(expected, rel=1e-9, abs=0.0)

    def test_curvature_is_undefined_where_the_likelihood_is(self):
        """A non-positive Iab diagonal leaves no REML likelihood to differentiate."""
        eigenvalues = np.array([0.0, 0.0, 100.0])
        Uab = np.zeros((3, 6))
        Uab[:, 0] = [1.0, 1.0, -3.0]
        Uab[:, 5] = 1.0

        assert np.isnan(reml_log_likelihood(1.0, eigenvalues, Uab, 1))
        assert np.isnan(
            null_likelihood_derivatives(1.0, eigenvalues, Uab, 1, reml=True)
        ).all()

    @pytest.mark.parametrize("study", PVE_SE_STUDIES)
    def test_matches_the_curvature_computed_at_60_digits(self, study):
        eigenvalues, UtW, Uty = _null_study(*PVE_SE_STUDIES[study])
        n_cvt = UtW.shape[1]
        lam, _ = compute_null_model_lambda(eigenvalues, UtW, Uty, n_cvt)
        curvature = _reml_curvature_at_60_digits(lam, eigenvalues, UtW, Uty)
        trace_G = np.sum(eigenvalues) / len(eigenvalues)

        _, pve_se = compute_and_log_pve(eigenvalues, UtW, Uty, n_cvt)

        if curvature >= 0:
            assert pve_se is None
        else:
            expected = trace_G / (trace_G * lam + 1) ** 2 * np.sqrt(-1 / curvature)
            assert pve_se == pytest.approx(expected, rel=1e-9)

    @pytest.mark.parametrize("study", PVE_SE_STUDIES)
    def test_one_ulp_of_input_noise_does_not_move_it(self, study):
        """Two BLAS runs on one input can differ in the last bit of any value."""
        eigenvalues, UtW, Uty = _null_study(*PVE_SE_STUDIES[study])
        n_cvt = UtW.shape[1]
        _, expected = compute_and_log_pve(eigenvalues, UtW, Uty, n_cvt)
        rng = np.random.default_rng(0)

        def nudge(values):
            toward = np.where(rng.random(values.shape) < 0.5, -np.inf, np.inf)
            return np.nextafter(values, toward)

        for _ in range(20):
            _, actual = compute_and_log_pve(nudge(eigenvalues), UtW, nudge(Uty), n_cvt)
            if expected is None:
                assert actual is None
            else:
                assert actual == pytest.approx(expected, rel=1e-11)


NULL_FITS = {
    "reml": (compute_null_model_lambda, reml_log_likelihood),
    "mle": (compute_null_model_mle, mle_log_likelihood),
}


class TestNullLambda:
    """The null lambda is the root of the null score, not a search midpoint."""

    @pytest.mark.parametrize("n_cvt", [1, 2, 4])
    @pytest.mark.parametrize("kind", NULL_FITS)
    def test_is_the_root_of_an_independent_score(self, kind, n_cvt):
        fit, log_likelihood = NULL_FITS[kind]
        eigenvalues, UtW, Uty = _null_study(3, _kinship_aligned, n_cvt)
        root = _null_lambda_root_at_40_digits(
            eigenvalues, UtW, Uty, reml=kind == "reml"
        )

        lam, logl = fit(eigenvalues, UtW, Uty, n_cvt)

        assert lam == pytest.approx(root, rel=1e-9, abs=0.0)
        assert logl == log_likelihood(lam, eigenvalues, compute_Uab(UtW, Uty), n_cvt)

    @pytest.mark.parametrize("study", ["lower-bound-peak", "lower-bound-concave"])
    @pytest.mark.parametrize("kind", NULL_FITS)
    def test_a_fit_at_the_lower_bound_keeps_the_search_result(self, kind, study):
        fit, log_likelihood = NULL_FITS[kind]
        eigenvalues, UtW, Uty = _null_study(*PVE_SE_STUDIES[study])
        n_cvt = UtW.shape[1]
        Uab = compute_Uab(UtW, Uty)

        searched = _golden_section_minimize(
            lambda lam: -log_likelihood(lam, eigenvalues, Uab, n_cvt)
        )

        assert searched[0] == pytest.approx(1e-5, rel=1e-4)
        assert fit(eigenvalues, UtW, Uty, n_cvt) == searched

    @pytest.mark.parametrize("bound", ["l_min", "l_max"])
    @pytest.mark.parametrize("kind", NULL_FITS)
    def test_a_fit_at_a_bound_beside_the_root_is_not_refined(self, kind, bound):
        fit, log_likelihood = NULL_FITS[kind]
        eigenvalues, UtW, Uty = _null_study(3, _kinship_aligned, 2)
        root = _null_lambda_root_at_40_digits(
            eigenvalues, UtW, Uty, reml=kind == "reml"
        )
        limit = {bound: root * (1 - 1e-6 if bound == "l_min" else 1 + 1e-6)}
        Uab = compute_Uab(UtW, Uty)

        searched = _golden_section_minimize(
            lambda lam: -log_likelihood(lam, eigenvalues, Uab, 2), **limit
        )

        assert abs(searched[0] / root - 1) > 1e-6
        assert fit(eigenvalues, UtW, Uty, 2, **limit) == searched

    @pytest.mark.parametrize(
        ("start", "bracket"),
        [
            pytest.param(0.0, (-0.1, 0.5), id="leaves-the-coarse-bracket"),
            pytest.param(-0.9, (-6.0, 6.0), id="overshoots-to-a-larger-score"),
            pytest.param(4.0, (-12.0, 12.0), id="starts-where-the-peak-is-convex"),
        ],
    )
    @pytest.mark.parametrize("kind", NULL_FITS)
    def test_an_unsafe_step_is_refused(self, kind, start, bracket):
        eigenvalues, UtW, Uty = _null_study(3, _kinship_aligned, 2)

        refined = refine_null_optimum(
            start, *bracket, eigenvalues, compute_Uab(UtW, Uty), 2, reml=kind == "reml"
        )

        assert refined == start
