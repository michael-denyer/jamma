"""Unit tests for Score test implementation.

Tests verify:
1. compute_null_model_lambda produces valid lambda
2. calc_score_test follows GEMMA formula (P_xx, P_xy, P_yy at correct level)
3. Score p-values are in valid range [0, 1]
4. Score test uses null model lambda (not per-SNP optimization)
"""

import numpy as np
import pytest

from jamma.lmm.eigen import eigendecompose_kinship
from jamma.lmm.likelihood import compute_null_model_lambda
from jamma.lmm.pab import calc_pab, compute_Uab, get_ab_index
from tests.reference.stats import calc_score_test, f_sf

pytestmark = pytest.mark.tier0


def _create_test_data(n_samples: int = 100, n_cvt: int = 1, seed: int = 42):
    """Create synthetic test data for LMM tests.

    Returns:
        Dictionary with eigenvalues, eigenvectors, UtW, Uty, Utx, W, y, x
    """
    rng = np.random.default_rng(seed)

    X = rng.standard_normal((n_samples, 200))
    K = X @ X.T / X.shape[1]

    eigenvalues, U = eigendecompose_kinship(K)

    y = rng.standard_normal(n_samples)
    W = np.ones((n_samples, n_cvt))
    x = rng.standard_normal(n_samples)

    Uty = U.T @ y
    UtW = U.T @ W
    Utx = U.T @ x

    return {
        "eigenvalues": eigenvalues,
        "eigenvectors": U,
        "UtW": UtW,
        "Uty": Uty,
        "Utx": Utx,
        "W": W,
        "y": y,
        "x": x,
        "n_samples": n_samples,
        "n_cvt": n_cvt,
    }


class TestNullModelLambda:
    """Tests for null model lambda computation."""

    def test_null_model_lambda_valid_range(self):
        """Null model lambda should be in valid range [l_min, l_max]."""
        data = _create_test_data(n_samples=100, n_cvt=1, seed=42)

        lambda_null, logl_null = compute_null_model_lambda(
            data["eigenvalues"],
            data["UtW"],
            data["Uty"],
            data["n_cvt"],
            l_min=1e-5,
            l_max=1e5,
        )

        assert lambda_null >= 1e-5, f"Lambda {lambda_null} below l_min"
        assert lambda_null <= 1e5, f"Lambda {lambda_null} above l_max"
        assert np.isfinite(lambda_null), "Lambda should be finite"
        assert np.isfinite(logl_null), "Log-likelihood should be finite"

    def test_null_model_lambda_no_genotype(self):
        """Null model uses Uab without genotype (Utx=None)."""
        data = _create_test_data(n_samples=80, n_cvt=1, seed=123)

        Uab_no_geno = compute_Uab(data["UtW"], data["Uty"], Utx=None)

        n_cvt = data["n_cvt"]
        idx_wx = get_ab_index(1, 2, n_cvt)
        idx_xx = get_ab_index(2, 2, n_cvt)
        idx_xy = get_ab_index(2, 3, n_cvt)

        assert np.allclose(Uab_no_geno[:, idx_wx], 0.0), (
            "WX column should be zero without genotype"
        )
        assert np.allclose(Uab_no_geno[:, idx_xx], 0.0), (
            "XX column should be zero without genotype"
        )
        assert np.allclose(Uab_no_geno[:, idx_xy], 0.0), (
            "XY column should be zero without genotype"
        )

        idx_ww = get_ab_index(1, 1, n_cvt)
        idx_wy = get_ab_index(1, 3, n_cvt)
        idx_yy = get_ab_index(3, 3, n_cvt)

        assert not np.allclose(Uab_no_geno[:, idx_ww], 0.0), (
            "WW column should be non-zero"
        )
        assert not np.allclose(Uab_no_geno[:, idx_wy], 0.0), (
            "WY column should be non-zero"
        )
        assert not np.allclose(Uab_no_geno[:, idx_yy], 0.0), (
            "YY column should be non-zero"
        )

    def test_null_model_lambda_reproducible(self):
        """Same inputs produce same lambda."""
        data = _create_test_data(n_samples=50, n_cvt=1, seed=999)

        lambda1, logl1 = compute_null_model_lambda(
            data["eigenvalues"], data["UtW"], data["Uty"], data["n_cvt"]
        )
        lambda2, logl2 = compute_null_model_lambda(
            data["eigenvalues"], data["UtW"], data["Uty"], data["n_cvt"]
        )

        assert lambda1 == lambda2, "Lambda should be reproducible"
        assert logl1 == logl2, "Log-likelihood should be reproducible"

    def test_null_model_lambda_multiple_covariates(self):
        """Null model lambda works with multiple covariates."""
        n_samples = 100
        n_cvt = 3
        rng = np.random.default_rng(42)

        X = rng.standard_normal((n_samples, 200))
        K = X @ X.T / X.shape[1]

        eigenvalues, U = eigendecompose_kinship(K)

        y = rng.standard_normal(n_samples)
        W = np.column_stack(
            [
                np.ones(n_samples),
                rng.standard_normal(n_samples),
                rng.standard_normal(n_samples),
            ]
        )

        Uty = U.T @ y
        UtW = U.T @ W

        lambda_null, logl_null = compute_null_model_lambda(eigenvalues, UtW, Uty, n_cvt)

        assert lambda_null >= 1e-5, f"Lambda {lambda_null} below l_min"
        assert lambda_null <= 1e5, f"Lambda {lambda_null} above l_max"
        assert np.isfinite(logl_null), "Log-likelihood should be finite"


class TestScoreTestMath:
    """Tests for Score test statistic computation."""

    def test_score_test_pvalue_valid_range(self):
        """Score test p-values should be in [0, 1]."""
        data = _create_test_data(n_samples=100, n_cvt=1, seed=42)

        lambda_null, _ = compute_null_model_lambda(
            data["eigenvalues"], data["UtW"], data["Uty"], data["n_cvt"]
        )

        Uab = compute_Uab(data["UtW"], data["Uty"], data["Utx"])

        Hi_eval = 1.0 / (lambda_null * data["eigenvalues"] + 1.0)
        Pab = calc_pab(data["n_cvt"], Hi_eval, Uab)

        beta, se, p_score = calc_score_test(Pab, data["n_cvt"], data["n_samples"])

        assert 0.0 <= p_score <= 1.0, f"P-value {p_score} not in [0, 1]"
        assert np.isfinite(beta), "Beta should be finite"
        assert np.isfinite(se), "SE should be finite"
        assert se > 0, f"SE should be positive, got {se}"

    def test_score_test_uses_correct_pab_level(self):
        """Score test extracts values at level n_cvt, not n_cvt+1."""
        data = _create_test_data(n_samples=100, n_cvt=1, seed=42)
        n_cvt = data["n_cvt"]

        lambda_null, _ = compute_null_model_lambda(
            data["eigenvalues"], data["UtW"], data["Uty"], n_cvt
        )

        Uab = compute_Uab(data["UtW"], data["Uty"], data["Utx"])
        Hi_eval = 1.0 / (lambda_null * data["eigenvalues"] + 1.0)
        Pab = calc_pab(n_cvt, Hi_eval, Uab)

        index_yy = get_ab_index(n_cvt + 2, n_cvt + 2, n_cvt)
        index_xx = get_ab_index(n_cvt + 1, n_cvt + 1, n_cvt)
        index_xy = get_ab_index(n_cvt + 2, n_cvt + 1, n_cvt)

        P_yy_score = Pab[n_cvt, index_yy]
        P_xx_score = Pab[n_cvt, index_xx]
        P_xy_score = Pab[n_cvt, index_xy]

        Px_yy_wald = Pab[n_cvt + 1, index_yy]

        n = data["n_samples"]
        f_stat_expected = n * (P_xy_score**2) / (P_yy_score * P_xx_score)

        _, _, p_score = calc_score_test(Pab, n_cvt, n)

        df = n - n_cvt - 1
        p_expected = f_sf(f_stat_expected, 1.0, float(df))

        assert np.isclose(p_score, p_expected, rtol=1e-10), (
            f"P-values differ: {p_score} vs {p_expected}"
        )

        assert P_yy_score != Px_yy_wald, (
            "Score and Wald should use different P_yy values"
        )

    def test_score_test_degenerate_snp(self):
        """Degenerate SNPs (P_xx <= 0) return NaN."""
        data = _create_test_data(n_samples=50, n_cvt=1, seed=42)
        n_cvt = data["n_cvt"]

        Utx_constant = np.zeros(data["n_samples"])

        Uab = compute_Uab(data["UtW"], data["Uty"], Utx_constant)

        lambda_null, _ = compute_null_model_lambda(
            data["eigenvalues"], data["UtW"], data["Uty"], n_cvt
        )
        Hi_eval = 1.0 / (lambda_null * data["eigenvalues"] + 1.0)
        Pab = calc_pab(n_cvt, Hi_eval, Uab)

        beta, se, p_score = calc_score_test(Pab, n_cvt, data["n_samples"])

        assert np.isnan(beta), "Beta should be NaN for degenerate SNP"
        assert np.isnan(se), "SE should be NaN for degenerate SNP"
        assert np.isnan(p_score), "P-score should be NaN for degenerate SNP"

    def test_score_statistic_formula(self):
        """Verify F = n * P_xy^2 / (P_yy * P_xx) formula."""
        data = _create_test_data(n_samples=80, n_cvt=1, seed=555)
        n_cvt = data["n_cvt"]
        n = data["n_samples"]

        lambda_null, _ = compute_null_model_lambda(
            data["eigenvalues"], data["UtW"], data["Uty"], n_cvt
        )

        Uab = compute_Uab(data["UtW"], data["Uty"], data["Utx"])
        Hi_eval = 1.0 / (lambda_null * data["eigenvalues"] + 1.0)
        Pab = calc_pab(n_cvt, Hi_eval, Uab)

        index_yy = get_ab_index(n_cvt + 2, n_cvt + 2, n_cvt)
        index_xx = get_ab_index(n_cvt + 1, n_cvt + 1, n_cvt)
        index_xy = get_ab_index(n_cvt + 2, n_cvt + 1, n_cvt)

        P_yy = Pab[n_cvt, index_yy]
        P_xx = Pab[n_cvt, index_xx]
        P_xy = Pab[n_cvt, index_xy]

        f_stat_manual = n * (P_xy**2) / (P_yy * P_xx)
        df = n - n_cvt - 1
        p_expected = f_sf(f_stat_manual, 1.0, float(df))

        _, _, p_score = calc_score_test(Pab, n_cvt, n)

        assert np.isclose(p_score, p_expected, rtol=1e-10), (
            f"Formula mismatch: {p_score} vs {p_expected}"
        )


class TestScoreVsWald:
    """Tests comparing Score and Wald test properties."""

    def test_score_uses_fixed_lambda(self):
        """Score test uses same lambda for all SNPs (null model)."""
        data = _create_test_data(n_samples=100, n_cvt=1, seed=42)
        n_cvt = data["n_cvt"]
        rng = np.random.default_rng(42)

        lambda_null, _ = compute_null_model_lambda(
            data["eigenvalues"], data["UtW"], data["Uty"], n_cvt
        )

        p_values = []
        for _i in range(10):
            Utx_i = data["eigenvectors"].T @ rng.standard_normal(data["n_samples"])

            Uab = compute_Uab(data["UtW"], data["Uty"], Utx_i)
            Hi_eval = 1.0 / (lambda_null * data["eigenvalues"] + 1.0)
            Pab = calc_pab(n_cvt, Hi_eval, Uab)

            _, _, p_score = calc_score_test(Pab, n_cvt, data["n_samples"])
            p_values.append(p_score)

        for i, p in enumerate(p_values):
            assert 0.0 <= p <= 1.0, f"SNP {i}: p-value {p} not in [0, 1]"

    def test_score_faster_concept(self):
        """Score test reuses lambda (concept test, not timing)."""
        data = _create_test_data(n_samples=50, n_cvt=1, seed=42)
        n_cvt = data["n_cvt"]
        rng = np.random.default_rng(42)

        lambda_null, _ = compute_null_model_lambda(
            data["eigenvalues"], data["UtW"], data["Uty"], n_cvt
        )

        n_snps = 20
        score_results = []
        for _ in range(n_snps):
            Utx_i = data["eigenvectors"].T @ rng.standard_normal(data["n_samples"])
            Uab = compute_Uab(data["UtW"], data["Uty"], Utx_i)
            Hi_eval = 1.0 / (lambda_null * data["eigenvalues"] + 1.0)
            Pab = calc_pab(n_cvt, Hi_eval, Uab)
            result = calc_score_test(Pab, n_cvt, data["n_samples"])
            score_results.append(result)

        assert len(score_results) == n_snps
        for i, (beta, se, p) in enumerate(score_results):
            assert np.isfinite(beta), f"SNP {i}: beta not finite"
            assert np.isfinite(se), f"SNP {i}: se not finite"
            assert 0.0 <= p <= 1.0, f"SNP {i}: p-value {p} not in [0, 1]"


class TestScoreTestEdgeCases:
    """Edge case tests for Score test."""

    def test_score_test_small_sample(self):
        """Score test works with small sample sizes."""
        data = _create_test_data(n_samples=20, n_cvt=1, seed=42)
        n_cvt = data["n_cvt"]

        lambda_null, _ = compute_null_model_lambda(
            data["eigenvalues"], data["UtW"], data["Uty"], n_cvt
        )

        Uab = compute_Uab(data["UtW"], data["Uty"], data["Utx"])
        Hi_eval = 1.0 / (lambda_null * data["eigenvalues"] + 1.0)
        Pab = calc_pab(n_cvt, Hi_eval, Uab)

        beta, se, p_score = calc_score_test(Pab, n_cvt, data["n_samples"])

        assert np.isfinite(beta), "Beta should be finite for small samples"
        assert np.isfinite(se), "SE should be finite for small samples"
        assert 0.0 <= p_score <= 1.0, f"P-value {p_score} not in [0, 1]"

    def test_score_test_extreme_lambda(self):
        """Score test handles extreme lambda values."""
        data = _create_test_data(n_samples=50, n_cvt=1, seed=42)
        n_cvt = data["n_cvt"]

        Uab = compute_Uab(data["UtW"], data["Uty"], data["Utx"])

        lambda_small = 1e-5
        Hi_eval_small = 1.0 / (lambda_small * data["eigenvalues"] + 1.0)
        Pab_small = calc_pab(n_cvt, Hi_eval_small, Uab)
        _, _, p_small = calc_score_test(Pab_small, n_cvt, data["n_samples"])
        assert 0.0 <= p_small <= 1.0, (
            f"P-value {p_small} not in [0, 1] for small lambda"
        )

        lambda_large = 1e5
        Hi_eval_large = 1.0 / (lambda_large * data["eigenvalues"] + 1.0)
        Pab_large = calc_pab(n_cvt, Hi_eval_large, Uab)
        _, _, p_large = calc_score_test(Pab_large, n_cvt, data["n_samples"])
        assert 0.0 <= p_large <= 1.0, (
            f"P-value {p_large} not in [0, 1] for large lambda"
        )

    def test_score_test_perfect_correlation(self):
        """Score test handles genotype perfectly correlated with phenotype."""
        n_samples = 50
        n_cvt = 1
        rng = np.random.default_rng(42)

        X = rng.standard_normal((n_samples, 200))
        K = X @ X.T / X.shape[1]
        eigenvalues, U = eigendecompose_kinship(K)

        y = rng.standard_normal(n_samples)
        x = y.copy()
        W = np.ones((n_samples, n_cvt))

        Uty = U.T @ y
        UtW = U.T @ W
        Utx = U.T @ x

        lambda_null, _ = compute_null_model_lambda(eigenvalues, UtW, Uty, n_cvt)

        Uab = compute_Uab(UtW, Uty, Utx)
        Hi_eval = 1.0 / (lambda_null * eigenvalues + 1.0)
        Pab = calc_pab(n_cvt, Hi_eval, Uab)

        beta, se, p_score = calc_score_test(Pab, n_cvt, n_samples)

        assert p_score < 0.01, (
            f"Perfect correlation should give small p-value, got {p_score}"
        )
        assert np.isfinite(beta), "Beta should be finite"
        assert np.isfinite(se), "SE should be finite"
