"""Tests for prepare_common.py: numerical correctness and edge cases.

Verifies that:
- _compute_null_model_common produces numerically correct results
- _build_covariate_matrix behaves correctly for the intercept-only case
- _eigendecompose_or_reuse passes through pre-computed values unchanged
"""

from __future__ import annotations

import numpy as np
import pytest

from jamma.lmm.prepare_common import (
    EigenPairs,
    KinshipMatrix,
    _build_covariate_matrix,
    _compute_null_model_common,
    _eigendecompose_or_reuse,
    fit_null,
    parse_eigen_input,
    rotate_basis,
    with_intercept,
)
from jamma.lmm.schema import LmmConfig

pytestmark = pytest.mark.tier0


def test_null_model_populated_regardless_of_caller_intent():
    """fit_null populates the null model the same way for every lmm_mode.

    The mode gate this replaced saved nothing: the null MLE costs 0.8 ms at
    n=2k and 28.8 ms at n=100k. A caller that only wants Wald gets the
    identical logl_H0 and Hi_eval_null a Score/All caller would get from the
    same rotated inputs, proven here by comparing fit_null's fields for each
    mode directly against _compute_null_model_common on the same UtW/Uty.
    """
    rng = np.random.default_rng(0)
    n_samples = 50
    kinship = np.eye(n_samples) + 0.01 * rng.standard_normal((n_samples, n_samples))
    kinship = (kinship + kinship.T) / 2
    phenotypes = rng.standard_normal(n_samples)
    W = np.ones((n_samples, 1))

    eigenvalues, U = _eigendecompose_or_reuse(
        KinshipMatrix(kinship), show_progress=False, label="test", check_memory=False
    )
    basis = rotate_basis(eigenvalues, U, W)

    for lmm_mode in (1, 2, 3, 4):
        fit = fit_null(
            basis,
            phenotypes,
            LmmConfig(lmm_mode=lmm_mode, show_progress=False, check_memory=False),
            compute_pve=False,
        )
        assert fit.Hi_eval_null.shape == (n_samples,)

        expected = _compute_null_model_common(
            eigenvalues_np=basis.eigenvalues,
            UtW=basis.UtW,
            Uty=fit.Uty,
            n_cvt=1,
            show_progress=False,
        )
        assert fit.logl_H0 == expected.logl_H0
        np.testing.assert_array_equal(fit.Hi_eval_null, expected.hi_eval_null)


def test_build_covariate_matrix_from_common():
    """_build_covariate_matrix(None, 100) returns intercept-only W of shape (100, 1)."""
    W, n_cvt = _build_covariate_matrix(None, 100)

    assert W.shape == (100, 1), f"Expected (100, 1), got {W.shape}"
    assert n_cvt == 1
    np.testing.assert_array_equal(W, np.ones((100, 1)))


def test_with_intercept_appends_when_none_constant():
    """A covariate matrix with no constant column gets a ones column, as GEMMA does.

    GEMMA's CheckCvt (param.cpp) appends a column of 1s and increments n_cvt
    when no covariate column is constant. Without it the model has no intercept
    and every SNP is biased toward significance.
    """
    rng = np.random.default_rng(0)
    cov = np.column_stack([np.linspace(-1.0, 1.0, 40), rng.normal(size=40)])
    mask = np.ones(40, dtype=bool)

    with_ones = with_intercept(cov, mask)

    assert with_ones is not None
    assert with_ones.shape == (40, 3)
    np.testing.assert_array_equal(with_ones[:, :2], cov)
    np.testing.assert_array_equal(with_ones[:, 2], np.ones(40))
    W, n_cvt = _build_covariate_matrix(with_ones, 40)
    assert n_cvt == 3
    assert W.shape == (40, 3)


def test_with_intercept_sees_constant_column_over_masked_rows_only():
    """A NaN in a masked-out row does not hide the intercept the analysed rows carry."""
    cov = np.column_stack([np.ones(40), np.linspace(-1.0, 1.0, 40)])
    cov[3, :] = np.nan
    mask = ~np.any(np.isnan(cov), axis=1)

    assert with_intercept(cov, mask) is cov
    assert with_intercept(None, mask) is None


def test_build_covariate_matrix_rejects_missing_intercept():
    """A matrix with no constant column is refused with a named cause.

    The intercept is appended once, after masking, by with_intercept; a
    caller that skips that step must fail here rather than in the kernel.
    """
    rng = np.random.default_rng(0)
    cov = np.column_stack([np.linspace(-1.0, 1.0, 40), rng.normal(size=40)])

    with pytest.raises(ValueError, match="intercept"):
        _build_covariate_matrix(cov, 40)


def test_build_covariate_matrix_keeps_existing_intercept():
    """A covariate matrix that already carries a constant column is unchanged."""
    cov = np.column_stack([np.ones(40), np.linspace(-1.0, 1.0, 40)])

    assert with_intercept(cov, np.ones(40, dtype=bool)) is cov
    W, n_cvt = _build_covariate_matrix(cov, 40)

    assert n_cvt == 2
    np.testing.assert_array_equal(W, cov)


def test_eigendecompose_or_reuse_passthrough():
    """Pre-computed eigenvalues/eigenvectors are returned unchanged."""
    eigenvalues = np.array([1.0, 2.0, 3.0])
    eigenvectors = np.eye(3)

    result_evals, result_evecs = _eigendecompose_or_reuse(
        EigenPairs(eigenvalues, eigenvectors),
        show_progress=False,
        label="test",
    )

    # Should return the exact same objects (no copy, no computation)
    assert result_evals is eigenvalues
    assert result_evecs is eigenvectors


def test_build_covariate_matrix_with_user_covariates():
    """_build_covariate_matrix passes through user covariates as-is."""
    rng = np.random.default_rng(99)
    # Build covariates with intercept in first column (as expected by GEMMA convention)
    user_cov = np.column_stack([np.ones(50), rng.standard_normal((50, 2))])
    W, n_cvt = _build_covariate_matrix(user_cov, 50)

    assert W.shape == (50, 3), f"Expected (50, 3), got {W.shape}"
    assert n_cvt == 3
    np.testing.assert_array_equal(W, user_cov.astype(np.float64))


def test_build_covariate_matrix_over_parameterized():
    """Over-parameterized model (n_samples <= n_cvt + 1) must raise ValueError."""
    # 3 samples with 3 covariates → df = 3 - 3 - 1 = -1
    W = np.ones((3, 3))
    with pytest.raises(ValueError, match="Over-parameterized"):
        _build_covariate_matrix(W, 3)


def test_build_covariate_matrix_rank_deficient():
    """Rank-deficient covariate matrix must raise ValueError."""
    # Two identical columns → rank 1, n_cvt 2
    W = np.ones((50, 2))
    with pytest.raises(ValueError, match="rank-deficient"):
        _build_covariate_matrix(W, 50)


def test_compute_null_model_common_rejects_negative_eigenvalues(monkeypatch):
    """_compute_null_model_common raises ValueError on non-positive Hi_eval_null.

    Injects eigenvalue=-10.0 and mocks optimizer to return lambda=1000,
    so lambda*eval+1 = 1000*(-10)+1 < 0.
    """
    from jamma.lmm import prepare_common

    rng = np.random.default_rng(99)
    n_samples = 50
    eigenvalues_np = np.sort(np.abs(rng.standard_normal(n_samples)) + 0.1)
    eigenvalues_np[0] = -10.0

    UtW = np.ones((n_samples, 1))
    Uty = rng.standard_normal(n_samples)

    with pytest.raises(ValueError, match="non-positive"):
        prepare_common._compute_null_model_common(
            eigenvalues_np=eigenvalues_np,
            UtW=UtW,
            Uty=Uty,
            n_cvt=1,
            show_progress=False,
        )


def test_compute_null_model_common_rejects_nan_hi_eval_null(monkeypatch):
    """_compute_null_model_common raises ValueError on non-finite Hi_eval_null.

    Mocks optimizer to return NaN lambda, producing NaN Hi_eval_null.
    """
    from jamma.lmm import prepare_common

    rng = np.random.default_rng(100)
    n_samples = 50
    eigenvalues_np = np.sort(np.abs(rng.standard_normal(n_samples)) + 0.1)
    eigenvalues_np[0] = np.nan
    UtW = np.ones((n_samples, 1))
    Uty = rng.standard_normal(n_samples)

    with pytest.raises(ValueError, match="non-finite"):
        prepare_common._compute_null_model_common(
            eigenvalues_np=eigenvalues_np,
            UtW=UtW,
            Uty=Uty,
            n_cvt=1,
            show_progress=False,
        )


def test_compute_null_model_common_accepts_near_zero_eigenvalues():
    """_compute_null_model_common does NOT raise for near-zero non-negative eigenvalues.

    With eigenvalue=1e-15 and any realistic lambda, lambda*eval+1 is positive.
    """
    rng = np.random.default_rng(42)
    n_samples = 50
    eigenvalues_np = np.sort(np.abs(rng.standard_normal(n_samples)) + 0.1)
    eigenvalues_np[0] = 1e-15  # near-zero but non-negative

    UtW = np.ones((n_samples, 1))
    Uty = rng.standard_normal(n_samples)

    # Should not raise — 1e-15 is positive so Hi_eval_null[0] > 0
    null_model = _compute_null_model_common(
        eigenvalues_np=eigenvalues_np,
        UtW=UtW,
        Uty=Uty,
        n_cvt=1,
        show_progress=False,
    )
    assert np.all(null_model.hi_eval_null > 0), (
        "All Hi_eval_null should be positive for non-negative eigenvalues"
    )


def test_numpy_score_chunk_rejects_negative_hi_eval_null():
    """Python fallback Score path rejects non-positive Hi_eval_null."""
    from jamma.lmm.compute_numpy import compute_lmm_chunk_numpy

    rng = np.random.default_rng(101)
    n_samples, n_snps, n_cvt = 50, 5, 1

    eigenvalues = np.sort(rng.uniform(0.1, 2.0, n_samples))
    Hi_eval_null = 1.0 / (0.5 * eigenvalues + 1.0)
    n_uab = (n_cvt + 2) * (n_cvt + 3) // 2
    Uab_batch = np.ones((n_snps, n_samples, n_uab), dtype=np.float64)

    hi_bad = Hi_eval_null.copy()
    hi_bad[2] = -0.5

    with pytest.raises(ValueError, match="non-positive"):
        compute_lmm_chunk_numpy(
            3,
            n_cvt,
            eigenvalues,
            Uab_batch,
            n_samples,
            Hi_eval_null=hi_bad,
            logl_H0=0.0,
        )


def test_numpy_score_chunk_rejects_nan_hi_eval_null():
    """Python fallback Score path rejects NaN Hi_eval_null."""
    from jamma.lmm.compute_numpy import compute_lmm_chunk_numpy

    rng = np.random.default_rng(102)
    n_samples, n_snps, n_cvt = 50, 5, 1

    eigenvalues = np.sort(rng.uniform(0.1, 2.0, n_samples))
    Hi_eval_null = 1.0 / (0.5 * eigenvalues + 1.0)
    n_uab = (n_cvt + 2) * (n_cvt + 3) // 2
    Uab_batch = np.ones((n_snps, n_samples, n_uab), dtype=np.float64)

    hi_bad = Hi_eval_null.copy()
    hi_bad[0] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        compute_lmm_chunk_numpy(
            3,
            n_cvt,
            eigenvalues,
            Uab_batch,
            n_samples,
            Hi_eval_null=hi_bad,
            logl_H0=0.0,
        )


def test_eigenvector_shape_mismatch_raises():
    """T7: Mismatched eigenvector dimensions raise ValueError in the runner."""
    from jamma.lmm.runner_numpy import run_lmm_association_numpy

    rng = np.random.default_rng(8)
    n_samples = 20
    n_snps = 10

    genotypes = rng.choice([0.0, 1.0, 2.0], size=(n_samples, n_snps))
    phenotypes = rng.standard_normal(n_samples)
    snp_info = [
        {"chr": "1", "rs": f"rs{i}", "pos": i * 100, "a1": "A", "a0": "G"}
        for i in range(n_snps)
    ]

    eigenvalues = np.ones(n_samples)
    eigenvectors_wrong = np.eye(n_samples + 5)

    with pytest.raises(ValueError, match="eigenvectors shape"):
        run_lmm_association_numpy(
            genotypes=genotypes,
            phenotypes=phenotypes,
            kinship=None,
            snp_info=snp_info,
            eigenvalues=eigenvalues,
            eigenvectors=eigenvectors_wrong,
            config=LmmConfig(check_memory=False, show_progress=False),
        )


def test_read_only_kinship_rejected_at_the_boundary():
    """A read-only kinship fails in KinshipMatrix, not inside center_kinship.

    The runner consumes the supplied matrix: center_kinship writes into it,
    then the eigendecomposition overwrites it. Both write before NumPy checks
    writeability, so without this guard the NumPy-fallback path reports a bare
    "output array is read-only" from the centring subtraction.
    """
    kinship = np.eye(4)
    kinship.flags.writeable = False

    with pytest.raises(ValueError, match="kinship must be writeable"):
        KinshipMatrix(kinship)

    with pytest.raises(ValueError, match="kinship must be writeable"):
        parse_eigen_input(kinship, None, None)


def test_read_only_kinship_rejected_by_the_public_runner():
    """run_lmm_association_numpy names the cause before any computation."""
    from jamma.lmm.runner_numpy import run_lmm_association_numpy

    rng = np.random.default_rng(11)
    n_samples = 20
    n_snps = 5

    kinship = np.eye(n_samples)
    kinship.flags.writeable = False

    with pytest.raises(ValueError, match="kinship must be writeable"):
        run_lmm_association_numpy(
            genotypes=rng.choice([0.0, 1.0, 2.0], size=(n_samples, n_snps)),
            phenotypes=rng.standard_normal(n_samples),
            kinship=kinship,
            snp_info=[
                {"chr": "1", "rs": f"rs{i}", "pos": i * 100, "a1": "A", "a0": "G"}
                for i in range(n_snps)
            ],
            config=LmmConfig(check_memory=False, show_progress=False),
        )


def test_constant_phenotype_rejected_uniformly_in_fit_null():
    """Constant non-zero phenotype raises a clear ValueError in fit_null."""
    from jamma.lmm.prepare_common import rotate_basis

    basis = rotate_basis(np.array([0.5, 1.0, 1.5, 2.0]), np.eye(4), np.ones((4, 1)))
    with pytest.raises(ValueError, match=r"variance|constant"):
        fit_null(
            basis,
            np.full(4, 0.3),
            LmmConfig(check_memory=False, show_progress=False),
            compute_pve=True,
        )


def test_boolean_case_control_phenotype_matches_zero_one_values():
    y = np.array([True, False, False, True])
    basis = rotate_basis(np.arange(4.0), np.eye(4), np.ones((4, 1)))
    config = LmmConfig(show_progress=False)
    expected = fit_null(basis, y.astype(float), config, compute_pve=False)
    actual = fit_null(basis, y, config, compute_pve=False)
    assert actual.logl_H0 == expected.logl_H0
    np.testing.assert_array_equal(actual.Hi_eval_null, expected.Hi_eval_null)


def test_math_edge_cases_dev2_reml_score_golden_and_betainc(monkeypatch):
    """Finite-difference stencil, REML non-PD diag, golden NaN probes, and betainc."""
    from jamma.lmm import likelihood, likelihood_numpy, reml_score, special
    from jamma.lmm.pab import compute_Uab

    # 1. finite_difference_dev2 stays inside [l_min, l_max] on tight bounds:
    # eigenvalues[0] has a pole at lam=3.1e-8 (outside l_max=3e-8), so stepping
    # past l_max produces negative Hi_eval[0] and NaN log-likelihood.
    evals_tight = np.array([-1.0 / 3.1e-8, 0.1, 0.1, 0.1])
    UtW_tight = np.array([[10.0], [1.0], [1.0], [1.0]])
    Uty = np.array([1.0, -0.5, 0.8, -1.3])
    Uab_tight = compute_Uab(UtW_tight, Uty, Utx=None)
    dev2 = likelihood.finite_difference_dev2(
        1.5e-8, evals_tight, Uab_tight, 1, l_min=1e-8, l_max=3e-8
    )
    assert np.isfinite(dev2)

    # 2. reml_log_likelihood returns NaN when d_pab <= 0
    evals = np.array([0.2, 0.5, 1.0, 2.0])
    zero_w_uab = compute_Uab(np.zeros((4, 1)), Uty, Utx=None)
    assert np.isnan(likelihood.reml_log_likelihood(1.0, evals, zero_w_uab, 1))

    # 3. _batch_golden_section_bracket_numpy ignores NaN probes instead of losing peak
    log_grid = np.linspace(np.log(1e-5), np.log(1e5), 10)
    grid_logls = -((log_grid[:, None] - 0.0) ** 2)

    def nan_right_probe(log_lams):
        vals = -((log_lams - 0.0) ** 2)
        return np.where(log_lams > 0.2, np.nan, vals)

    log_opt, *_ = likelihood_numpy._batch_golden_section_bracket_numpy(
        nan_right_probe, grid_logls, log_grid, 20
    )
    assert abs(float(log_opt[0]) - 0.0) < 0.25

    # 4. _batch_reml_score_log_lambda_numpy returns NaN on zero/negative Schur pivot
    deg_uab = np.zeros((1, 4, 6), dtype=np.float64)
    deg_uab[0, :, 0] = -1.0  # negative ww
    deg_uab[0, :, 5] = 1.0
    score = reml_score._batch_reml_score_log_lambda_numpy(
        1, np.array([0.0]), evals, deg_uab
    )
    assert np.isnan(score[0])

    # 5. betainc_batch returns NaN on non-convergence and uses complement_z near z=1
    f_small = 1e-20
    df = 100.0
    z_round_one = np.array([df / (df + f_small)])
    cz_exact = np.array([f_small / (df + f_small)])
    assert z_round_one[0] == 1.0
    val_cz = special.betainc_batch(
        np.array([df / 2.0]), np.array([0.5]), z_round_one, complement_z=cz_exact
    )
    assert val_cz[0] < 1.0  # 1 - O(sqrt(cz)) ~ 1 - 1.1e-10 < 1.0 in float64

    monkeypatch.setattr(special, "_CF_MAX_ITER", 0)
    non_conv = special.betainc_batch(np.array([5.0]), np.array([0.5]), np.array([0.3]))
    assert np.isnan(non_conv[0])
