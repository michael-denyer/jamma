"""The batch Wald, Score and LRT statistics that fill an ``AssocResult``.

The vectorised forms of GEMMA's CalcRLWald, CalcRLScore and the LRT
p-value, applied to a chunk of SNPs at once. The scalar ports they are
checked against live in ``tests/reference/stats.py``.
"""

from __future__ import annotations

import numpy as np

from jamma.lmm.pab import build_index_table, replace_zero_p_yy
from jamma.lmm.special import betainc_batch, chi2_sf_batch
from jamma.lmm.uab import batch_compute_pab_numpy


def _beta_se_from_pab(
    P_XX: np.ndarray,
    P_XY: np.ndarray,
    Px_YY: np.ndarray,
    df: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute beta, SE, and validity mask from Pab projections.

    Shared by Wald and Score tests. Non-positive genotype variance and
    negative residual variance produce NaN beta and SE.

    Args:
        P_XX: Projected genotype variance per SNP (n_snps,).
        P_XY: Projected genotype-phenotype covariance per SNP (n_snps,).
        Px_YY: Projected phenotype variance at n_cvt+1 level (n_snps,).
        df: Degrees of freedom (n_samples - n_cvt - 1).

    Returns:
        Tuple of (beta, se, is_valid) each shape (n_snps,).
    """
    # Match the native statistic when the fitted Schur complement lost
    # positive semidefiniteness in a nearly exact fit.
    is_valid = (P_XX > 0) & (Px_YY >= 0)
    safe_P_XX = np.where(is_valid, P_XX, 1.0)

    beta = np.where(is_valid, P_XY / safe_P_XX, np.nan)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        tau = df / Px_YY
        variance = 1.0 / (tau * safe_P_XX)
        se = np.where(is_valid, np.sqrt(variance), np.nan)
        # The square root can be representable even when its square, or
        # the reciprocal of its square, has gone out of range.
        rescale = is_valid & (
            (variance < np.finfo(float).tiny) | ~np.isfinite(variance)
        )
        if np.any(rescale):
            se[rescale] = np.sqrt(Px_YY[rescale]) / np.sqrt(df) / np.sqrt(P_XX[rescale])

    return beta, se, is_valid


def _f_to_pvalue(f_stat: np.ndarray, df: int, is_valid: np.ndarray) -> np.ndarray:
    """Convert F-statistics to p-values via regularized incomplete beta.

    Shared by Wald and Score test computations. Uses algebraically exact
    complement_z = f_safe / (df + f_safe) to avoid cancellation near z = 1.

    Args:
        f_stat: F-statistics per SNP (n_snps,).
        df: Degrees of freedom (n_samples - n_cvt - 1).
        is_valid: Boolean mask of valid (non-degenerate) SNPs.

    Returns:
        P-values (n_snps,), NaN for invalid SNPs.
    """
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        f_safe = np.maximum(f_stat, 1e-10)
        denom = df + f_safe
        z = np.clip(df / denom, 0.0, 1.0)
        complement_z = np.where(np.isposinf(f_safe), 1.0, f_safe / denom)
    a_arr = np.full_like(z, df / 2.0)
    b_arr = np.full_like(z, 0.5)
    p_val = betainc_batch(a_arr, b_arr, z, complement_z)
    p_val = np.where(f_stat <= 0, 1.0, p_val)
    return np.where(is_valid, p_val, np.nan)


def batch_calc_wald_stats_from_pab_numpy(
    n_cvt: int,
    Pab_batch: np.ndarray,
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Wald test statistics from pre-computed Pab batch.

    The REML optimizers always return the Pab batch they evaluated at the
    optimal lambda, so callers pass it straight through instead of
    reconstructing Hi_eval and Pab from the optimized lambdas.

    Args:
        n_cvt: Number of covariates.
        Pab_batch: Pre-computed Pab (n_snps, n_cvt+2, n_index) at optimal lambdas.
        n_samples: Number of samples.

    Returns:
        Tuple of (betas, ses, p_walds) each shape (n_snps,).
    """
    table = build_index_table(n_cvt)
    idx_xx = table.idx_xx
    idx_xy = table.idx_xy
    idx_yy = table.idx_yy
    df = n_samples - n_cvt - 1

    P_XX = Pab_batch[:, n_cvt, idx_xx]
    P_XY = Pab_batch[:, n_cvt, idx_xy]
    P_YY = Pab_batch[:, n_cvt, idx_yy]
    Px_YY = Pab_batch[:, n_cvt + 1, idx_yy]

    Px_YY = replace_zero_p_yy(Px_YY)

    beta, se, is_valid = _beta_se_from_pab(P_XX, P_XY, Px_YY, df)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        tau = df / Px_YY
        explained = P_YY - Px_YY
        f_stat = explained * tau
        rescale = np.isinf(tau)
        if np.any(rescale):
            f_stat[rescale] = (explained[rescale] / Px_YY[rescale]) * df
    valid_all = (
        is_valid
        & np.isfinite(P_YY)
        & ~np.isnan(f_stat)
        & (f_stat != -np.inf)
        & np.isfinite(beta)
        & np.isfinite(se)
    )
    beta = np.where(valid_all, beta, np.nan)
    se = np.where(valid_all, se, np.nan)
    p_wald = _f_to_pvalue(f_stat, df, valid_all)

    return beta, se, p_wald


def batch_calc_score_stats_numpy(
    n_cvt: int,
    Hi_eval_null: np.ndarray,
    Uab_batch: np.ndarray,
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Score test statistics for a batch of SNPs.

    Compute batch Score test statistics. Uses fixed null-model
    Hi_eval shared across all SNPs (cheaper than Wald — no per-SNP optimization).

    Score F-statistic uses n_samples (not df) in numerator and P_yy*P_xx
    denominator (not Px_yy). Matches GEMMA CalcRLScore exactly.

    Args:
        n_cvt: Number of covariates.
        Hi_eval_null: Null-model 1/(lambda_null*eval+1) vector (n_samples,).
        Uab_batch: Uab matrices (n_snps, n_samples, n_index).
        n_samples: Number of samples.

    Returns:
        Tuple of (betas, ses, p_scores) each shape (n_snps,).
    """
    table = build_index_table(n_cvt)
    idx_xx = table.idx_xx
    idx_xy = table.idx_xy
    idx_yy = table.idx_yy
    df = n_samples - n_cvt - 1

    # Batch Pab with shared null Hi_eval
    with np.errstate(over="ignore"):
        Pab_batch = batch_compute_pab_numpy(n_cvt, Hi_eval_null, Uab_batch)

    # Score test: extract at level n_cvt (covariates only, NOT genotype)
    P_yy = Pab_batch[:, n_cvt, idx_yy]
    P_yy = replace_zero_p_yy(P_yy)
    P_xx = Pab_batch[:, n_cvt, idx_xx]
    P_xy = Pab_batch[:, n_cvt, idx_xy]

    # Px_yy for beta/se computation
    Px_yy = Pab_batch[:, n_cvt + 1, idx_yy]
    overflow = np.isneginf(Px_yy) & (P_xx > 0) & np.isfinite(P_yy)
    if np.any(overflow):
        # The Schur update squared P_xy before dividing by P_xx.
        with np.errstate(over="ignore"):
            projection = P_xy[overflow] / np.sqrt(P_xx[overflow])
            Px_yy[overflow] = P_yy[overflow] - projection * projection
    Px_yy = replace_zero_p_yy(Px_yy)

    beta, se, is_valid = _beta_se_from_pab(P_xx, P_xy, Px_yy, df)

    # Score F-statistic: F = n * P_xy^2 / (P_yy * P_xx)
    valid = is_valid & (P_yy > 0) & np.isfinite(P_yy) & np.isfinite(P_xx)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        numerator = n_samples * (P_xy * P_xy)
        denominator = P_yy * P_xx
        f_stat = numerator / denominator
        rescale = valid & (
            ~np.isfinite(numerator)
            | ~np.isfinite(denominator)
            | (denominator == 0)
            | ((numerator == 0) & (P_xy != 0))
        )
        if np.any(rescale):
            corr = (P_xy[rescale] / np.sqrt(P_xx[rescale])) / np.sqrt(P_yy[rescale])
            f_stat[rescale] = n_samples * corr * corr

    valid &= np.isfinite(f_stat) & np.isfinite(beta) & np.isfinite(se)
    p_score = _f_to_pvalue(f_stat, df, valid)
    return np.where(valid, beta, np.nan), np.where(valid, se, np.nan), p_score


def batch_lrt_pvalues_numpy(
    logls_mle: np.ndarray,
    logl_H0: float,
) -> np.ndarray:
    """Compute LRT p-values for a batch of SNPs.

    The NumPy reference the C accelerator's LRT p-values are held to.
    LRT statistic = 2 * (logl_H1 - logl_H0), chi2 with df=1.

    Args:
        logls_mle: Per-SNP MLE log-likelihoods under alternative (n_snps,).
        logl_H0: Null model MLE log-likelihood (scalar).

    Returns:
        LRT p-values (n_snps,).
    """
    lrt_stats = 2.0 * (logls_mle - logl_H0)
    lrt_stats = np.maximum(lrt_stats, 0.0)
    p_lrts = chi2_sf_batch(lrt_stats)
    # Propagate NaN from MLE optimization failures (degenerate SNPs)
    p_lrts = np.where(np.isnan(logls_mle), np.nan, p_lrts)
    return p_lrts
