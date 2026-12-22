"""REML/MLE log-likelihood computation following GEMMA's exact algorithm.

Implements restricted maximum likelihood (REML) and maximum likelihood (MLE)
functions for variance component estimation in LMM. This closely follows
GEMMA's lmm.cpp CalcPab, LogRL_f and LogL_f for the null model
(``calc_null=true``), the only form production evaluates in scalar. The
alternative-model LogRL_f and the scalar ports GEMMA keeps alongside
(CalcPPab, CalcPPPab, LogRL_dev2, CalcRLWald, CalcRLScore) live in
``tests/reference``.

Also fits the null model, by golden section search and score refinement. The
MLE fit feeds the Score and LRT tests, the REML fit the PVE estimate.

This module owns likelihood evaluation and the golden section search. The
packed Uab/Pab representation it evaluates over, the index tables, the
C-friendly flattened table, and the P_yy guard live in ``jamma.lmm.pab``.
The one value this module supplies is ``Hi_eval``, the
1/(lambda * eigenvalues + 1) weighting vector each Pab row is built from.

Reference: Zhou & Stephens (2012) Nature Genetics, Supplementary Information
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import numpy as np
from loguru import logger

from jamma.lmm.pab import (
    build_index_table,
    calc_iab,
    calc_pab,
    compute_Uab,
    guard_p_yy,
    reset_p_yy_warned,
)
from jamma.lmm.reml_score import refine_null_optimum

__all__ = [
    "compute_null_model_lambda",
    "compute_null_model_mle",
    "mle_log_likelihood",
    "reml_log_likelihood",
]


def reml_log_likelihood(
    lambda_val: float,
    eigenvalues: np.ndarray,
    Uab: np.ndarray,
    n_cvt: int,
) -> float:
    """Compute the null-model REML log-likelihood following GEMMA's LogRL_f.

    The REML log-likelihood is:
    f = c - 0.5 * logdet_h - 0.5 * logdet_hiw - 0.5 * df * log(P_yy)

    where:
    - c = 0.5 * df * (log(df) - log(2*pi) - 1)
    - logdet_h = sum(log(lambda * eval + 1))
    - logdet_hiw = sum(log(Pab[i,ww])) - sum(log(Iab[i,ww])) over n_cvt rows
    - P_yy = Pab[n_cvt, index_yy]
    - df = n - n_cvt

    Args:
        lambda_val: Variance component ratio (sigma_g^2 / sigma_e^2)
        eigenvalues: Eigenvalues of kinship matrix (n_samples,)
        Uab: Matrix products from compute_Uab (n_samples, n_index)
        n_cvt: Number of covariates

    Returns:
        Log-likelihood value (positive for maximization)
    """
    n = len(eigenvalues)
    df = n - n_cvt

    v_temp = lambda_val * eigenvalues + 1.0
    Hi_eval = 1.0 / v_temp
    logdet_h = np.sum(np.log(np.abs(v_temp)))

    table = build_index_table(n_cvt)
    Pab = calc_pab(n_cvt, Hi_eval, Uab)
    Iab = calc_iab(n_cvt, Uab)

    logdet_hiw = 0.0
    for i, index_ww in table.logdet_diag_indices[:n_cvt]:
        d_pab = Pab[i, index_ww]
        d_iab = Iab[i, index_ww]
        if not (d_pab > 0.0 and d_iab > 0.0):
            return float("nan")
        logdet_hiw += np.log(d_pab) - np.log(d_iab)

    P_yy = float(guard_p_yy(Pab[n_cvt, table.idx_yy]))

    c = 0.5 * df * (np.log(df) - np.log(2 * np.pi) - 1.0)
    f = c - 0.5 * logdet_h - 0.5 * logdet_hiw - 0.5 * df * np.log(P_yy)

    return f


def _golden_section_minimize(
    func: Callable[[float], float],
    l_min: float = 1e-5,
    l_max: float = 1e5,
    n_grid: int = 50,
    n_iter: int = 20,
    refine: Callable[[float, float, float], float] | None = None,
) -> tuple[float, float]:
    """Minimize a scalar function over [l_min, l_max] using golden section search.

    Pure Python implementation using grid search + golden section refinement:
    1. Log-spaced grid search to bracket the minimum
    2. Golden section refinement within the bracket
    3. Optional ``refine`` step, when the refined bracket left both coarse
       endpoints

    Operates in log-lambda space for numerical stability across the wide
    lambda range (1e-5 to 1e5). After 20 iterations, achieves relative
    tolerance of 0.618^20 ~ 6.6e-5, comparable to Brent's method with
    tol=1e-5.

    Args:
        func: Scalar function to minimize (negative log-likelihood).
        l_min: Lower bound for lambda search.
        l_max: Upper bound for lambda search.
        n_grid: Number of coarse grid points.
        n_iter: Golden section refinement iterations.
        refine: Maps the golden section log-lambda and the coarse grid bracket
            around it to a more accurate log-lambda.

    Returns:
        (optimal_lambda, positive_logl) where positive_logl = -func(optimal_lambda).
    """
    import math

    phi = 0.6180339887498949

    log_l_min = math.log(l_min)
    log_l_max = math.log(l_max)
    step = (log_l_max - log_l_min) / (n_grid - 1)
    log_lambdas = [log_l_min + i * step for i in range(n_grid)]

    best_idx = 0
    best_val = float("inf")
    for i in range(n_grid):
        val = func(math.exp(log_lambdas[i]))
        if not math.isnan(val) and val < best_val:
            best_val = val
            best_idx = i

    if math.isinf(best_val):
        logger.warning(
            "All grid points returned NaN log-likelihood — "
            "kinship matrix may be degenerate. Returning boundary lambda."
        )
        return l_min, float("nan")

    idx_low = max(best_idx - 1, 0)
    idx_high = min(best_idx + 1, n_grid - 1)
    a = log_lambdas[idx_low]
    b = log_lambdas[idx_high]

    def _eval(lam: float) -> float:
        val = func(lam)
        return float("inf") if math.isnan(val) else val

    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = _eval(math.exp(c))
    fd = _eval(math.exp(d))

    for _ in range(n_iter):
        if fc < fd:
            b = d
            d = c
            fd = fc
            c = b - phi * (b - a)
            fc = _eval(math.exp(c))
        else:
            a = c
            c = d
            fc = fd
            d = a + phi * (b - a)
            fd = _eval(math.exp(d))

    log_opt = (a + b) / 2.0
    coarse_a, coarse_b = log_lambdas[idx_low], log_lambdas[idx_high]
    if refine is not None and a > coarse_a and b < coarse_b:
        log_opt = refine(log_opt, coarse_a, coarse_b)
    opt_lambda = math.exp(log_opt)
    opt_val = func(opt_lambda)
    if math.isnan(opt_val):
        return math.exp(log_lambdas[best_idx]), -best_val

    return opt_lambda, -opt_val


def compute_null_model_lambda(
    eigenvalues: np.ndarray,
    UtW: np.ndarray,
    Uty: np.ndarray,
    n_cvt: int,
    l_min: float = 1e-5,
    l_max: float = 1e5,
) -> tuple[float, float]:
    """Compute lambda under null model (no genotype effect).

    Used for the PVE estimate, whose standard error comes from the REML
    curvature at this lambda.

    Uses reml_log_likelihood(), GEMMA's LogRL_f with calc_null=true.
    refine_null_optimum() refines an interior optimum.

    Args:
        eigenvalues: Kinship eigenvalues (n_samples,)
        UtW: Rotated covariates (n_samples, n_cvt)
        Uty: Rotated phenotype (n_samples,)
        n_cvt: Number of covariates
        l_min, l_max: Lambda bounds for optimization

    Returns:
        (lambda_null, logl_null) - Null model lambda and log-likelihood
    """
    reset_p_yy_warned()

    Uab = compute_Uab(UtW, Uty, Utx=None)

    def neg_reml_null(lam: float) -> float:
        return -reml_log_likelihood(lam, eigenvalues, Uab, n_cvt)

    refine = partial(
        refine_null_optimum, eigenvalues=eigenvalues, Uab=Uab, n_cvt=n_cvt, reml=True
    )
    return _golden_section_minimize(neg_reml_null, l_min, l_max, refine=refine)


def mle_log_likelihood(
    lambda_val: float,
    eigenvalues: np.ndarray,
    Uab: np.ndarray,
    n_cvt: int,
) -> float:
    """Compute the null-model MLE log-likelihood following GEMMA's LogL_f.

    Key differences from REML:
    - Uses n (sample size) instead of df
    - Does NOT include logdet_hiw term
    - MLE constant: c = 0.5 * n * (log(n) - log(2*pi) - 1)

    The MLE log-likelihood is:
    f = c - 0.5 * logdet_h - 0.5 * n * log(P_yy)

    where:
    - c = 0.5 * n * (log(n) - log(2*pi) - 1)
    - logdet_h = sum(log(lambda * eval + 1))
    - P_yy = Pab[n_cvt, index_yy]

    Used by LRT (-lmm 2) which requires MLE likelihood.

    Args:
        lambda_val: Variance component ratio (sigma_g^2 / sigma_e^2)
        eigenvalues: Eigenvalues of kinship matrix (n_samples,)
        Uab: Matrix products from compute_Uab (n_samples, n_index)
        n_cvt: Number of covariates

    Returns:
        Log-likelihood value (positive for maximization)
    """
    n = len(eigenvalues)

    v_temp = lambda_val * eigenvalues + 1.0
    Hi_eval = 1.0 / v_temp
    logdet_h = np.sum(np.log(np.abs(v_temp)))

    Pab = calc_pab(n_cvt, Hi_eval, Uab)
    P_yy = float(guard_p_yy(Pab[n_cvt, build_index_table(n_cvt).idx_yy]))

    c = 0.5 * n * (np.log(n) - np.log(2 * np.pi) - 1.0)
    f = c - 0.5 * logdet_h - 0.5 * n * np.log(P_yy)

    return f


def compute_null_model_mle(
    eigenvalues: np.ndarray,
    UtW: np.ndarray,
    Uty: np.ndarray,
    n_cvt: int,
    l_min: float = 1e-5,
    l_max: float = 1e5,
) -> tuple[float, float]:
    """Compute MLE lambda under null model (no genotype effect).

    Used by LRT (-lmm 2), which requires MLE (not REML) likelihood, and by
    the Score test (-lmm 3), which weights every SNP by this lambda.
    The null model MLE is computed once and reused for all SNPs.

    Uses mle_log_likelihood(), GEMMA's LogL_f with calc_null=true.
    refine_null_optimum() refines an interior optimum.

    Args:
        eigenvalues: Kinship eigenvalues (n_samples,)
        UtW: Rotated covariates (n_samples, n_cvt)
        Uty: Rotated phenotype (n_samples,)
        n_cvt: Number of covariates
        l_min, l_max: Lambda bounds for optimization

    Returns:
        (lambda_null_mle, logl_H0) - Null model MLE lambda and log-likelihood
    """
    reset_p_yy_warned()

    Uab = compute_Uab(UtW, Uty, Utx=None)

    def neg_mle_null(lam: float) -> float:
        return -mle_log_likelihood(lam, eigenvalues, Uab, n_cvt)

    refine = partial(
        refine_null_optimum, eigenvalues=eigenvalues, Uab=Uab, n_cvt=n_cvt, reml=False
    )
    return _golden_section_minimize(neg_mle_null, l_min, l_max, refine=refine)
