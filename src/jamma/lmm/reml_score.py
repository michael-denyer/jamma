"""Stable analytic REML and MLE derivatives and safeguarded refinement of optima.

Differentiate the weighted cross-products directly. Subtracting Pab and PPab
would lose precision when lambda is small. Compensated reductions retain the
score information that rounded log-likelihood comparisons can discard.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from jamma.lmm.pab import build_index_table, calc_iab, calc_pab, guard_p_yy
from jamma.lmm.uab import _fill_pab_recursion

_SCORE_PROBE_DELTA = 1e-3


def _differentiate_pab_recursion(
    pab: np.ndarray, derivative: np.ndarray, n_cvt: int
) -> None:
    """Apply the exact Schur-complement chain rule to a Pab derivative."""
    table = build_index_table(n_cvt)
    for p in range(1, n_cvt + 2):
        for _a, _b, ab, aw, bw, ww in table.pab_recursion[p]:
            q = pab[..., p - 1, ww]
            safe = q != 0.0
            with np.errstate(divide="ignore", invalid="ignore"):
                inv = np.where(safe, 1.0 / q, 0.0)
            derivative[..., p, ab] = (
                derivative[..., p - 1, ab]
                - (
                    derivative[..., p - 1, aw] * pab[..., p - 1, bw]
                    + pab[..., p - 1, aw] * derivative[..., p - 1, bw]
                )
                * inv
                + pab[..., p - 1, aw]
                * pab[..., p - 1, bw]
                * derivative[..., p - 1, ww]
                * inv
                * inv
            )


def _differentiate_pab_recursion_twice(
    pab: np.ndarray, first: np.ndarray, second: np.ndarray, n_cvt: int
) -> None:
    """Fill a Pab second derivative, given the first derivative at every level."""
    table = build_index_table(n_cvt)
    for p in range(1, n_cvt + 2):
        for _a, _b, ab, aw, bw, ww in table.pab_recursion[p]:
            q = pab[p - 1, ww]
            inv = 1.0 / q if q != 0.0 else 0.0
            ratio_a = pab[p - 1, aw] * inv
            ratio_b = pab[p - 1, bw] * inv
            slope_a = first[p - 1, aw] - ratio_a * first[p - 1, ww]
            slope_b = first[p - 1, bw] - ratio_b * first[p - 1, ww]
            second[p, ab] = (
                second[p - 1, ab]
                - ratio_a * second[p - 1, bw]
                - ratio_b * second[p - 1, aw]
                + ratio_a * ratio_b * second[p - 1, ww]
                - 2.0 * slope_a * slope_b * inv
            )


def null_likelihood_derivatives(
    lambda_val: float,
    eigenvalues: np.ndarray,
    Uab: np.ndarray,
    n_cvt: int,
    *,
    reml: bool,
) -> tuple[float, float]:
    """Return the first and second derivatives in lambda of the null likelihood.

    Analytic, as in GEMMA's LogRL_dev1 and LogRL_dev2. A difference stencil on
    the log-likelihood is rounding noise at the lower lambda bound.
    Treat cancellation within the roundoff scale of the sample reductions
    as zero curvature. Otherwise even an identity kinship can yield a
    spurious finite standard error on an exactly flat profile.

    Args:
        lambda_val: Null-model lambda.
        eigenvalues: Kinship eigenvalues (n_samples,).
        Uab: Null-model Uab (n_samples, n_index).
        n_cvt: Number of covariates.
        reml: Differentiate the REML log-likelihood if True, the MLE if False.

    Returns:
        Both derivatives, each NaN when P_yy is negative or, for REML, when a
        covariate pivot is not positive.
    """
    hi = 1.0 / (lambda_val * eigenvalues + 1.0)
    k_hi = eigenvalues * hi
    pab = calc_pab(n_cvt, hi, Uab)
    first = np.zeros_like(pab)
    second = np.zeros_like(pab)
    first[0] = (-k_hi * hi) @ Uab
    second[0] = (2.0 * k_hi * k_hi * hi) @ Uab
    _differentiate_pab_recursion(pab, first, n_cvt)
    _differentiate_pab_recursion_twice(pab, first, second, n_cvt)

    def log_derivatives(cell: tuple[int, int], value: float) -> tuple[float, float]:
        slope = first[cell] / value
        return float(slope), float(second[cell] / value - slope**2)

    table = build_index_table(n_cvt)
    n = len(eigenvalues)
    df = n
    logdet_hiw_dev1 = logdet_hiw_dev2 = 0.0
    if reml:
        df = n - n_cvt
        iab = calc_iab(n_cvt, Uab)
        for cell in table.logdet_diag_indices[:n_cvt]:
            if not (pab[cell] > 0.0 and iab[cell] > 0.0):
                return float("nan"), float("nan")
            dev1, dev2 = log_derivatives(cell, pab[cell])
            logdet_hiw_dev1 += dev1
            logdet_hiw_dev2 += dev2
    yy = (n_cvt, table.idx_yy)
    log_p_yy_dev1, log_p_yy_dev2 = log_derivatives(yy, float(guard_p_yy(pab[yy])))
    slope = -0.5 * (float(np.sum(k_hi)) + logdet_hiw_dev1 + df * log_p_yy_dev1)
    logdet_h = 0.5 * float(np.sum(k_hi * k_hi))
    covariates = 0.5 * logdet_hiw_dev2
    residual = 0.5 * df * log_p_yy_dev2
    curvature = logdet_h - covariates - residual
    scale = logdet_h + abs(covariates) + abs(residual)
    if np.isfinite(scale) and abs(curvature) <= n * np.finfo(float).eps * scale:
        return slope, 0.0
    return slope, curvature


def refine_null_optimum(
    log_opt: float,
    coarse_a: float,
    coarse_b: float,
    eigenvalues: np.ndarray,
    Uab: np.ndarray,
    n_cvt: int,
    *,
    reml: bool,
) -> float:
    """Refine an interior null-model peak until the log-lambda error is small.

    Applies the acceptance rule of ``_refine_reml_optima``, with the analytic
    curvature in place of a score difference.

    Args:
        log_opt: Golden section estimate of the optimal log-lambda.
        coarse_a, coarse_b: Coarse grid bracket that no step may leave.
        eigenvalues: Kinship eigenvalues (n_samples,).
        Uab: Null-model Uab (n_samples, n_index).
        n_cvt: Number of covariates.
        reml: Refine the REML optimum if True, the MLE optimum if False.

    Returns:
        The refined log-lambda, or ``log_opt`` when no step is safe.
    """

    def score_and_curvature(log_lambda: float) -> tuple[float, float]:
        lam = math.exp(log_lambda)
        dev1, dev2 = null_likelihood_derivatives(
            lam, eigenvalues, Uab, n_cvt, reml=reml
        )
        return lam * dev1, lam * dev1 + lam * lam * dev2

    score, curvature = score_and_curvature(log_opt)
    for _ in range(3):
        if not curvature < 0.0:
            break
        candidate = log_opt - score / curvature
        if not coarse_a <= candidate <= coarse_b:
            break
        corrected_score, corrected_curvature = score_and_curvature(candidate)
        if not abs(corrected_score) < abs(score):
            break
        log_opt = candidate
        if abs(corrected_score / curvature) <= 1e-10:
            break
        score, curvature = corrected_score, corrected_curvature
    return log_opt


def _compensated_weighted_sum(weights: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Kahan sum over samples while retaining vectorized SNP/column axes."""
    total = np.zeros(values.shape[:1] + values.shape[2:], dtype=np.float64)
    compensation = np.zeros_like(total)
    for sample in range(values.shape[1]):
        term = weights[:, sample, None] * values[:, sample, :] - compensation
        updated = total + term
        compensation = (updated - total) - term
        total = updated
    return total


def _score_terms(
    n_cvt: int,
    log_lambdas: np.ndarray,
    eigenvalues: np.ndarray,
    Uab_batch: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(-0.5 * dlogdet(H), Pab, dPab)``, each derivative by log(lambda)."""
    lambdas = np.exp(log_lambdas)
    h = 1.0 / (1.0 + lambdas[:, None] * eigenvalues[None, :])
    dh = -lambdas[:, None] * eigenvalues[None, :] * h * h
    row0 = _compensated_weighted_sum(h, Uab_batch)
    drow0 = _compensated_weighted_sum(dh, Uab_batch)
    table = build_index_table(n_cvt)
    shape = (len(lambdas), n_cvt + 2, table.n_index)
    pab = np.zeros(shape, dtype=np.float64)
    dpab = np.zeros(shape, dtype=np.float64)
    pab[:, 0, :] = row0
    dpab[:, 0, :] = drow0
    _fill_pab_recursion(pab, table, n_cvt)
    _differentiate_pab_recursion(pab, dpab, n_cvt)

    trace_values = (lambdas[:, None] * eigenvalues[None, :] * h)[:, :, None]
    score = -0.5 * _compensated_weighted_sum(np.ones_like(h), trace_values)[:, 0]
    return score, pab, dpab


def _batch_reml_score_log_lambda_numpy(
    n_cvt: int,
    log_lambdas: np.ndarray,
    eigenvalues: np.ndarray,
    Uab_batch: np.ndarray,
) -> np.ndarray:
    """Evaluate the analytic REML score with respect to log(lambda)."""
    score, pab, dpab = _score_terms(n_cvt, log_lambdas, eigenvalues, Uab_batch)
    table = build_index_table(n_cvt)
    invalid = np.zeros(len(log_lambdas), dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        for row, col in table.logdet_diag_indices:
            d = pab[:, row, col]
            invalid |= ~(d > 0.0)
            score -= 0.5 * dpab[:, row, col] / d
        nc_total = n_cvt + 1
        pyy = pab[:, nc_total, table.idx_yy]
        invalid |= ~(pyy > 0.0)
        score -= (
            0.5
            * (len(eigenvalues) - n_cvt - 1)
            * (dpab[:, nc_total, table.idx_yy] / pyy)
        )
    score[invalid] = np.nan
    return score


def _batch_mle_score_log_lambda_numpy(
    n_cvt: int,
    log_lambdas: np.ndarray,
    eigenvalues: np.ndarray,
    Uab_batch: np.ndarray,
) -> np.ndarray:
    """Evaluate the analytic MLE score with respect to log(lambda)."""
    score, pab, dpab = _score_terms(n_cvt, log_lambdas, eigenvalues, Uab_batch)
    yy = build_index_table(n_cvt).idx_yy
    pyy = pab[:, n_cvt + 1, yy]
    with np.errstate(divide="ignore", invalid="ignore"):
        score -= 0.5 * len(eigenvalues) * (dpab[:, n_cvt + 1, yy] / pyy)
    score[~(pyy > 0.0)] = np.nan
    return score


def _refine_reml_optima(
    log_opt: np.ndarray,
    coarse_a: np.ndarray,
    coarse_b: np.ndarray,
    interior: np.ndarray,
    score_at: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> np.ndarray:
    """Refine interior REML or MLE peaks until the log-lambda error is small."""
    if not np.any(interior):
        return log_opt
    indices = np.flatnonzero(interior)
    result = log_opt.copy()
    for _ in range(3):
        x = result[indices]
        low = coarse_a[indices]
        high = coarse_b[indices]
        delta = np.min(
            (
                np.full_like(x, _SCORE_PROBE_DELTA),
                0.25 * (high - low),
                0.5 * (x - low),
                0.5 * (high - x),
            ),
            axis=0,
        )
        score = score_at(x, indices)
        score_minus = score_at(x - delta, indices)
        score_plus = score_at(x + delta, indices)
        with np.errstate(divide="ignore", invalid="ignore"):
            curvature = (score_plus - score_minus) / (2.0 * delta)
            candidate = x - score / curvature
        eligible = (
            np.isfinite(candidate)
            & np.isfinite(curvature)
            & np.isfinite(delta)
            & (delta > 0.0)
            & (curvature < 0.0)
            & (candidate >= low)
            & (candidate <= high)
        )
        evaluated_candidate = np.where(eligible, candidate, x)
        corrected_score = score_at(evaluated_candidate, indices)
        safe = (
            eligible
            & np.isfinite(corrected_score)
            & (np.abs(corrected_score) < np.abs(score))
        )
        result[indices] = np.where(safe, candidate, x)
        with np.errstate(divide="ignore", invalid="ignore"):
            remaining = np.abs(corrected_score / curvature)
        indices = indices[safe & (remaining > 1e-10)]
        if indices.size == 0:
            break

    return result
