"""_lmm_accel C extension tests: import, edge cases, and input validation.

Split from the original single test_lmm_accel module. Shared fixtures
live in tests/lmm_accel/_helpers.py.

The kernel under test is the fused n_cvt=1 Wald workspace, which is what
``DispatchPath.FUSED`` reaches for lmm_mode 1. This module used to drive
``compute_lmm_batch_c``, a batch entry point no dispatch path selects, through
``compute_wald_numpy``. That function's inner C ladder is unreachable by
construction: its only production caller is ``compute_lmm_chunk_numpy``, which
the runner reaches only on ``NUMPY_FALLBACK``, and that path is chosen only when
the extension is absent.

Numerical agreement with NumPy, thread determinism and the single-degenerate-SNP
case are checked on the fused kernel in test_lmm_accel_fused.py. What is here is
what that does not cover: that the extension imports, the two batch-shape edge
cases, and the validation the kernel does on its arguments.
"""

import numpy as np
import pytest

from jamma.lmm import accel
from jamma.lmm.compute_numpy import compute_lmm_chunk_numpy
from jamma.lmm.schema import MIN_N_GRID
from jamma.lmm.uab import compute_uab_invariant_soa
from tests.builders import covariate_lmm_inputs, gram_uab_batch
from tests.support import requires_c

pytestmark = pytest.mark.tier0


def _make_workspace(
    fused_data,
    *,
    eigenvalues=None,
    uab_invariant_soa=None,
    n_samples=None,
    l_min=1e-5,
    l_max=1e5,
    n_grid=50,
    n_refine=20,
):
    """Build the fused workspace, with any argument overridden by keyword.

    The overridable arguments are spelled out rather than merged from a dict so
    the call stays typed; a dict merge widens every value to the union of the
    dict's types and ty rejects the call.
    """
    fixture_eigenvalues, w, Uty, _, fixture_inv_soa, fixture_n = fused_data
    return accel.require().create_workspace_c(
        fixture_eigenvalues if eigenvalues is None else eigenvalues,
        fixture_inv_soa if uab_invariant_soa is None else uab_invariant_soa,
        w[:, None],
        Uty,
        fixture_n if n_samples is None else n_samples,
        l_min,
        l_max,
        n_grid,
        n_refine,
        1,
        1,
        lmm_mode=1,
    )


@requires_c
def test_c_extension_importable():
    """The kernels the dispatch table names are importable and callable."""
    from jamma.lmm._lmm_accel import compute_lmm_chunk_c, create_workspace_c

    for fn in (create_workspace_c, compute_lmm_chunk_c):
        assert callable(fn)


def test_c_fallback_when_extension_unavailable(monkeypatch):
    """With no extension loaded, the Python path runs without error."""
    eigenvalues, Uab_batch = gram_uab_batch()
    n_samples = eigenvalues.shape[0]

    monkeypatch.setattr(accel, "_accel", None)

    result = compute_lmm_chunk_numpy(
        lmm_mode=1,
        n_cvt=1,
        eigenvalues=eigenvalues,
        Uab_batch=Uab_batch,
        n_samples=n_samples,
        Hi_eval_null=np.ones(n_samples),
        logl_H0=0.0,
    )

    assert result["lambdas"] is not None
    assert not np.any(np.isnan(result["lambdas"])), (
        "Python fallback produced NaN lambdas"
    )


@requires_c
def test_c_extension_single_snp(fused_data):
    """Minimal case: n_snps=1 works without index errors."""
    _, _, _, utg_t, _, _ = fused_data

    result = accel.require().compute_lmm_chunk_c(
        _make_workspace(fused_data), utg_t[:1], 1
    )

    for key in ("lambdas", "betas", "ses", "pwalds"):
        assert result[key].shape == (1,), f"{key} shape {result[key].shape} != (1,)"
    assert not np.isnan(result["lambdas"][0]), "Single SNP lambda should not be NaN"


@requires_c
def test_c_extension_all_degenerate_snps(fused_data):
    """Every SNP degenerate: the whole output is NaN rather than a crash."""
    _, _, _, utg_t, _, _ = fused_data

    utg_degen = np.zeros_like(utg_t)

    result = accel.require().compute_lmm_chunk_c(
        _make_workspace(fused_data), utg_degen, 1
    )

    for key in ("betas", "ses", "pwalds"):
        assert np.all(np.isnan(result[key])), f"Expected all-NaN {key}"


@requires_c
class TestFusedWorkspaceInputValidation:
    """The kernel raises clean errors on invalid array arguments."""

    def test_wrong_eigenvalues_shape(self, fused_data):
        eigenvalues = fused_data[0]
        with pytest.raises(ValueError, match="eigenvalues"):
            _make_workspace(fused_data, eigenvalues=eigenvalues[:10])

    @pytest.mark.parametrize(
        "bad_value", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "neg_inf"]
    )
    def test_nonfinite_eigenvalues(self, fused_data, bad_value):
        bad = fused_data[0].copy()
        bad[10] = bad_value
        with pytest.raises(ValueError, match=r"eigenvalues.*not finite"):
            _make_workspace(fused_data, eigenvalues=bad)

    def test_eigenvalue_below_minus_one_over_l_max(self, fused_data):
        bad = fused_data[0].copy()
        bad[10] = -1.0
        with pytest.raises(ValueError, match=r"eigenvalues.*non-positive"):
            _make_workspace(fused_data, eigenvalues=bad)

    def test_round_off_negative_eigenvalue_is_accepted(self, fused_data):
        ev = fused_data[0].copy()
        ev[0] = -1e-16
        _make_workspace(fused_data, eigenvalues=ev)

    @pytest.mark.parametrize("n_cvt", [1, 2])
    @pytest.mark.parametrize("lmm_mode", [1, 4])
    def test_edge_eigenvalue_keeps_the_l_max_peak(self, n_cvt, lmm_mode):
        """Eigenvalues just above -1/l_max leave lambda = l_max searchable.

        Each makes l_max * ev + 1 a tiny positive number, which adds about 18
        to the log-likelihood at l_max and under 1 one grid point lower. With
        three of them on this seeded data, l_max beats the interior peak only
        at the top grid point. The search once put that point a few ulp above
        l_max, where the term is negative; the scan skipped the NaN and every
        SNP reported the interior peak, lambda near 0.2 or l_min. Two, four or
        more edge eigenvalues do not separate the builds on this data.
        """
        l_max = 1e5
        d = covariate_lmm_inputs(n_cvt=n_cvt, seed=7)
        edge = slice(d.n_samples - 3, None)
        uty, utw = d.Uty.copy(), d.UtW.copy()
        utg_t = np.ascontiguousarray(d.UtG.T)
        uty[edge], utw[edge], utg_t[:, edge] = 0.0, 0.0, 0.0
        inv_soa = compute_uab_invariant_soa(utw, uty, n_cvt)
        mle = lmm_mode == 4
        key = "lambdas_mle" if mle else "lambdas"
        c = accel.require()

        ev = d.eigenvalues.copy()
        edge_value = -1.0 / l_max
        admitted = 0
        for _ in range(40):
            edge_value = np.nextafter(edge_value, 0.0)
            ev[edge] = edge_value
            try:
                ws = c.create_workspace_c(
                    ev,
                    inv_soa,
                    utw,
                    uty,
                    d.n_samples,
                    1e-5,
                    l_max,
                    50,
                    20,
                    1,
                    n_cvt,
                    lmm_mode=lmm_mode,
                    hi_eval_null=np.ones(d.n_samples) if mle else None,
                    logl_H0=0.0 if mle else None,
                )
            except ValueError:
                continue
            admitted += 1
            lambdas = c.compute_lmm_chunk_c(ws, utg_t, 1)[key]
            assert np.all(lambdas > 0.99 * l_max), (edge_value, float(np.min(lambdas)))
        assert admitted >= 20

    def test_wrong_invariant_soa_shape(self, fused_data):
        uab_inv_soa = fused_data[4]
        with pytest.raises(ValueError, match="uab_invariant"):
            _make_workspace(fused_data, uab_invariant_soa=uab_inv_soa.T)

    def test_wrong_utg_t_n_samples(self, fused_data):
        _, _, _, utg_t, _, _ = fused_data
        ws = _make_workspace(fused_data)
        with pytest.raises(ValueError, match="utg_t"):
            accel.require().compute_lmm_chunk_c(
                ws, np.ascontiguousarray(utg_t[:, :10]), 1
            )


@requires_c
class TestFusedWorkspaceScalarValidation:
    """The kernel validates its scalar parameters."""

    def test_n_samples_too_small(self, fused_data):
        with pytest.raises(ValueError, match="n_samples"):
            _make_workspace(fused_data, n_samples=2)

    def test_l_min_zero(self, fused_data):
        with pytest.raises(ValueError, match="l_min"):
            _make_workspace(fused_data, l_min=0.0)

    def test_l_max_le_l_min(self, fused_data):
        with pytest.raises(ValueError, match="l_min"):
            _make_workspace(fused_data, l_min=1.0, l_max=1.0)

    def test_n_grid_too_small(self, fused_data):
        """The kernel enforces the same minimum the config layer does.

        Anchored on MIN_N_GRID so the Python bound and the C bound in
        validate_batch_params cannot drift apart silently.
        """
        with pytest.raises(ValueError, match="n_grid"):
            _make_workspace(fused_data, n_grid=MIN_N_GRID - 1)

    def test_n_refine_too_small(self, fused_data):
        with pytest.raises(ValueError, match="n_refine"):
            _make_workspace(fused_data, n_refine=0)

    @pytest.mark.parametrize(
        ("l_min", "l_max"),
        [(float("nan"), 1e5), (1e-5, float("nan")), (1e-5, float("inf"))],
    )
    def test_nonfinite_lambda_bounds_rejected(self, fused_data, l_min, l_max):
        with pytest.raises(ValueError, match="l_min"):
            _make_workspace(fused_data, l_min=l_min, l_max=l_max)

    def test_l_max_times_eigenvalue_overflow_rejected(self, fused_data):
        ev = fused_data[0].copy()
        ev[0] = 1e10
        with pytest.raises(ValueError, match="eigenvalues"):
            _make_workspace(fused_data, eigenvalues=ev, l_max=1e305)

    def test_non_positive_df_rejected(self):
        c = accel.require()
        n_samples, n_cvt = 4, 4
        n_inv = (n_cvt + 3) * (n_cvt + 2) // 2 - (n_cvt + 2)
        with pytest.raises(ValueError, match="n_samples"):
            c.create_workspace_c(
                np.ones(n_samples),
                np.zeros((n_inv, n_samples)),
                np.eye(n_samples, n_cvt),
                np.arange(n_samples, dtype=np.float64),
                n_samples,
                1e-5,
                1e5,
                10,
                20,
                1,
                n_cvt,
                lmm_mode=3,
                hi_eval_null=np.ones(n_samples),
            )


@requires_c
def test_exact_fit_infinite_fstat_matches_python_and_warn_path_is_ascii():
    """Exact fit with f_stat=+inf gives p_wald=0.0 without non-ASCII format crash."""
    from jamma.lmm.compute_numpy import compute_wald_numpy
    from jamma.lmm.uab import batch_compute_uab_numpy, compute_uab_invariant_soa

    n_samples, n_cvt = 4, 1
    evals = np.zeros(n_samples)
    UtW = np.array([[0.0], [0.0], [1.0], [1.0]])
    Uty = np.array([2.0**505, 0.0, 0.0, 0.0])
    utg_t = np.array([[1.0, 0.0, 0.0, 0.0]])

    c = accel.require()
    ws = c.create_workspace_c(
        evals,
        compute_uab_invariant_soa(UtW, Uty, n_cvt),
        UtW,
        Uty,
        n_samples,
        1e-5,
        1e5,
        10,
        20,
        1,
        n_cvt,
        lmm_mode=1,
    )
    c_res = c.compute_lmm_chunk_c(ws, utg_t, 1)
    py_res = compute_wald_numpy(
        n_cvt,
        evals,
        batch_compute_uab_numpy(n_cvt, UtW, Uty, utg_t),
        n_samples,
        1e-5,
        1e5,
        10,
        20,
    )
    assert c_res["pwalds"][0] == 0.0
    assert py_res["pwalds"][0] == 0.0
    np.testing.assert_allclose(c_res["betas"], py_res["betas"], rtol=1e-12)


@requires_c
def test_score_is_invariant_under_large_phenotype_rescaling():
    from jamma.lmm.stats import batch_calc_score_stats_numpy
    from jamma.lmm.uab import batch_compute_uab_numpy, compute_uab_invariant_soa

    n = 16
    w = np.ones((n, 1))
    x = np.tile([0.0, 2.0], n // 2)[None, :]
    y = x[0] - 1.0 + np.tile([-1.0, -1.0, 1.0, 1.0], n // 4)
    hi = np.ones(n)
    expected = batch_calc_score_stats_numpy(
        1, hi, batch_compute_uab_numpy(1, w, y, x), n
    )[2]
    for scale in (5e152, 1e153):
        scaled = y * scale
        ws = accel.require().create_workspace_c(
            np.zeros(n),
            compute_uab_invariant_soa(w, scaled, 1),
            w,
            scaled,
            n,
            1e-5,
            1e5,
            10,
            20,
            1,
            1,
            lmm_mode=3,
            hi_eval_null=hi,
        )
        native = accel.require().compute_lmm_chunk_c(ws, x, 1)["p_scores"]
        numpy_score = batch_calc_score_stats_numpy(
            1, hi, batch_compute_uab_numpy(1, w, scaled, x), n
        )[2]
        np.testing.assert_allclose(native, expected, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(numpy_score, expected, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("backend", ["numpy", pytest.param("native", marks=requires_c)])
def test_wald_preserves_finite_statistic_for_tiny_residuals(backend):
    from jamma.lmm.compute_numpy import compute_wald_numpy
    from jamma.lmm.uab import batch_compute_uab_numpy, compute_uab_invariant_soa

    n = 16
    df = n - 2
    x = np.tile([0.0, 2.0], n // 2)[None, :]
    scale = 1e-155
    y = scale * (0.1 * (x[0] - 1) + np.tile([-1.0, -1.0, 1.0, 1.0], n // 4))
    w = np.ones((n, 1))
    e = np.zeros(n)
    if backend == "native":
        c = accel.require()
        ws = c.create_workspace_c(
            e,
            compute_uab_invariant_soa(w, y, 1),
            w,
            y,
            n,
            1e-5,
            1e5,
            10,
            20,
            1,
            1,
            lmm_mode=1,
        )
        result = c.compute_lmm_chunk_c(ws, x, 1)
    else:
        result = compute_wald_numpy(
            1, e, batch_compute_uab_numpy(1, w, y, x), n, 1e-5, 1e5, 10, 20
        )
    assert result["pwalds"][0] == pytest.approx(0.7138870138622673)
    assert result["ses"][0] / scale == pytest.approx(1 / np.sqrt(df))
