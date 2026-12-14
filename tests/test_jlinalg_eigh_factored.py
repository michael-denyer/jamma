"""``jamma.jlinalg.eigh_factored``: eigenvectors as two vendor-computed factors.

The eigenvector matrix is ``U = q_t.T @ s_t.T``. Its columns are only unique
up to sign and to rotation inside a repeated eigenvalue, so every check here
is an invariant of the decomposition, never a comparison of U's entries.
"""

from __future__ import annotations

import mpmath
import numpy as np
import pytest

from jamma import jlinalg
from jamma.jlinalg import HAS_C_EXTENSION, blas_has_eigh_factored, eigh_factored

pytestmark = pytest.mark.tier0

_HAS_FACTORED = HAS_C_EXTENSION and bool(blas_has_eigh_factored)
needs_vendor_dsyrdb = pytest.mark.skipif(
    not _HAS_FACTORED,
    reason="vendor DSYRDB and DSTEDC required; MKL-ILP64 exports them",
)


def _kinship(n: int, n_snps: int, seed: int) -> np.ndarray:
    """A centred genotype kinship; rank-deficient when ``n_snps < n``."""
    rng = np.random.default_rng(seed)
    genotypes = rng.binomial(2, rng.uniform(0.1, 0.9, size=n_snps), size=(n, n_snps))
    centred = genotypes - genotypes.mean(axis=0)
    return np.ascontiguousarray(centred @ centred.T / n_snps)


_SMALL = [(4, 9), (5, 3), (17, 40), (64, 20)]
_LARGER = [(200, 500), (300, 120)]
"""(samples, SNPs). Narrow bands are tried on the small ones only: DSYRDB at
band width 2 is two orders of magnitude slower than at 8."""


def _assert_decomposes(K: np.ndarray, values, q_t, s_t) -> None:
    n = len(K)
    U = q_t.T @ s_t.T
    scale = max(1.0, float(np.abs(K).max()))
    assert np.all(np.diff(values) >= 0), "eigenvalues must ascend"
    assert np.abs(K @ U - U * values).max() <= 200 * n * np.finfo(float).eps * scale
    assert np.abs(U.T @ U - np.eye(n)).max() <= 200 * n * np.finfo(float).eps
    assert np.abs(q_t @ q_t.T - np.eye(n)).max() <= 200 * n * np.finfo(float).eps


@needs_vendor_dsyrdb
class TestFactoredDecomposition:
    @pytest.mark.parametrize(
        ("n", "n_snps", "band_width"),
        [
            *((n, snps, kd) for n, snps in _SMALL for kd in (1, 2, 8, 256)),
            *((n, snps, kd) for n, snps in _LARGER for kd in (8, 256)),
        ],
    )
    def test_factors_decompose_the_matrix(self, n, n_snps, band_width):
        K = _kinship(n, n_snps, seed=n + n_snps)
        values, q_t, s_t = eigh_factored(K.copy(), band_width=band_width)
        _assert_decomposes(K, values, q_t, s_t)

    @pytest.mark.parametrize("n", [4, 5, 9, 33])
    def test_band_width_at_and_past_the_matrix_order_is_clamped(self, n):
        """DSYRDB returns a wrong Q with info 0 at band width 1 and n - 1."""
        K = _kinship(n, 3 * n, seed=n)
        for band_width in (n - 2, n - 1, n, n + 7):
            values, q_t, s_t = eigh_factored(K.copy(), band_width=band_width)
            _assert_decomposes(K, values, q_t, s_t)

    def test_eigenvalues_match_a_fifty_digit_reference(self):
        n = 24
        K = _kinship(n, 60, seed=7)
        with mpmath.workdps(50):
            exact = mpmath.eigsy(mpmath.matrix(K.tolist()), eigvals_only=True)
            reference = np.sort([float(value) for value in exact])
        values, _, _ = eigh_factored(K.copy())
        np.testing.assert_allclose(
            values, reference, rtol=0, atol=64 * np.finfo(float).eps * reference[-1]
        )

    def test_rank_deficient_kinship_has_its_null_space_at_zero(self):
        n, n_snps = 120, 30
        K = _kinship(n, n_snps, seed=11)
        values, q_t, s_t = eigh_factored(K.copy())
        _assert_decomposes(K, values, q_t, s_t)
        n_null = n - n_snps
        assert np.abs(values[:n_null]).max() <= 1e-12 * values[-1]
        assert values[n_null] > 1e-6 * values[-1]

    def test_only_the_lower_triangle_is_read(self):
        n = 40
        K = _kinship(n, 90, seed=5)
        poisoned = K.copy()
        poisoned[np.triu_indices(n, 1)] = 1e300
        values, q_t, s_t = eigh_factored(poisoned)
        _assert_decomposes(K, values, q_t, s_t)

    def test_first_factor_is_written_over_the_input(self):
        K = _kinship(32, 80, seed=2)
        work = K.copy()
        _, q_t, s_t = eigh_factored(work)
        assert q_t is work
        assert s_t.shape == work.shape
        assert s_t.flags.c_contiguous

    def test_agrees_with_the_product_route(self):
        K = _kinship(150, 400, seed=13)
        values, _, _ = eigh_factored(K.copy())
        dense_values, _, _ = jlinalg.eigh(K.copy())
        np.testing.assert_allclose(
            values, dense_values, rtol=0, atol=1e-13 * dense_values.max()
        )

    def test_vendor_lapack_kill_switch_refuses_the_route(self, monkeypatch):
        monkeypatch.setenv("JLINALG_NO_VENDOR_LAPACK", "1")
        with pytest.raises(RuntimeError, match="vendor DSYRDB"):
            eigh_factored(_kinship(16, 40, seed=1))


@pytest.mark.skipif(
    _HAS_FACTORED, reason="a host with vendor DSYRDB computes instead of refusing"
)
def test_refuses_without_vendor_dsyrdb():
    with pytest.raises(RuntimeError, match="vendor DSYRDB"):
        eigh_factored(_kinship(16, 40, seed=1))


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: np.zeros((4, 5)), "square"),
        (lambda: np.zeros(4), "2-D"),
        (lambda: np.eye(3), "at least 4"),
        (lambda: np.eye(6, dtype=np.float32), "float64"),
        (lambda: np.asfortranarray(_kinship(6, 9, seed=1)), "C-contiguous"),
    ],
)
def test_rejects_input_the_vendor_routines_cannot_take(make, message):
    with pytest.raises(ValueError, match=message):
        eigh_factored(make())


def test_rejects_a_read_only_matrix():
    K = _kinship(6, 9, seed=1)
    K.flags.writeable = False
    with pytest.raises(ValueError, match="writeable"):
        eigh_factored(K)


@pytest.mark.parametrize("band_width", [0, -3])
def test_rejects_a_band_width_below_one(band_width):
    with pytest.raises(ValueError, match="band_width"):
        eigh_factored(_kinship(6, 9, seed=1), band_width=band_width)
