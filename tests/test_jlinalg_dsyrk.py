"""Tests for jlinalg dsyrk (symmetric rank-k update).

Tests cover:
- Correctness vs NumPy reference at multiple sizes (BL3-05)
- Bitwise symmetry of dsyrk result (BL3-06)
- Boundary sizes (tests.builders.BOUNDARY_SIZES)
- Zero-dimension edge cases (N=0, K=0)
- Throughput benchmark scaffold (skipped until C extension)
- Input validation: ValueError on bad shapes

Run with -n0 to avoid parallel interference with OpenMP threading tests:
    uv run pytest tests/test_jlinalg_dsyrk.py -x -n0 -v
"""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pytest

from jamma.jlinalg import HAS_C_EXTENSION, _dsyrk, dsyrk, mirror_lower
from tests.builders import BOUNDARY_SIZES

pytestmark = pytest.mark.tier0


def _dsyrk_numpy(
    X: np.ndarray,
    *,
    out: np.ndarray | None = None,
    beta: float = 0.0,
    mirror: bool = True,
) -> np.ndarray:
    """The public ``dsyrk`` contract with the NumPy backend, whatever is bound."""
    _dsyrk.validate(X, out, beta, mirror)
    return _dsyrk.numpy_impl(X, out=out, beta=beta, mirror=mirror)


_BOTH_BACKENDS = pytest.mark.parametrize(
    "impl", [dsyrk, _dsyrk_numpy], ids=["bound", "numpy"]
)


def _reference_dsyrk(X: np.ndarray) -> np.ndarray:
    """Reference dsyrk: compute X @ X.T via np.dot."""
    X64 = X.astype(np.float64, copy=False)
    return np.dot(X64, X64.T)


class TestDsyrkCorrectness:
    """dsyrk(X) must match np.dot(X, X.T) within rtol=1e-12 at various sizes."""

    @pytest.mark.parametrize("N", [1, 10, 100, 1000])
    @pytest.mark.parametrize("K", [1, 50, 200])
    def test_correctness_parametrized(self, N: int, K: int) -> None:
        """dsyrk(X) matches np.dot(X, X.T) for shape (N, K)."""
        rng = np.random.default_rng(42 + N * 1000 + K)
        X = rng.standard_normal((N, K))
        result = dsyrk(X)
        expected = _reference_dsyrk(X)
        npt.assert_allclose(
            result,
            expected,
            rtol=1e-12,
            atol=1e-12,
            err_msg=f"dsyrk mismatch at N={N}, K={K}",
        )

    def test_rectangular_tall_skinny(self) -> None:
        """Tall skinny X: N=500, K=5."""
        rng = np.random.default_rng(42)
        X = rng.standard_normal((500, 5))
        result = dsyrk(X)
        expected = _reference_dsyrk(X)
        npt.assert_allclose(result, expected, rtol=1e-12)

    def test_rectangular_wide(self) -> None:
        """Wide X: N=10, K=300."""
        rng = np.random.default_rng(43)
        X = rng.standard_normal((10, 300))
        result = dsyrk(X)
        expected = _reference_dsyrk(X)
        npt.assert_allclose(result, expected, rtol=1e-12)

    def test_output_shape(self) -> None:
        """Output shape is (N, N) for any input (N, K)."""
        rng = np.random.default_rng(44)
        X = rng.standard_normal((37, 19))
        result = dsyrk(X)
        assert result.shape == (37, 37)

    def test_output_dtype(self) -> None:
        """Output dtype is float64."""
        rng = np.random.default_rng(45)
        X = rng.standard_normal((10, 5))
        result = dsyrk(X)
        assert result.dtype == np.float64

    def test_float32_input_promoted(self) -> None:
        """float32 input is promoted to float64 before computation."""
        rng = np.random.default_rng(46)
        X = rng.standard_normal((20, 10)).astype(np.float32)
        result = dsyrk(X)
        expected = _reference_dsyrk(X)
        assert result.dtype == np.float64
        npt.assert_allclose(result, expected, rtol=1e-5)

    def test_identity_input(self) -> None:
        """dsyrk(I_n) == I_n for NxN identity (square case K==N)."""
        eye10 = np.eye(10)
        result = dsyrk(eye10)
        npt.assert_allclose(result, np.eye(10), rtol=1e-14)

    def test_zero_input(self) -> None:
        """dsyrk(zeros) == zeros."""
        X = np.zeros((10, 5))
        result = dsyrk(X)
        npt.assert_array_equal(result, np.zeros((10, 10)))

    def test_single_row(self) -> None:
        """N=1, K=100: result is 1x1 scalar (sum of squares)."""
        rng = np.random.default_rng(47)
        X = rng.standard_normal((1, 100))
        result = dsyrk(X)
        expected = np.sum(X**2).reshape(1, 1)
        npt.assert_allclose(result, expected, rtol=1e-12)


class TestDsyrkSymmetry:
    """dsyrk result must be bitwise symmetric: result[i,j] == result[j,i]."""

    @pytest.mark.parametrize("N", [1, 10, 100, 1000])
    def test_bitwise_symmetric(self, N: int) -> None:
        """result == result.T (bitwise equality via assert_array_equal)."""
        rng = np.random.default_rng(99 + N)
        X = rng.standard_normal((N, max(1, N // 2)))
        result = dsyrk(X)
        npt.assert_array_equal(
            result,
            result.T,
            err_msg=(
                f"dsyrk result at N={N} is not bitwise symmetric. "
                "Upper triangle must equal lower triangle exactly."
            ),
        )

    def test_symmetric_after_blocking(self) -> None:
        """Symmetry holds across several blocking passes (N=300, K=400)."""
        rng = np.random.default_rng(99)
        X = rng.standard_normal((300, 400))
        result = dsyrk(X)
        npt.assert_array_equal(result, result.T)

    def test_symmetric_non_square_input(self) -> None:
        """Symmetry holds for tall (N=7, K=3) and wide (N=3, K=7) inputs."""
        rng = np.random.default_rng(100)
        for N, K in [(7, 3), (3, 7), (13, 100)]:
            X = rng.standard_normal((N, K))
            result = dsyrk(X)
            npt.assert_array_equal(
                result,
                result.T,
                err_msg=f"dsyrk not symmetric for N={N}, K={K}",
            )


class TestDsyrkBoundary:
    """Boundary sizes to catch packing overruns and tail-handling bugs."""

    @pytest.mark.parametrize("size", BOUNDARY_SIZES)
    def test_boundary_square(self, size: int) -> None:
        """Square input (N=K=size): result matches np.dot(X, X.T)."""
        rng = np.random.default_rng(42 + size)
        X = rng.standard_normal((size, size))
        result = dsyrk(X)
        expected = _reference_dsyrk(X)
        rtol = 1e-9 if size >= 256 else 1e-12
        npt.assert_allclose(
            result,
            expected,
            rtol=rtol,
            atol=1e-12,
            err_msg=f"dsyrk boundary mismatch at size={size}",
        )

    @pytest.mark.parametrize("size", BOUNDARY_SIZES)
    def test_boundary_fixed_k(self, size: int) -> None:
        """N=size, K=100: result matches np.dot(X, X.T)."""
        rng = np.random.default_rng(99 + size)
        X = rng.standard_normal((size, 100))
        result = dsyrk(X)
        expected = _reference_dsyrk(X)
        rtol = 1e-9 if size >= 256 else 1e-12
        npt.assert_allclose(
            result,
            expected,
            rtol=rtol,
            atol=1e-12,
            err_msg=f"dsyrk boundary mismatch at size={size}, K=100",
        )

    def test_mr_boundary_avx2(self) -> None:
        """N = 5, 6, 7 with K=256."""
        rng = np.random.default_rng(200)
        for N in [5, 6, 7]:
            X = rng.standard_normal((N, 256))
            result = dsyrk(X)
            expected = _reference_dsyrk(X)
            npt.assert_allclose(
                result, expected, rtol=1e-10, err_msg=f"dsyrk boundary N={N}"
            )

    def test_mr_boundary_neon(self) -> None:
        """N = 7, 8, 9 with K=256."""
        rng = np.random.default_rng(201)
        for N in [7, 8, 9]:
            X = rng.standard_normal((N, 256))
            result = dsyrk(X)
            expected = _reference_dsyrk(X)
            npt.assert_allclose(
                result, expected, rtol=1e-10, err_msg=f"dsyrk boundary N={N}"
            )

    def test_mc_boundary_avx2(self) -> None:
        """N = 71, 72, 73 with K=256."""
        rng = np.random.default_rng(202)
        for N in [71, 72, 73]:
            X = rng.standard_normal((N, 256))
            result = dsyrk(X)
            expected = _reference_dsyrk(X)
            npt.assert_allclose(
                result, expected, rtol=1e-10, err_msg=f"dsyrk boundary N={N}"
            )

    def test_kc_boundary(self) -> None:
        """K = 255, 256, 257 with N=72."""
        rng = np.random.default_rng(203)
        for K in [255, 256, 257]:
            X = rng.standard_normal((72, K))
            result = dsyrk(X)
            expected = _reference_dsyrk(X)
            npt.assert_allclose(
                result, expected, rtol=1e-10, err_msg=f"dsyrk boundary K={K}"
            )

    def test_prime_dimensions(self) -> None:
        """N=97, K=131 (both prime, no clean blocking)."""
        rng = np.random.default_rng(204)
        X = rng.standard_normal((97, 131))
        result = dsyrk(X)
        expected = _reference_dsyrk(X)
        npt.assert_allclose(result, expected, rtol=1e-10)


class TestDsyrkZero:
    """Zero-dimension edge cases for dsyrk."""

    def test_n_zero(self) -> None:
        """N=0: result has shape (0, 0)."""
        X = np.empty((0, 5), dtype=np.float64)
        result = dsyrk(X)
        assert result.shape == (0, 0)
        assert result.dtype == np.float64

    def test_k_zero(self) -> None:
        """K=0: result has shape (N, N) and is all zeros."""
        X = np.empty((5, 0), dtype=np.float64)
        result = dsyrk(X)
        assert result.shape == (5, 5)
        assert result.dtype == np.float64
        npt.assert_array_equal(result, np.zeros((5, 5)))

    @pytest.mark.skipif(
        not HAS_C_EXTENSION, reason="C extension required for allocator regression"
    )
    def test_native_k_zero_does_not_read_fresh_output_memory(self) -> None:
        """A fresh native output for K=0 is initialized, even after heap churn."""
        from jamma.jlinalg import _jlinalg

        if not _jlinalg.blas_has_dsyrk:
            pytest.skip("vendor DSYRK required for native-path regression")

        n = 23
        X = np.empty((n, 0), dtype=np.float64)
        expected = np.zeros((n, n), dtype=np.float64)
        for _ in range(32):
            dirty = np.full((n, n), np.nan, dtype=np.float64)
            del dirty
            result = _jlinalg.dsyrk(X)
            npt.assert_array_equal(result, expected)
            del result


class TestDsyrkValidation:
    """dsyrk must raise ValueError for non-2D inputs."""

    def test_1d_input_raises(self) -> None:
        """1-D input raises ValueError."""
        with pytest.raises(ValueError, match=r"2-D|2D|ndim"):
            dsyrk(np.ones(10))

    def test_3d_input_raises(self) -> None:
        """3-D input raises ValueError."""
        with pytest.raises(ValueError, match=r"2-D|2D|ndim"):
            dsyrk(np.ones((2, 3, 4)))

    def test_scalar_input_raises(self) -> None:
        """0-D (scalar) input raises ValueError."""
        with pytest.raises(ValueError, match=r"2-D|2D|ndim"):
            dsyrk(np.array(1.0))

    @pytest.mark.parametrize(
        "kwargs",
        [
            pytest.param({"beta": 1.0}, id="beta_without_out"),
            pytest.param({"mirror": False}, id="unmirrored_without_out"),
            pytest.param({"out": np.zeros((1, 1))}, id="out_shape_mismatch"),
            pytest.param(
                {"out": np.zeros((3, 3), dtype=np.float32)}, id="out_wrong_dtype"
            ),
            pytest.param({"out": np.zeros((3, 3), order="F")}, id="out_not_contiguous"),
        ],
    )
    def test_validation_error_identical_across_backends(self, kwargs) -> None:
        """A bad dsyrk call raises the same error text on both backends.

        dsyrk always validates once through ``_dsyrk.validate`` before either
        backend runs; this pins that invariant alongside dgemm's equivalent
        (Finding 5, review/03_jlinalg.md).
        """
        X = np.eye(3, dtype=np.float64)
        messages = set()
        for impl in (dsyrk, _dsyrk_numpy):
            with pytest.raises(ValueError) as excinfo:
                impl(X, **kwargs)
            messages.add(str(excinfo.value))
        assert len(messages) == 1, f"backends disagree on message: {messages}"


class TestDsyrkOutput:
    """dsyrk can update a caller-owned symmetric output buffer."""

    def test_accumulates_into_output(self) -> None:
        rng = np.random.default_rng(314)
        X = rng.standard_normal((12, 7))
        initial = rng.standard_normal((12, 12))
        initial = initial @ initial.T
        out = initial.copy()

        result = dsyrk(X, out=out, beta=1.0)

        assert result is out
        npt.assert_allclose(out, initial + X @ X.T, rtol=1e-12, atol=1e-14)
        npt.assert_array_equal(out, out.T)

    def test_beta_zero_overwrites_output(self) -> None:
        rng = np.random.default_rng(315)
        X = rng.standard_normal((8, 5))
        out = np.full((8, 8), np.nan)

        result = dsyrk(X, out=out)

        assert result is out
        npt.assert_allclose(out, X @ X.T, rtol=1e-12, atol=1e-14)

    @pytest.mark.skipif(
        not HAS_C_EXTENSION, reason="C extension required for native out regression"
    )
    def test_native_unaligned_out_is_rejected(self) -> None:
        """Native dsyrk must not replace an unaligned out array with a copy."""
        from jamma.jlinalg import _jlinalg

        if not _jlinalg.blas_has_dsyrk:
            pytest.skip("vendor DSYRK required for native-path regression")

        X = np.arange(12, dtype=np.float64).reshape(4, 3)
        storage = bytearray(4 + 4 * 4 * np.dtype(np.float64).itemsize)
        out = np.frombuffer(storage, dtype=np.float64, count=16, offset=4).reshape(4, 4)
        assert not out.flags["ALIGNED"]

        with pytest.raises(ValueError, match="aligned"):
            _jlinalg.dsyrk(X, out=out)

        with pytest.raises(ValueError, match="aligned"):
            dsyrk(X, out=out)

    def test_zero_width_input_scales_output(self) -> None:
        X = np.empty((6, 0), dtype=np.float64)
        out = np.eye(6, dtype=np.float64) * 4.0

        dsyrk(X, out=out, beta=0.25)

        npt.assert_array_equal(out, np.eye(6))

    def test_beta_without_output_raises(self) -> None:
        with pytest.raises(ValueError, match="beta requires out"):
            dsyrk(np.ones((3, 2)), beta=1.0)

    @pytest.mark.parametrize(
        ("out", "message"),
        [
            (np.empty(3, dtype=np.float64), "2-D"),
            (np.empty((3, 4), dtype=np.float64), "shape"),
            (np.empty((3, 3), dtype=np.float32), "float64"),
            (np.empty((3, 6), dtype=np.float64)[:, ::2], "C-contiguous"),
        ],
    )
    def test_invalid_output_raises(self, out: np.ndarray, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            dsyrk(np.ones((3, 2)), out=out)

    def test_readonly_output_raises(self) -> None:
        out = np.empty((3, 3), dtype=np.float64)
        out.flags.writeable = False
        with pytest.raises(ValueError, match="writeable"):
            dsyrk(np.ones((3, 2)), out=out)

    def test_non_array_output_raises(self) -> None:
        with pytest.raises(TypeError, match="numpy array"):
            dsyrk(np.ones((3, 2)), out=[[0.0] * 3] * 3)  # ty: ignore[invalid-argument-type]

    def test_output_is_keyword_only(self) -> None:
        with pytest.raises(TypeError):
            dsyrk(np.ones((3, 2)), np.empty((3, 3)))  # ty: ignore[too-many-positional-arguments]

    @pytest.mark.parametrize("beta", [0.0, 1.0, 2.0])
    def test_overlapping_output_matches_non_overlapping(self, beta: float) -> None:
        """Aliased or partially overlapping X and out must not corrupt results."""
        base = np.arange(16.0, dtype=np.float64).reshape(4, 4)
        base = base + base.T
        x_copy = base.ravel()[:8].reshape(4, 2).copy()
        expected = base.copy()
        dsyrk(x_copy, out=expected, beta=beta)

        out_c = base.copy()
        dsyrk(out_c.ravel()[:8].reshape(4, 2), out=out_c, beta=beta)
        npt.assert_allclose(out_c, expected, rtol=1e-12, atol=1e-14)

        out_np = base.copy()
        _dsyrk_numpy(out_np.ravel()[:8].reshape(4, 2), out=out_np, beta=beta)
        npt.assert_allclose(out_np, expected, rtol=1e-12, atol=1e-14)

    @pytest.mark.skipif(not HAS_C_EXTENSION, reason="C extension required")
    def test_native_beta_without_out_raises(self) -> None:
        from jamma.jlinalg import _jlinalg

        if not _jlinalg.blas_has_dsyrk:
            pytest.skip("vendor DSYRK required")
        with pytest.raises(ValueError, match="beta requires out"):
            _jlinalg.dsyrk(np.ones((4, 2)), beta=2.0)

    @pytest.mark.skipif(not HAS_C_EXTENSION, reason="C extension required")
    def test_native_unmirrored_without_out_raises(self) -> None:
        """A fresh native output would keep an uninitialised upper triangle."""
        from jamma.jlinalg import _jlinalg

        if not _jlinalg.blas_has_dsyrk:
            pytest.skip("vendor DSYRK required")
        with pytest.raises(ValueError, match="mirror=False requires out"):
            _jlinalg.dsyrk(np.ones((4, 2)), mirror=False)

    @pytest.mark.parametrize("beta", [0.0, 1.0, 2.0])
    def test_unmirrored_overlapping_output_matches_non_overlapping(
        self, beta: float
    ) -> None:
        base = np.arange(16.0, dtype=np.float64).reshape(4, 4)
        base = base + base.T
        x_copy = base.ravel()[:8].reshape(4, 2).copy()
        expected = base.copy()
        dsyrk(x_copy, out=expected, beta=beta, mirror=False)

        for impl in (dsyrk, _dsyrk_numpy):
            out = base.copy()
            impl(out.ravel()[:8].reshape(4, 2), out=out, beta=beta, mirror=False)
            npt.assert_allclose(np.tril(out), np.tril(expected), rtol=1e-12, atol=1e-14)


class TestDsyrkDeferredMirror:
    """``mirror=False`` defines the lower triangle only; ``mirror_lower`` ends it."""

    @_BOTH_BACKENDS
    @pytest.mark.parametrize(("beta", "value"), [(1.0, 1e154), (2.0, 1.0)])
    def test_upper_triangle_cannot_trigger_overflow(self, impl, beta, value) -> None:
        n = 16
        X = np.full((n, 1), value)
        out = np.ones((n, n))
        out[np.triu_indices(n, 1)] = 1e308

        with np.errstate(over="raise"):
            impl(X, out=out, beta=beta, mirror=False)

        npt.assert_array_equal(out[np.tril_indices(n)], value * value + beta)

    @_BOTH_BACKENDS
    def test_one_closing_mirror_matches_a_mirror_per_update(self, impl) -> None:
        """Deferring the mirror changes no bit of the result.

        Both runs reuse one output buffer and the same input arrays, so a
        vendor kernel that picks its code path from an address sees the same
        addresses twice.
        """
        rng = np.random.default_rng(2718)
        n = 700
        updates = [
            np.ascontiguousarray(rng.standard_normal((n, k))) for k in (5, 64, 1, 130)
        ]
        out = np.zeros((n, n))
        for X in updates:
            impl(X, out=out, beta=1.0)
        mirrored_every_update = out.copy()

        out[...] = 0.0
        for X in updates:
            impl(X, out=out, beta=1.0, mirror=False)
        mirror_lower(out)

        npt.assert_array_equal(out, mirrored_every_update)

    @_BOTH_BACKENDS
    @pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
    def test_lower_triangle_does_not_depend_on_the_upper(
        self, impl, beta: float
    ) -> None:
        """An unmirrored update never reads above the diagonal.

        That is what lets a caller skip the mirror between updates: whatever
        the upper triangle holds, NaN included, the lower triangle comes out
        the same bit for bit.
        """
        rng = np.random.default_rng(3141)
        n = 600
        X = np.ascontiguousarray(rng.standard_normal((n, 40)))
        start = rng.standard_normal((n, n))

        out = start.copy()
        impl(X, out=out, beta=beta, mirror=False)
        lower = np.tril(out)

        out[...] = start
        out[np.triu_indices(n, 1)] = np.nan
        impl(X, out=out, beta=beta, mirror=False)

        npt.assert_array_equal(np.tril(out), lower)
        npt.assert_allclose(
            lower, np.tril(X @ X.T + beta * start), rtol=1e-12, atol=1e-12
        )


class TestMirrorLower:
    """``mirror_lower`` copies the strict lower triangle onto the upper in place."""

    @pytest.mark.parametrize("n", [0, 1, 2, 511, 512, 513, 1100])
    def test_copies_the_strict_lower_triangle_up(self, n: int) -> None:
        rng = np.random.default_rng(1618 + n)
        C = rng.standard_normal((n, n))
        lower = np.tril(C)

        mirror_lower(C)

        npt.assert_array_equal(C, lower + np.tril(lower, -1).T)

    @pytest.mark.parametrize("shape", [(3,), (3, 4), (2, 3, 3)])
    def test_rejects_anything_but_a_square_matrix(self, shape) -> None:
        with pytest.raises(ValueError, match="square"):
            mirror_lower(np.zeros(shape))


class TestDsyrkFallback:
    """Test the NumPy fallback dsyrk (``_dsyrk_numpy``) directly.

    Always exercised, independent of whether the C extension is present.
    """

    def test_fallback_correctness(self) -> None:
        """Fallback matches reference for random (30, 20) input."""
        rng = np.random.default_rng(77)
        X = rng.standard_normal((30, 20))
        npt.assert_allclose(_dsyrk_numpy(X), _reference_dsyrk(X), rtol=1e-14)

    def test_fallback_symmetric(self) -> None:
        """Fallback result is bitwise symmetric."""
        rng = np.random.default_rng(78)
        X = rng.standard_normal((50, 30))
        result = _dsyrk_numpy(X)
        npt.assert_array_equal(result, result.T)

    def test_production_fallback_accumulates_into_output(self) -> None:
        """The production NumPy backend preserves the validated out contract."""
        X = np.arange(12, dtype=np.float64).reshape(4, 3)
        initial = np.eye(4, dtype=np.float64)
        out = initial.copy()

        result = _dsyrk_numpy(X, out=out, beta=0.5)

        assert result is out
        npt.assert_allclose(out, X @ X.T + 0.5 * initial, rtol=1e-14, atol=0.0)

    @pytest.mark.parametrize("n", [1, 2, 511, 512, 513, 1100])
    def test_production_fallback_accumulation_spans_tiles(self, n: int) -> None:
        """Row-block accumulation and tiled mirror agree with the reference.

        The accumulating path fills only the lower triangle and mirrors it up,
        both in tiles. These sizes straddle the mirror tile edge (512) and the
        row-block divisor, so a tile boundary that dropped or double-counted a
        strip would show up as an asymmetry or a wrong entry here.
        """
        rng = np.random.default_rng(1234 + n)
        X = np.ascontiguousarray(rng.standard_normal((n, 7)))
        initial = rng.standard_normal((n, n))
        initial = initial + initial.T

        out = initial.copy()
        result = _dsyrk_numpy(X, out=out, beta=1.0)

        npt.assert_allclose(result, initial + X @ X.T, rtol=1e-12, atol=1e-14)
        npt.assert_array_equal(result, result.T)

    def test_fallback_1d_raises(self) -> None:
        """Fallback raises ValueError on 1-D input."""
        with pytest.raises(ValueError, match=r"2-D|ndim"):
            _dsyrk_numpy(np.ones(10))

    def test_fallback_3d_raises(self) -> None:
        """Fallback raises ValueError on 3-D input."""
        with pytest.raises(ValueError, match=r"2-D|ndim"):
            _dsyrk_numpy(np.ones((2, 3, 4)))

    def test_via_jamma_jlinalg(self) -> None:
        """jamma.jlinalg.dsyrk produces correct results (fallback or C extension)."""
        rng = np.random.default_rng(79)
        X = rng.standard_normal((40, 25))
        result = dsyrk(X)
        expected = _reference_dsyrk(X)
        npt.assert_allclose(result, expected, rtol=1e-12)

    def test_fallback_rejects_non_array_output(self) -> None:
        """Fallback matches the native output type contract."""
        with pytest.raises(TypeError, match="numpy array"):
            _dsyrk_numpy(np.ones((3, 2)), out=[[0.0] * 3] * 3)  # ty: ignore[invalid-argument-type]

    def test_fallback_rejects_non_2d_output(self) -> None:
        """Fallback reports dimensionality before shape mismatch."""
        with pytest.raises(ValueError, match="2-D"):
            _dsyrk_numpy(np.ones((3, 2)), out=np.empty(3, dtype=np.float64))


@pytest.mark.skipif(
    not HAS_C_EXTENSION, reason="Thread safety test requires C extension"
)
class TestDsyrkThreadSafety:
    """Thread safety: dsyrk results must be identical for any OMP_NUM_THREADS."""

    def test_dsyrk_single_vs_multi_thread(self) -> None:
        """OMP_NUM_THREADS=1 and OMP_NUM_THREADS=4 give bitwise-identical dsyrk results.

        Runs each configuration in a separate subprocess so that the OpenMP
        runtime is initialised fresh with the correct thread count.
        """
        import os
        import subprocess
        import sys
        import textwrap

        script = textwrap.dedent("""
            import sys
            import numpy as np
            from jamma.jlinalg import dsyrk

            rng = np.random.default_rng(54321)
            X = rng.standard_normal((300, 200))
            C = dsyrk(X)
            sys.stdout.buffer.write(C.tobytes())
        """)

        env_single = {**os.environ, "OMP_NUM_THREADS": "1"}
        env_multi = {**os.environ, "OMP_NUM_THREADS": "4"}

        result_single = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            env=env_single,
            timeout=60,
        )
        result_multi = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            env=env_multi,
            timeout=60,
        )

        assert result_single.returncode == 0, (
            f"Single-thread subprocess failed: {result_single.stderr.decode()}"
        )
        assert result_multi.returncode == 0, (
            f"Multi-thread subprocess failed: {result_multi.stderr.decode()}"
        )

        C_single = np.frombuffer(result_single.stdout, dtype=np.float64).reshape(
            300, 300
        )
        C_multi = np.frombuffer(result_multi.stdout, dtype=np.float64).reshape(300, 300)

        from jamma.jlinalg import blas_backend

        if blas_backend == "MKL-ILP64":
            npt.assert_array_equal(
                C_multi,
                C_multi.T,
                err_msg="Multi-threaded MKL dsyrk output is not bitwise symmetric.",
            )
            npt.assert_allclose(
                C_single,
                C_multi,
                rtol=1e-11,
                atol=1e-11,
                err_msg=(
                    "MKL dsyrk results diverge beyond ULP rounding between "
                    "OMP_NUM_THREADS=1 and OMP_NUM_THREADS=4."
                ),
            )
        else:
            npt.assert_array_equal(
                C_single,
                C_multi,
                err_msg=(
                    "dsyrk results differ between OMP_NUM_THREADS=1 and "
                    "OMP_NUM_THREADS=4. This indicates a thread-safety bug in "
                    "the dsyrk implementation."
                ),
            )


@pytest.mark.skipif(
    not HAS_C_EXTENSION, reason="C extension required for throughput test"
)
def test_dsyrk_throughput() -> None:
    """VALID-06: vendor-dispatched dsyrk keeps pace with np.matmul(X, X.T).

    N=4000, K=2000 is a CI-sized proxy for the kinship workload
    (N=10000, K=5000 in bench_jlinalg.py). np.matmul already routes X @ X.T
    to the vendor syrk, so both calls reach the same library and the ratio
    is a routing regression gate, not a kernel contest. Measured on
    Accelerate-ILP64 (2026-09-23): idle ratio 1.00 to 1.22, and 0.86 to 1.37
    with two background BLAS loops mimicking ``-n 3``. The 0.5 floor clears
    every sample by 1.4x and still catches a serialised call.
    """
    import time

    from jamma.jlinalg import blas_backend, blas_has_dsyrk

    if not blas_has_dsyrk:
        pytest.skip(
            f"blas_backend={blas_backend}: jlinalg.dsyrk is the NumPy fallback, "
            "so the ratio would compare np.matmul with itself"
        )

    rng = np.random.default_rng(42)
    N = 4000
    K = 2000
    X = rng.standard_normal((N, K))

    _ = dsyrk(X)
    _ = np.matmul(X, X.T)

    n_iters = 3
    best_jlinalg = float("inf")
    for _ in range(n_iters):
        t0 = time.perf_counter()
        dsyrk(X)
        best_jlinalg = min(best_jlinalg, time.perf_counter() - t0)

    best_numpy = float("inf")
    for _ in range(n_iters):
        t0 = time.perf_counter()
        np.matmul(X, X.T)
        best_numpy = min(best_numpy, time.perf_counter() - t0)

    flops = 2.0 * N * N * K
    gflops_jlinalg = flops / best_jlinalg / 1e9
    gflops_numpy = flops / best_numpy / 1e9
    ratio = best_numpy / best_jlinalg

    print(
        f"\ndsyrk N={N}, K={K}: {gflops_jlinalg:.1f} GF ({best_jlinalg * 1e3:.0f} ms)"
    )
    print(f"np.matmul(X, X.T):  {gflops_numpy:.1f} GF ({best_numpy * 1e3:.0f} ms)")
    print(f"Ratio:              {ratio:.3f} (backend: {blas_backend})")

    assert ratio >= 0.5, (
        f"jlinalg dsyrk fell below the np.matmul throughput floor at N={N}, K={K} "
        f"on {blas_backend}: ratio={ratio:.3f}, jlinalg={gflops_jlinalg:.1f} GFLOPS, "
        f"numpy={gflops_numpy:.1f} GFLOPS"
    )
