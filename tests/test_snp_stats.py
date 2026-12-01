"""Tests for jlinalg compute_snp_stats_chunk C kernel and fallback."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from jamma.jlinalg import HAS_C_EXTENSION, blas_backend, compute_snp_stats_chunk

pytestmark = pytest.mark.tier0


def _python_reference(data, compute_hwe=False):
    """Pure-Python reference implementation for validation.

    Always computes in float64 to match the C kernel's double-precision
    accumulation (C kernel always accumulates in double regardless of input dtype).
    """
    import warnings

    data64 = data.astype(np.float64)
    mc = np.sum(np.isnan(data64), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(data64, axis=0)
        v = np.nanvar(data64, axis=0)
    m = np.nan_to_num(m, nan=0.0)
    v = np.nan_to_num(v, nan=0.0)
    result = {"means": m, "miss_counts": mc, "vars": v}
    if compute_hwe:
        valid = ~np.isnan(data)
        result["n_aa"] = np.sum((data == 0) & valid, axis=0)
        result["n_ab"] = np.sum((data == 1) & valid, axis=0)
        result["n_bb"] = np.sum((data == 2) & valid, axis=0)
    return result


class TestSnpStatsC:
    """Test C kernel parity with Python reference."""

    @pytest.fixture
    def genotypes_f32(self):
        """Known genotype chunk: 5 samples x 4 SNPs with NaN."""
        return np.array(
            [
                [0.0, 1.0, 2.0, np.nan],
                [1.0, 1.0, 0.0, np.nan],
                [2.0, 0.0, 1.0, np.nan],
                [0.0, 2.0, np.nan, np.nan],
                [1.0, 1.0, 1.0, np.nan],
            ],
            dtype=np.float32,
        )

    @pytest.fixture
    def genotypes_f64(self, genotypes_f32):
        return genotypes_f32.astype(np.float64)

    def _call(self, data, compute_hwe=False):
        n_snps = data.shape[1]
        means = np.zeros(n_snps, dtype=np.float64)
        miss = np.zeros(n_snps, dtype=np.intp)
        vari = np.zeros(n_snps, dtype=np.float64)
        naa = nab = nbb = None
        if compute_hwe:
            naa = np.zeros(n_snps, dtype=np.int64)
            nab = np.zeros(n_snps, dtype=np.int64)
            nbb = np.zeros(n_snps, dtype=np.int64)
        compute_snp_stats_chunk(data, means, miss, vari, naa, nab, nbb)
        return means, miss, vari, naa, nab, nbb

    def test_float32_parity(self, genotypes_f32):
        ref = _python_reference(genotypes_f32)
        means, miss, vari, _, _, _ = self._call(genotypes_f32)
        assert_allclose(means, ref["means"], rtol=1e-14)
        np.testing.assert_array_equal(miss, ref["miss_counts"])
        assert_allclose(vari, ref["vars"], rtol=1e-14)

    def test_float64_parity(self, genotypes_f64):
        ref = _python_reference(genotypes_f64)
        means, miss, vari, _, _, _ = self._call(genotypes_f64)
        assert_allclose(means, ref["means"], rtol=1e-14)
        np.testing.assert_array_equal(miss, ref["miss_counts"])
        assert_allclose(vari, ref["vars"], rtol=1e-14)

    def test_dtype_parity(self, genotypes_f32, genotypes_f64):
        m32, mc32, v32, _, _, _ = self._call(genotypes_f32)
        m64, mc64, v64, _, _, _ = self._call(genotypes_f64)
        assert_allclose(m32, m64, rtol=1e-14)
        np.testing.assert_array_equal(mc32, mc64)
        assert_allclose(v32, v64, rtol=1e-14)

    def test_all_nan(self):
        data = np.full((10, 3), np.nan, dtype=np.float32)
        means, miss, vari, _, _, _ = self._call(data)
        assert_allclose(means, [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(miss, [10, 10, 10])
        assert_allclose(vari, [0.0, 0.0, 0.0])

    def test_hwe_counts(self, genotypes_f32):
        ref = _python_reference(genotypes_f32, compute_hwe=True)
        _, _, _, naa, nab, nbb = self._call(genotypes_f32, compute_hwe=True)
        # compute_hwe=True must populate all three count arrays.
        assert naa is not None
        assert nab is not None
        assert nbb is not None
        np.testing.assert_array_equal(naa, ref["n_aa"])
        np.testing.assert_array_equal(nab, ref["n_ab"])
        np.testing.assert_array_equal(nbb, ref["n_bb"])
        # HWE counts sum to n_valid
        n_valid = genotypes_f32.shape[0] - np.sum(np.isnan(genotypes_f32), axis=0)
        np.testing.assert_array_equal(naa + nab + nbb, n_valid)

    def test_rectangular_chunk(self):
        """Non-square chunk catches stride bugs."""
        rng = np.random.default_rng(42)
        data = rng.choice(
            [0.0, 1.0, 2.0, np.nan], size=(7, 13), p=[0.3, 0.4, 0.2, 0.1]
        ).astype(np.float32)
        ref = _python_reference(data, compute_hwe=True)
        means, miss, vari, naa, nab, nbb = self._call(data, compute_hwe=True)
        assert_allclose(means, ref["means"], rtol=1e-14)
        np.testing.assert_array_equal(miss, ref["miss_counts"])
        assert_allclose(vari, ref["vars"], rtol=1e-14)
        np.testing.assert_array_equal(naa, ref["n_aa"])
        np.testing.assert_array_equal(nab, ref["n_ab"])
        np.testing.assert_array_equal(nbb, ref["n_bb"])

    def test_no_hwe(self, genotypes_f32):
        """Passing None for HWE arrays works without error."""
        means, miss, vari, naa, nab, nbb = self._call(genotypes_f32, compute_hwe=False)
        assert naa is None
        assert nab is None
        assert nbb is None
        assert means.shape == (4,)

    # Gated on the forced fallback alone: an extension that failed to build
    # must still fail here rather than skip.
    @pytest.mark.skipif(
        blas_backend == "numpy-fallback-forced",
        reason="JAMMA_FORCE_NUMPY_FALLBACK keeps the extension out by design",
    )
    def test_c_extension_loaded(self):
        """Verify C extension is available (not fallback)."""
        assert HAS_C_EXTENSION, "C extension not loaded; tests need compiled _jlinalg"

    def test_single_sample(self):
        """Edge case: single sample per SNP."""
        data = np.array([[1.0, 0.0, 2.0]], dtype=np.float32)
        means, miss, vari, _, _, _ = self._call(data)
        assert_allclose(means, [1.0, 0.0, 2.0])
        assert_allclose(vari, [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(miss, [0, 0, 0])

    def test_fortran_order_input(self):
        """Non-contiguous (Fortran-order) input handled by C wrapper."""
        data_c = np.array([[0.0, 1.0], [2.0, 0.0], [1.0, 1.0]], dtype=np.float32)
        data_f = np.asfortranarray(data_c)
        assert not data_f.flags["C_CONTIGUOUS"]
        means_c, miss_c, var_c, _, _, _ = self._call(data_c)
        means_f, miss_f, var_f, _, _, _ = self._call(data_f)
        assert_allclose(means_c, means_f)
        np.testing.assert_array_equal(miss_c, miss_f)
        assert_allclose(var_c, var_f)

    def test_single_snp(self):
        """Edge case: single SNP column."""
        data = np.array([[0.0], [1.0], [2.0], [np.nan]], dtype=np.float32)
        means, miss, vari, _, _, _ = self._call(data)
        assert_allclose(means, [1.0])
        assert miss[0] == 1


@pytest.mark.skipif(not HAS_C_EXTENSION, reason="error paths guard the C wrapper")
class TestSnpStatsErrorPaths:
    """Every rejecting exit of the C wrapper raises and leaks no references.

    These exercise the single goto-cleanup unwind: each error path must
    release a_data plus any output arrays already coerced, and discard
    (never commit) the INOUT writeback copies.
    """

    def _outs(self, n_snps, hwe=False):
        means = np.zeros(n_snps, dtype=np.float64)
        miss = np.zeros(n_snps, dtype=np.intp)
        vari = np.zeros(n_snps, dtype=np.float64)
        if not hwe:
            return means, miss, vari, None, None, None
        naa = np.zeros(n_snps, dtype=np.int64)
        nab = np.zeros(n_snps, dtype=np.int64)
        nbb = np.zeros(n_snps, dtype=np.int64)
        return means, miss, vari, naa, nab, nbb

    def test_bad_dtype_rejected(self):
        data = np.zeros((4, 3), dtype=np.int32)
        with pytest.raises(TypeError, match="float32 or float64"):
            compute_snp_stats_chunk(data, *self._outs(3))

    def test_non_2d_rejected(self):
        data = np.zeros(12, dtype=np.float64)
        with pytest.raises(ValueError, match="must be 2-D"):
            compute_snp_stats_chunk(data, *self._outs(1))

    def test_mixed_hwe_none_rejected(self):
        data = np.zeros((4, 3), dtype=np.float64)
        means, miss, vari, naa, _, _ = self._outs(3, hwe=True)
        with pytest.raises(ValueError, match="all be arrays or all None"):
            compute_snp_stats_chunk(data, means, miss, vari, naa, None, None)

    def test_undersized_output_rejected(self):
        data = np.zeros((4, 5), dtype=np.float64)
        with pytest.raises(ValueError, match="at least 5"):
            compute_snp_stats_chunk(data, *self._outs(2))

    def test_undersized_hwe_rejected(self):
        data = np.zeros((4, 5), dtype=np.float64)
        means, miss, vari, _, _, _ = self._outs(5)
        naa = np.zeros(2, dtype=np.int64)
        nab = np.zeros(2, dtype=np.int64)
        nbb = np.zeros(2, dtype=np.int64)
        with pytest.raises(ValueError, match="HWE arrays must have at least 5"):
            compute_snp_stats_chunk(data, means, miss, vari, naa, nab, nbb)

    def test_error_paths_do_not_leak_refs(self):
        """Repeated rejection leaves the argument refcounts stable.

        A missed Py_XDECREF on any goto-cleanup branch would grow the
        refcount of a re-used argument monotonically; a double-DECREF would
        crash. Re-use the same arrays across many failing calls and assert
        their refcounts do not drift.
        """
        import sys

        data = np.zeros((4, 5), dtype=np.float64)
        means, miss, vari, _, _, _ = self._outs(2)  # undersized -> always rejects

        def counts():
            return (
                sys.getrefcount(data),
                sys.getrefcount(means),
                sys.getrefcount(miss),
                sys.getrefcount(vari),
            )

        for _ in range(3):  # warm up any interning
            with pytest.raises(ValueError):
                compute_snp_stats_chunk(data, means, miss, vari, None, None, None)
        before = counts()
        for _ in range(50):
            with pytest.raises(ValueError):
                compute_snp_stats_chunk(data, means, miss, vari, None, None, None)
        assert counts() == before, "error path leaked or over-released a reference"

    def test_success_still_writes_outputs(self):
        """The refactor preserves the success path: outputs are populated."""
        data = np.array([[0.0], [1.0], [2.0], [np.nan]], dtype=np.float64)
        means, miss, vari, _, _, _ = self._outs(1)
        compute_snp_stats_chunk(data, means, miss, vari, None, None, None)
        assert_allclose(means, [1.0])
        assert miss[0] == 1


def test_numpy_fallback_means_float32_input_in_double():
    """The fallback matches the C kernel: float32 genotypes give float64 means."""
    from jamma.jlinalg._snp_stats import compute_snp_stats_chunk as fallback

    rng = np.random.default_rng(7)
    data = rng.integers(0, 3, size=(1001, 6)).astype(np.float64)
    data[::13, 2] = np.nan

    def means_of(chunk):
        means = np.empty(6)
        fallback(chunk, means, np.empty(6, dtype=np.intp), np.empty(6))
        return means

    np.testing.assert_array_equal(means_of(data.astype(np.float32)), means_of(data))


def test_numpy_fallback_variances_float32_input_in_double():
    """The fallback matches the C kernel: float32 genotypes give float64 variances."""
    from jamma.jlinalg._snp_stats import compute_snp_stats_chunk as fallback

    rng = np.random.default_rng(7)
    data = rng.integers(0, 3, size=(1001, 6)).astype(np.float64)
    data[::13, 2] = np.nan

    def variances_of(chunk):
        variances = np.empty(6)
        fallback(chunk, np.empty(6), np.empty(6, dtype=np.intp), variances)
        return variances

    np.testing.assert_array_equal(
        variances_of(data.astype(np.float32)), variances_of(data)
    )


def test_numpy_fallback_is_independent_of_memory_order():
    """The fallback matches the C kernel: equal values give equal statistics.

    NumPy sums a C-ordered and a Fortran-ordered array in different orders, so
    the matrix and PLINK readers would otherwise disagree in the last bits.
    """
    from jamma.jlinalg._snp_stats import compute_snp_stats_chunk as fallback

    rng = np.random.default_rng(7)
    data = rng.integers(0, 3, size=(1001, 6)).astype(np.float64)
    data[::13, 2] = np.nan

    def stats_of(chunk):
        means, variances = np.empty(6), np.empty(6)
        fallback(chunk, means, np.empty(6, dtype=np.intp), variances)
        return means, variances

    layouts = {
        "C": data,
        "strided": np.repeat(data, 2, axis=1)[:, ::2],
    }
    expected = stats_of(np.asfortranarray(data))
    for name, chunk in layouts.items():
        means, variances = stats_of(chunk)
        np.testing.assert_array_equal(means, expected[0], err_msg=name)
        np.testing.assert_array_equal(variances, expected[1], err_msg=name)


def test_hard_call_mean_is_correctly_rounded_whatever_the_first_genotype():
    """An allele count exactly at the MAF threshold must not round below it."""
    from jamma.genotype.snp_filter import compute_snp_filter_mask
    from jamma.jlinalg import _snp_stats

    rng = np.random.default_rng(11)
    data = rng.integers(0, 3, size=(1940, 40)).astype(np.float64)
    data[0] = rng.integers(1, 3, size=40)  # a nonzero first genotype
    data[::17, 3] = np.nan
    boundary = np.zeros(100)
    boundary[:10] = 1.0  # MAF exactly 0.05, first sample a het
    valid = ~np.isnan(data)
    expected = np.where(valid, data, 0).sum(axis=0) / valid.sum(axis=0)
    for kernel in (compute_snp_stats_chunk, _snp_stats.compute_snp_stats_chunk):
        means = np.empty(40)
        kernel(data, means, np.empty(40, dtype=np.intp), np.empty(40))
        np.testing.assert_array_equal(means, expected)

        stats = np.empty(1), np.empty(1, dtype=np.intp), np.empty(1)
        kernel(boundary.reshape(100, 1), *stats)
        keep, _afs, mafs = compute_snp_filter_mask(*stats, 100, 0.05, 1.0)
        assert mafs[0] == 0.05
        assert keep[0]


def test_constant_fractional_dosage_variance():
    from jamma.jlinalg import _snp_stats

    values = np.full((100, 3), 20 / 255)
    values[:7, 1] = np.nan
    values[-1, 2] += 1e-9
    for kernel in (compute_snp_stats_chunk, _snp_stats.compute_snp_stats_chunk):
        means, misses, variances = np.empty(3), np.empty(3, dtype=np.intp), np.empty(3)
        kernel(values, means, misses, variances)
        np.testing.assert_array_equal(misses, [0, 7, 0])
        np.testing.assert_array_equal(variances[:2], [0.0, 0.0])
        np.testing.assert_allclose(variances[2], np.nanvar(values[:, 2]), rtol=1e-7)


@pytest.mark.parametrize("precision", ["f4", "f8"])
def test_fallback_accepts_non_native_float_byte_order(precision):
    from jamma.jlinalg._snp_stats import compute_snp_stats_chunk as fallback

    dtype = np.dtype(precision).newbyteorder("S")
    data = np.array([[0, 1], [2, 2]], dtype=dtype)
    means, misses, variances = np.empty(2), np.empty(2, dtype=np.intp), np.empty(2)
    fallback(data, means, misses, variances)
    np.testing.assert_array_equal(means, [1.0, 1.5])
    np.testing.assert_array_equal(misses, [0, 0])
    np.testing.assert_array_equal(variances, [1.0, 0.25])


def test_oversized_output_buffers_and_keyword_args_and_inf_parity():
    from jamma.jlinalg import _snp_stats

    data = np.array([[0.0, np.inf], [2.0, 1.0]], dtype=np.float64)
    for kernel in (compute_snp_stats_chunk, _snp_stats.compute_snp_stats_chunk):
        means = np.full(5, -7.0)
        misses = np.full(5, -7, dtype=np.intp)
        variances = np.full(5, -7.0)
        kernel(
            data=data,
            means=means,
            miss_counts=misses,
            variances=variances,
            n_aa=None,
            n_ab=None,
            n_bb=None,
        )
        assert means[0] == 1.0
        assert np.isposinf(means[1])
        assert variances[0] == 1.0
        assert np.isnan(variances[1])
        np.testing.assert_array_equal(means[2:], [-7.0, -7.0, -7.0])
