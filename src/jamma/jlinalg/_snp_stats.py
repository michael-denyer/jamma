"""NumPy fallback for the native single-pass SNP statistics kernel."""

from __future__ import annotations

import warnings

import numpy as np


def compute_snp_stats_chunk(
    data: np.ndarray,
    means: np.ndarray,
    miss_counts: np.ndarray,
    variances: np.ndarray,
    n_aa: np.ndarray | None = None,
    n_ab: np.ndarray | None = None,
    n_bb: np.ndarray | None = None,
) -> None:
    """Compute per-SNP statistics into preallocated output arrays."""
    data = np.asarray(data)
    if data.dtype.type not in (np.float32, np.float64):
        raise TypeError("compute_snp_stats_chunk: data must be float32 or float64")
    if data.ndim != 2:
        raise ValueError("compute_snp_stats_chunk: data must be 2-D")
    n_hwe_none = sum(arr is None for arr in (n_aa, n_ab, n_bb))
    if n_hwe_none not in (0, 3):
        raise ValueError(
            "compute_snp_stats_chunk: n_aa, n_ab, n_bb must all be arrays or all None"
        )
    n_snps = data.shape[1]
    if means.size < n_snps or miss_counts.size < n_snps or variances.size < n_snps:
        raise ValueError(
            f"compute_snp_stats_chunk: output arrays must have at least {n_snps} "
            f"elements (data has {n_snps} columns), got means={means.size}, "
            f"miss={miss_counts.size}, vars={variances.size}"
        )
    if (
        n_aa is not None
        and n_ab is not None
        and n_bb is not None
        and (n_aa.size < n_snps or n_ab.size < n_snps or n_bb.size < n_snps)
    ):
        raise ValueError(
            f"compute_snp_stats_chunk: HWE arrays must have at least {n_snps} "
            f"elements, got n_aa={n_aa.size}, n_ab={n_ab.size}, n_bb={n_bb.size}"
        )
    # NumPy's summation order follows memory order, so reduce every chunk in
    # one layout: equal values then give equal statistics, as in the C kernel.
    data = np.asfortranarray(data)
    is_nan = np.isnan(data)
    missing = np.sum(is_nan, axis=0)
    valid_counts = data.shape[0] - missing
    has_valid = valid_counts > 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        # The mean is the plain one: origin + offset rounds twice and can move
        # an allele frequency sitting exactly on the MAF threshold below it.
        mean = np.nanmean(data, axis=0, dtype=np.float64)
        # Deviations are taken about a representable dosage first: even the
        # mean of identical floats can round away from the common value.
        origin = np.nanmin(data, axis=0, initial=np.inf)
        squares = np.subtract(data, origin, dtype=np.float64)
        np.copyto(squares, 0.0, where=is_nan)
        offset = squares.sum(axis=0) / valid_counts
        squares -= offset
        np.copyto(squares, 0.0, where=is_nan)
        np.square(squares, out=squares)
        variance = squares.sum(axis=0) / valid_counts
    means[:n_snps] = np.where(has_valid, mean, 0.0)
    miss_counts[:n_snps] = missing
    variances[:n_snps] = np.where(has_valid, variance, 0.0)
    if n_aa is not None and n_ab is not None and n_bb is not None:
        valid = ~is_nan
        n_aa[:n_snps] = np.sum((data == 0) & valid, axis=0)
        n_ab[:n_snps] = np.sum((data == 1) & valid, axis=0)
        n_bb[:n_snps] = np.sum((data == 2) & valid, axis=0)
