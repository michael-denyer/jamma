"""Symmetric kinship accumulation and the sample-subset validator."""

from __future__ import annotations

import numpy as np

from jamma import jlinalg
from jamma.core.thread_pool import map_blocks, row_blocks


def new_accumulator(n_samples: int) -> np.ndarray:
    """Return an n-by-n float64 zero matrix whose pages are already written.

    DSYRK reads an accumulator before it writes it. On Linux a read of memory
    that was never written maps the shared zero page, and the write that
    follows gets a 4 KB page where a first write would have got a 2 MB one.
    ``np.zeros`` hands back never-written memory, so an accumulator from it
    ends up on 4 KB pages for the whole run. Writing the zeros here costs one
    threaded pass over the matrix and leaves the values unchanged.
    """
    K = np.empty((n_samples, n_samples))
    map_blocks(lambda rows: K[rows].fill(0.0), row_blocks(n_samples))
    return K


def accumulate_kinship(K: np.ndarray, X_centered: np.ndarray) -> None:
    """Add a centered SNP batch's contribution to the accumulator's lower triangle.

    Uses jlinalg.dsyrk (symmetric rank-k update) with in-place accumulation.
    The upper triangle is neither read nor kept in step, so any number of
    batches share one ``symmetrize_kinship`` call after the last.

    Args:
        K: Current kinship matrix accumulator (n_samples, n_samples)
        X_centered: Centered genotype batch (n_samples, batch_snps)

    The accumulator is mutated in place.
    """
    jlinalg.dsyrk(X_centered, out=K, beta=1.0, mirror=False)


def symmetrize_kinship(K: np.ndarray) -> None:
    """Copy the accumulated lower triangle onto the upper triangle in place."""
    jlinalg.mirror_lower(K)


def validate_valid_indices(valid_indices: np.ndarray, n_samples: int) -> None:
    """Validate valid_indices for emptiness, bounds, duplicates, and ordering.

    The single source of truth for the sample-subset invariant. Internal helpers
    below a validating boundary trust the value and do not re-check.

    Args:
        valid_indices: Array of sample indices to keep.
        n_samples: Total number of samples (upper bound for indices).

    Raises:
        ValueError: If indices are empty, out of bounds, duplicated, or unsorted.
    """
    if (
        not isinstance(valid_indices, np.ndarray)
        or valid_indices.ndim != 1
        or not np.issubdtype(valid_indices.dtype, np.integer)
    ):
        raise ValueError("valid_indices must be a 1-D integer numpy array")
    if len(valid_indices) == 0:
        raise ValueError("valid_indices must not be empty")
    if valid_indices.min() < 0 or valid_indices.max() >= n_samples:
        raise ValueError(
            f"valid_indices out of bounds: min={valid_indices.min()}, "
            f"max={valid_indices.max()}, n_samples={n_samples}"
        )
    n_unique = len(np.unique(valid_indices))
    if len(valid_indices) != n_unique:
        raise ValueError(
            f"valid_indices contains {len(valid_indices) - n_unique} duplicates"
        )
    if not np.all(np.diff(valid_indices) > 0):
        raise ValueError(
            "valid_indices must be strictly increasing (sorted, no duplicates)"
        )
