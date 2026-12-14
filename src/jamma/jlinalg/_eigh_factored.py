"""Two-factor symmetric eigendecomposition contract.

The eigenvector matrix of a symmetric K is ``U = Q @ S``: Q reduces K to a
tridiagonal T and S holds T's own eigenvectors. Forming the product is a full
n-cubed multiply, which a caller that only rotates a few columns by U never
needs. This operation stops before it.

Vendor only. It needs MKL's ``dsyrdb``, which no other backend exports and
NumPy has no equivalent of, so there is no NumPy implementation: callers test
``jlinalg.blas_has_eigh_factored`` and use ``eigh`` otherwise.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

DEFAULT_BAND_WIDTH = 256
MIN_SAMPLES = 4
"""Smallest matrix order with a valid band width.

MKL's ``dsyrdb`` returns ``info = 0`` with a wrong orthogonal factor at band
widths 1 and N - 1, so the width is clamped to [2, N - 2].
"""

EighFactoredBackend = Callable[
    [np.ndarray, int], tuple[np.ndarray, np.ndarray, np.ndarray]
]


def validate(k: np.ndarray, band_width: int) -> None:
    """Validate the public contract before backend dispatch."""
    if k.ndim != 2:
        raise ValueError(f"eigh_factored: K must be a 2-D array, got {k.ndim}-D")
    if k.shape[0] != k.shape[1]:
        raise ValueError(f"eigh_factored: K must be square, got shape {k.shape}")
    if k.shape[0] < MIN_SAMPLES:
        raise ValueError(
            f"eigh_factored: K must be at least {MIN_SAMPLES} x {MIN_SAMPLES}, "
            f"got shape {k.shape}"
        )
    if k.dtype != np.float64:
        raise ValueError(f"eigh_factored: K must be float64, got {k.dtype}")
    if not k.flags["C_CONTIGUOUS"]:
        raise ValueError("eigh_factored: K must be C-contiguous")
    if not k.flags["ALIGNED"]:
        raise ValueError("eigh_factored: K must be aligned")
    if not k.flags["WRITEABLE"]:
        raise ValueError("eigh_factored: K must be writeable")
    if isinstance(band_width, bool) or not isinstance(band_width, int):
        raise TypeError(
            f"eigh_factored: band_width must be an int, got {type(band_width).__name__}"
        )
    if band_width < 1:
        raise ValueError(f"eigh_factored: band_width must be >= 1, got {band_width}")


def unavailable(
    k: np.ndarray, band_width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raise: bound when vendor DSYRDB and DSTEDC are not both wired."""
    del k, band_width
    raise RuntimeError(
        "eigh_factored: vendor DSYRDB and DSTEDC are not both available "
        "(jlinalg.blas_has_eigh_factored == 0). Use jlinalg.eigh instead."
    )
