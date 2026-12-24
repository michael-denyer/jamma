"""DSYRK contract, NumPy implementation, and scratch accounting."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from jamma.core.thread_pool import map_blocks


class DsyrkBackend(Protocol):
    """Compute step behind ``dsyrk``, native or NumPy, after validation."""

    def __call__(
        self,
        x: np.ndarray,
        *,
        out: np.ndarray | None = None,
        beta: float = 0.0,
        mirror: bool = True,
    ) -> np.ndarray: ...


_BLOCK_BYTES = 64 << 20
_BLOCK_FRACTION = 8
_MIRROR_BLOCK = 512

_MIRROR_SCRATCH_BYTES = 8 * (
    3 * (_MIRROR_BLOCK * (_MIRROR_BLOCK - 1) // 2) + _MIRROR_BLOCK * _MIRROR_BLOCK
)


def validate(x: np.ndarray, out: np.ndarray | None, beta: float, mirror: bool) -> None:
    """Validate the public DSYRK contract before backend dispatch."""
    if x.ndim != 2:
        raise ValueError(f"dsyrk: X must be a 2-D array, got {x.ndim}-D")
    if out is None:
        if beta != 0.0:
            raise ValueError("dsyrk: beta requires out")
        if not mirror:
            raise ValueError("dsyrk: mirror=False requires out")
        return
    if not isinstance(out, np.ndarray):
        raise TypeError("dsyrk: out must be a numpy array")
    if out.dtype != np.float64:
        raise ValueError(f"dsyrk: out must be float64, got {out.dtype}")
    if not out.flags["C_CONTIGUOUS"]:
        raise ValueError("dsyrk: out must be C-contiguous")
    if not out.flags["ALIGNED"]:
        raise ValueError("dsyrk: out must be aligned")
    if not out.flags["WRITEABLE"]:
        raise ValueError("dsyrk: out must be writeable")
    if out.ndim != 2:
        raise ValueError(f"dsyrk: out must be 2-D, got {out.ndim}-D")
    expected = (x.shape[0], x.shape[0])
    if out.shape != expected:
        raise ValueError(
            f"dsyrk: out shape {out.shape} doesn't match result shape {expected}"
        )


def _row_block(n: int) -> int:
    """Rows per accumulation block.

    Held to a fraction of ``n`` as well as an absolute byte cap: the scratch is
    block-by-n, so a byte cap alone leaves it comparable to the whole output at
    modest ``n``.
    """
    by_bytes = _BLOCK_BYTES // max(1, n * 8)
    by_fraction = max(1, n // _BLOCK_FRACTION)
    return max(1, min(n, by_fraction, by_bytes))


def scratch_bytes(n: int, backend: DsyrkBackend) -> int:
    """Upper bound on what a ``dsyrk`` update and its mirror hold beyond the output.

    The native backend updates in place, so the fixed set of tiles
    ``mirror_lower`` copies through is all it needs. The NumPy fallback also
    holds one block-by-n float64 product during accumulation, and needs
    whichever is larger. A memory pre-flight budgeting only the accumulator
    under-counts a fallback run, so ``jamma.core.memory`` adds this to the
    kinship phase peak.
    """
    if backend is not numpy_impl:
        return _MIRROR_SCRATCH_BYTES
    return max(_row_block(n) * n * 8, _MIRROR_SCRATCH_BYTES)


def mirror_lower(result: np.ndarray) -> None:
    """Copy the strictly lower triangle onto the upper in place, tile by tile.

    ``np.tril_indices_from`` allocates two n^2/2 index arrays plus an n^2/2
    value gather, together more than the matrix being symmetrised. Tiling both
    axes caps every temporary at the tile edge, so the scratch is constant in
    ``n`` and ``_MIRROR_SCRATCH_BYTES`` can state it exactly.

    Tiles below the diagonal need no scratch and are copied on several threads,
    longest rows first so that the threads finish together. Diagonal tiles do
    need it, so the calling thread copies them one at a time.

    Raises:
        ValueError: If ``result`` is not a square matrix.
    """
    if result.ndim != 2 or result.shape[0] != result.shape[1]:
        raise ValueError(
            f"mirror_lower: expected a square matrix, got shape {result.shape}"
        )
    n = result.shape[0]
    block = min(_MIRROR_BLOCK, n) or 1
    full_il = np.tril_indices(block, -1)
    tile_rows = [slice(i, min(i + block, n)) for i in range(0, n, block)]

    def copy_below_diagonal(rows: slice) -> None:
        i, j = rows.start, rows.stop
        for column in range(0, i, block):
            # Rows i:j, columns column:column+block lie entirely below the
            # diagonal. Every such tile is full width: i is a multiple of
            # block, so the partial tile can only ever be the diagonal one
            # handled below.
            result[column : column + block, i:j] = result[
                i:j, column : column + block
            ].T

    map_blocks(copy_below_diagonal, tile_rows[::-1])
    for rows in tile_rows:
        diagonal = result[rows, rows]
        edge = rows.stop - rows.start
        il = full_il if edge == block else np.tril_indices(edge, -1)
        diagonal.T[il] = diagonal[il]


def _update_lower(x: np.ndarray, out: np.ndarray, beta: float) -> None:
    """Keep the same BLAS block shapes and update only the defined entries."""
    n = x.shape[0]
    block = _row_block(n)
    for start in range(0, n, block):
        stop = min(start + block, n)
        product = x[start:stop] @ x[:stop].T
        for offset, row in enumerate(range(start, stop)):
            lower = out[row, : row + 1]
            if beta == 0.0:
                lower[:] = product[offset, : row + 1]
            else:
                if beta != 1.0:
                    lower *= beta
                lower += product[offset, : row + 1]
        del product


def numpy_impl(
    x: np.ndarray,
    *,
    out: np.ndarray | None = None,
    beta: float = 0.0,
    mirror: bool = True,
) -> np.ndarray:
    """Unchecked NumPy implementation of ``C = x @ x.T + beta*C``.

    Accumulation holds one row block of the product at a time, as budgeted by
    ``scratch_bytes``. With ``mirror=False`` only the lower triangle and diagonal
    are updated. The upper triangle stays untouched.
    """
    x64 = np.ascontiguousarray(x, dtype=np.float64)
    n = x64.shape[0]
    if out is None:
        result = np.dot(x64, x64.T)
    else:
        if np.shares_memory(x64, out):
            x64 = x64.copy()
        result = out
        if not mirror:
            _update_lower(x64, result, beta)
        elif beta == 0.0:
            np.dot(x64, x64.T, out=result)
        else:
            if beta != 1.0:
                result *= beta
            block = _row_block(n)
            for i in range(0, n, block):
                j = min(i + block, n)
                result[i:j, :j] += x64[i:j] @ x64[:j].T
    if mirror:
        mirror_lower(result)
    return result
