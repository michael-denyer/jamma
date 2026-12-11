"""Kinship eigenvectors as one matrix or as two factors, and rotation by either.

The association rotates the covariates, the phenotype and each genotype chunk
into the eigenbasis, and uses the eigenvectors for nothing else. A two-stage
solve leaves them as ``U = Q @ S``, so rotating with the factors in turn gives
``U.T @ X`` without the n-cubed multiply that forms U. That pays when few
columns are rotated, which is LOCO, where one chromosome's SNPs go through
each decomposition.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from jamma import jlinalg


@dataclass(frozen=True, slots=True)
class FactoredEigenvectors:
    """Eigenvectors ``U = Q @ S`` held as the two factors, each transposed.

    The layout is what ``jlinalg.eigh_factored`` returns: column-major vendor
    output read as C-contiguous arrays, so neither factor is copied.

    Attributes:
        q_t: ``Q.T``, the orthogonal matrix that reduces the kinship to
            tridiagonal form, shape (n, n), C-contiguous.
        s_t: ``S.T``, the eigenvectors of the tridiagonal matrix, shape
            (n, n), C-contiguous.
    """

    q_t: np.ndarray
    s_t: np.ndarray

    def __post_init__(self) -> None:
        if self.q_t.ndim != 2 or self.q_t.shape[0] != self.q_t.shape[1]:
            raise ValueError(f"q_t must be square, got shape {self.q_t.shape}")
        if self.s_t.shape != self.q_t.shape:
            raise ValueError(
                f"s_t shape {self.s_t.shape} does not match q_t shape {self.q_t.shape}"
            )

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the eigenvector matrix the factors stand for."""
        n = self.q_t.shape[0]
        return (n, n)


Eigenvectors = np.ndarray | FactoredEigenvectors
"""The eigenvector matrix U, or the two factors whose product is U."""


def rotate(vectors: Eigenvectors, x: np.ndarray) -> np.ndarray:
    """Return ``U.T @ x`` for a vector or a block of columns."""
    if isinstance(vectors, FactoredEigenvectors):
        return vectors.s_t @ (vectors.q_t @ x)
    return vectors.T @ x


def rotation_scratch(vectors: Eigenvectors, n_columns: int) -> np.ndarray | None:
    """Allocate what ``rotate_genotypes`` holds between the two factors.

    Returns:
        A (n_columns, n) buffer for factored eigenvectors, None for a matrix.
    """
    if isinstance(vectors, FactoredEigenvectors):
        return np.empty((n_columns, vectors.shape[0]), dtype=np.float64)
    return None


def rotate_genotypes(
    vectors: Eigenvectors,
    genotypes: np.ndarray,
    *,
    out: np.ndarray,
    scratch: np.ndarray | None,
) -> np.ndarray:
    """Write ``genotypes.T @ U`` into ``out``, one row per SNP.

    Native jlinalg converts operands to C order. Pass the C-contiguous view of
    the dosages and let BLAS transpose only row-major input.

    Args:
        vectors: The eigenvectors.
        genotypes: Imputed genotypes, shape (n, m).
        out: Destination, shape (m, n), C-contiguous float64.
        scratch: Buffer from ``rotation_scratch`` with at least m rows. Read
            only for factored eigenvectors.
    """
    if genotypes.flags.c_contiguous:
        dosages, transa = genotypes, "T"
    else:
        dosages, transa = genotypes.T, "N"
    if isinstance(vectors, FactoredEigenvectors):
        half = None if scratch is None else scratch[: genotypes.shape[1]]
        half = jlinalg.dgemm(dosages, vectors.q_t, transa=transa, transb="T", out=half)
        return jlinalg.dgemm(half, vectors.s_t, transb="T", out=out)
    return jlinalg.dgemm(dosages, vectors, transa=transa, out=out)
