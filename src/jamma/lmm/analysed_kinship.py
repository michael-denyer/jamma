"""From a kinship matrix to the eigenpairs of the analysed samples.

Every path that decomposes a kinship goes through ``AnalysedKinship``: the
standard and LOCO runs, the NumPy runners and ``-gk -eigen``. GEMMA fixes the
order. Keep the analysed rows and columns, centre them, apply ``-widv``
weights, decompose, then scale the eigenvector rows by the same weights.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

import numpy as np

from jamma.io.weight import apply_individual_weights, apply_weights_to_eigenvectors
from jamma.lmm.eigen import center_kinship
from jamma.lmm.eigenvectors import Eigenvectors
from jamma.lmm.genotype_source import SampleBasis

_Vectors = TypeVar("_Vectors", bound=Eigenvectors)


def lay_out_for_cut(kinship: np.ndarray, basis: SampleBasis) -> np.ndarray:
    """Return the kinship in a layout whose cut the solver can overwrite.

    A symmetric matrix stored by columns is its own transpose stored by rows.
    A slice of a larger array has no room for a contiguous cut, so its analysed
    samples are copied out.
    """
    if basis.is_all_samples:
        return kinship
    for given in (kinship, kinship.T):
        if given.flags.carray:
            return given
    return kinship[np.ix_(basis.positions, basis.positions)]


class AnalysedKinship:
    """A kinship over exactly the analysed samples, good for one decomposition.

    Building one cuts the matrix, which needs the input and the cut in memory
    together. Let go of the full matrix before ``decompose``, whose workspace
    is the larger peak.
    """

    def __init__(
        self, kinship: np.ndarray, basis: SampleBasis, *, copy: bool = False
    ) -> None:
        """Keep the rows and columns of the analysed samples.

        A matrix already over the analysed samples is taken as it is, and
        ``decompose`` overwrites it.

        Args:
            kinship: Kinship over every sample of ``basis``, or over its
                analysed samples alone.
            basis: The analysed samples.
            copy: Own the matrix even when nothing is cut, for a caller whose
                buffer is reused before the decomposition runs.

        Raises:
            ValueError: If the matrix order is neither sample count.
        """
        analysed, every = basis.analyzed_sample_count, basis.source_row_count
        if kinship.shape == (analysed, analysed):
            self._matrix: np.ndarray | None = kinship.copy() if copy else kinship
        elif kinship.shape == (every, every):
            self._matrix = kinship[np.ix_(basis.positions, basis.positions)]
        else:
            raise ValueError(
                f"kinship shape {kinship.shape} matches neither the {every} "
                f"samples nor the {analysed} analysed"
            )

    @classmethod
    def consuming(cls, kinship: np.ndarray, basis: SampleBasis) -> AnalysedKinship:
        """Cut inside a row-major matrix, so no second one is allocated.

        The kept rows and columns move to the front of its storage and the
        rest of it is left scrambled.

        Raises:
            ValueError: If the matrix order is neither sample count.
        """
        every, kept = basis.source_row_count, basis.positions
        if kinship.shape == (every, every) and not basis.is_all_samples:
            n = len(kept)
            cut = kinship.reshape(-1)[: n * n].reshape(n, n)
            for row, position in enumerate(kept):
                cut[row] = kinship[position].take(kept)
            kinship = cut
        return cls(kinship, basis)

    def decompose(
        self,
        solve: Callable[[np.ndarray], tuple[np.ndarray, _Vectors]],
        weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, _Vectors]:
        """Centre, weight and solve, then scale the eigenvectors.

        Args:
            solve: Eigensolver that may overwrite the matrix it is given.
            weights: ``-widv`` weights of the analysed samples, or None.

        Returns:
            Eigenvalues, ascending, and the eigenvectors ``solve`` returned.

        Raises:
            RuntimeError: If this kinship was already decomposed.
        """
        kinship, self._matrix = self._matrix, None
        if kinship is None:
            raise RuntimeError("this kinship was already decomposed")
        center_kinship(kinship)
        if weights is not None:
            apply_individual_weights(kinship, weights)
        eigenvalues, eigenvectors = solve(kinship)
        del kinship
        if weights is not None:
            assert isinstance(eigenvectors, np.ndarray), "weighted runs plan no factors"
            apply_weights_to_eigenvectors(eigenvectors, weights)
        return eigenvalues, eigenvectors
