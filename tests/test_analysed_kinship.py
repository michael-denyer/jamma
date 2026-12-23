"""The one path from a kinship to the eigenpairs of the analysed samples."""

from __future__ import annotations

import weakref

import numpy as np
import pytest

from jamma.lmm.analysed_kinship import AnalysedKinship
from jamma.lmm.genotype_source import SampleBasis
from tests.support import prepared_kinship

pytestmark = pytest.mark.tier0

_N = 12
_KEPT = np.array([0, 2, 3, 5, 8, 9, 11])
_SOME = SampleBasis(_KEPT, _N)
_EVERYONE = SampleBasis(np.arange(_N), _N)


def _kinship() -> np.ndarray:
    factor = np.random.default_rng(3).standard_normal((_N, _N + 4)) + 0.7
    return factor @ factor.T / (_N + 4)


def _centred(kinship: np.ndarray) -> np.ndarray:
    """Double centring written out as two dense products."""
    n = len(kinship)
    project = np.eye(n) - np.ones((n, n)) / n
    return project @ kinship @ project


def test_solves_the_centred_submatrix_of_the_analysed_samples():
    kinship = _kinship()
    expected = _centred(kinship[_KEPT][:, _KEPT])

    values, vectors = AnalysedKinship(kinship, _SOME).decompose(np.linalg.eigh)

    np.testing.assert_allclose((vectors * values) @ vectors.T, expected, atol=1e-12)


def test_weights_divide_the_centred_matrix_and_then_scale_the_eigenvectors():
    """Scaled eigenvectors rebuild the centred kinship from before weighting."""
    weights = np.linspace(0.5, 2.0, len(_KEPT))
    centred = _centred(_kinship()[_KEPT][:, _KEPT])

    given = prepared_kinship(AnalysedKinship(_kinship(), _SOME), weights)
    values, vectors = AnalysedKinship(_kinship(), _SOME).decompose(
        np.linalg.eigh, weights
    )

    np.testing.assert_allclose(
        given, centred / np.sqrt(np.outer(weights, weights)), atol=1e-12
    )
    np.testing.assert_allclose((vectors * values) @ vectors.T, centred, atol=1e-12)


@pytest.mark.parametrize("basis", [_SOME, _EVERYONE])
def test_a_matrix_already_over_the_analysed_samples_is_not_cut(basis):
    kinship = _kinship()[: basis.analyzed_sample_count, : basis.analyzed_sample_count]
    before = kinship.copy()

    assert prepared_kinship(AnalysedKinship(kinship, basis)) is kinship
    np.testing.assert_allclose(kinship, _centred(before), atol=1e-12)


def test_copy_leaves_the_callers_buffer_alone():
    kinship = _kinship()
    before = kinship.copy()

    given = prepared_kinship(AnalysedKinship(kinship, _EVERYONE, copy=True))

    np.testing.assert_array_equal(kinship, before)
    np.testing.assert_allclose(given, _centred(before), atol=1e-12)


@pytest.mark.parametrize("shape", [(_N - 1, _N - 1), (_N, len(_KEPT)), (_N,)])
def test_refuses_a_matrix_of_neither_sample_count(shape):
    with pytest.raises(ValueError, match="matches neither the 12 samples nor the 7"):
        AnalysedKinship(np.zeros(shape), _SOME)


def test_refuses_a_full_matrix_where_the_run_planned_the_analysed_one():
    """Cutting it would hide that the run held more memory than it priced."""
    assert _SOME.within(_N) is _SOME

    with pytest.raises(ValueError, match="matches neither"):
        AnalysedKinship(_kinship(), _SOME.within(len(_KEPT)))


def test_decomposes_once_and_lets_go_of_the_matrix():
    analysed = AnalysedKinship(_kinship(), _SOME)
    given = weakref.ref(prepared_kinship(analysed))

    assert given() is None
    with pytest.raises(RuntimeError, match="already decomposed"):
        analysed.decompose(np.linalg.eigh)
