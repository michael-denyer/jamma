"""A stand-in for ``jamma.jlinalg`` at the ``jamma.lmm.eigen`` import site.

``eigen.py`` reads seven names from jlinalg: the four detection flags, the
backend label, ``eigh_factored``, and ``eigh``. Vendor LAPACK cannot be made
to raise ``MemoryError`` on a 20x20 matrix, or to report LP64 on this machine,
so tests of the error and warning paths substitute this object for the module.
Anything ``eigen.py`` reads that is not declared here raises
``AttributeError``, which is what distinguishes it from ``MagicMock``.
``tests/fakes/test_fakes.py`` checks the declared names against the real
module and against every ``jlinalg.<name>`` read in ``eigen.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from jamma.jlinalg import EighStatus
from jamma.lmm import eigen


@dataclass
class FakeJlinalg:
    """Configurable ``jamma.jlinalg`` surface as seen from ``eigen.py``.

    ``eigh`` raises ``eigh_error`` when set, returns ``eigh_result`` when
    set, and otherwise computes the real ``np.linalg.eigh``.
    ``eigh_factored`` raises ``eigh_factored_error`` when set, and otherwise
    returns a real two-factor decomposition built with NumPy, whose factors
    are both dense, so a host without vendor DSYRDB can run everything
    downstream of the solve.
    """

    blas_has_dsyevd: int = 1
    blas_has_dsyevr: int = 0
    blas_has_eigh_factored: int = 0
    blas_is_ilp64: int = 1
    blas_backend: str = "fake"
    eigh_result: tuple[np.ndarray, np.ndarray, EighStatus] | None = None
    eigh_error: BaseException | None = None
    eigh_factored_error: BaseException | None = None

    def eigh(
        self, K: np.ndarray, inplace: bool = False, driver: str = "auto"
    ) -> tuple[np.ndarray, np.ndarray, EighStatus]:
        del inplace
        if self.eigh_error is not None:
            raise self.eigh_error
        if self.eigh_result is not None:
            return self.eigh_result
        w, v = np.linalg.eigh(K)
        driver_used = "dsyevr" if driver == "dsyevr" else "dsyevd"
        return w, v, EighStatus(driver_used=driver_used)

    def eigh_factored(
        self, K: np.ndarray, *, band_width: int = 256
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        del band_width
        if self.eigh_factored_error is not None:
            raise self.eigh_factored_error
        w, u = np.linalg.eigh(K)
        q, _ = np.linalg.qr(np.random.default_rng(len(K)).normal(size=K.shape))
        return w, np.ascontiguousarray(q.T), np.ascontiguousarray((q.T @ u).T)


class MeteredJlinalg(FakeJlinalg):
    """Hold the matrices each driver holds, where ``tracemalloc`` sees them.

    The eigenvectors are the identity, because these tests read memory and not
    results. ``np.linalg.eigh`` holds four matrices beside its input: the
    vectors, its own copy of the input, and two of DSYEVD workspace.
    """

    def eigh(
        self, K: np.ndarray, inplace: bool = False, driver: str = "auto"
    ) -> tuple[np.ndarray, np.ndarray, EighStatus]:
        n = len(K)
        values = np.linspace(0.1, 2.0, n)
        if driver == "dsyevr":
            return values, np.eye(n), EighStatus(driver_used="dsyevr")
        if not inplace:
            workspace = np.empty((3, n, n))
            vectors = np.eye(n)
            del workspace
            return values, vectors, EighStatus(driver_used="none")
        workspace = np.empty((2, n, n))
        K[:] = 0.0
        np.fill_diagonal(K, 1.0)
        del workspace
        return values, K, EighStatus(driver_used="dsyevd")

    def eigh_factored(
        self, K: np.ndarray, *, band_width: int = 256
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        del band_width
        n = len(K)
        second = np.eye(n)
        workspace = np.empty((n, n))
        K[:] = second
        del workspace
        return np.linspace(0.1, 2.0, n), K, second


def use_fake_jlinalg(monkeypatch: pytest.MonkeyPatch, fake: FakeJlinalg) -> FakeJlinalg:
    """Install ``fake`` where ``eigen.py`` looks jlinalg up, for one test."""
    monkeypatch.setattr(
        eigen, "jlinalg", fake
    )  # allow-patch: the one seam a fake jlinalg enters by
    return fake
