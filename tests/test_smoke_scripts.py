"""The wheel and image smoke tests must fail when vendor BLAS or LAPACK is lost.

``build-wheels.yml`` and ``docker.yml`` run these scripts against the shipped
artifact. The facade falls back to NumPy, so a script that checks only numbers
passes on a wheel that lost its vendor routines.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from jamma.jlinalg import blas_backend, blas_is_ilp64

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
JLINALG_SMOKE = str(SCRIPTS / "smoke_test_jlinalg.py")
EIGEN_SMOKE = str(SCRIPTS / "smoke_test_eigen_extension.py")

pytestmark = [
    pytest.mark.tier0,
    pytest.mark.skipif(
        not blas_is_ilp64,
        reason="needs the C extension on an ILP64 vendor BLAS",
    ),
]


def _python(*args: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        timeout=60,
    )


def test_jlinalg_smoke_passes_on_the_expected_backend():
    proc = _python(JLINALG_SMOKE, blas_backend)

    assert proc.returncode == 0, proc.stderr
    assert "Smoke test passed" in proc.stdout


def test_jlinalg_smoke_fails_on_another_backend():
    proc = _python(JLINALG_SMOKE, "Other-ILP64")

    assert proc.returncode == 1, proc.stdout
    assert blas_backend in proc.stderr
    assert "Other-ILP64" in proc.stderr


def test_jlinalg_smoke_requires_an_expected_backend():
    assert _python(JLINALG_SMOKE).returncode == 2


@pytest.mark.parametrize(
    ("switch", "flag"),
    [
        ("JLINALG_NO_VENDOR_DGEMM", "blas_has_dgemm"),
        ("JLINALG_NO_VENDOR_DSYRK", "blas_has_dsyrk"),
        ("JLINALG_NO_VENDOR_DSYEVR", "blas_has_dsyevr"),
        pytest.param(
            "JLINALG_NO_VENDOR_DSYRDB",
            "blas_has_eigh_factored",
            marks=pytest.mark.skipif(
                blas_backend != "MKL-ILP64", reason="only MKL wires factored eigh"
            ),
        ),
    ],
)
def test_jlinalg_smoke_fails_when_a_vendor_routine_is_unwired(switch, flag):
    """The backend name still reads as the vendor's, so only the flag shows it."""
    proc = _python(JLINALG_SMOKE, blas_backend, **{switch: "1"})

    assert proc.returncode == 1, proc.stdout
    assert flag in proc.stderr


def test_jlinalg_smoke_fails_when_the_package_falls_back_to_numpy():
    """The C module still imports and reports its flags; the package ignores it."""
    proc = _python(JLINALG_SMOKE, blas_backend, JAMMA_FORCE_NUMPY_FALLBACK="1")

    assert proc.returncode == 1, proc.stdout
    assert "fell back to NumPy" in proc.stderr


_ROUTINE_RETURNS_NAN = """
import runpy
import sys

import numpy as np

import jamma.jlinalg

script, backend, routine = sys.argv[1:]
real = getattr(jamma.jlinalg, routine)
setattr(jamma.jlinalg, routine, lambda *args: np.full_like(real(*args), np.nan))
sys.argv = [script, backend]
runpy.run_path(script, run_name="__main__")
"""


@pytest.mark.parametrize("routine", ["dgemm", "dsyrk"])
def test_jlinalg_smoke_fails_when_a_routine_returns_nan(routine):
    proc = _python("-c", _ROUTINE_RETURNS_NAN, JLINALG_SMOKE, blas_backend, routine)

    assert proc.returncode == 1, proc.stdout
    assert f"FAIL: {routine}" in proc.stderr


_EIGH_RAISES = """
import runpy
import sys

from jamma.jlinalg import _jlinalg


def eigh(K):
    raise RuntimeError("eigh: ABI mismatch")


_jlinalg.eigh = eigh
_jlinalg.blas_has_dsyevd = _jlinalg.blas_has_dsyevr = int(sys.argv[2])
runpy.run_path(sys.argv[1], run_name="__main__")
"""


def test_eigen_smoke_passes_on_a_working_extension():
    proc = _python(EIGEN_SMOKE)

    assert proc.returncode == 0, proc.stderr
    assert "SPD reconstruction error" in proc.stdout


@pytest.mark.parametrize("lapack_detected", ["1", "0"])
def test_eigen_smoke_fails_when_eigh_raises(lapack_detected):
    proc = _python("-c", _EIGH_RAISES, EIGEN_SMOKE, lapack_detected)

    assert proc.returncode == 1, proc.stdout
    assert "ABI mismatch" in proc.stderr
