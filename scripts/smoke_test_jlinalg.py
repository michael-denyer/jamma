"""Smoke test for the jlinalg C extension, run on the wheels and the image.

Verifies:
1. The package loaded its C extension instead of falling back to NumPy
2. jlinalg_isa and HAS_OPENMP constants are present and correct type
3. Dispatch resolved the expected backend and wired every vendor routine
4. dgemm and dsyrk produce correct results

Every value comes from the jamma.jlinalg package, because that is what JAMMA calls.
The package can reject a C module that still imports and reports its own flags. The
wiring check reads the capability flags, because blas_backend keeps the vendor's name
when a routine is not wired.

Exit 0 on success, non-zero on any failure.

Usage:
    python scripts/smoke_test_jlinalg.py OpenBLAS-ILP64
"""

import argparse
import sys

import numpy as np

from jamma.jlinalg import (
    HAS_C_EXTENSION,
    HAS_OPENMP,
    blas_backend,
    blas_has_dgemm,
    blas_has_dsyevd,
    blas_has_dsyevr,
    blas_has_dsyrk,
    blas_has_eigh_factored,
    blas_is_ilp64,
    dgemm,
    dsyrk,
    jlinalg_isa,
)

parser = argparse.ArgumentParser(description="Smoke-test the jlinalg C extension.")
parser.add_argument("expected_backend", help="blas_backend this platform must resolve")
expected_backend = parser.parse_args().expected_backend

if not HAS_C_EXTENSION:
    print(
        f"FAIL: jamma.jlinalg fell back to NumPy (blas_backend {blas_backend!r})",
        file=sys.stderr,
    )
    sys.exit(1)

print(f"_jlinalg OK, ISA={jlinalg_isa!r}, OpenMP={bool(HAS_OPENMP)}")
print(f"BLAS dispatch: backend={blas_backend!r}, ilp64={blas_is_ilp64}")

if not isinstance(jlinalg_isa, str):
    print(f"FAIL: jlinalg_isa is {type(jlinalg_isa)}, expected str", file=sys.stderr)
    sys.exit(1)

valid_isa = {"AVX2", "NEON", "generic"}
if jlinalg_isa not in valid_isa:
    print(f"FAIL: jlinalg_isa {jlinalg_isa!r} not in {valid_isa}", file=sys.stderr)
    sys.exit(1)

if not isinstance(HAS_OPENMP, bool):
    print(f"FAIL: HAS_OPENMP is {type(HAS_OPENMP)}, expected bool", file=sys.stderr)
    sys.exit(1)

if blas_backend != expected_backend:
    print(
        f"FAIL: blas_backend is {blas_backend!r}, expected {expected_backend!r}",
        file=sys.stderr,
    )
    sys.exit(1)

vendor_routines = {
    "blas_has_dgemm": blas_has_dgemm,
    "blas_has_dsyrk": blas_has_dsyrk,
    "blas_has_dsyevd": blas_has_dsyevd,
    "blas_has_dsyevr": blas_has_dsyevr,
}
if blas_backend == "MKL-ILP64":
    vendor_routines["blas_has_eigh_factored"] = blas_has_eigh_factored
unwired = [name for name, wired in vendor_routines.items() if not wired]
if unwired:
    print(f"FAIL: {blas_backend} left {', '.join(unwired)} at 0", file=sys.stderr)
    sys.exit(1)
print(f"Vendor routines wired: {', '.join(vendor_routines)}")

rng = np.random.default_rng(42)


def check_close(name, got, expected, atol=1e-10):
    """Check max absolute error and exit on failure."""
    max_err = np.max(np.abs(got - expected))
    if not max_err <= atol:
        print(
            f"FAIL: {name} numerical mismatch: max_err={max_err:.2e}",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"{name}: OK (max_err={max_err:.2e})")


A = rng.standard_normal((100, 50))
B = rng.standard_normal((50, 80))
check_close("dgemm", dgemm(A, B), A @ B)

X = rng.standard_normal((60, 40))
check_close("dsyrk", dsyrk(X), X @ X.T)

print("Smoke test passed")
sys.exit(0)
