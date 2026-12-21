"""Smoke test for the C extension's eigh, run on the wheels and the image.

Verifies:
1. The compiled C extension imports successfully (ABI match)
2. eigh produces correct eigenvalues and eigenvectors through vendor LAPACK

The C eigh has no fallback. It raises RuntimeError when vendor LAPACK is missing
or its ABI does not match, and that error fails this script.
"""

import numpy as np

from jamma.jlinalg._jlinalg import (
    ABI_VERSION,
    blas_backend,
    blas_has_dsyevd,
    blas_has_dsyevr,
    eigh,
)

print(f"_jlinalg OK, ABI={ABI_VERSION}, backend={blas_backend}")
print(f"LAPACK: DSYEVD={blas_has_dsyevd}, DSYEVR={blas_has_dsyevr}")

n = 100
K = np.eye(n, dtype=np.float64)
w, v, _ = eigh(K)

assert w.shape == (n,), f"Expected ({n},) eigenvalues, got {w.shape}"
assert v.shape == (n, n), f"Expected ({n},{n}) eigenvectors, got {v.shape}"
np.testing.assert_allclose(w, np.ones(n), rtol=1e-14)
print(f"Identity eigenvalues OK: min={np.min(w):.15f}, max={np.max(w):.15f}")

rng = np.random.default_rng(42)
A = rng.standard_normal((50, 50))
K_spd = (A @ A.T) / 50
K_ref = K_spd.copy()
w2, v2, _ = eigh(K_spd)

K_recon = v2 @ np.diag(w2) @ v2.T
max_err = np.max(np.abs(K_ref - K_recon))
assert max_err < 1e-10, f"Reconstruction error: {max_err}"
print(f"SPD reconstruction error: {max_err:.2e}")
print("Eigen extension smoke test passed")
