"""Smoke test for the C extension wheel — used by cibuildwheel CIBW_TEST_COMMAND.

Verifies:
1. The compiled C extension imports successfully (ABI match)
2. The fused Wald kernel produces finite outputs on synthetic data
3. Degenerate SNPs (P_XX <= 0) produce NaN beta/se/pwald via is_valid flag
4. The extension was built with threads, and two threads give one thread's output

Drives create_workspace_c and compute_lmm_chunk_c, which is what
DispatchPath.FUSED resolves to for n_cvt=1. It used to drive
compute_lmm_batch_c, an entry point no dispatch path selected, so a wheel could
have passed this while shipping a broken production kernel.
"""

import sys

import numpy as np

try:
    from jamma.lmm._lmm_accel import (
        HAS_THREADS,
        compute_lmm_chunk_c,
        create_workspace_c,
    )
except ImportError as exc:
    print(f"FAIL: C extension import failed (ABI mismatch?): {exc}", file=sys.stderr)
    sys.exit(1)

print(f"C extension OK, threads={bool(HAS_THREADS)}")
if not HAS_THREADS:
    print("FAIL: _lmm_accel was built without threads", file=sys.stderr)
    sys.exit(1)

rng = np.random.default_rng(42)
n = 50
n_snps = 4
n_threads = 2

eigenvalues = np.sort(rng.uniform(0.1, 2.0, n))

w = rng.standard_normal(n)
Uty = rng.standard_normal(n)
utg_t = rng.standard_normal((n_snps, n))

utg_t[3, :] = 0.0

uab_inv_soa = np.empty((3, n), dtype=np.float64)
uab_inv_soa[0] = w * w
uab_inv_soa[1] = w * Uty
uab_inv_soa[2] = Uty * Uty

ws = create_workspace_c(
    eigenvalues,
    uab_inv_soa,
    w[:, None],
    Uty,
    n,
    1e-5,
    1e5,
    50,
    20,
    n_threads,
    1,
    lmm_mode=1,
)
result = compute_lmm_chunk_c(ws, utg_t, n_threads)

many_snps = rng.standard_normal((2000, n))
serial = compute_lmm_chunk_c(ws, many_snps, 1)
threaded = compute_lmm_chunk_c(ws, many_snps, n_threads)
for key, values in serial.items():
    if not np.array_equal(threaded[key], values, equal_nan=True):
        print(f"FAIL: {key} differs between 1 and {n_threads} threads")
        sys.exit(1)

if not np.isfinite(result["lambdas"][:3]).all():
    print(f"FAIL: Non-finite lambdas for normal SNPs: {result['lambdas'][:3]}")
    sys.exit(1)

for key in ("betas", "ses", "pwalds"):
    if not np.isnan(result[key][3]):
        print(f"FAIL: Degenerate SNP {key} not NaN: {result[key][3]}")
        sys.exit(1)

print(f"lambdas: {result['lambdas']}")
print("Degenerate SNP correctly produced NaN beta/se/pwald")
print("Numerical sanity check passed")
