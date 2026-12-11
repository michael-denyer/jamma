"""Vendor BLAS/LAPACK dispatch with NumPy fallbacks.

This package facade owns backend discovery and reload semantics. Numerical
contracts and fallback implementations live in operation-specific modules.

Env vars:
    JAMMA_FORCE_NUMPY_FALLBACK: when truthy (anything other than "" or "0"),
        skips the _jlinalg.so import entirely. ASAN plus dlopen(...,
        RTLD_LAZY) inside blas_dispatch.c can produce false-positive
        heap-buffer-overflow reports, so the sanitizer workflow needs the
        import skipped rather than downstream calls disabled; that way dlopen
        never runs and ASAN's interceptors never see the unowned
        BLAS-internal pointers. blas_backend is set to "numpy-fallback-forced"
        so the workflow log can confirm the gate engaged, distinguishable from
        the natural "numpy-fallback" used when the .so genuinely failed.
    JLINALG_NO_VENDOR_DGEMM: when truthy, dispatch leaves vendor dgemm
        unwired, so blas_has_dgemm reports 0 with the extension loaded. That
        is the permanent state of an LP64-only host, which CI never reaches.
    JLINALG_NO_VENDOR_DSYRK, JLINALG_NO_VENDOR_DSYEVR: the same for vendor
        dsyrk and DSYEVR. Test seams for the unwired-routine contracts.
    JLINALG_NO_VENDOR_DSYRDB: when truthy, dispatch leaves vendor dsyrdb
        unwired, so blas_has_eigh_factored reports 0 and LOCO keeps the
        DSYEVD route on a host that has both.
    JLINALG_NO_VENDOR_LAPACK: when truthy, eigh routes to the NumPy fallback
        regardless of the bound backend, and eigh_factored raises as it does
        with no vendor routine. Checked per call. eigendecompose_kinship
        and the pre-flight memory estimators read the same var via
        lmm.eigen_plan.forced_numpy_fallback so pre-flight and runtime agree.
"""

from __future__ import annotations

import importlib.util
import os
import warnings

import numpy as np

from jamma._build_support.compile_and_link import JLINALG_SPEC
from jamma._native import _load_c_module
from jamma.core.constants import Env, env_flag
from jamma.core.threading import get_physical_core_count
from jamma.jlinalg import _dgemm as _dgemm_operation
from jamma.jlinalg import _dsyrk as _dsyrk_operation
from jamma.jlinalg import _eigh as _eigh_operation
from jamma.jlinalg import _eigh_factored as _eigh_factored_operation
from jamma.jlinalg._dsyrk import mirror_lower
from jamma.jlinalg._eigh import Driver, EighStatus
from jamma.jlinalg._snp_stats import compute_snp_stats_chunk as _numpy_snp_stats

_EXPECTED_JLINALG_ABI = 22
_so_exists = importlib.util.find_spec("jamma.jlinalg._jlinalg") is not None
_force_numpy = Env.current().force_numpy_fallback

_dgemm_backend = _dgemm_operation.numpy_impl
_dsyrk_backend = _dsyrk_operation.numpy_impl
_eigh_backend = _eigh_operation.numpy
_eigh_factored_backend = _eigh_factored_operation.unavailable

HAS_C_EXTENSION = False
_module = _load_c_module(JLINALG_SPEC, _EXPECTED_JLINALG_ABI)

if _module is not None:
    ABI_VERSION = _module.ABI_VERSION
    HAS_OPENMP = _module.HAS_OPENMP
    blas_backend = _module.blas_backend
    blas_has_dgemm = _module.blas_has_dgemm
    blas_has_dsyevd = _module.blas_has_dsyevd
    blas_has_dsyevr = _module.blas_has_dsyevr
    blas_has_dsyrk = _module.blas_has_dsyrk
    blas_has_eigh_factored = _module.blas_has_eigh_factored
    blas_has_lapacke_dsyevd = _module.blas_has_lapacke_dsyevd
    blas_is_ilp64 = _module.blas_is_ilp64
    compute_snp_stats_chunk = _module.compute_snp_stats_chunk
    get_n_threads = _module.get_n_threads
    jlinalg_isa = _module.jlinalg_isa
    set_n_threads = _module.set_n_threads

    if not os.environ.get("OMP_NUM_THREADS"):
        set_n_threads(get_physical_core_count())

    HAS_C_EXTENSION = True
    _dgemm_backend = _module.dgemm if blas_has_dgemm else _dgemm_operation.numpy_impl
    _dsyrk_backend = _module.dsyrk if blas_has_dsyrk else _dsyrk_operation.numpy_impl
    if blas_has_dsyevd or blas_has_dsyevr:
        _eigh_backend = _eigh_operation.native_wrapper(_module.eigh)
    if blas_has_eigh_factored:
        _eigh_factored_backend = _module.eigh_factored

else:
    ABI_VERSION = 0
    HAS_OPENMP = False
    jlinalg_isa = "numpy-fallback"
    blas_backend = "numpy-fallback-forced" if _force_numpy else "numpy-fallback"
    blas_is_ilp64 = 0
    blas_has_dgemm = 0
    blas_has_dsyrk = 0
    blas_has_dsyevd = 0
    blas_has_dsyevr = 0
    blas_has_eigh_factored = 0
    blas_has_lapacke_dsyevd = 0
    compute_snp_stats_chunk = _numpy_snp_stats

    if not _force_numpy:
        message = (
            "jlinalg C extension found but failed to load; this usually indicates "
            "an ABI mismatch or missing shared library. Falling back to NumPy "
            "(slower). Reinstall jamma or run "
            "'python -m jamma.jlinalg._compile_jlinalg'."
            if _so_exists
            else "jlinalg C extension not compiled; using NumPy fallback (slower). "
            "Run 'python -m jamma.jlinalg._compile_jlinalg' to compile."
        )
        warnings.warn(message, stacklevel=2)

    def get_n_threads() -> int:
        """Return 1: the NumPy SNP-stats fallback is unthreaded."""
        return 1

    def set_n_threads(n: int) -> int:
        """Validate ``n`` and return 1; the NumPy fallback is unthreaded."""
        if n < 1:
            raise ValueError("set_n_threads: n must be >= 1")
        return 1


def dgemm(
    A: np.ndarray,
    B: np.ndarray,
    transa: str = "N",
    transb: str = "N",
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Compute ``op(A) @ op(B)`` through vendor BLAS or NumPy."""
    _dgemm_operation.validate(A, B, transa, transb, out)
    return _dgemm_backend(A, B, transa, transb, out)


def dsyrk(
    X: np.ndarray,
    *,
    out: np.ndarray | None = None,
    beta: float = 0.0,
    mirror: bool = True,
) -> np.ndarray:
    """Compute ``X @ X.T + beta*out`` through vendor BLAS or NumPy.

    With ``mirror=False`` only the lower triangle and diagonal are updated,
    so a caller making several updates can call ``mirror_lower`` once at the end.
    ``mirror=False`` requires ``out``.
    """
    _dsyrk_operation.validate(X, out, beta, mirror)
    return _dsyrk_backend(X, out=out, beta=beta, mirror=mirror)


def dsyrk_scratch_bytes(n: int) -> int:
    """Return scratch memory required beyond the n-by-n result."""
    return _dsyrk_operation.scratch_bytes(n, _dsyrk_backend)


def eigh(
    K: np.ndarray,
    inplace: bool = False,
    *,
    driver: Driver = "auto",
) -> tuple[np.ndarray, np.ndarray, EighStatus]:
    """Eigendecompose a symmetric matrix through vendor LAPACK or NumPy.

    Dispatches to the bound backend (vendor DSYEVD/DSYEVR when available, else
    the NumPy fallback). ``JLINALG_NO_VENDOR_LAPACK`` forces the NumPy path
    regardless of the backend, checked per call so a run can toggle it. K is
    consumed (overwritten as scratch) on every path.

    Args:
        K: Symmetric matrix, shape (N, N). Consumed on exit.
        inplace: If True, return the eigenvectors in K's buffer.
        driver: ``"auto"`` tries DSYEVD first, falling through to DSYEVR on a
            workspace allocation failure. ``"dsyevr"`` skips DSYEVD and
            requires DSYEVR directly, because the caller's memory plan already
            decided DSYEVD's footprint would not fit, so the driver that runs
            must match the one that was budgeted. ``"dsyevd"`` is the same as
            ``"auto"``. No effect on the NumPy fallback.

    Returns:
        Tuple of (eigenvalues ascending, eigenvectors, status). ``status.
        driver_used`` names the driver that actually ran.

    Raises:
        ValueError: If K is not 2-D square, or ``inplace`` is set on an array
            that is not C-contiguous writeable float64, or ``driver`` is not
            one of the three accepted values.
        RuntimeError: If ``driver="dsyevr"`` is requested but vendor DSYEVR is
            not available.
        numpy.linalg.LinAlgError: If the selected solver fails to converge.
            The solver may already have overwritten K when it reports failure.
    """
    return _eigh_operation.run(
        _eigh_backend,
        K,
        inplace,
        driver,
        force_numpy=env_flag("JLINALG_NO_VENDOR_LAPACK"),
    )


def eigh_factored(
    K: np.ndarray,
    *,
    band_width: int = _eigh_factored_operation.DEFAULT_BAND_WIDTH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eigendecompose a symmetric matrix, leaving its eigenvectors as two factors.

    The eigenvector matrix is ``U = Q @ S``, where Q reduces K to tridiagonal
    form and S holds the tridiagonal matrix's eigenvectors. Vendor DSYRDB and
    DSTEDC compute the two factors and the product is never formed, which
    saves a full n-cubed multiply. Rotate a block X with
    ``s_t @ (q_t @ X)``, which equals ``U.T @ X``.

    Vendor only: test ``blas_has_eigh_factored`` first and call ``eigh`` where
    it is 0.

    Args:
        K: Symmetric matrix, shape (N, N) with N >= 4, C-contiguous
            writeable float64. Only the lower triangle is read. Overwritten
            with ``Q.T``.
        band_width: Width of the intermediate band matrix, clamped to
            [2, N - 2].

    Returns:
        Tuple of (eigenvalues ascending, ``q_t``, ``s_t``). ``q_t`` is K's own
        buffer holding ``Q.T``, and ``s_t`` is a new array holding ``S.T``.
        Both are C-contiguous.

    Raises:
        ValueError: If K is not a square C-contiguous, aligned, writeable
            float64 array of order 4 or more, or ``band_width`` is below 1.
        TypeError: If ``band_width`` is not an int.
        RuntimeError: If vendor DSYRDB and DSTEDC are not both available, or
            ``JLINALG_NO_VENDOR_LAPACK`` is set.
        MemoryError: If a workspace cannot be allocated. K is then unmodified.
        numpy.linalg.LinAlgError: If the solver fails to converge. K may
            already be overwritten.
    """
    _eigh_factored_operation.validate(K, band_width)
    if env_flag("JLINALG_NO_VENDOR_LAPACK"):
        return _eigh_factored_operation.unavailable(K, band_width)
    return _eigh_factored_backend(K, band_width)


__all__ = [
    "ABI_VERSION",
    "HAS_C_EXTENSION",
    "HAS_OPENMP",
    "EighStatus",
    "blas_backend",
    "blas_has_dgemm",
    "blas_has_dsyevd",
    "blas_has_dsyevr",
    "blas_has_dsyrk",
    "blas_has_eigh_factored",
    "blas_has_lapacke_dsyevd",
    "blas_is_ilp64",
    "compute_snp_stats_chunk",
    "dgemm",
    "dsyrk",
    "dsyrk_scratch_bytes",
    "eigh",
    "eigh_factored",
    "get_n_threads",
    "jlinalg_isa",
    "mirror_lower",
    "set_n_threads",
]
