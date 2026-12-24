"""Eigendecomposition of kinship matrix.

Provides GEMMA-compatible eigendecomposition with small eigenvalue thresholding.
Uses jlinalg.eigh which dispatches to vendor DSYEVD/DSYEVR, falling back
to np.linalg.eigh when no vendor LAPACK is available.

Thread control is handled by jamma.core.threading via threadpool_limits.

Note: Uses jlinalg (backed by vendor LAPACK) for eigendecomposition because
large kinship matrices (46k+) require ILP64 LAPACK.
With ILP64 vendor BLAS, matrices up to 200k+ are supported.
"""

import mmap
import time
import warnings
from typing import TYPE_CHECKING, cast

import numpy as np
from loguru import logger
from threadpoolctl import threadpool_info

from jamma import jlinalg
from jamma.core import memory
from jamma.core.memory_snapshot import log_memory_snapshot
from jamma.core.progress import timed_progress
from jamma.core.thread_pool import map_blocks, row_blocks, split_evenly
from jamma.core.threading import (
    blas_thread_label,
    blas_threads,
    get_blas_thread_count,
    local_mkl_threads,
)
from jamma.jlinalg._eigh_factored import MIN_SAMPLES as _FACTORED_MIN_SAMPLES
from jamma.lmm.eigen_plan import (
    EigenDriverPlan,
    forced_numpy_fallback,
    plan_eigen_driver,
)
from jamma.lmm.eigenvectors import Eigenvectors, FactoredEigenvectors

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer

_SAMPLED_SYMMETRY_THRESHOLD = 5_000

_SYMMETRY_ATOL = 1e-11

_SYMMETRY_BLOCK = 64

_CALLER_OF_EIGENDECOMPOSE_KINSHIP = 3


def _check_symmetry_sampled(
    K: np.ndarray, n: int, *, atol: float = _SYMMETRY_ATOL
) -> None:
    """Check kinship symmetry via deterministic strided row sampling.

    Samples every sqrt(n)-th row and compares it against the
    corresponding column. Total work: O(n*sqrt(n)), no n*n temporary.
    Every column is covered at least once, so systematic asymmetry
    (e.g. from non-deterministic BLAS accumulation order) is caught.

    jlinalg.eigh reads only the lower triangle, so asymmetry is
    harmless — this check is purely diagnostic.

    Args:
        K: Square matrix (n, n).
        n: Matrix dimension (== K.shape[0]).
        atol: Absolute tolerance for element-wise comparison.
    """
    stride = max(1, int(np.sqrt(n)))
    max_asym = float(np.max(np.abs(K[::stride, :] - K[:, ::stride].T)))

    if max_asym > atol:
        logger.warning(
            "Kinship matrix is not symmetric (sampled max asymmetry: {:.2e}). "
            "jlinalg.eigh will use lower triangle only.",
            max_asym,
        )


def _warn_if_asymmetric(K: np.ndarray) -> None:
    """Warn about an asymmetric kinship, sampling rows once K is large.

    A smaller K is compared in full, a block of rows at a time. Comparing it
    whole holds three more matrices, where in-place DSYEVD needs two.
    """
    n_samples = K.shape[0]
    if n_samples >= _SAMPLED_SYMMETRY_THRESHOLD:
        _check_symmetry_sampled(K, n_samples, atol=_SYMMETRY_ATOL)
        return
    starts = range(0, n_samples, _SYMMETRY_BLOCK)
    blocks = [slice(start, start + _SYMMETRY_BLOCK) for start in starts]
    if not all(
        np.allclose(K[rows], K[:, rows].T, atol=_SYMMETRY_ATOL, rtol=0)
        for rows in blocks
    ):
        logger.warning(
            "Kinship matrix is not symmetric (max asymmetry: {:.2e}). "
            "jlinalg.eigh will use lower triangle only.",
            np.max([np.max(np.abs(K[rows] - K[:, rows].T)) for rows in blocks]),
        )


def _log_solver_blas(n_threads: int) -> None:
    """Log the BLAS pools as the thread running LAPACK sees them."""
    blas_libs = [lib for lib in threadpool_info() if lib.get("user_api") == "blas"]
    if blas_libs:
        detected = ", ".join(
            f"{lib.get('internal_api')}({lib.get('num_threads')}t)" for lib in blas_libs
        )
        logger.debug(
            f"BLAS active={jlinalg.blas_backend}, detected in solver: {detected}, "
            f"target={n_threads}t"
        )


def plan_eigen_driver_for_machine(
    n_samples: int,
    available_gb: float,
    *,
    budget_gb: float | None,
    inplace_blocker: str | None,
    resident_gb: float = 0.0,
    input_overhead_gb: float = 0.0,
    allow_factored: bool = False,
) -> EigenDriverPlan:
    """Plan the eigendecomposition driver with this process's LAPACK capabilities.

    The one place that reads ``jlinalg``'s vendor flags and the forced-numpy
    environment override, so the preflight, the LOCO planner, and the runtime
    decomposition all reach ``plan_eigen_driver`` with the same facts.

    Args:
        n_samples: Kinship matrix dimension.
        available_gb: Memory the decomposition may use, in GB.
        budget_gb: User-set ceiling in GB, or None for no ceiling.
        inplace_blocker: Why K cannot be overwritten in place, or None when it
            can.
        resident_gb: Storage already charged to process RAM.
        input_overhead_gb: Storage held in addition to the driver buffers.
        allow_factored: The caller can rotate with eigenvectors held as two
            factors and gains by it. Granted only where vendor DSYRDB and
            DSTEDC are wired and the matrix is large enough for them.
    """
    return plan_eigen_driver(
        n_samples,
        available_gb,
        has_dsyevd=bool(jlinalg.blas_has_dsyevd),
        has_dsyevr=bool(jlinalg.blas_has_dsyevr),
        forced_numpy=forced_numpy_fallback(),
        inplace_blocker=inplace_blocker,
        budget_gb=budget_gb,
        resident_gb=resident_gb,
        input_overhead_gb=input_overhead_gb,
        allow_factored=allow_factored
        and bool(jlinalg.blas_has_eigh_factored)
        and n_samples >= _FACTORED_MIN_SAMPLES,
    )


def _inplace_blocker(K: np.ndarray) -> str | None:
    if K.dtype != np.float64:
        return f"K dtype is {K.dtype}, not float64"
    if not K.flags.aligned:
        return "K is not aligned"
    if not K.flags["C_CONTIGUOUS"]:
        return "K is not C-contiguous"
    if not K.flags["WRITEABLE"]:
        return "kinship not writeable, cannot use inplace"
    return None


def storage_gb(array: np.ndarray) -> tuple[float, float]:
    """Return the storage an input keeps alive and its resident credit.

    A view keeps its whole owner alive. File-backed pages earn no credit.
    """
    owner: object = array
    while isinstance(owner, (np.ndarray, memoryview)):
        if isinstance(owner, memoryview):
            owner = owner.obj
        elif owner.base is not None:
            owner = owner.base
        else:
            held_gb = owner.nbytes / 1e9
            return held_gb, held_gb
    if not isinstance(owner, mmap.mmap):
        try:
            held_gb = memoryview(cast("ReadableBuffer", owner)).nbytes / 1e9
        except TypeError:
            pass
        else:
            return held_gb, held_gb
    low, high = np.lib.array_utils.byte_bounds(array)
    return (high - low) / 1e9, 0.0


def _plan_solve(
    K: np.ndarray,
    n_samples: int,
    available_gb: float,
    *,
    mem_budget: float | None,
    held_gb: float = 0.0,
    eigen_plan: EigenDriverPlan | None = None,
) -> tuple[EigenDriverPlan, float, float]:
    """Choose the driver for a solve in the storage of ``K``.

    Args:
        K: The input, or the larger matrix that will be cut down to it in
            place.
        n_samples: Order of the matrix the solver will see.
        available_gb: What the system reports free.
        mem_budget: User-set ceiling in GB, or None for no ceiling.
        held_gb: Resident memory the caller keeps beside the solve.
        eigen_plan: Driver plan from an earlier preflight, or None.

    Returns:
        The driver plan, the peak in GB with everything held beside the
        driver's buffers, and how much of that is already resident.
    """
    input_gb, resident_gb = storage_gb(K)
    dense_gb = memory.array_gb(n_samples, n_samples)
    blocker = _inplace_blocker(K)
    beside_gb = input_gb + held_gb
    resident_gb += held_gb
    overhead_gb = beside_gb - (dense_gb if blocker is None else 0.0)
    plan = eigen_plan
    if plan is None or (plan.overwrites_input and blocker is not None):
        plan = plan_eigen_driver_for_machine(
            n_samples,
            available_gb,
            budget_gb=mem_budget,
            inplace_blocker=blocker,
            resident_gb=resident_gb,
            input_overhead_gb=overhead_gb,
        )
    if plan.no_vendor:
        overhead_gb = beside_gb - (dense_gb if K.dtype == np.float64 else 0.0)
    return plan, plan.required_gb + overhead_gb, resident_gb


def admit_solve(
    K: np.ndarray,
    n_samples: int,
    *,
    check_memory: bool,
    mem_budget: float | None,
    held_gb: float,
) -> EigenDriverPlan:
    """Check a solve's memory and choose its driver before ``K`` is touched.

    Args:
        K: Kinship that will be cut to ``n_samples`` in place and solved.
        n_samples: Analysed samples.
        check_memory: Raise when the solve does not fit.
        mem_budget: User-set ceiling in GB, or None for no ceiling.
        held_gb: Resident memory the caller keeps beside the solve.

    Raises:
        MemoryError: If the solve fits neither the budget nor free RAM.
    """
    available_gb = memory.available_ram_gb()
    plan, required_gb, resident_gb = _plan_solve(
        K, n_samples, available_gb, mem_budget=mem_budget, held_gb=held_gb
    )
    if check_memory:
        memory.require(
            required_gb,
            available_gb,
            f"eigendecomposition of {n_samples:,}x{n_samples:,} kinship matrix",
            budget_gb=mem_budget,
            resident_gb=resident_gb,
        )
    return plan


def eigendecompose_kinship(
    K: np.ndarray,
    threshold: float = 1e-10,
    *,
    check_memory: bool = True,
    mem_budget: float | None = None,
    eigen_plan: EigenDriverPlan | None = None,
    show_progress: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Eigendecompose kinship matrix, zeroing small eigenvalues.

    GEMMA behavior from EigenDecomp_Zeroed:
    - Eigenvalues with |value| < 1e-10 are set to 0
    - Eigenvalues below -1e-10 are set to 0, with a warning
    - Warning if >1 eigenvalue has |value| < 1e-10

    Uses jlinalg.eigh (vendor DSYEVD/DSYEVR dispatch, np.linalg.eigh fallback).
    K is consumed (overwritten as scratch) — callers must not reuse K.

    Args:
        K: Symmetric kinship matrix (n_samples, n_samples). Overwritten on exit.
        threshold: Eigenvalues below this are zeroed (default: 1e-10)
        check_memory: If True (default), check available memory before
            eigendecomposition. Set False to skip (e.g., when already checked).
        mem_budget: User-set ceiling in GB, or None for no ceiling. Gates the
            run, and picks the driver when ``eigen_plan`` is absent.
        eigen_plan: Driver plan from an earlier preflight, or None to plan here.
        show_progress: Draw the time-based progress bar around the solve.
            False runs the solve inline on the calling thread; concurrent
            LOCO workers pass False, since their bars would overwrite each
            other on one terminal line. The log lines stay either way.

    Returns:
        Tuple of (eigenvalues, eigenvectors) where:
        - eigenvalues: (n_samples,) sorted ascending
        - eigenvectors: (n_samples, n_samples) columns are eigenvectors

    Raises:
        ValueError: If kinship matrix is not square or has invalid shape.
        MemoryError: If matrix is too large to decompose.
        numpy.linalg.LinAlgError: If eigendecomposition fails to converge.
        RuntimeError: If eigendecomposition fails internally or inplace
            mode is unavailable (no vendor DSYEVD/DSYEVR).
        ValueError: If ``eigen_plan`` is a factored plan, which yields no
            eigenvector matrix.
    """
    if eigen_plan is not None and eigen_plan.factored:
        raise ValueError(
            "eigendecompose_kinship returns the eigenvector matrix; a factored "
            "eigen plan leaves two factors and belongs to LOCO"
        )
    n_threads = get_blas_thread_count()
    with blas_threads(n_threads):
        eigenvalues, eigenvectors = eigendecompose_kinship_in_scope(
            K,
            threshold,
            check_memory=check_memory,
            mem_budget=mem_budget,
            eigen_plan=eigen_plan,
            show_progress=show_progress,
            n_threads=n_threads,
        )
    return eigenvalues, cast("np.ndarray", eigenvectors)


def eigendecompose_kinship_in_scope(
    K: np.ndarray,
    threshold: float = 1e-10,
    *,
    check_memory: bool = True,
    mem_budget: float | None = None,
    eigen_plan: EigenDriverPlan | None = None,
    show_progress: bool = True,
    n_threads: int,
) -> tuple[np.ndarray, Eigenvectors]:
    """Decompose within the caller's process-wide BLAS scope.

    The eigenvectors come back as two factors only when ``eigen_plan`` is a
    factored plan. A plan made here is never factored.
    """
    n_samples = K.shape[0]
    n_elements = n_samples * n_samples

    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError(f"Kinship matrix must be square, got shape {K.shape}")

    _warn_if_asymmetric(K)

    logger.info(f"Eigendecomposing kinship matrix ({n_samples:,} x {n_samples:,})")
    logger.debug(
        f"Matrix elements: {n_elements:,}, "
        f"memory: ~{memory.array_gb(n_samples, n_samples):.1f} GB"
    )

    log_memory_snapshot(f"before_eigendecomp_{n_samples}samples")
    available_gb = memory.available_ram_gb()
    plan, required_gb, k_resident_gb = _plan_solve(
        K, n_samples, available_gb, mem_budget=mem_budget, eigen_plan=eigen_plan
    )
    plan = plan._replace(required_gb=required_gb)

    if (
        not plan.no_vendor
        and not plan.use_dsyevr
        and not memory.admits(
            required_gb, available_gb=available_gb, resident_gb=k_resident_gb
        )
    ):
        logger.warning(
            f"DSYEVD peak ({required_gb:.1f}GB) may exceed available memory "
            f"({available_gb:.1f}GB) and DSYEVR is not available. "
            f"Proceeding with {plan.driver}."
        )

    logger.info(plan.describe(available_gb))

    if check_memory:
        op_label = f"eigendecomposition of {n_samples:,}x{n_samples:,} kinship matrix"
        memory.require(
            required_gb,
            available_gb,
            op_label,
            budget_gb=mem_budget,
            resident_gb=k_resident_gb,
        )

    from jamma.estimates import (
        estimate_eigendecomp_seconds,
        estimate_eigendecomp_time,
    )

    est_seconds = estimate_eigendecomp_seconds(n_samples, n_threads)
    logger.info(f"  Estimated time: {estimate_eigendecomp_time(n_samples, n_threads)}")

    eigh_driver = "dsyevr" if plan.use_dsyevr else "auto"

    start_time = time.perf_counter()

    def solve() -> tuple[np.ndarray, Eigenvectors, str]:
        with local_mkl_threads(n_threads):
            _log_solver_blas(n_threads)
            if plan.factored:
                values, q_t, s_t = jlinalg.eigh_factored(K)
                return values, FactoredEigenvectors(q_t, s_t), "dsyrdb+dstedc"
            values, vectors, status = jlinalg.eigh(
                K, inplace=plan.use_inplace, driver=eigh_driver
            )
            return values, vectors, status.driver_used

    try:
        if show_progress:
            eigenvalues, eigenvectors, driver_used = timed_progress(
                solve,
                estimated_seconds=est_seconds,
                desc=f"Eigendecomp {n_samples:,}x{n_samples:,}",
            )
        else:
            eigenvalues, eigenvectors, driver_used = solve()
    except MemoryError:
        logger.error(
            f"MemoryError during eigendecomposition of "
            f"{n_samples:,}x{n_samples:,} matrix. "
            f"Estimated memory: ~{required_gb:.1f} GB. "
            f"Consider using a machine with more RAM or reducing sample size."
        )
        raise
    except np.linalg.LinAlgError as e:
        logger.error(
            f"Eigendecomposition convergence failure: {e}. "
            f"Kinship matrix may not be positive semi-definite."
        )
        raise
    except RuntimeError as e:
        logger.error(
            f"Eigendecomposition failed with internal error: {e}. "
            f"This may indicate a jlinalg bug — please report it."
        )
        raise

    thread_label = blas_thread_label(n_threads, jlinalg.blas_backend)
    logger.info(f"Eigendecomp: {driver_used}, threads={thread_label}")

    elapsed = time.perf_counter() - start_time
    logger.info(f"Eigendecomposition completed in {elapsed:.2f} seconds")
    log_memory_snapshot(f"after_eigendecomp_{n_samples}samples")

    n_negative, n_near_zero = _zero_small_eigenvalues(eigenvalues, threshold)
    if n_negative > 0:
        warnings.warn(
            f"Kinship matrix has {n_negative} negative eigenvalue(s). "
            "Zeroing them (matrix not positive semi-definite).",
            stacklevel=_CALLER_OF_EIGENDECOMPOSE_KINSHIP,
        )
    if n_near_zero > 1:
        warnings.warn(
            f"Kinship matrix has {n_near_zero} eigenvalues close to zero. "
            "Matrix may be rank-deficient.",
            stacklevel=_CALLER_OF_EIGENDECOMPOSE_KINSHIP,
        )

    return eigenvalues, eigenvectors


def _zero_small_eigenvalues(
    eigenvalues: np.ndarray, threshold: float
) -> tuple[int, int]:
    """Zero small eigenvalues in place, as GEMMA's EigenDecomp_Zeroed does.

    Every eigenvalue below ``-threshold`` or within ``threshold`` of zero
    becomes 0.

    Returns:
        The count below ``-threshold`` and the count within ``threshold`` of
        zero.
    """
    negative = eigenvalues < -threshold
    near_zero = np.abs(eigenvalues) < threshold
    eigenvalues[negative | near_zero] = 0.0
    return int(np.sum(negative)), int(np.sum(near_zero))


_MEAN_COLUMNS = 1024


def center_kinship(K: np.ndarray) -> None:
    """Centre an analysis kinship matrix in place, as GEMMA's CenterMatrix does.

    Apply H K H, where H removes the sample mean, before individual weighting
    and eigendecomposition. A principal submatrix of centred full kinship is
    generally not itself centred. Only O(n) scratch is needed.

    Threads split the column means by column. NumPy adds the rows of a block in
    order, as it does for the whole matrix, unless the block is one column wide.
    ``split_evenly`` never cuts one that narrow, so the thread count cannot
    change the result.
    """
    n = K.shape[0]
    means = np.concatenate(
        map_blocks(
            lambda columns: K[:, columns].mean(axis=0),
            split_evenly(n, _MEAN_COLUMNS),
        )
    )
    grand_mean = means.mean()

    def center(rows: slice) -> None:
        K[rows] -= means
        K[rows] -= means[rows, np.newaxis]
        K[rows] += grand_mean

    map_blocks(center, row_blocks(n))
