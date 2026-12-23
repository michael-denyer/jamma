"""Memory gate and sizing primitives for large-scale GWAS operations.

``lmm.association_plan.ExecutableAssociationPlan.price`` owns the run's
quote. This module holds what every layer shares: the machine read
(``available_ram_gb``), the gate (``admits``, ``require``) that compares a
price against it, and the shape-only size (``array_gb``) the quote is
built from.
"""

import math
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import psutil


def array_gb(*shape: int) -> float:
    """Memory (GB) for a float64 array of the given shape."""
    total = 8
    for dim in shape:
        total *= dim
    return total / 1e9


def resident_array_gb(array: np.ndarray | None) -> float:
    """Credit dense in-memory input storage already included in a float64 quote.

    File-backed pages can be reclaimable and broadcasts can alias one element
    many times. Only credit contiguous storage backed by a NumPy allocation.
    """
    if array is None or not array.flags.forc:
        return 0.0
    owner = array
    while isinstance(owner.base, np.ndarray):
        owner = owner.base
    if not owner.flags.owndata:
        return 0.0
    return min(array.nbytes / 1e9, array_gb(*array.shape))


def block_working_set_gb(n_rows: int, n_cols: int) -> float:
    """Three float64 blocks and two bool masks of shape ``(n_rows, n_cols)``.

    Kinship preprocessing and the NumPy SNP statistics kernel each peak here:
    their input, two same-shape float temporaries, and two missingness masks.
    """
    return (3 + 2 / 8) * array_gb(n_rows, n_cols)


def available_ram_gb() -> float:
    """Available system RAM in GB, the one read every memory decision uses.

    Every gate, the chunk planner's budget, the eigendecomposition driver
    plan, and LOCO's pass planner take their ``available_gb`` from here, so a
    test pins the whole run's view of the machine with one
    ``monkeypatch.setattr(memory, "available_ram_gb", ...)``.
    ``memory_snapshot.py`` reads psutil separately for its logging snapshot;
    nothing decides on that figure.
    """
    return psutil.virtual_memory().available / 1e9


def margin_gb(peak_gb: float) -> float:
    """Safety margin: 10% of *peak_gb*, capped at 10GB absolute.

    The single spelling of the margin. At large scale (500GB+) an uncapped
    10% (50GB) is excessive: OS and process overhead do not scale with the
    eigendecomposition workspace.
    """
    return min(peak_gb * 0.1, 10.0)


def fits(required_gb: float, available_gb: float) -> bool:
    """Whether *required_gb* plus the margin fits in *available_gb*.

    The RAM inequality under ``admits``: strict, with the margin taken of
    the requirement, never of the machine.
    """
    return (required_gb + margin_gb(required_gb)) < available_gb


_process_gb: ContextVar[float] = ContextVar("process_gb", default=0.0)
_lowest_start_gb = math.inf
_blas_gb: float | None = None


@contextmanager
def budget_includes_process() -> Generator[None]:
    """Count what this process already holds against every budget checked inside.

    The entry point of a whole run wraps itself in this, so ``--mem-budget``
    bounds the process. Free RAM needs no such charge, because the system
    already counts this process as used. The process is read once, on entry:
    a later reading would include arrays that the estimates list. For the same
    reason a function that is handed such an array does not use this.

    The lowest entry reading of the process stands for every later run in it.
    The system still counts memory that a finished run freed, and the next run
    reuses that memory.
    """
    global _lowest_start_gb
    held_gb = psutil.Process().memory_info().rss / 1e9
    _lowest_start_gb = min(_lowest_start_gb, held_gb)
    token = _process_gb.set(_lowest_start_gb)
    try:
        yield
    finally:
        _process_gb.reset(token)


def _process_share_gb() -> float:
    """What a budget is charged for the process: its start, and its BLAS.

    A BLAS library loads its kernels, starts its threads and makes its buffers
    when it is first used, which is after the start was read. The first check
    against a budget makes it do so with one small solve, and measures that.
    Zero outside ``budget_includes_process``.
    """
    global _blas_gb
    start_gb = _process_gb.get()
    if not start_gb:
        return 0.0
    if _blas_gb is None:
        before = psutil.Process().memory_info().rss
        triangle = np.tri(300)
        np.linalg.eigh(triangle @ triangle.T)
        _blas_gb = max(0, psutil.Process().memory_info().rss - before) / 1e9
    return start_gb + _blas_gb


def budget_needed_gb(required_gb: float) -> float:
    """The smallest budget that admits a peak of *required_gb*.

    The estimate, the margin free RAM is held to, and what the process held
    when the run started, with what its BLAS library then loads.
    """
    return required_gb + margin_gb(required_gb) + _process_share_gb()


def budget_headroom_gb(budget_gb: float) -> float:
    """The largest requirement *budget_gb* admits, inverting ``budget_needed_gb``."""
    return headroom_gb(budget_gb - _process_share_gb())


def admits(
    required_gb: float,
    *,
    available_gb: float,
    budget_gb: float | None = None,
    resident_gb: float = 0.0,
) -> bool:
    """Whether a peak of *required_gb* passes both of the run's ceilings.

    The one admission predicate: every memory gate and every planner that
    sizes against the machine asks it. ``budget_gb`` bounds the whole peak,
    its margin, and what the process held before the run
    (``budget_needed_gb``). Free RAM need only cover what is not already
    resident, so ``resident_gb`` is credited against the RAM check alone.

    Args:
        required_gb: Estimated peak requirement.
        available_gb: What the system reports free.
        budget_gb: User-set ceiling in GB, or None for no ceiling.
        resident_gb: Storage already resident and included in required_gb.
    """
    within_budget = budget_gb is None or not budget_needed_gb(required_gb) > budget_gb
    return within_budget and fits(max(0.0, required_gb - resident_gb), available_gb)


def headroom_gb(available_gb: float) -> float:
    """The largest requirement whose margin still fits in *available_gb*.

    The inverse of ``required + margin_gb(required)``, so a caller sizing a
    batch against a fixed budget can subtract its fixed costs from this
    figure and divide, and land where ``fits`` agrees. Taking
    ``margin_gb(available_gb)`` off the machine instead reserves 10% of the
    machine, which is more than 10% of the requirement below the 10GB cap.
    """
    if available_gb > 110.0:
        return available_gb - 10.0
    return available_gb / 1.1


def require(
    required_gb: float,
    available_gb: float,
    operation: str = "operation",
    *,
    budget_gb: float | None = None,
    resident_gb: float = 0.0,
) -> None:
    """Raise ``MemoryError`` when *required_gb* does not fit the run's ceiling.

    The sole place JAMMA constructs and raises a ``MemoryError``. Every
    memory gate (the pipeline preflight, the LMM batch runner, the kinship
    accumulator, the eigendecomposition driver, and LOCO's pass planner)
    calls this instead of raising its own, so every insufficient-memory
    error looks the same and the message lives in one place.

    Two independent ceilings, checked in order:

    1. ``budget_gb``, a user-set ``--mem-budget`` ceiling, when given, via
       ``budget_needed_gb``.
    2. ``available_gb``, what the machine reports free, via ``fits``.

    Args:
        required_gb: Estimated peak requirement.
        available_gb: What the system reports free.
        operation: Description of what needed the memory, for the message.
        budget_gb: User-set ceiling in GB, or None for no ceiling.
        resident_gb: Storage already resident and included in required_gb.

    Raises:
        MemoryError: Naming which ceiling failed and how to override. A budget
            error also names a budget that is enough, with a margin on the
            process's share, because the next process can start a little larger.
    """
    if admits(
        required_gb,
        available_gb=available_gb,
        budget_gb=budget_gb,
        resident_gb=resident_gb,
    ):
        return

    if budget_gb is not None and budget_needed_gb(required_gb) > budget_gb:
        process_gb = _process_share_gb()
        enough_gb = budget_needed_gb(required_gb) + margin_gb(process_gb)
        enough_gb = (math.floor(enough_gb * 100) + 1) / 100
        message = (
            f"Estimated memory ({required_gb:.2f}GB, +{margin_gb(required_gb):.2f}GB "
            f"margin, +{process_gb:.2f}GB already held by this process) for "
            f"{operation} exceeds budget ({budget_gb}GB). Use --mem-budget "
            f"{enough_gb:.2f} or more, or --no-check-memory to override."
        )
    else:
        incremental_gb = max(0.0, required_gb - resident_gb)
        margin = margin_gb(incremental_gb)
        message = (
            f"Insufficient memory for {operation}. "
            f"Need {incremental_gb:.1f}GB (+{margin:.1f}GB margin = "
            f"{incremental_gb + margin:.1f}GB), but only {available_gb:.1f}GB "
            f"available. Use --no-check-memory to override, or use a machine "
            f"with more RAM."
        )
    raise MemoryError(message)
