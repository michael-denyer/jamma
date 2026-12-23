"""Memory pricing and BLAS ownership for concurrent LOCO eigen solves."""

import queue
import threading
from collections import deque
from collections.abc import Callable, Generator, Iterable
from concurrent.futures import Future
from typing import NamedTuple, TypeVar

import numpy as np

from jamma.core import memory
from jamma.core.threading import blas_threads
from jamma.kinship.loco import LocoRetainedSet
from jamma.lmm.eigen_plan import EigenDriverPlan
from jamma.lmm.eigenvectors import Eigenvectors

EigenResult = tuple[str, np.ndarray, Eigenvectors]
_Input = TypeVar("_Input")


class LocoWorkerPlan(NamedTuple):
    """Selected concurrency, and the memory it adds to the kinship stream."""

    workers: int
    memory_allows: int
    cores: int
    consumer_gb: float
    requested: int
    n_chr: int

    def describe(self) -> str:
        if self.requested == 1:
            return "LOCO workers: 1"
        return (
            f"LOCO workers: {self.workers} (requested {self.requested}; "
            f"{self.n_chr} chromosomes; {self.cores} cores; "
            f"memory allows {self.memory_allows})"
        )


def plan_loco_workers(
    requested: int,
    *,
    n_chr: int,
    retained: LocoRetainedSet,
    eigen_plan: EigenDriverPlan,
    available_gb: float,
    budget_gb: float | None,
    association_gb: float,
    cores: int,
) -> LocoWorkerPlan:
    """Price ``workers`` solves in flight while association consumes the oldest.

    Each driver peak already includes its owned input, so a worker costs
    ``eigen_plan.required_gb`` and nothing more. The consumer's moment of
    peak is the larger of every worker solving at once and association
    running while the other ``workers - 1`` still solve. The kinship stream's
    retained set sits underneath both, except that a lone worker can solve in
    the stream's own buffer (``LocoRetainedSet.lone_consumer_gb``). NumPy's
    solver stays outside that exception: ``np.linalg.eigh`` copies its input,
    and its ``required_gb`` leaves the copy out. The caller gates the
    one-worker floor if even that cannot fit.
    """

    def consumer(workers: int) -> float:
        if workers == 1 and not eigen_plan.no_vendor:
            return retained.lone_consumer_gb(eigen_plan.required_gb, association_gb)
        return (workers - 1) * eigen_plan.required_gb + max(
            eigen_plan.required_gb, association_gb
        )

    def admits(workers: int) -> bool:
        return memory.admits(
            retained.while_consuming_gb + consumer(workers),
            available_gb=available_gb,
            budget_gb=budget_gb,
        )

    low, high = 1, requested + 1
    while low + 1 < high:
        middle = (low + high) // 2
        if admits(middle):
            low = middle
        else:
            high = middle
    workers = max(1, min(low, n_chr, cores))
    return LocoWorkerPlan(workers, low, cores, consumer(workers), requested, n_chr)


def _unwinds_keyboard_interrupt(exc: BaseException) -> bool:
    """Return whether ``exc`` was raised while a KeyboardInterrupt was unwinding."""
    context = exc.__context__
    while context is not None:
        if isinstance(context, KeyboardInterrupt):
            return True
        context = context.__context__
    return False


def solve_eigen_pairs(
    inputs: Iterable[tuple[str, _Input]],
    solve: Callable[[_Input], tuple[np.ndarray, Eigenvectors]],
    *,
    workers: int,
    n_threads: int,
) -> Generator[EigenResult, None, None]:
    """Yield eigenpairs in input order with at most ``workers`` solves in flight.

    The consumer owns process-wide BLAS settings for the whole stream.
    Association's own scope nests inside this one between pulls. Solves
    still in flight inherit changes to shared limits. Each solver thread
    applies its own local MKL limit when supported. The consumer restores
    shared settings once the workers stop on exhaustion or early close.

    Workers are daemon threads rather than a ``ThreadPoolExecutor``: a
    ``KeyboardInterrupt`` on the consumer's thread propagates without joining
    a solve still inside LAPACK, so Ctrl-C ends the run as promptly as it
    ends GEMMA. That holds when the interrupt lands in the consumer's loop
    body too, where it arrives as a close. Every other exit joins the workers.
    """

    def solve_named(name: str, K: _Input) -> EigenResult:
        return name, *solve(K)

    work: queue.SimpleQueue[tuple[Future[EigenResult], str, _Input] | None] = (
        queue.SimpleQueue()
    )

    def run() -> None:
        while (item := work.get()) is not None:
            future, name, K = item
            del item
            if future.set_running_or_notify_cancel():
                try:
                    future.set_result(solve_named(name, K))
                except BaseException as exc:  # noqa: BLE001 — worker thread routes every failure through its Future; the consumer re-raises it in chromosome order
                    future.set_exception(exc)
            del future, K

    threads = [
        threading.Thread(target=run, name=f"loco-eigen-{i}", daemon=True)
        for i in range(workers)
    ]
    pending: deque[Future[EigenResult]] = deque()
    interrupted = False
    with blas_threads(n_threads):
        try:
            for thread in threads:
                thread.start()
            for name, K in inputs:
                future: Future[EigenResult] = Future()
                pending.append(future)
                work.put((future, name, K))
                del future, K
                if len(pending) == workers:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        except KeyboardInterrupt:
            interrupted = True
            raise
        except GeneratorExit as exc:
            # A Ctrl-C in the consumer's loop body arrives here as a close from
            # its ExitStack or ``closing``, with the interrupt as the context.
            interrupted = _unwinds_keyboard_interrupt(exc)
            raise
        finally:
            for future in pending:
                future.cancel()
            for _ in threads:
                work.put(None)
            if not interrupted:
                for thread in threads:
                    if thread.ident is not None:
                        thread.join()
