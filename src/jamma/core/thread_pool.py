"""Thread-pool scopes that finish borrowed work before propagating interrupts."""

from collections.abc import Callable, Sequence
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from threading import Condition
from typing import Any, ParamSpec, TypeVar

from jamma.core.threading import get_blas_thread_count

_P = ParamSpec("_P")
_T = TypeVar("_T")

_ROW_BLOCK_VALUES = 1 << 20


class JoiningThreadPoolExecutor(ThreadPoolExecutor):
    """Drain submitted work even when Ctrl-C interrupts shutdown's join.

    A callable's completion establishes that it has stopped using its
    arguments. Thread.is_alive() cannot establish that after an interrupted
    join on affected CPython versions. Count callable completions separately so
    callers can safely release input buffers and restore process-wide limits.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._completion = Condition()
        self._outstanding: dict[object, tuple[str, Future[Any] | None]] = {}

    def submit(
        self, fn: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs
    ) -> Future[_T]:
        token = object()

        def settle(*, cancel=False):
            with self._completion:
                entry = self._outstanding.get(token)
                if cancel and entry is not None and entry[0] == "running":
                    return
                self._outstanding.pop(token, None)
                self._completion.notify_all()

        def run() -> _T:
            with self._completion:
                entry = self._outstanding.get(token)
                if entry is None:
                    raise CancelledError
                self._outstanding[token] = ("running", entry[1])
            try:
                return fn(*args, **kwargs)
            finally:
                settle()

        try:
            with self._completion:
                self._outstanding[token] = ("pending", None)
            future = super().submit(run)
            with self._completion:
                entry = self._outstanding.get(token)
                if entry is not None:
                    self._outstanding[token] = (entry[0], future)
            future.add_done_callback(lambda _completed: settle(cancel=True))
            return future
        except BaseException:
            settle(cancel=True)
            raise

    def shutdown(self, wait=True, *, cancel_futures=False):
        if not wait:
            return super().shutdown(wait=False, cancel_futures=cancel_futures)

        interruption = None
        while True:
            try:
                if cancel_futures:
                    with self._completion:
                        self._outstanding = {
                            token: entry
                            for token, entry in self._outstanding.items()
                            if entry[0] == "running"
                        }
                        self._completion.notify_all()
                super().shutdown(wait=False, cancel_futures=cancel_futures)
                with self._completion:
                    while True:
                        self._outstanding = {
                            token: entry
                            for token, entry in self._outstanding.items()
                            if not (
                                entry[0] == "pending"
                                and entry[1] is not None
                                and entry[1].done()
                            )
                        }
                        if not self._outstanding:
                            break
                        self._completion.wait()
                super().shutdown(wait=True, cancel_futures=cancel_futures)
                break
            except KeyboardInterrupt as exc:
                interruption = exc
        if interruption is not None:
            raise interruption


def split_evenly(n: int, size: int) -> list[slice]:
    """Cut ``range(n)`` into slices of at least ``size``, or one if it is shorter."""
    parts = max(1, n // size)
    return [slice(n * i // parts, n * (i + 1) // parts) for i in range(parts)]


def row_blocks(n: int) -> list[slice]:
    """Cut the rows of an n-by-n float64 matrix into blocks of about 8 MB."""
    return split_evenly(n, max(1, _ROW_BLOCK_VALUES // max(1, n)))


def map_blocks(work: Callable[[slice], _T], blocks: Sequence[slice]) -> list[_T]:
    """Call ``work`` on each block over the BLAS thread count, results in order.

    ``work`` has to spend its time in NumPy calls that release the GIL, and no
    two blocks may write the same values. A single block runs on the caller's
    thread. An error or Ctrl-C drops the blocks that have not started, and
    propagates once the running ones have stopped using the arrays.
    """
    workers = min(get_blas_thread_count(), len(blocks))
    if workers <= 1:
        return [work(block) for block in blocks]
    with JoiningThreadPoolExecutor(workers) as pool:
        return list(pool.map(work, blocks))
