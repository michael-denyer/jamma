"""Shared plumbing for the parallel text matrix reader and writer.

matrix_reader.py parses a text matrix into a memmap across a spawn pool, and
matrix_writer.py formats a memmap back to text across one. The pool setup, the
worker cap, and the temp-dir-beside-the-target are the same in both; only the
worker function, the gather step, and the output shape differ. Those identical
pieces live here.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import shutil
import tempfile
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import islice
from multiprocessing.connection import Connection, wait
from multiprocessing.context import SpawnProcess
from multiprocessing.pool import (
    ExceptionWithTraceback,  # ty: ignore[missing-module-member]
)
from pathlib import Path
from typing import Literal, TypeVar

import numpy as np
from loguru import logger

__all__ = [
    "MAX_WORKERS",
    "MemmapRef",
    "default_worker_count",
    "run_spawn_pool",
    "temp_dir_beside",
]

MAX_WORKERS = 32


def default_worker_count() -> int:
    """CPU count capped at MAX_WORKERS. Callers apply their own floor policy."""
    return min(os.cpu_count() or 1, MAX_WORKERS)


@dataclass(frozen=True, slots=True)
class MemmapRef:
    """Picklable description of a file-backed matrix shared with pool workers."""

    path: str
    shape: tuple[int, int]
    dtype: str

    def open(self, mode: Literal["r", "r+", "w+"]) -> np.memmap:
        """Map the backing file with this shape and dtype."""
        return np.memmap(
            self.path, dtype=np.dtype(self.dtype), mode=mode, shape=self.shape
        )


@contextmanager
def temp_dir_beside(target: Path, prefix: str) -> Generator[Path, None, None]:
    """Create a temp dir on the same filesystem as ``target`` for one block.

    Tries the target's parent directory first so large temp files land beside
    the input or output rather than on a possibly RAM-backed /tmp. Falls back
    to the system default on OSError. The directory and everything in it is
    removed when the block exits, on success, error, or interrupt.

    Args:
        target: The input or output file whose parent directory is preferred.
        prefix: mkdtemp prefix (dotted so the beside-the-target dir is hidden).

    Yields:
        The created temp directory.
    """
    parent = target.parent
    try:
        path = Path(tempfile.mkdtemp(prefix=prefix, dir=parent))
    except OSError as e:
        logger.warning(
            f"Cannot create temp dir in {parent} ({e}), falling back to system "
            "tmpdir. If /tmp is RAM-backed (tmpfs), this may increase memory "
            "usage significantly for large matrices."
        )
        path = Path(tempfile.mkdtemp(prefix=prefix.lstrip(".")))
    try:
        yield path
    finally:
        try:
            shutil.rmtree(path)
        except OSError as e:
            logger.warning(f"Could not remove temp dir {path}: {e}")


WorkItem = TypeVar("WorkItem")


def _run_task(
    worker_fn: Callable[[WorkItem], object], item: WorkItem, outcome: Connection
) -> None:
    """Run one task in its own process, then send None or the task's error."""
    try:
        worker_fn(item)
    except Exception as e:  # noqa: BLE001 - the parent raises it
        outcome.send(ExceptionWithTraceback(e, e.__traceback__))
    else:
        outcome.send(None)


def _receive(
    process: SpawnProcess, outcome: Connection, error_context: str
) -> Exception | None:
    """Return a task's error or None, or raise if its worker died without either."""
    try:
        if outcome.poll():
            return outcome.recv()
    except (EOFError, OSError):
        process.join()
    raise RuntimeError(
        f"Pool worker {process.name} exited unexpectedly "
        f"(exitcode={process.exitcode}) {error_context}"
    )


def _stop(processes: Iterable[SpawnProcess]) -> None:
    """Kill and reap every started process.

    SIGKILL, because a process can survive SIGTERM: until a new process has
    finished ``exec``, it runs the parent's Python-level handler, if there is
    one. Both signals end a worker without cleanup, so a worker loses nothing.
    """
    live = [process for process in processes if process.is_alive()]
    for process in live:
        process.kill()
    for process in live:
        process.join()


def run_spawn_pool(
    worker_fn: Callable[[WorkItem], object],
    args: Iterable[WorkItem],
    *,
    error_context: str,
    n_workers: int,
) -> None:
    """Run ``worker_fn`` over ``args`` in spawned processes, one per task.

    At most ``n_workers`` run at once. Workers communicate through files, so
    return values are discarded. A task's error is raised once every earlier
    task has succeeded. A worker that exits without an outcome is an error at
    once. On any BaseException, including KeyboardInterrupt and SystemExit,
    every worker is killed and reaped so none is orphaned, then the error is
    re-raised. The exception is logged unless it is a KeyboardInterrupt or
    SystemExit, where an interrupt is not an error worth a stack trace.

    Each worker has its own pipe and shares no lock, so its death at any moment
    blocks neither the parent nor another worker. ``multiprocessing.Pool`` does
    not have this property: ``Pool.terminate`` waits for ever on a queue lock
    held by an idle worker that was killed.

    Args:
        worker_fn: A module-level function (spawn requires it be picklable).
        args: One argument per task, consumed lazily.
        error_context: Phrase for the error log, e.g. "reading /path".
        n_workers: Most processes to run at once; caller has already resolved
            and validated it.
    """
    ctx = mp.get_context("spawn")
    tasks = enumerate(args, start=1)
    running: dict[int, tuple[SpawnProcess, Connection]] = {}
    errors: dict[int, Exception] = {}
    try:
        while True:
            for number, item in islice(tasks, n_workers - len(running)):
                outcome, sender = ctx.Pipe(duplex=False)
                process = ctx.Process(
                    target=_run_task,
                    args=(worker_fn, item, sender),
                    name=f"SpawnPoolWorker-{number}",
                    daemon=True,
                )
                running[number] = process, outcome
                with sender:
                    process.start()
            if not running:
                break
            exited = [n for n, (p, _) in running.items() if p.exitcode is not None]
            ready = wait([outcome for _, outcome in running.values()], timeout=0.1)
            for number, (process, outcome) in list(running.items()):
                if number in exited or outcome in ready:
                    error = _receive(process, outcome, error_context)
                    _stop([process])
                    del running[number]
                    if error is not None:
                        errors[number] = error
            if errors and min(errors) < min(running, default=float("inf")):
                raise errors[min(errors)]
    except BaseException as e:
        _stop(process for process, _ in running.values())
        if not isinstance(e, (KeyboardInterrupt, SystemExit)):
            logger.opt(exception=e).error(f"Pool error {error_context}: {e}")
        raise
