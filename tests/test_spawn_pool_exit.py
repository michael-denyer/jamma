"""run_spawn_pool must return or raise, and stop its workers, however a task ends."""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
import sys
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import pytest
from loguru import logger

from jamma.io._parallel_text import run_spawn_pool

pytestmark = pytest.mark.tier0

HANG_SECONDS = 100


class Outcome(NamedTuple):
    """What one run_spawn_pool call did, seen from the calling process."""

    result: str
    message: str
    cause: str
    log: list[str]
    alive: int


def _call(task: tuple[Callable[[object], None], object]) -> None:
    function, argument = task
    function(argument)


def _run_case(tasks: list, n_workers: int, report) -> None:
    """Call the pool as a program with its own SIGTERM handler would.

    The process leads its own group, so a hung case and its workers can be
    killed together.
    """

    def stop(_signal, _frame):
        raise KeyboardInterrupt

    os.setsid()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    log: list[str] = []
    logger.remove()
    logger.add(lambda message: log.append(message.record["message"]))
    result, message, cause = "returned", "", ""
    try:
        run_spawn_pool(_call, tasks, error_context="exit test", n_workers=n_workers)
    except BaseException as exc:  # noqa: BLE001 - every outcome is reported
        result, message, cause = type(exc).__name__, str(exc), str(exc.__cause__)
    report.put(Outcome(result, message, cause, log, len(mp.active_children())))


def _outcome(tasks: list, n_workers: int) -> Outcome:
    """Run a case in its own process and fail if it does not finish."""
    ctx = mp.get_context("spawn")
    report = ctx.Queue()
    parent = ctx.Process(target=_run_case, args=(tasks, n_workers, report))
    parent.start()
    try:
        parent.join(HANG_SECONDS)
        assert not parent.is_alive(), "run_spawn_pool hung"
        assert parent.exitcode == 0
        return report.get(timeout=5)
    finally:
        if parent.pid is not None and parent.is_alive():
            os.killpg(parent.pid, signal.SIGKILL)
            parent.join()
        report.close()
        report.join_thread()


def _await(path: Path) -> None:
    while not path.exists():
        time.sleep(0.01)


def _sleep_until_orphaned() -> None:
    parent = os.getppid()
    while os.getppid() == parent:
        time.sleep(0.05)


def _exit_now(code: int) -> None:
    """Call ``os._exit``, which slipcover wraps so that it cannot be pickled."""
    os._exit(code)


def _exit_with_pipes_shared(_argument: _ForksWhenPickled) -> None:
    os._exit(7)


def _ignore_sigterm(directory: Path) -> None:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    (directory / "ignoring").touch()
    _sleep_until_orphaned()


def _exit_beside_ignorer(directory: Path) -> None:
    _await(directory / "ignoring")
    os._exit(7)


def _die_when_idle(seconds: float) -> None:
    threading.Timer(seconds, os._exit, (9,)).start()


def _interrupt_parent(_argument: object) -> None:
    os.kill(os.getppid(), signal.SIGINT)
    _sleep_until_orphaned()


def _fail_first(directory: Path) -> None:
    _await(directory / "second-failed")
    time.sleep(0.5)
    raise ValueError("first task failed")


def _fail_second(directory: Path) -> None:
    (directory / "second-failed").touch()
    raise ValueError("second task failed")


def _count_running(directory: Path) -> None:
    name = uuid.uuid4().hex
    marker = directory / f"running-{name}"
    marker.touch()
    running = len(list(directory.glob("running-*")))
    (directory / f"seen-{name}").write_text(str(running))
    time.sleep(0.2)
    marker.unlink()


class _ForksWhenPickled:
    """Fork a process as the pool sends the task, which keeps copies of open pipes.

    It must not fork in pytest, which also pickles the task: the copy would hold
    the resource tracker's pipe, and pytest would wait for it at exit.
    """

    def __reduce__(self):
        if mp.parent_process() is not None and os.fork() == 0:
            _sleep_until_orphaned()
            os._exit(0)
        return _ForksWhenPickled, ()


@pytest.mark.parametrize(
    ("task", "exitcode"),
    [
        ((_exit_now, 0), 0),
        ((_exit_now, 7), 7),
        ((sys.exit, 7), 7),
    ],
    ids=["exit-0", "exit-7", "system-exit"],
)
def test_exited_worker_is_reported(task: tuple, exitcode: int) -> None:
    outcome = _outcome([task], n_workers=1)

    assert outcome.result == "RuntimeError", outcome
    assert outcome.message.startswith("Pool worker SpawnPoolWorker-")
    assert outcome.message.endswith(
        f"exited unexpectedly (exitcode={exitcode}) exit test"
    )
    assert outcome.log == [f"Pool error exit test: {outcome.message}"]
    assert outcome.alive == 0


def test_worker_that_survives_sigterm_is_stopped(tmp_path: Path) -> None:
    """A SIGTERM can be lost, so stopping a worker must not depend on one."""
    outcome = _outcome(
        [(_ignore_sigterm, tmp_path), (_exit_beside_ignorer, tmp_path)], n_workers=2
    )

    assert outcome.result == "RuntimeError", outcome
    assert "(exitcode=7)" in outcome.message
    assert outcome.alive == 0


def test_death_of_a_finished_worker_loses_nothing() -> None:
    """A worker killed after its task must not hang the tasks still running."""
    outcome = _outcome([(_die_when_idle, 0.5), (time.sleep, 2.0)], n_workers=2)

    assert outcome.result == "returned", outcome
    assert outcome.alive == 0


def test_exit_is_reported_while_another_process_holds_the_pipe() -> None:
    outcome = _outcome([(_exit_with_pipes_shared, _ForksWhenPickled())], n_workers=1)

    assert outcome.result == "RuntimeError", outcome
    assert "exited unexpectedly" in outcome.message


def test_interrupt_stops_workers_without_an_error_log() -> None:
    outcome = _outcome([(_interrupt_parent, None)], n_workers=1)

    assert outcome.result == "KeyboardInterrupt", outcome
    assert outcome.log == []
    assert outcome.alive == 0


def test_earliest_failed_task_is_raised_with_its_traceback(tmp_path: Path) -> None:
    outcome = _outcome([(_fail_first, tmp_path), (_fail_second, tmp_path)], n_workers=2)

    assert (outcome.result, outcome.message) == ("ValueError", "first task failed")
    assert "in _fail_first" in outcome.cause


def test_every_task_runs_with_at_most_n_workers_at_once(tmp_path: Path) -> None:
    outcome = _outcome([(_count_running, tmp_path)] * 5, n_workers=2)

    assert outcome.result == "returned", outcome
    seen = [int(path.read_text()) for path in tmp_path.glob("seen-*")]
    assert len(seen) == 5
    assert max(seen) <= 2
