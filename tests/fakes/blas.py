"""Observable fakes for BLAS thread controls. Numerical work stays real."""

import threading
from collections.abc import Callable
from contextlib import contextmanager
from types import SimpleNamespace
from typing import TypeVar

from threadpoolctl import ThreadpoolController

from jamma.core import threading as core_threading
from jamma.lmm import chunk_pipeline

_Limits = TypeVar("_Limits")


def fake_blas_controller(active_limit: list[int], transitions: list[tuple[str, int]]):
    @contextmanager
    def control(limit: int):
        previous = active_limit[0]
        transitions.append(("enter", limit))
        active_limit[0] = limit
        try:
            yield
        finally:
            active_limit[0] = previous
            transitions.append(("restore", previous))

    return control


class FakeBlasPool:
    """A threadpoolctl library with either a shared or a thread-local limit."""

    user_api = "blas"

    def __init__(self, api: str, *, local: bool):
        self.internal_api = self.prefix = self.filepath = api
        self.check_symbols = ("MKL_Set_Num_Threads_Local",) if local else ()
        self.state = threading.local() if local else SimpleNamespace()
        self.changes = []

    def info(self, **kwargs):
        return {
            "user_api": "blas",
            "internal_api": self.internal_api,
            "num_threads": getattr(self.state, "limit", 8),
        }

    def set_num_threads(self, limit):
        self.changes.append((threading.get_ident(), limit))
        self.state.limit = limit


def install_blas_pools(monkeypatch, *, local: bool):
    """Expose MKL and a process-wide OpenBLAS pool to the real threadpoolctl."""
    mkl = FakeBlasPool("mkl", local=local)
    shared = FakeBlasPool("openblas", local=False)

    def discover(controller):
        controller.lib_controllers = [mkl, shared]

    monkeypatch.setattr(ThreadpoolController, "__init__", discover)
    monkeypatch.setattr(core_threading, "is_blas_controllable", lambda: True)
    return mkl, shared


def observe_rotation_limits(
    read_limits: Callable[[], _Limits], target: int
) -> list[_Limits]:
    """Read limits during foreground preparation and every background pull."""
    caller = threading.get_ident()
    threads = []
    seen = []

    class Engine:
        def prepare(self):
            threads.append(threading.get_ident())
            seen.append(read_limits())
            return len(seen) if len(seen) <= 3 else None

        def compute_and_write(self, chunk: int) -> None:
            pass

    chunk_pipeline._drive_pipeline(
        Engine(),  # ty: ignore[invalid-argument-type]
        n_chunks=3,
        rotation_threads=target,
        n_samples=4,
        n_filtered=3,
        show_progress=False,
        progress_label="test",
    )
    assert threads[0] == caller
    assert caller not in threads[1:]
    return seen
