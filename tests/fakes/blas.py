"""Observable fakes for BLAS thread controls. Numerical work stays real."""

import threading
from contextlib import contextmanager
from types import SimpleNamespace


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
