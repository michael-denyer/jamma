"""Type stubs for the _lmm_accel C extension."""

from collections.abc import Sequence
from typing import NewType, Protocol

import numpy as np
import numpy.typing as npt

ABI_VERSION: int
HAS_THREADS: int

def workspace_sizes_c(
    n_samples: int, n_cvt: int, n_grid: int, lmm_mode: int, n_threads: int
) -> tuple[int, int]: ...

# One workspace type for every n_cvt. The creator's lmm_mode picks which tests
# compute_lmm_chunk_c runs: 1 Wald, 2 LRT, 3 Score, 4 all three. Under
# lmm_mode 4 the returned dict carries three extra keys.
Workspace = NewType("Workspace", object)

def create_workspace_c(
    eigenvalues: npt.NDArray[np.float64],
    uab_invariant: npt.NDArray[np.float64],
    UtW: npt.NDArray[np.float64],
    Uty: npt.NDArray[np.float64],
    n_samples: int,
    l_min: float,
    l_max: float,
    n_grid: int,
    n_refine: int,
    n_threads: int,
    n_cvt: int,
    *,
    lmm_mode: int,
    hi_eval_null: npt.NDArray[np.float64] | None = None,
    logl_H0: float | None = None,
) -> Workspace: ...
def compute_lmm_chunk_c(
    workspace: Workspace,
    utg_t: npt.NDArray[np.float64],
    n_threads: int,
) -> dict[str, npt.NDArray[np.float64]]: ...

class _BufferProvider(Protocol):
    def __buffer__(self, flags: int, /) -> memoryview: ...

def decode_bgen_probabilities_c(
    buffers: Sequence[bytes | bytearray | memoryview | _BufferProvider],
    uncompressed_lengths: npt.NDArray[np.int64] | None,
    n_samples: int,
    dosages: npt.NDArray[np.float64],
    q11: npt.NDArray[np.uint16],
    q12: npt.NDArray[np.uint16],
    missing: npt.NDArray[np.bool_],
    bit_depth: npt.NDArray[np.uint8],
    n_threads: int,
    info_rows: npt.NDArray[np.bool_] | None = None,
    info_sums: npt.NDArray[np.int64] | None = None,
) -> tuple[int, str] | None: ...
def _workspace_bytes_c(workspace: object) -> tuple[int, int]: ...
def _get_aligned_alloc_test_ptr(n: int) -> int:
    """Return the address of an ``alloc_aligned_doubles(n)`` buffer.

    Used by tests/lmm_accel/test_lmm_accel_split.py to assert 32-byte
    alignment. Always compiled.
    """

def jamma_sentinel_oob() -> int:
    """Deliberately read one byte past a heap allocation.

    Compiled **only** when ``-DJAMMA_SENTINEL_UB`` is set, which just the
    sanitizers workflow does. Absent from every normal build, so callers must
    guard on ``hasattr`` first — tests/test_sanitizer_sentinel.py does.
    """
