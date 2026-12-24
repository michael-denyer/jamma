"""Loader for the `_lmm_accel` C extension.

The one place that imports, ABI-validates, and (on failure) auto-recompiles
`_lmm_accel`, through the shared seam in `jamma._native`.

``available()`` and ``require()`` read ``_accel`` on every call, so a test that
clears ``accel._accel`` (directly, or through the ``no_c_kernels`` fixture in
``tests/conftest.py``) drives the fallback for real rather than describing it.
``HAS_THREADS`` is computed once, at import, and does not follow a later change
to ``_accel``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict, cast

from jamma._build_support.compile_and_link import LMM_ACCEL_SPEC
from jamma._native import _load_c_module
from jamma.core.constants import env_flag

if TYPE_CHECKING:
    from types import ModuleType

    import numpy as np

    from jamma.lmm import _lmm_accel

    class _NativeModule(ModuleType):
        """Operations exported by the ABI-checked module, typed from its stub."""

        workspace_sizes_c = staticmethod(_lmm_accel.workspace_sizes_c)
        create_workspace_c = staticmethod(_lmm_accel.create_workspace_c)
        compute_lmm_chunk_c = staticmethod(_lmm_accel.compute_lmm_chunk_c)
        decode_bgen_probabilities_c = staticmethod(
            _lmm_accel.decode_bgen_probabilities_c
        )


class NullModelInputs(TypedDict, total=False):
    """Keyword inputs for the null-model tests enabled in this workspace."""

    hi_eval_null: np.ndarray
    logl_H0: float


_EXPECTED_ABI_VERSION = 25

_accel = cast(
    "_NativeModule | None", _load_c_module(LMM_ACCEL_SPEC, _EXPECTED_ABI_VERSION)
)

if _accel is None and not env_flag("JAMMA_FORCE_NUMPY_FALLBACK"):
    from loguru import logger as _logger

    _logger.warning(
        "C extension _lmm_accel not available — using pure-Python path "
        "(LMM may be slower without C extension; magnitude depends on "
        "dataset size and core count). To compile, run: "
        "python -m jamma.lmm._compile_accel"
    )
    del _logger

HAS_THREADS: bool = bool(_accel is not None and _accel.HAS_THREADS)


def available() -> bool:
    """Report whether the loaded C extension is usable right now."""
    return _accel is not None


def require() -> _NativeModule:
    """Return the loaded C extension, or raise naming the fix.

    Every kernel entry point needs the same guard. Hand-writing it per symbol
    drifted before: some sites raised while others asserted, and an assert
    vanishes under ``python -O``, turning a clear diagnostic into a
    ``NoneType is not callable`` from inside the C call.
    """
    if _accel is None:
        raise RuntimeError(
            "This kernel requires the _lmm_accel C extension with ABI version "
            f"{_EXPECTED_ABI_VERSION}. Recompile: python -m jamma.lmm._compile_accel"
        )
    return _accel
