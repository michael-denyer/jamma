"""OpenMP detection for C extension compilation.

Ships inside the installed package as
``jamma._build_support.openmp_detect``. hatch_build.py loads this module
via ``importlib.util.spec_from_file_location`` under the distinct
namespace ``jamma_build_support.openmp_detect`` because the package is
not yet installed at wheel-build time and a regular import would pull in
the full jamma runtime (loguru, numpy, ...).

The core problem: MKL-backed numpy bundles Intel OpenMP (libiomp5).  Two
failure modes exist when compiling C extensions with OpenMP on such systems:

1. **Dual runtime** (Error #15): linking ``-fopenmp`` on GCC implicitly adds
   ``-lgomp``, creating two OpenMP runtimes.  Suppressed by
   ``KMP_DUPLICATE_LIB_OK=TRUE`` but unreliable.

2. **GOMP shim assertion** (Error #13): even when linked against libiomp5
   only, GCC's ``-fopenmp`` emits ``GOMP_*`` ABI calls.  libiomp5 provides
   a compatibility shim for these, but it has assertion failures
   (``kmp_runtime.cpp``) after heavy MKL LAPACK usage (e.g. DSYEVR).

Solution: prefer **clang** when libiomp5 is present.  Clang with
``-fopenmp`` natively generates ``kmp_*`` calls that libiomp5 handles
correctly — no GOMP shim involved.  Falls back to GCC with a warning.
"""

from __future__ import annotations

import importlib.metadata
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .build_models import BuildReport

_LIBIOMP5_SHARED_NAME = re.compile(r"^libiomp5(?:-[0-9a-fA-F]{6,})?\.so(?:\.[0-9]+)*$")


def _libiomp5_candidate(directory: Path) -> Path | None:
    """Return the preferred loadable Intel OpenMP runtime in a directory."""
    return _preferred_libiomp5(directory.iterdir())


def _is_regular_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _preferred_libiomp5(paths: Iterable[Path]) -> Path | None:
    """Return the preferred loadable Intel OpenMP runtime among paths."""
    candidates = [
        path
        for path in paths
        if _LIBIOMP5_SHARED_NAME.fullmatch(path.name) and _is_regular_file(path)
    ]
    if not candidates:
        return None

    def preference(path: Path) -> tuple[int, str]:
        name = path.name
        if name == "libiomp5.so":
            return (0, name)
        if name.startswith("libiomp5.so."):
            return (1, name)
        return (2, name)

    return min(candidates, key=preference)


def _intel_openmp_distribution_libiomp5() -> Path | None:
    """Return libiomp5 from the ``intel-openmp`` pip distribution, if installed.

    The distribution installs the runtime at ``<prefix>/lib/libiomp5.so``,
    outside any package directory, so only its file record finds it.
    """
    try:
        files = importlib.metadata.files("intel-openmp")
    except importlib.metadata.PackageNotFoundError:
        return None
    if not files:
        return None
    # RECORD paths climb out of site-packages (../../../lib/libiomp5.so).
    return _preferred_libiomp5(Path(os.path.normpath(f.locate())) for f in files)


def openmp_disabled_by_env() -> bool:
    """Return whether JAMMA_NO_OPENMP disables OpenMP.

    Applies the same presence-based rule as ``jamma.core.constants.env_flag``,
    spelled out here because ``_build_support`` runs under PEP 517 build
    isolation with no runtime jamma module importable. Named rather than inline
    so a test can hold the two spellings against each other.
    """
    return os.environ.get("JAMMA_NO_OPENMP", "").strip() not in ("", "0")


def detect_openmp_flags(
    cc_cmd: str,
    system: str,
    report: BuildReport,
) -> tuple[list[str], list[str], str]:
    """Detect OpenMP compile and link flags for the current platform.

    Args:
        cc_cmd: C compiler command name (e.g. "gcc", "cc").
        system: Platform name from ``platform.system()`` ("Linux" or "Darwin").
        report: Output channel; probe progress goes to ``detail`` and unsafe
            OpenMP setups to ``warn``.

    Returns:
        ``(compile_flags, link_flags, cc_override)`` for OpenMP, or
        ``([], [], cc_cmd)`` if unavailable.  ``cc_override`` may differ
        from *cc_cmd* when the detector switches to clang for libiomp5
        compatibility (see ``_detect_linux_openmp_flags``).
    """
    if openmp_disabled_by_env():
        report.detail(
            "OpenMP disabled (JAMMA_NO_OPENMP set). "
            "C extensions will be single-threaded."
        )
        return ([], [], cc_cmd)
    if system == "Darwin":
        cflags, lflags = _detect_darwin_openmp_flags(report)
        return (cflags, lflags, cc_cmd)
    return _detect_linux_openmp_flags(cc_cmd, report)


def _detect_darwin_openmp_flags(
    report: BuildReport,
) -> tuple[list[str], list[str]]:
    """Detect OpenMP via Homebrew libomp on macOS."""
    try:
        result = subprocess.run(
            ["brew", "--prefix", "libomp"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            stderr = result.stderr.strip()
            report.detail(
                "OpenMP not available (brew --prefix libomp failed, "
                f"exit code {result.returncode}): {stderr or '<no stderr>'}. "
                "Extension will be single-threaded. "
                "Install for parallelism: brew install libomp"
            )
            return ([], [])
        prefix = result.stdout.strip()
        lib_dir = Path(prefix) / "lib"
        if lib_dir.is_dir():
            report.detail(f"OpenMP: Homebrew libomp at {prefix}")
            return (
                [f"-I{prefix}/include", "-Xpreprocessor", "-fopenmp"],
                [f"-L{prefix}/lib", "-lomp"],
            )
        report.detail(
            f"OpenMP: Homebrew prefix {prefix} exists but lib/ not found. "
            "Extension will be single-threaded. "
            "Install for parallelism: brew install libomp"
        )
    except FileNotFoundError:
        report.detail(
            "OpenMP not available (brew not found on PATH). "
            "Extension will be single-threaded. "
            "Install for parallelism: brew install libomp"
        )
    except subprocess.TimeoutExpired:
        report.detail(
            "OpenMP not available (brew --prefix libomp timed out after 10s — "
            "stuck brew install?). Extension will be single-threaded."
        )
    return ([], [])


def _detect_linux_openmp_flags(
    cc_cmd: str,
    report: BuildReport,
) -> tuple[list[str], list[str], str]:
    """Detect the best OpenMP flags for Linux.

    Prefers Intel OpenMP (libiomp5) when available to avoid the libgomp/libiomp5
    dual-runtime conflict on systems with MKL-backed numpy. MKL uses libiomp5
    internally; linking against libgomp creates two OpenMP runtimes in the
    same process, which can cause thread oversubscription or hangs.

    When libiomp5 is found, we prefer clang over GCC as the compiler.  GCC's
    ``-fopenmp`` emits ``GOMP_*`` ABI calls even when linked against libiomp5;
    libiomp5 provides a GOMP compatibility shim, but it has known assertion
    failures (``kmp_runtime.cpp``) after heavy MKL LAPACK usage (e.g.
    DSYEVR).  Clang with ``-fopenmp`` natively generates ``kmp_*`` calls
    that libiomp5 handles correctly.

    Detection order:
    1. libiomp5 via ``_find_libiomp5`` (``JAMMA_LIBIOMP5``, numpy's bundled
       libs, the ``intel-openmp`` distribution, ``sys.prefix/lib``, system
       paths) → prefer clang, fallback to GCC
    2. libgomp (GNU OpenMP) → standard fallback via -fopenmp
    """
    libiomp5_path = _find_libiomp5(report)
    if libiomp5_path is not None:
        return _openmp_flags_for_libiomp5(cc_cmd, libiomp5_path, report)

    # Fallback to GNU OpenMP (libgomp). Safe to use -fopenmp for both
    # compile and link on systems without libiomp5. Surface this via
    # warn, not detail: on an MKL-backed numpy box where libiomp5 was
    # expected but the detector missed it (unusual install layout),
    # silently linking libgomp produces dual-runtime crashes at runtime
    # ("OMP: Error #15"). An always-visible log line lets the user catch
    # this before they deploy.
    report.warn(
        f"OpenMP: using GNU libgomp via -fopenmp ({cc_cmd}). If this is "
        "an MKL-backed numpy environment, libiomp5 should have been "
        "detected — missing it risks dual OpenMP runtime crashes."
    )
    return (["-fopenmp"], ["-fopenmp"], cc_cmd)


def _find_libiomp5(report: BuildReport) -> Path | None:
    """Locate libiomp5.so for linking the C extensions.

    Search order: the ``JAMMA_LIBIOMP5`` path, numpy's bundled libs, the
    ``intel-openmp`` distribution's file record, ``sys.prefix/lib``, then
    system library directories.

    Raises:
        FileNotFoundError: ``JAMMA_LIBIOMP5`` is set but names no file. An
            explicit pin that silently fell back to libgomp would rebuild the
            dual-runtime crash it exists to prevent.
    """
    pinned = os.environ.get("JAMMA_LIBIOMP5", "").strip()
    if pinned:
        lib = Path(pinned)
        if not lib.is_file():
            raise FileNotFoundError(f"JAMMA_LIBIOMP5={pinned} is not a file")
        report.detail(f"Intel OpenMP found (JAMMA_LIBIOMP5): {lib}")
        return lib

    try:
        import numpy as np

        np_dir = Path(np.__file__).parent
        search_dirs = [
            np_dir / ".libs",
            np_dir.parent / "numpy.libs",
            np_dir / "_core" / ".libs",
        ]
        for d in search_dirs:
            if not d.is_dir():
                continue
            lib = _libiomp5_candidate(d)
            if lib is not None:
                report.detail(f"Intel OpenMP found: {lib}")
                return lib
    except ImportError as e:
        # numpy failing to import during a probe is itself a signal — an
        # ILP64 ABI mismatch is exactly what runtime recompile exists to fix,
        # and silently skipping to the system-path fallback can pick up a
        # mismatched libiomp5. Log so post-mortems can see the miss.
        report.detail(
            f"libiomp5 probe: numpy import failed ({e}); "
            "falling through to system paths"
        )

    lib = _intel_openmp_distribution_libiomp5()
    if lib is not None:
        report.detail(f"Intel OpenMP found (intel-openmp distribution): {lib}")
        return lib

    # pip build isolation hides the installing environment's distributions
    # from importlib.metadata but keeps its sys.prefix, where intel-openmp
    # puts the runtime.
    prefix_lib = Path(sys.prefix) / "lib"
    if prefix_lib.is_dir():
        lib = _libiomp5_candidate(prefix_lib)
        if lib is not None:
            report.detail(f"Intel OpenMP found (sys.prefix): {lib}")
            return lib

    # Check well-known system paths for libiomp5
    for search_dir in (Path("/usr/lib"), Path("/usr/lib64"), Path("/usr/local/lib")):
        if not search_dir.is_dir():
            continue
        lib = _libiomp5_candidate(search_dir)
        if lib is not None:
            report.detail(f"Intel OpenMP found (system): {lib}")
            return lib

    return None


# Mirrors the extension sources: omp.h, a parallel region, an omp_* call. A
# probe without them passes on hosts where the real compile cannot find omp.h
# or the real link cannot resolve the __kmpc_* entry points.
_CLANG_PROBE_SOURCE = """\
#include <omp.h>
int main(void) {
    int n = 0;
#pragma omp parallel reduction(+ : n)
    n += omp_get_thread_num() >= 0;
    return n > 0 ? 0 : 1;
}
"""


def _intel_openmp_include_dir(libiomp5_path: Path) -> Path | None:
    """Return the directory holding the omp.h shipped beside libiomp5, if any.

    The ``intel-openmp`` wheel installs ``<prefix>/lib/libiomp5.so`` and
    ``<prefix>/opt/compiler/include/omp.h``. clang only has its own omp.h
    when ``libomp-dev`` is installed, so without this header clang cannot
    compile the OpenMP sources. The path is resolved first so a symlink such
    as ``/usr/local/lib/libiomp5.so`` leads to the wheel's prefix.
    """
    include_dir = libiomp5_path.resolve().parent.parent / "opt" / "compiler" / "include"
    return include_dir if (include_dir / "omp.h").is_file() else None


def _clang_probe_commands(
    clang_path: str,
    compile_flags: list[str],
    link_flags: list[str],
    source: Path,
) -> tuple[list[str], list[str]]:
    """Return the compile and link argv for the clang+libiomp5 probe.

    The two steps match ``execute_build``: ``-fopenmp`` only at compile
    time, then a link that names libiomp5 by path. Passing ``-fopenmp`` to
    the link would make clang add ``-lomp``, which fails wherever LLVM's
    libomp is not installed, even though the build never links it.
    """
    obj = source.with_suffix(".o")
    return (
        [clang_path, *compile_flags, "-c", str(source), "-o", str(obj)],
        [clang_path, str(obj), "-o", str(source.with_suffix("")), *link_flags],
    )


def _openmp_flags_for_libiomp5(
    cc_cmd: str,
    libiomp5_path: Path,
    report: BuildReport,
) -> tuple[list[str], list[str], str]:
    """Build OpenMP flags for linking against a specific libiomp5.

    Prefers clang when available — clang with ``-fopenmp`` natively generates
    ``kmp_*`` calls compatible with libiomp5.  GCC generates ``GOMP_*`` calls
    that go through libiomp5's compatibility shim, which has known assertion
    failures (``OMP: Error #13 at kmp_runtime.cpp``) after heavy MKL LAPACK
    usage.
    """
    lib_dir = libiomp5_path.parent
    link_flags = [str(libiomp5_path), f"-Wl,-rpath,{lib_dir}"]

    # Prefer clang for libiomp5 compatibility — avoids GOMP shim bugs.
    # clang with -fopenmp natively generates kmp_* calls; GCC generates
    # GOMP_* calls that use libiomp5's buggy compatibility shim.
    clang_path = shutil.which("clang")
    if clang_path is not None:
        clang_compile = ["-fopenmp"]
        include_dir = _intel_openmp_include_dir(libiomp5_path)
        if include_dir is not None:
            clang_compile.append(f"-I{include_dir}")
        with tempfile.TemporaryDirectory(prefix="jamma-omp-probe-") as tmp:
            source = Path(tmp) / "probe.c"
            source.write_text(_CLANG_PROBE_SOURCE)
            try:
                for command in _clang_probe_commands(
                    clang_path, clang_compile, link_flags, source
                ):
                    result = subprocess.run(
                        command, capture_output=True, text=True, timeout=10
                    )
                    if result.returncode != 0:
                        break
            except (OSError, subprocess.TimeoutExpired) as e:
                # Broken clang symlink (OSError/FileNotFoundError) or a wedged
                # compiler (TimeoutExpired) must not crash detection — the whole
                # point of this probe is to decide whether to use clang. Fall
                # through to the GCC+libiomp5 path.
                report.detail(
                    f"clang found but probe failed ({type(e).__name__}: {e}); "
                    "falling back to GCC"
                )
            else:
                if result.returncode == 0:  # type: ignore[unbound-name]
                    report.detail(
                        f"Using clang ({clang_path}) for libiomp5 compatibility "
                        f"(avoids GCC GOMP shim assertion failures)"
                    )
                    return (clang_compile, link_flags, clang_path)
                report.detail(
                    f"clang found but OpenMP test failed: {result.stderr.strip()}"
                )

    # Fallback to GCC — compile with -fopenmp (generates GOMP_* calls),
    # link against libiomp5 by full path.  This relies on libiomp5's GOMP
    # compatibility shim, which may trigger assertion failures after MKL
    # LAPACK operations on some systems.
    # warn (always visible), not detail: this is a known-crashy configuration.
    report.warn(
        f"WARNING: Using {cc_cmd} with libiomp5 — GCC's GOMP compatibility "
        f"shim may cause assertion failures after MKL LAPACK calls.  "
        f"Install clang to avoid this: apt-get install clang"
    )
    return (["-fopenmp"], link_flags, cc_cmd)
