"""Tests for jamma._native.auto_recompile_c_extension.

Covers the observable outcomes of the runtime recompile shim:
  1. compile_extension raises -> False + warning log + fallback msg
  2. compile_extension returns False -> False + warning log + fallback msg
  3. compile_extension returns True -> True + sys.modules key evicted

The shim is a thin lock-and-retry wrapper around
``jamma._build_support.compile_and_link.compile_extension``. Tests here run
against the shim's public contract only; no real subprocess / compilation
ever fires. End-to-end wheel-install -> auto_recompile_c_extension -> real
compile coverage is tracked as a follow-up (tier2, scratch venv) and is not
yet implemented.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from jamma._native import _import_and_validate, auto_recompile_c_extension

pytestmark = pytest.mark.tier0


def _fake_spec(*, output_stem, sys_module_key, label):
    """Build a BuildSpec carrying only the load identity these tests exercise."""
    from jamma._build_support.build_models import BuildSpec

    return BuildSpec(
        package_parts=(),
        source_parts=(),
        include_parts=(),
        sources=(),
        lapack_sources=(),
        output_stem=output_stem,
        sys_module_key=sys_module_key,
        fallback_label=label,
    )


def _recompile(*, output_stem, sys_module_key, label):
    return auto_recompile_c_extension(
        _fake_spec(
            output_stem=output_stem,
            sys_module_key=sys_module_key,
            label=label,
        )
    )


def _patch_compile_extension(monkeypatch, fn):
    """Patch the ``compile_extension`` the shim calls.

    ``auto_recompile_c_extension`` looks it up on the ``compile_and_link``
    module at call time, so patching the module attribute redirects it.
    """
    import jamma._build_support.compile_and_link as compile_and_link_mod

    monkeypatch.setattr(compile_and_link_mod, "compile_extension", fn)


def _stub_compile(result):
    """Build a fake ``compile_extension(spec, package_dir, report, *, dev_mode)``
    that ignores every argument and returns ``result``."""

    def _fake(spec, package_dir, report, *, dev_mode):
        return result

    return _fake


@pytest.fixture(autouse=True)
def _isolate_lock_files(monkeypatch, tmp_path):
    """Redirect every test's lock file into tmp_path.

    Without this, _lock_path_for derives the lock path from the fake
    sys_module_key (e.g. "jamma._fake_ext_success") and writes a
    .lock file into the real src/jamma/ source tree on every run.
    """
    import jamma._native as recompile_mod

    monkeypatch.setattr(
        recompile_mod,
        "_lock_path_for",
        lambda key: tmp_path / f"{key.replace('.', '_')}.lock",
    )


def test_compiler_raises_returns_false_and_does_not_evict(monkeypatch):
    """Exception during compile -> False; stale module entry must remain.

    If the shim popped sys.modules on failure, a subsequent import would
    try to rebuild from scratch and likely re-hit the same crash loop.
    """
    sys_key = "jamma._fake_ext_raises"

    def _raises(spec, package_dir, report, *, dev_mode):
        raise RuntimeError("fake failure")

    _patch_compile_extension(monkeypatch, _raises)
    sentinel = type(sys)("jamma._fake_ext_raises")
    monkeypatch.setitem(sys.modules, sys_key, sentinel)

    result = _recompile(
        output_stem="_fake_ext_raises",
        sys_module_key=sys_key,
        label="fake",
    )

    assert result is False
    assert sys.modules.get(sys_key) is sentinel, (
        "stale module must NOT be evicted on failure — eviction would "
        "force re-import into the same broken path"
    )


def test_compiler_returns_false_does_not_evict(monkeypatch):
    """compile_extension returned False -> shim returns False, no eviction."""
    sys_key = "jamma._fake_ext_false"

    _patch_compile_extension(monkeypatch, _stub_compile(False))
    sentinel = type(sys)("jamma._fake_ext_false")
    monkeypatch.setitem(sys.modules, sys_key, sentinel)

    result = _recompile(
        output_stem="_fake_ext_false",
        sys_module_key=sys_key,
        label="fake",
    )

    assert result is False
    assert sys.modules.get(sys_key) is sentinel


def test_successful_recompile_evicts_stale_module(monkeypatch):
    """Success path -> returns True AND pops the stale sys.modules entry so
    subsequent import picks up the freshly compiled .so."""
    sys_key = "jamma._fake_ext_success"

    _patch_compile_extension(monkeypatch, _stub_compile(True))
    stale = type(sys)("jamma._fake_ext_success")
    monkeypatch.setitem(sys.modules, sys_key, stale)

    result = _recompile(
        output_stem="_fake_ext_success",
        sys_module_key=sys_key,
        label="fake",
    )

    assert result is True
    assert sys_key not in sys.modules, (
        "success must evict the stale module so re-import picks up the "
        "freshly compiled .so — a regression here would silently serve "
        "stale bytecode forever"
    )


def test_successful_recompile_with_no_prior_sys_modules_entry(monkeypatch):
    """pop(key, None) must not raise when the key was never present."""
    sys_key = "jamma._fake_ext_no_prior"

    _patch_compile_extension(monkeypatch, _stub_compile(True))
    monkeypatch.delitem(sys.modules, sys_key, raising=False)

    result = _recompile(
        output_stem="_fake_ext_no_prior",
        sys_module_key=sys_key,
        label="fake",
    )

    assert result is True


def test_build_warnings_reach_the_log_as_warnings(monkeypatch, capsys):
    """A build warning (an OpenMP retry) reported during runtime recompile
    must reach the user as a logged warning. Without this, runtime recompile
    silently falls back to single-threaded with no user-visible signal.
    """
    from loguru import logger as _logger

    sys_key = "jamma._fake_ext_retry"
    calls: list[str] = []

    def _compile(spec, package_dir, report, *, dev_mode):
        calls.append(spec.output_stem)
        report.warn("OpenMP compilation failed, retrying without OpenMP")
        return True

    _patch_compile_extension(monkeypatch, _compile)
    monkeypatch.delitem(sys.modules, sys_key, raising=False)

    # Route loguru to stderr so capsys can observe it.
    sink_id = _logger.add(sys.stderr, level="WARNING")
    try:
        result = _recompile(
            output_stem="_fake_ext_retry",
            sys_module_key=sys_key,
            label="fake",
        )
    finally:
        _logger.remove(sink_id)

    assert result is True
    assert calls == ["_fake_ext_retry"]
    captured = capsys.readouterr()
    assert captured.err.count("OpenMP compilation failed") == 1, (
        "a build warning must be logged exactly once at WARNING level"
    )


def test_concurrent_recompiles_serialize(monkeypatch, tmp_path):
    """Regression for jamma-oy1c: N threads triggering auto_recompile must
    not interleave inside compile_extension. The file lock around the
    compiler call must serialize them.

    Uses 8 threads with a 100ms critical section and a shared lock path.
    The timestamp-based overlap check is strict: any two threads whose
    [enter, exit] intervals intersect are a lock failure. Exit counter
    plus overlap check together prove mutual exclusion.
    """
    import threading
    import time

    import jamma._native as recompile_mod

    # All threads share one lock file — the invariant under test.
    shared_lock = tmp_path / "shared.lock"
    monkeypatch.setattr(recompile_mod, "_lock_path_for", lambda key: shared_lock)

    n_workers = 8
    critical_sleep_s = 0.1

    # Record (enter_ns, exit_ns) per call.
    intervals: list[tuple[int, int]] = []
    intervals_lock = threading.Lock()

    def slow_compile(spec, package_dir, report, *, dev_mode):
        enter_ns = time.monotonic_ns()
        time.sleep(critical_sleep_s)
        exit_ns = time.monotonic_ns()
        with intervals_lock:
            intervals.append((enter_ns, exit_ns))
        return True

    _patch_compile_extension(monkeypatch, slow_compile)

    # Each worker uses a distinct sys_module_key so the post-lock re-import
    # check cannot short-circuit them — isolates lock serialization from
    # the already-built fast-path.
    sys_keys = [f"jamma._fake_ext_concurrent_{i}" for i in range(n_workers)]
    for k in sys_keys:
        monkeypatch.setitem(sys.modules, k, type(sys)(k))

    results: list[bool] = []
    results_lock = threading.Lock()

    def worker(sys_key: str) -> None:
        r = _recompile(
            output_stem="_fake_ext_concurrent",
            sys_module_key=sys_key,
            label="fake",
        )
        with results_lock:
            results.append(r)

    threads = [threading.Thread(target=worker, args=(k,)) for k in sys_keys]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results == [True] * n_workers, (
        f"all {n_workers} recompiles must succeed, got {results!r}"
    )
    assert len(intervals) == n_workers, (
        f"compile_extension must run {n_workers} times, got {len(intervals)}"
    )

    # Observable invariant: no two intervals overlap. Sort by enter time
    # and check each subsequent enter is >= previous exit.
    intervals.sort()
    for i in range(1, len(intervals)):
        prev_exit = intervals[i - 1][1]
        this_enter = intervals[i][0]
        assert this_enter >= prev_exit, (
            f"intervals {intervals[i - 1]} and {intervals[i]} overlap — "
            f"file lock failed to serialize. Concurrent linkers will race "
            f"on the .so output path."
        )


def test_concurrent_recompiles_fail_without_lock(monkeypatch, tmp_path):
    """Negative control: if the lock is stubbed to a no-op, overlap IS
    observed. Proves the preceding test would catch a broken lock — it
    isn't just passing because the scheduler happens to serialize.
    """
    import contextlib
    import threading
    import time

    import jamma._native as recompile_mod

    shared_lock = tmp_path / "shared.lock"
    monkeypatch.setattr(recompile_mod, "_lock_path_for", lambda key: shared_lock)

    # Replace _file_lock with a no-op context manager — simulates a broken
    # lock implementation.
    @contextlib.contextmanager
    def _no_op_lock(_path):
        yield

    monkeypatch.setattr(recompile_mod, "_file_lock", _no_op_lock)

    n_workers = 8
    critical_sleep_s = 0.1

    intervals: list[tuple[int, int]] = []
    intervals_lock = threading.Lock()

    def slow_compile(spec, package_dir, report, *, dev_mode):
        enter_ns = time.monotonic_ns()
        time.sleep(critical_sleep_s)
        exit_ns = time.monotonic_ns()
        with intervals_lock:
            intervals.append((enter_ns, exit_ns))
        return True

    _patch_compile_extension(monkeypatch, slow_compile)

    sys_keys = [f"jamma._fake_ext_nolock_{i}" for i in range(n_workers)]
    for k in sys_keys:
        monkeypatch.setitem(sys.modules, k, type(sys)(k))

    def worker(sys_key: str) -> None:
        _recompile(
            output_stem="_fake_ext_nolock",
            sys_module_key=sys_key,
            label="fake",
        )

    threads = [threading.Thread(target=worker, args=(k,)) for k in sys_keys]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Without the lock, threads MUST overlap given 8 workers * 100ms sleep
    # on any modern scheduler. If this assertion ever spuriously fails
    # (e.g. CI on a single-core VM serializes everything), raise n_workers
    # or critical_sleep_s — do not relax the assertion.
    intervals.sort()
    overlap_found = any(
        intervals[i][0] < intervals[i - 1][1] for i in range(1, len(intervals))
    )
    assert overlap_found, (
        "Negative control did not detect overlap — the positive test above "
        "may pass whether or not the lock works. Review test timing."
    )


# --- _lock_path_for coverage ---
#
# The autouse _isolate_lock_files fixture monkeypatches
# recompile_mod._lock_path_for for every test. These tests need the REAL
# function, so they undo the monkeypatch first.


def test_lock_path_for_installed_package_lives_in_package_dir(monkeypatch):
    """For an installed package, the lock file is placed next to the .so so
    concurrent interpreters sharing site-packages serialize on it.

    Uses the ``jamma.core`` package — always present in-tree and packaged.
    """
    monkeypatch.undo()  # drop the autouse _lock_path_for patch

    from jamma._native import _lock_path_for

    path = _lock_path_for("jamma.core._fake_ext")

    import jamma.core as jamma_core

    # Resolve both sides for symlink parity (e.g. macOS /var vs /private/var).
    pkg_dir = Path(next(iter(jamma_core.__path__))).resolve()
    assert path.resolve().is_relative_to(pkg_dir), (
        f"lock path {path} must live inside package dir {pkg_dir} "
        f"so site-packages-shared interpreters serialize on it"
    )
    import sysconfig as _sysconfig

    ext_suffix = _sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    assert path.name.endswith(f"{ext_suffix}.lock"), (
        f"lock path {path} must end with {ext_suffix}.lock, got {path.name!r}"
    )


def test_lock_path_for_unknown_package_falls_back_to_tempdir(monkeypatch):
    """When find_spec returns None (package truly missing), the helper must
    fall back to tempdir rather than raising.
    """
    monkeypatch.undo()

    import tempfile as _tempfile

    from jamma._native import _lock_path_for

    path = _lock_path_for("jamma_nonexistent_pkg_xyz._x")

    tempdir = Path(_tempfile.gettempdir()).resolve()
    assert path.resolve().is_relative_to(tempdir), (
        f"fallback path {path} must live in tempdir {tempdir}"
    )
    assert path.name.endswith(".lock")


def test_lock_path_for_toplevel_module_falls_back_to_tempdir(monkeypatch):
    """A sys_module_key with no dot (no package) must hit the tempdir
    fallback branch — the ``if package_name:`` check gates the package-dir
    path and must not raise on top-level names.
    """
    monkeypatch.undo()

    import tempfile as _tempfile

    from jamma._native import _lock_path_for

    path = _lock_path_for("_toplevel_ext")

    tempdir = Path(_tempfile.gettempdir()).resolve()
    assert path.resolve().is_relative_to(tempdir)
    assert path.name.endswith(".lock")


def test_lock_skipped_when_sibling_recompiled(monkeypatch, tmp_path):
    """After acquiring the lock, if a sibling already rebuilt the .so the
    shim must skip its own compile and return True. Avoids redundant
    rebuilds in pytest-xdist worker pools where N workers all hit the
    same ABI mismatch on first import.
    """
    import importlib as importlib_mod

    import jamma._native as recompile_mod

    monkeypatch.setattr(
        recompile_mod, "_lock_path_for", lambda key: tmp_path / "shared.lock"
    )

    sys_key = "jamma._fake_ext_skip"

    compile_calls = [0]

    def should_not_compile(spec, package_dir, report, *, dev_mode):
        compile_calls[0] += 1
        return True

    _patch_compile_extension(monkeypatch, should_not_compile)

    # The shim's post-lock recheck is:
    #   if sys_module_key not in sys.modules:
    #       importlib.import_module(sys_module_key)  # success -> skip rebuild
    # So we must (a) delete the key from sys.modules and (b) make
    # import_module succeed (simulating "sibling process already rebuilt
    # the .so and registered it"). Patching import_module to populate
    # sys.modules and return a fake module is the cleanest way.
    monkeypatch.delitem(sys.modules, sys_key, raising=False)
    sibling_built = type(sys)(sys_key)

    real_import = importlib_mod.import_module

    def fake_import(name):
        if name == sys_key:
            sys.modules[name] = sibling_built
            return sibling_built
        return real_import(name)

    monkeypatch.setattr(recompile_mod.importlib, "import_module", fake_import)

    result = _recompile(
        output_stem="_fake_ext_skip",
        sys_module_key=sys_key,
        label="fake",
    )

    assert result is True
    assert compile_calls[0] == 0, (
        "compile_extension must be skipped when sibling process already "
        f"rebuilt the .so, but it was called {compile_calls[0]} time(s)"
    )


# --- WARNING-level logging on load failure (surface reason, not silence it) ---


def _fake_build_spec(*, output_stem, sys_module_key, fallback_label, required_attrs=()):
    from jamma._build_support.build_models import BuildSpec

    return BuildSpec(
        package_parts=(),
        source_parts=(),
        include_parts=(),
        sources=(),
        lapack_sources=(),
        output_stem=output_stem,
        sys_module_key=sys_module_key,
        fallback_label=fallback_label,
        required_attrs=required_attrs,
    )


def test_import_and_validate_import_error_logs_warning_with_reason(capsys):
    """A genuine import failure (dlopen error, missing .so) must be a
    WARNING carrying the exception text, not a DEBUG line the user never
    sees behind the generic 'not available' message.
    """
    from loguru import logger as _logger

    spec = _fake_build_spec(
        output_stem="_fake_ext_importerr",
        sys_module_key="jamma._fake_ext_that_does_not_exist_importerr",
        fallback_label="fake-fallback",
    )

    sink_id = _logger.add(sys.stderr, level="WARNING")
    try:
        result = _import_and_validate(spec, expected_abi=1)
    finally:
        _logger.remove(sink_id)

    assert result is None
    captured = capsys.readouterr()
    assert "_fake_ext_importerr" in captured.err
    assert "fake-fallback" in captured.err
    assert "No module named" in captured.err, (
        "the ImportError text must be included so the user knows why the "
        "compiled extension failed to import"
    )


def test_import_and_validate_missing_abi_version_logs_warning(monkeypatch, capsys):
    """A module with no ABI_VERSION attribute must log a WARNING naming the
    missing attribute, not a silent DEBUG line.
    """
    from loguru import logger as _logger

    sys_key = "jamma._fake_ext_no_abi"
    fake_mod = type(sys)(sys_key)
    monkeypatch.setitem(sys.modules, sys_key, fake_mod)

    spec = _fake_build_spec(
        output_stem="_fake_ext_no_abi",
        sys_module_key=sys_key,
        fallback_label="fake-fallback",
    )

    sink_id = _logger.add(sys.stderr, level="WARNING")
    try:
        result = _import_and_validate(spec, expected_abi=1)
    finally:
        _logger.remove(sink_id)

    assert result is None
    captured = capsys.readouterr()
    assert "ABI_VERSION missing" in captured.err
    assert "fake-fallback" in captured.err


def test_import_and_validate_missing_required_attrs_logs_warning_with_names(
    monkeypatch, capsys
):
    """A module missing a declared required_attrs symbol must log a WARNING
    naming the missing attribute(s), not a silent DEBUG line. A
    required_attrs typo would otherwise trigger a wasted rebuild and then a
    silent fallback with no way to tell why.
    """
    from loguru import logger as _logger

    sys_key = "jamma._fake_ext_missing_attr"
    fake_mod = type(sys)(sys_key)
    fake_mod.ABI_VERSION = 1  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, sys_key, fake_mod)

    spec = _fake_build_spec(
        output_stem="_fake_ext_missing_attr",
        sys_module_key=sys_key,
        fallback_label="fake-fallback",
        required_attrs=("dgemm", "eigh"),
    )

    sink_id = _logger.add(sys.stderr, level="WARNING")
    try:
        result = _import_and_validate(spec, expected_abi=1)
    finally:
        _logger.remove(sink_id)

    assert result is None
    captured = capsys.readouterr()
    assert "dgemm" in captured.err
    assert "eigh" in captured.err
    assert "fake-fallback" in captured.err


@pytest.mark.parametrize("spec_name", ["LMM_ACCEL_SPEC", "JLINALG_SPEC"])
def test_recompile_builds_from_the_directory_holding_the_sources(
    monkeypatch, spec_name
):
    """The shim must hand ``compile_extension`` the installed ``jamma/`` dir.

    ``run_build`` joins the spec's parts onto it and refuses to build when a
    source is missing, so a wrong directory turns every runtime rebuild into a
    "C source files missing" warning and a permanent NumPy fallback.
    """
    from jamma._build_support import build_models

    spec = getattr(build_models, spec_name)
    seen: list[Path] = []

    def _record(spec, package_dir, report, *, dev_mode):
        seen.append(package_dir)
        return False

    _patch_compile_extension(monkeypatch, _record)
    # A loaded entry skips the post-lock sibling probe, so the build always runs.
    monkeypatch.setitem(sys.modules, spec.sys_module_key, type(sys)("stale"))

    auto_recompile_c_extension(spec)

    src_dir = seen[0].joinpath(*spec.package_parts, *spec.source_parts)
    assert [n for n in spec.sources if not (src_dir / n).exists()] == []


def test_rebuild_after_stale_abi_load_falls_back_and_asks_for_restart(
    monkeypatch, capsys
):
    """A build that imported but failed its ABI check stays loaded.

    CPython keeps a single-phase C extension for the life of the process, so
    re-importing after a rebuild returns the same stale module. The loader
    must fall back and say a restart picks up the rebuilt ``.so``.
    """
    import importlib.abc
    import importlib.util

    from loguru import logger as _logger

    from jamma._native import _load_c_module

    sys_key = "jamma._fake_ext_stale_abi"
    stale = type(sys)(sys_key)
    stale.ABI_VERSION = 1

    class _ExtensionCache(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        """Serve the one loaded module, as CPython's extension cache does."""

        def find_spec(self, fullname, path=None, target=None):
            if fullname != sys_key:
                return None
            return importlib.util.spec_from_loader(fullname, self)

        def create_module(self, spec):
            return stale

        def exec_module(self, module):
            pass

    # The forced fallback returns before the import this test drives.
    monkeypatch.delenv("JAMMA_FORCE_NUMPY_FALLBACK", raising=False)
    monkeypatch.setattr(sys, "meta_path", [_ExtensionCache(), *sys.meta_path])
    monkeypatch.delitem(sys.modules, sys_key, raising=False)
    builds: list[str] = []
    _patch_compile_extension(
        monkeypatch,
        lambda spec, package_dir, report, *, dev_mode: builds.append("x") or True,
    )
    spec = _fake_spec(
        output_stem="_fake_ext_stale_abi", sys_module_key=sys_key, label="fake"
    )

    sink_id = _logger.add(sys.stderr, level="WARNING")
    try:
        result = _load_c_module(spec, expected_abi=2)
    finally:
        _logger.remove(sink_id)

    assert result is None
    assert builds == ["x"]
    err = capsys.readouterr().err
    assert "restart" in err
    assert err.count("ABI mismatch") == 1, "the stale module must not be re-validated"


def test_runtime_rebuild_never_targets_the_build_host(monkeypatch, tmp_path):
    """A rebuild after an ABI mismatch writes a .so that every host can load.

    The rebuilt library lands in the installed package, which a shared venv
    serves to every machine, so ``-march=native`` must never reach the
    compiler. The real build runs against a stand-in compiler that records its
    arguments and fails, so nothing is written into the package.
    """
    from jamma._build_support.build_execution import Toolchain
    from jamma._build_support.build_models import LMM_ACCEL_SPEC

    argv_log = tmp_path / "argv"
    cc = tmp_path / "cc"
    cc.write_text(f'#!/bin/sh\necho "$@" >> "{argv_log}"\nexit 1\n')
    cc.chmod(0o755)
    monkeypatch.setattr(
        "jamma._build_support.compile_and_link.detect_toolchain",
        lambda report, **_kwargs: Toolchain(
            cc_cmd=str(cc),
            cc_extra=(),
            python_inc="",
            numpy_inc="",
            system="Linux",
            omp_compile=(),
            omp_link=(),
        ),
    )
    monkeypatch.delenv("CFLAGS", raising=False)
    # A loaded module skips the post-lock probe for a sibling's rebuild.
    monkeypatch.setitem(
        sys.modules, LMM_ACCEL_SPEC.sys_module_key, type(sys)("stale_accel")
    )

    assert auto_recompile_c_extension(LMM_ACCEL_SPEC) is False

    commands = argv_log.read_text()
    assert commands, "the stand-in compiler never ran"
    assert "-march=native" not in commands


@pytest.mark.tier0
def test_import_without_posix_locking():
    import os
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, "-c", "import sys; sys.modules['fcntl'] = None; import jamma"],
        env={**os.environ, "JAMMA_FORCE_NUMPY_FALLBACK": "1"},
        check=True,
    )


def test_load_c_module_does_not_recompile_repeatedly_after_stale_abi_load(monkeypatch):
    """Repeated _load_c_module calls after a stale single-phase load rebuild once."""
    import importlib.abc
    import importlib.util

    from jamma._native import _load_c_module

    sys_key = "jamma._fake_ext_stale_repeat"
    stale = type(sys)(sys_key)
    stale.ABI_VERSION = 1  # type: ignore[attr-defined]

    class _ExtensionCache(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path=None, target=None):
            if fullname != sys_key:
                return None
            return importlib.util.spec_from_loader(fullname, self)

        def create_module(self, spec):
            return stale

        def exec_module(self, module):
            pass

    monkeypatch.delenv("JAMMA_FORCE_NUMPY_FALLBACK", raising=False)
    monkeypatch.setattr(sys, "meta_path", [_ExtensionCache(), *sys.meta_path])
    monkeypatch.delitem(sys.modules, sys_key, raising=False)
    builds: list[str] = []
    _patch_compile_extension(
        monkeypatch,
        lambda spec, package_dir, report, *, dev_mode: builds.append("x") or True,
    )
    spec = _fake_spec(
        output_stem="_fake_ext_stale_repeat", sys_module_key=sys_key, label="fake"
    )

    assert _load_c_module(spec, expected_abi=2) is None
    assert _load_c_module(spec, expected_abi=2) is None
    assert len(builds) == 1
