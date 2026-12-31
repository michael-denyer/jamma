# Testing

JAMMA's pytest suite balances CI speed against tight numerical parity with
GEMMA. This document is split into four parts:

1. **[Running tests](#1-running-tests)** — setup, commands, CI workflows.
2. **[Test design rules](#2-test-design-rules)** — philosophy, mocking
   policy, anti-patterns, when to skip.
3. **[Suite map and current state](#3-suite-map-and-current-state)** —
   what each subsystem's tests cover, plus a list of tests to improve or
   fold.
4. **[Formal models](#4-formal-models)** — what the TLA+ and Lean models
   check about the thread protocols and buffer arithmetic, and how to rerun
   them.

> **Source of truth.** The marker list, default `addopts`, and timeout live
> in [`pyproject.toml`](../pyproject.toml) under
> `[tool.pytest.ini_options]`. If anything here disagrees with that file,
> `pyproject.toml` wins.

---

## 1. Running Tests

### 1.1 Framework

| Tool | Min version | Purpose |
|------|-------------|---------|
| `pytest` | `8.0.0` | Test runner |
| `pytest-xdist` | `3.5.0` | Parallel execution (`-n 3`) |
| `pytest-randomly` | `3.15.0` | Order randomization (`--randomly-seed=last`) |
| `pytest-timeout` | `2.3.0` | Per-test cap (`--timeout=120`) |
| `pytest-cov` | `4.0.0` | Local coverage (CI uses slipcover) |
| `pytest-benchmark` | `5.0.0` | Microbenchmarks (run separately, `-n0`) |
| `hypothesis` | `6.100.0` | Property-based tests |
| `scipy` | `1.10.0` | **Test-only.** Used by `test_special.py` and `test_lmm_io_validation.py` for `scipy.stats` reference values |

> **Never make `scipy` a runtime dependency.** It overwrites the ILP64
> numpy build and breaks 100k+ sample eigendecomposition. Production code
> uses the NumPy `jamma.lmm.special` module instead. New stat functions
> go there first; reach for `scipy.stats` only to produce a reference value.

### 1.2 Setup

```bash
uv sync
uv run python -m jamma.lmm._compile_accel
uv run python -m jamma.jlinalg._compile_jlinalg
uv run python -m jamma.io._compile_matrix_text
```

`tests/conftest.py` warns at session start if any C extension is stale
relative to its source. The pre-push hook
(`scripts/check_c_extension_freshness.py`) is the blocking gate.

### 1.3 Default test run

```bash
uv run pytest tests/ -x
```

Picks up `addopts` from `pyproject.toml` automatically:

```text
-n 3 --randomly-seed=last --benchmark-skip --timeout=120
-m 'not slow and not tier2' --no-cov
```

**Never `-n auto`** — it spawns too many workers and contaminates
BLAS-threaded tests. Use `-n 3` (or `-n0` for benchmarks).

### 1.4 The 120-second timeout

Every test is killed at 120 seconds. Tier0 should finish in <5s, tier1 in
<60s — the cap exists to catch accidental BLAS-on-100k-samples calls,
deadlocks, and infinite loops.

If a test legitimately needs longer:

```python
@pytest.mark.tier2
@pytest.mark.timeout(600)
def test_streaming_100k_samples(): ...
```

A test that needs `@pytest.mark.timeout(N)` for `N > 120` almost always
needs `tier2`/`slow` too — it should not run under the default filter.

### 1.5 Tier system

| Marker | Speed | Description | Runs in CI |
|--------|-------|-------------|-----------|
| `tier0` | <5s each | Pure computation, no I/O, no GEMMA reference | Every push/PR |
| `tier1` | <60s each | Numerical parity against GEMMA reference fixtures | Every push/PR |
| `tier2` | Minutes | Large samples (10k+), memory-constrained scenarios | Slow Tests workflow |
| `slow` | — | Independent slow marker — long but not memory-bound | Slow Tests workflow |
| `benchmark` | — | `pytest-benchmark` microbenchmarks | Manually only |

> **`slow` is independent of `tier2`.** Earlier docs called it an alias; it
> is not. The Slow Tests workflow runs `tier2 or slow`. Use `slow` when a
> test is too long for the default suite but does not need the large-memory
> CI runner that `tier2` implies.

### 1.6 Mandatory tier marker

Every `test_*` function must resolve to at least one tier marker — per-test,
per-class, or module-level:

```python
import pytest

pytestmark = pytest.mark.tier0
```

The `scripts/check_test_markers.py` lint (pre-commit, and the CI `lint` job)
unions the module `pytestmark`, the enclosing class's decorators, and the
function's own decorators for every test item, and fails naming any function
whose union carries none of `tier0`/`tier1`/`tier2`/`slow`/`benchmark`. The
check is per-item, not per-file: a module marker or a marker on one function
in a file does not cover a sibling test that carries none of its own. An
earlier, file-granular version of this gate passed a file the moment *any*
test in it had a marker, so 88 tests across nine files ran with no tier for
their whole lifetime. The gate reads source rather than collected items,
because a collection-based gate failed open under `-n N`: xdist controllers
skip collection of the worker test files. A bare `pytest` run does not apply
it; run `scripts/check_test_markers.py` or `prek run --all-files`. Recognises
parametrised markers (`@pytest.mark.skipif(...)`) and list-form `pytestmark`.
Promote the function (or its file) to its correct tier rather than silencing
the check.

`tier1` means the test reads a GEMMA reference: a `FixtureDataset.ref(...)`
path, a `.kinship` fixture file, or a recorded GEMMA constant, and compares
its own output against it. A test that only *passes* a kinship or bfile path
through to a fake runner, or that computes its own kinship/eigendecomp
in-process and checks internal consistency (batch vs streaming, fused-C vs
split-C, CLI argument parsing through a fake factory), reads no reference
and belongs in `tier0` even though a kinship-shaped path appears in its
source.

### 1.7 Common commands

```bash
# By tier
uv run pytest -m tier0 -x
uv run pytest -m "tier0 or tier1" -x
uv run pytest -m tier2 -v -o 'addopts='        # local, large memory

# Single file / test
uv run pytest tests/test_likelihood_numpy.py -x
uv run pytest tests/test_kinship_validation.py -k "matches_gemma" -x

# Reproduce a random order
uv run pytest tests/ -x                          # reuse last seed
uv run pytest tests/ --randomly-seed=12345
uv run pytest tests/ -p no:randomly              # disable

# Coverage (matches CI)
uv run slipcover --source src/jamma --json --out coverage.json -m pytest \
  -m "not tier2 and not slow and not benchmark" -v -n 3 -o 'addopts='
uv run python scripts/check_subsystem_coverage.py coverage.json
```

### 1.8 Benchmarks

Always `-n0` to avoid cross-test timing interference.

```bash
# Microbenchmarks
uv run pytest tests/test_jlinalg_dgemm.py tests/test_jlinalg_dsyrk.py tests/lmm_accel/ \
  -v -n0 --benchmark-only -m benchmark

# End-to-end backend comparison (vs GEMMA on mouse_hs1940)
uv run python scripts/bench_all_backends.py
```

Update the Performance table in `README.md` after any change to runner
logic, chunk sizing, BLAS threading, C extensions, or likelihood
computation.

### 1.9 CI workflows

| Workflow | Trigger | Test command |
|----------|---------|-------------|
| `ci.yml` → `lint` | push/PR | `prek run --all-files` |
| `ci.yml` → `test` (Linux 3.11/3.12/3.13/3.14, Linux MKL ILP64) | push/PR | `pytest -m "not tier2 and not slow and not benchmark" -v -n 3` |
| `ci.yml` → `coverage` | push/PR | `slipcover -m pytest ... -n 3`, then `scripts/check_subsystem_coverage.py` (80% each for the whole package, lmm, jlinalg, kinship and io) |
| `ci.yml` → `package-smoke` | push/PR | Verify the sdist and wheel contents, compare installed native libraries with the wheel, check which libraries load, exercise the CLI, and test runtime repair on a disposable copy |
| `ci.yml` → `link-check` | push/PR | lychee `--offline` over every `.md`, sharing `lychee.toml` with the pre-commit hook |
| `ci.yml` → `numpy-fallback-parity` | push/PR | `JAMMA_FORCE_NUMPY_FALLBACK=1 pytest -m tier1 tests/ -x -n 3`. GEMMA parity had never once run under the forced fallback; this job closes that gap for the tier1 selection. Not yet a required context — it waits for a week of green on master before joining the branch protection ruleset by name |
| `test-slow.yml` | push to master | `pytest -m "tier2 or slow" -v -o 'addopts=' --no-cov` |
| `test-macos.yml` (ARM Mac 3.12, Accelerate) | push to master, Friday 06:00 UTC + dispatch | The `ci.yml` → `test` command, with one retry for a timeout or a failed assertion. Not a pull request check, because GitHub often has no free macOS runner. `build-wheels.yml` publishes a release only if it passed on the tagged commit |
| `fingerprint.yml` | PR touching `_lmm_*.c`, `_lmm_*.h`, `_build_support/`, or the fingerprint scripts | Builds both sides of the merge base and diffs per-entry-point result digests. Tolerance-based tests do not catch last-bit drift |
| `kinship-digest.yml` | dispatch only: `gh workflow run kinship-digest.yml --ref <branch> -f digest=assoc`, or `-f digest=kinship` | Builds a base ref and HEAD, runs `scripts/<digest>_digest.py --out` on each, diffs with `--diff`. `assoc` covers association results from the pipeline's phenotype loop down to the chunk engine. `kinship` covers kinship and eigendecomposition. Both include runs with missing phenotypes, which restrict a kinship matrix to the analysed samples. `fingerprint.yml` does not path-match `src/jamma/kinship/stream.py` or `src/jamma/kinship/loco.py`, so `kinship` is the only bit-exactness check a change there gets. Never a required check |
| `sanitizers.yml` | Wednesday cron + dispatch | Broad forced-fallback suite plus focused native LMM/jlinalg, workspace, grouped-phenotype, and LOCO coverage under ASAN/UBSAN; both run serially |
| `flaky-detect.yml` | Sunday 06:00 UTC + dispatch | `pytest` under ten new random seeds, or under the ones you pass with `gh workflow run flaky-detect.yml -f seeds=7,42`. A seed sets the test order and the Hypothesis inputs. Opens an issue when a seed fails, but not when you cancel the run. To replay one, run `uv run pytest --randomly-seed=<seed> --hypothesis-profile=fuzz --hypothesis-seed=<seed>`. Every other CI job runs Hypothesis with its `ci` profile, which generates the same inputs each time |
| `formal.yml` | push/PR touching `tla/`, `lean/`, the checker or the workflow, + dispatch | `scripts/check_formal_models.py --tla` on everystate and `--lean`; see [§4.4](#44-rechecking) |

CI overrides `addopts` via `-o 'addopts='` so markers and parallelism are
controlled per-job, independent of the local default.

### 1.10 Running under sanitizers (local repro of CI)

The weekly `Sanitizers (ASAN + UBSAN)` workflow rebuilds the C extensions
with `-fsanitize=address,undefined` and runs two serial passes under ASAN. The
broad suite forces the NumPy fallback to avoid vendor-BLAS interceptor noise.
A focused pass starts fresh Python processes with that import-time gate unset,
asserts that the LMM and jlinalg extensions loaded with threads, and exercises
native math, workspace lifetime/planning, grouped-phenotype reuse, and LOCO
eigendecomposition. CI uploads separate broad-suite and native-pass logs.
Linux is the supported repro target — macOS works for UBSAN-only, but
ASAN on macOS requires Xcode's clang and a runtime libasan that is not
typically on the default `LD_PRELOAD` path.

```bash
# Force the NumPy fallback so MKL / dlopen don't confuse ASAN's
# interceptors (RESEARCH §"Pitfall 4": ASAN + dlopen interaction can
# produce false-positive heap-buffer-overflow reports inside
# dispatched BLAS calls).
export JAMMA_FORCE_NUMPY_FALLBACK=1

# Tell the build helpers to inject sanitizer flags via
# resolve_flags.
export JAMMA_SANITIZE=address,undefined

# Use gcc to match the LD_PRELOAD libasan path (mixing gcc-built .so
# and clang's libasan crashes ASAN at startup).
export CC=gcc

# Rebuild both extensions with sanitizers.
uv run python -m jamma.jlinalg._compile_jlinalg
uv run python -m jamma.lmm._compile_accel

# Preload libasan from the SAME compiler used to build the .so files.
export LD_PRELOAD="$(gcc -print-file-name=libasan.so)"
# scripts/asan-suppressions.txt is in LSAN-format (`leak:<symbol>` lines);
# it must be referenced via LSAN_OPTIONS, NOT ASAN_OPTIONS — ASan aborts
# at startup with "failed to parse suppressions" if it tries to read leak:
# patterns as ASan-format ones.
export ASAN_OPTIONS="detect_leaks=1:abort_on_error=1:strict_string_checks=1:allocator_may_return_null=1:symbolize=1:print_stacktrace=1"
export LSAN_OPTIONS="suppressions=$PWD/scripts/asan-suppressions.txt:print_suppressions=0"
export UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1:symbolize=1"

uv run pytest -m "not benchmark and not slow" -n 0 -p no:randomly
```

To restore your local environment to the default (non-sanitizer) build
after testing, unset the env vars and recompile:

```bash
unset JAMMA_SANITIZE JAMMA_FORCE_NUMPY_FALLBACK LD_PRELOAD ASAN_OPTIONS LSAN_OPTIONS UBSAN_OPTIONS
uv run python -m jamma.jlinalg._compile_jlinalg
uv run python -m jamma.lmm._compile_accel
```

#### Interpreting failures

| Output | Meaning | Action |
|--------|---------|--------|
| `AddressSanitizer: heap-buffer-overflow` in `_lmm_accel.c:NNN` or `_jlinalg/<file>.c:NNN` | Real bug in JAMMA C code | Fix the bug — file/line and stack trace point at the offending site |
| `LeakSanitizer: detected memory leaks` with frames in `_PyImport_LoadDynamic`, `PyType_Ready`, `PyArray_API`, `OPENSSL_init_crypto`, etc. | Expected interpreter / NumPy / OpenSSL init noise | Verify the symbol is covered in `scripts/asan-suppressions.txt`; if not, add it with an upstream-issue citation per the file's header. NEVER add a `leak:jamma_*` suppression — that defeats the workflow. |
| `runtime error: signed integer overflow` (UBSAN) | Real bug — usually arithmetic on int sizes/strides | Fix, or add an explicit cast and give its safety argument in the pull request (and in an ADR when it is a lasting decision) |
| pytest failures with no `AddressSanitizer:` or `runtime error:` line in the log | A test fails under the NumPy fallback, not a memory bug | Reproduce without ASAN: `JAMMA_FORCE_NUMPY_FALLBACK=1 uv run pytest <node id> -n 0`. Fix the fallback or the test. A test whose subprocess cannot fit its timeout under the runtime takes `skip_under_sanitizer` from `tests/support.py` |
| Workflow exits 0 with no `AddressSanitizer:` lines anywhere in the asan-ubsan log | Either (a) clean run (good) or (b) ASAN not actually wired (BAD) | The `asan-sentinel-meta-test` job exists exactly to distinguish these cases — if it's also green, ASAN is wired and the asan-ubsan green is real |

> **Note:** The broad sanitizer pass uses `JAMMA_FORCE_NUMPY_FALLBACK=1`, so
> the C extensions are skipped at import time in that pass. The focused native
> pass unsets it before starting Python and verifies that both instrumented
> extensions and OpenMP are active. On an LP64 runner, jlinalg may still route
> vendor-BLAS operations through NumPy by policy; its native non-BLAS kernels
> remain loaded and covered.

See also: [`.github/workflows/sanitizers.yml`](../.github/workflows/sanitizers.yml),
[`scripts/asan-suppressions.txt`](../scripts/asan-suppressions.txt),
[`src/jamma/_build_support/build_models.py`](../src/jamma/_build_support/build_models.py)
(`resolve_flags`, which reads `JAMMA_SANITIZE`).

### 1.11 A missing fixture is a bug, not a skip

Everything under `tests/fixtures/` is committed and hash-verified by the
`GEMMA fixture sha256 manifest` pre-commit hook. So a test that cannot find
a fixture is not reporting a missing input, it is reporting its own wrong
path. Guarded with `pytest.skip`, that bug is invisible: the run stays green
and the test simply never executes.

Two GEMMA-parity tests in `tests/test_likelihood_derivatives.py` sat dormant
for their whole lifetime this way. The fixture directory was wrong *and* the
kinship filename was wrong, and a single `.exists()` guard turned both into
one skip (#147).

**Guard with `require_fixture`, not `pytest.skip`.** `require_fixture` in
`tests/support.py` raises `FileNotFoundError` when any argument does not
exist, naming every missing path relative to the repository root, and
returns `None` otherwise:

```python
from tests.support import require_fixture


def test_something():
    require_fixture(MOUSE_BFILE.with_suffix(".bed"), MOUSE_KINSHIP)
```

Pass every path the test is about to read, in one call. A wrong directory
then reports all of its files at once rather than stopping at the first,
which is the half of #147 a single check could not show. For a file whose
tests all need the same fixture, call it once at module level, as
`tests/test_loco_eigen_cache.py` does; a wrong path there fails collection.

**The skip gate is the backstop.** `scripts/check_test_markers.py` parses every
`tests/**/test_*.py` and fails, listing each file and line. Same lint as the §1.6
tier gate: source-parsed, so no collection filter hides a guard, and it flags the
guard even in a file whose tests never ran.

It applies **three independent detectors**, and reports every category in one
failure so a sweep clears in a single pass:

**1. The reason names a fixture** (`_fixture_skip_lines`) — reads the reason
string of a `pytest.skip(...)` or `@pytest.mark.skipif(..., reason=...)`.

- **Any wording is caught.** The detector looks for the word `fixture`, so
  `fixture missing`, `no fixture data` and `fixture absent` all fail. It replaced
  a runtime check that matched only the exact phrase `fixture not available` in
  skip *reports*, which could fire only when the guarded test actually ran and
  only for that one wording. `test_fixture_manifest.py` carried a fixture skip
  worded around it, and the source-parsed gate is what found it.
- **A computed reason is not judged.** Only string literals are inspected; an
  f-string reason cannot be read from source and is left alone.

**2. The skip is guarded by a filesystem check** (`_path_guarded_skip_lines`) —
ignores the reason entirely and reads the control flow, flagging a
`pytest.skip` reached because `.exists()`, `.is_file()`, `.is_dir()`,
`os.path.isfile()` or `os.path.isdir()` was False, in either the `if` or the
`else` branch, or in a `@pytest.mark.skipif(not P.exists(), ...)` decorator.

Detector 2 exists because detector 1 has a blind spot that a real test sat in
for months. `TestDstedcNoAbort` in `tests/test_jlinalg_eigh.py` read a
`src/jamma/jlinalg/src/dstedc.c` that commit `663a22b` had deleted, and skipped
with the reason `source not available`. The word `fixture` never appeared, so
the gate passed it and the test reported green on every run until #156 deleted
it. Wording is the wrong thing to key on, because whoever writes the next guard
chooses it freely; the shape is not optional.

A guard now has to evade both detectors, and the evasions pull against each
other: avoid the word and the shape still shows, keep the check implicit and the
wording has nothing left to describe it with.

**3. The skip is gated on whether a name exists**
(`_attribute_probed_skip_lines`) — flags a `pytest.skip` or
`@pytest.mark.skipif` whose condition reaches a `hasattr` or `getattr` call,
following module-level bindings so the usual
`AVAILABLE = ... hasattr(mod, "FLAG")` plus `skipif(not AVAILABLE, ...)` pair is
caught rather than just the inline form.

Detector 3 covers what neither of the others can see: a guard whose path is fine
and whose reason is accurate, but which asks whether a name is still there.
`hasattr` answers False for a deleted name exactly as readily as for one that was
never built, so the guard turns itself off during an unrelated refactor.
`test_lmm_accel_fused.py` probed `compute_numpy._C_FUSED_AVAILABLE`; #182
collapsed the thirteen `_C_*_AVAILABLE` flags to a single capability bit and
removed it, and the nine `TestFusedParity` tests covering the live fused Wald
kernel skipped from that merge onward, on machines with the extension fully
built.

**Gate on the capability, not on the name.** For the C extension that is
`accel.available()` (`jamma.lmm.accel`), which is the one bit the ABI-equality
gate actually admits. Use the `requires_c` marker from `tests/support.py` and the
`no_c_kernels` fixture from `tests/conftest.py` rather than spelling the check out per test. If a
test needs a specific attribute to be present, `assert` it: the assert fails
when the name goes, which is the whole point.

- **Skips about the environment are untouched.** `C extension not available`,
  `uv not available on PATH`, an absent optional import and an env-var gate are
  all legitimate conditional skips and stay skips. Neither detector fires on them.
- **Fail on a path, do not skip on it.** If a file should be there and is not,
  use `pytest.fail`, an `assert`, or `require_fixture`, as
  `tests/test_fingerprint_harness.py` does with `pytest.fail` when the recorder
  writes nothing. If the file may be absent because it is a build
  output, gate on the flag that predicts it (`HAS_C_EXTENSION` and the like)
  rather than on the path.

All three mechanisms have regression tests in
`tests/test_conftest_fixture_skip_gate.py`, including one that plants the exact
shape `TestDstedcNoAbort` had.

---

## 2. Test Design Rules

### 2.1 Test philosophy

Tests validate **observable behavior** — return values, exceptions,
warnings, files written, DataFrame columns. Default to no comments;
default to no source inspection. If you find yourself reaching for
`inspect.getsource()`, you are testing the wrong layer.

### 2.2 Boundary catalogue (where mocking is allowed)

`@patch` and `MagicMock` are allowed **only** at OS/hardware/process
boundaries. Everywhere else, write a fake.

| Allowed mock target | Why it qualifies |
|---|---|
| `psutil.virtual_memory`, `psutil.Process(...).memory_info`, through `use_fake_psutil` | OS state; cannot be set without large allocations |
| `gc.collect` | Process-level side effect |
| `jamma.core.memory.available_ram_gb` | The one RAM read every memory decision uses |
| `jlinalg.blas_is_ilp64`, `blas_has_dsyevd`, `blas_has_dsyevr`, `blas_backend` | Library detection that cannot be flipped at runtime |
| `jlinalg.set_n_threads` | Thread control; a process-level side effect |
| `jamma.lmm.eigen.jlinalg`, replaced by `FakeJlinalg` | Vendor LAPACK cannot be made to raise `MemoryError` on a 20x20 matrix; see §2.3 |
| `os.environ` setters | Process state |
| `subprocess.run` / `subprocess.Popen` | Spawns external processes |
| `progressbar.ProgressBar` | External UI library — see §2.4 |

If your patch target is not on this list, you are mocking the wrong
layer. Either justify the addition in PR review or write a fake.

### 2.3 Fakes over mocks

For non-boundary collaborators, write a fake class implementing the real
interface. Fakes catch interface drift; `MagicMock()` silently accepts
any attribute access and hides renames.

Shared fakes live in the
[`tests/fakes/`](../tests/fakes/) package. The canonical example is
[`FakeAssocWriter`](../tests/fakes/assoc_writer.py): it replaces
`MagicMock()` for the `IncrementalAssocWriter` interface and captures
`write_arrays_batch` calls in a list. The package also ships
`FakeProgressBar`/`FakeProgressbarModule`
([`progress.py`](../tests/fakes/progress.py)),
`FakePipelineRunnerFactory`
([`pipeline.py`](../tests/fakes/pipeline.py)) and `FakeJlinalg`
([`jlinalg.py`](../tests/fakes/jlinalg.py)), which stands in for
`jamma.jlinalg` at the `jamma.lmm.eigen` import site through
`use_fake_jlinalg(monkeypatch, FakeJlinalg(eigh_error=MemoryError()))`;
its self-tests check the declared names against the real module and
against every `jlinalg.<name>` read in `eigen.py`. `use_fake_psutil(monkeypatch, available=..., total=..., rss=..., vms=...)`
([`memory.py`](../tests/fakes/memory.py)) pins both psutil reads with
`FakeVirtualMemory` and `FakeProcess`, whose fields are checked against
psutil's result types. Each fake's self-tests are
in [`tests/fakes/test_fakes.py`](../tests/fakes/test_fakes.py); accessing
an undeclared attribute raises `AttributeError` (the contract that
distinguishes a fake from `MagicMock`).

### 2.4 Structural source tests (narrow exception)

Most "read source code and grep" tests are anti-patterns, but a few are
legitimate **build/assembly guardrails** that no behavioral test can
catch. The carve-out is:

| Allowed structural test | Why behavior tests can't replace it |
|---|---|
| Compile-flag literals not in the four compile entry points or `_native.py` ([`scripts/check_compile_flag_literals.py`](../scripts/check_compile_flag_literals.py)) | Drift between `hatch_build.py` and runtime recompile produces ABI mismatch at runtime |
| Every `_lmm_accel*.c` unit reaches `Python.h` before any header that pulls in `<math.h>` ([`tests/test_c_include_order.py`](../tests/test_c_include_order.py)) | `M_PI` is not C11. glibc defines it only under `_XOPEN_SOURCE`, which `Python.h` sets; macOS defines it unconditionally. Get the order wrong and the local build and ARM Mac CI pass while every Linux job fails to compile |

**Rules for adding a new structural source test:**

1. The thing being checked must be uncatchable by behavioral tests (a
   process abort, a compiler-stripped check, a build-time flag, an
   ABI-relevant directive).
2. Explain in the test's docstring *why* a behavior test cannot replace it.
3. Mark `tier0` so it runs everywhere — these are guardrails, not parity.
4. Assert on something that exists. A structural test whose target file is
   deleted degrades to a permanent skip and reads as coverage it is not
   providing. `test_avx2_vzeroupper_source` sat that way from `663a22b`
   until it was removed.

If the rule is "X function should call Y", that is a behavior test, not
a structural test. Test the behavior.

### 2.5 Anti-patterns

| Anti-pattern | Preferred approach |
|---|---|
| `inspect.getsource()` assertions | Assert on warnings, exceptions, return values |
| `MagicMock()` for data classes (`MemoryPlan`, `ExecutionPlan`, `Path`) | Construct real instances with test values |
| `MagicMock(spec=Path)` to stand in for a path | Use `tmp_path` or `Path("/tmp/x")` |
| `@patch` on a non-boundary collaborator (`PipelineRunner`, `numpy.linalg.eigh`) | Inject a fake; or test against real values |
| Mocking numerical functions (eigh, BLAS, likelihood) | Use small synthetic data with known results |
| `@patch` on the function under test | Patch only its external dependencies |
| `assert mock.call_count == N` for internal functions | Assert on observable output |
| Performance assertions in pass/fail tests (`assert c_time < py_time / 2`) | Use `pytest-benchmark`, track over time |

`assert_called_once_with` is acceptable at boundaries — external APIs,
subprocess calls, dispatch routers where delegation IS the observable
behavior. Not for internal functions.

The "mocking numerical functions" anti-pattern is enforced by
[`scripts/check_forbidden_patches.py`](../scripts/check_forbidden_patches.py),
a pre-commit hook that walks each test module's `ast`. It collects every
`patch(...)`, `patch.object(...)`, `mocker.patch(...)` and
`monkeypatch.setattr(...)` call, resolves a module-object first argument
through the test's own import table, and then canonicalises the target
through the source tree's import tables, so
`patch("jamma.lmm.eigen.jlinalg.eigh")` and `patch.object(jl, "eigh")` are
both `jamma.jlinalg.eigh`, and `jamma.pipeline.eigendecompose_kinship` is
`jamma.lmm.eigen.eigendecompose_kinship`. The gate keys on that canonical
name, so line wrapping and aliasing cannot hide a target from it (the
regex gate it replaced missed 38 sites that way). It bans `numpy.linalg`,
`numpy.matmul`, `scipy`, `jamma.jlinalg`, `jamma.kinship.stream`, `jamma.kinship.loco` and the
`jamma.lmm` numerical modules (`likelihood`, `likelihood_numpy`, `pab`,
`compute_numpy`, `uab`, `special`, `prepare_common`, `eigen`). ALL_CAPS
knobs (`_CF_MAX_ITER`) and the documented seams are allowed: `accel._accel`,
which is one bit because the ABI-equality gate admits all of the C
extension's `methods[]` table or none of it, and the `jlinalg.blas_*`
detection flags and thread setters. Where delegation is the contract
under test (a spy that wraps the real function to observe dispatch), put
`# allow-patch: <reason>` on the call or the line above it.
`--list` prints every resolved site. Read failures (`OSError`,
`UnicodeDecodeError`) exit non-zero rather than passing vacuously.

### 2.6 When `pytest.skip` is acceptable

The suite has ~220 skip/xfail calls. Three categories — only the first
two are acceptable:

1. **Hardware/library availability** — vendor LAPACK absent, ILP64 not
   active, BLAS backend mismatch. Use module-level
   `pytestmark = pytest.mark.skipif(...)` so the file skips at collection
   time. Example: [`tests/test_jlinalg_dispatch.py:18`](../tests/test_jlinalg_dispatch.py#L18).
   For the `_lmm_accel` C extension specifically, use the `requires_c` marker
   from `tests/support.py` (`@requires_c` above the test or class) rather
   than a hand-written `skipif(not accel.available(), ...)`; it is one
   spelling for the one capability bit. To hold the extension out for a test
   that exercises the NumPy fallback deliberately, use the `no_c_kernels`
   fixture, or `monkeypatch.setattr(accel, "_accel", None)` directly where a
   fixture does not fit the test's shape (a `with` block driving both the C
   and the NumPy path in one test body, for instance).
2. **Optional fixture absent** — a dataset too large to commit. There is no
   fixture in this category, and §1.11's gate now rejects any skip reason that
   names a fixture, whatever the wording. `gemma_loco` and `mouse_hs1940` are
   both committed in full and their guards use `require_fixture`, which raises.
   If an un-committable dataset ever arrives, gate it on an environment
   variable or a marker rather than on the word "fixture" in a skip reason.
3. **Test is broken / commented-out** — *not acceptable*. Either fix or
   delete.

`@pytest.mark.xfail` is only for known bugs with an open GitHub
issue. Include the issue ID in the reason string.

### 2.7 Bug fix workflow

1. **Reproduce**: write a failing test that demonstrates the bug.
2. **Fix**: change production code to make the test pass.
3. **Keep**: the regression test stays permanently. Fold it into the
   canonical module test file (e.g. `test_loco_numpy.py`) or, if the
   bug class warrants its own file, name it after the *behavior*
   (`test_loco_orchestration.py`) — never after the trigger
   (`test_loco_bugs.py`, `test_review_fixes.py`).
4. **Scope**: only test the broken behavior, not surrounding code.

### 2.8 Agent-generated test rules

- Only write tests for code modified in the current task.
- Never modify production code to make a test pass — if a test fails,
  the test is wrong or there's a real bug.
- Each test must be traceable to a specific behavior change or bug fix.
- Do not write speculative tests for code you did not touch.

### 2.9 Tier selection for new tests

| If the test... | Use tier |
|---|---|
| Pure computation, no I/O, no reference data | `tier0` |
| Validates output against GEMMA reference fixtures | `tier1` |
| Needs >1 GB memory or runtime >60s | `tier2` |
| Long but not memory-bound | `slow` |

### 2.10 Numerical comparison tolerances

Use `ToleranceConfig` from
[`src/jamma/validation/tolerances.py`](../src/jamma/validation/tolerances.py).
The defaults are calibrated from formal error propagation analysis (see
[`docs/GEMMA_EQUIVALENCE.md`](GEMMA_EQUIVALENCE.md)):

```python
from jamma.validation import ToleranceConfig

config = ToleranceConfig()
np.testing.assert_allclose(result, reference, rtol=config.pvalue_rtol, atol=config.atol)
```

Association comparison classifies each reported lambda against
`ToleranceConfig.lambda_boundary` before comparing its magnitude. The default
bounds are `1e-5` and `1e5`, with a relative classification margin of `2e-5`.
Pass a `LambdaBoundaryPolicy` with the actual bounds when validating a run that
used different bounds. A boundary/interior or opposite-bound disagreement fails.
Only matching lower-bound hits, and matching upper-bound hits for MLE, receive
the boundary exemption. Interior values retain `lambda_rtol`; paired NaNs are
handled explicitly as degenerate results.

Do not relax tolerances to make tests pass. If a tolerance is too tight,
either fix the algorithm or update [`docs/GEMMA_EQUIVALENCE.md`](GEMMA_EQUIVALENCE.md)
*and* `ToleranceConfig` in one PR.

### 2.11 Shared fixtures

Defined in [`tests/conftest.py`](../tests/conftest.py):

| Fixture | Description |
|---------|-------------|
| `sample_plink_data` | Path prefix for synthetic PLINK files (`SYNTHETIC.bfile`) |
| `output_dir` | Temporary output directory wrapping `tmp_path` |
| `asymmetric_plink` | PLINK prefix whose SNPs cross QC thresholds when rows are dropped |
| `no_c_kernels` | Holds the `_lmm_accel` extension out for one test |
| `synthetic_data` | `gemma_synthetic` PLINK data, kinship, phenotypes and `snp_info` |
| `synthetic_data_with_covariates` | `synthetic_data` plus the `gemma_covariate` covariates |
| `math_evidence_dir` | Evidence bundle path for a GEMMA comparison; raises unless the test is `tier1` |

[`tests/lmm_accel/conftest.py`](../tests/lmm_accel/conftest.py) adds
`synthetic_covariate_data_ncvt2` and `synthetic_covariate_data_ncvt4`, a
`GeneralCase` over `covariate_lmm_inputs` with 2 or 4 covariates (200
samples, 50 SNPs). `GeneralCase` in `tests/lmm_accel/_helpers.py` derives
the Uab layouts and the null model the general kernels read.

If you add a fixture, also add a row here.

Three modules beside `conftest.py` hold what the fixtures do not:

- [`tests/support.py`](../tests/support.py) is the helper library test
  modules import: `require_fixture`, `requires_c`, `skip_under_sanitizer`,
  `preflight`, and `install_lint_script`.
  `conftest.py` holds only fixtures and hooks.

- [`tests/fixture_paths.py`](../tests/fixture_paths.py) names every
  committed dataset once. `SYNTHETIC`, `MOUSE` and `LOCO` are frozen
  `FixtureDataset`s with `.bfile`, `.bed`, `.bim`, `.fam`, `.kinship`,
  `.covariates` and `.ref("covar_lrt")` for the recorded GEMMA outputs;
  `NUMPY_GEMMA_TOLERANCES` lives there too. Do not derive a `fixtures`
  root in a test file. Build `snp_info` with `GenotypeDataset.open_plink(bfile).variants`.
- [`tests/builders.py`](../tests/builders.py) builds synthetic inputs.
  `rotated_lmm_inputs(n_samples, n_snps, n_cvt=1, seed=42)` returns an
  `LmmInputs` (eigenvalues, `UtW`, `Uty`, `UtG`, `uab_batch()`) drawn in
  the order the inline recipe used, so a migrated test sees bit-identical
  arrays. `covariate_lmm_inputs(n_cvt, ...)` is the general-kernel recipe
  (descending eigenvalues, `|normal| + 0.5` covariates), `gram_uab_batch()`
  builds an n_cvt=1 Uab batch from per-SNP vectors, and
  `make_runner_synthetic_data()` returns unrotated genotypes, phenotypes,
  kinship and `snp_info` for runner tests. `tests/test_builders.py` pins
  each recipe's bytes. `write_fam(path, *columns, missing_at=...)` writes a `.fam`.
  `read_plink_genotypes(bfile)` reads a whole `.bed` as float32 through
  bed-reader directly, the oracle for any test that needs the dense matrix.
  Phenotypes are read back with `jamma.io.read_fam_phenotypes`, the same
  parser the pipeline uses.

### 2.12 Property-based tests

Live in [`tests/test_hypothesis.py`](../tests/test_hypothesis.py):

```python
from hypothesis import given, strategies as st


@given(st.integers(min_value=10, max_value=100))
def test_kinship_symmetry(n_samples): ...
```

Run with `uv run pytest tests/test_hypothesis.py -x`.

[`tests/lmm_accel/test_bgen_decode_properties.py`](../tests/lmm_accel/test_bgen_decode_properties.py)
feeds the C BGEN decoder corrupted and hostile probability blocks. The decoder
must reject exactly the variants the NumPy oracle in `tests/reference/bgen.py`
rejects, and match it bit for bit on the rest. The strategies put each header
field one step outside its accepted range, so a loosened bounds check fails the
test. An out-of-bounds read that leaves the values unchanged is caught by the
sanitizer workflow instead, which runs `tests/lmm_accel` under ASan.

---

## 3. Suite Map and Current State

### 3.1 Suite map by subsystem

| Subsystem | Test files | What's covered |
|---|---|---|
| **LMM core** | `lmm_accel/` (10 per-kernel-family modules), `test_lmm_unit.py`, `test_lmm_score.py`, `test_lmm_dispatch.py`, `test_lmm_compute_dispatch.py`, `test_lmm_audit.py`, `test_lmm_io_validation.py`, `test_likelihood_numpy.py`, `test_likelihood_numpy_wald.py`, `test_likelihood_derivatives.py` | C accelerator parity vs NumPy reference; Pab/Uab math; Wald/score/LRT statistics; dispatch routing; numerical guards; assoc-line/dispatch-table validation; REML 2nd/3rd derivatives |
| **LMM runners** | `test_runner_numpy.py`, `test_runner_dispatch.py`, `test_chunk_dispatch.py`, `test_chunk_sizing.py`, `test_lmm_results.py`, `test_numpy_streaming.py`, `test_numpy_streaming_fused.py`, `test_compute_numpy.py`, `test_chunk_runner_guards.py`, `test_covariate_r2.py`, `test_pipeline.py`, `test_pipeline_eigen.py`, `test_pipeline_plan.py`, `test_pipeline_config.py`, `test_pipeline_kinship.py`, `test_pipeline_helpers.py`, `test_pipeline_banner.py`, `test_pipeline_validation_order.py` | Batch + streaming runners; GEMMA parity and covariate runs; fused streaming dispatch; dispatch-path selection and the kernel each path builds; `compute_chunk_size_numpy` sizing policy; lambda diagnostics, streamed output and chunk-failure messages; shared chunk runner and its guards; the covariate r2 filter against GEMMA; backend selection; validated pipeline analysis variants; pipeline orchestration and validation ordering; CLI banner |
| **Kinship** | `test_kinship_numpy.py`, `test_kinship_io.py`, `test_kinship_validation.py` | DSYRK-based kinship computation; .cXX.txt I/O; GEMMA parity |
| **jlinalg (BLAS dispatch)** | `test_jlinalg_dgemm.py`, `test_jlinalg_dgemm_runtime.py`, `test_jlinalg_dsyrk.py`, `test_jlinalg_eigh.py`, `test_jlinalg_eigh_vendor.py`, `test_jlinalg_dispatch.py`, `test_jlinalg_build.py`, `test_eigh_inplace.py` | DGEMM/DSYRK/eigh contracts; DGEMM extension and thread runtime; LP64 vs ILP64 dispatch; vendor BLAS/LAPACK dispatch correctness; build artefact sanity |
| **LOCO** | `test_loco_numpy.py`, `test_loco_eigen_cache.py`, `test_loco_chromosome_cache.py`, `test_eigen_cache_key.py`, `test_loco_orchestration.py` | Leave-one-chromosome-out orchestration; per-chromosome eigen cache; cache-key derivation and manifest validation |
| **I/O** | `test_io.py`, `test_io_error_paths.py`, `test_error_paths.py`, `test_eigen_io.py`, `test_eigen_io_roundtrip.py`, `test_matrix_reader.py`, `test_matrix_writer.py`, `test_incremental_writer.py`, `test_kinship_io.py`, `test_snp_list.py`, `test_plink_validation.py` | PLINK reader; eigenvector cache I/O and property round trips; incremental .assoc.txt writer; SNP filters; error and rollback paths |
| **BGEN and phenotypes** | `test_bgen_reader.py`, `lmm_accel/test_bgen_decode.py`, `test_info.py`, `test_bgen_info_filters.py`, `test_bgen_cli.py`, `test_bgen_gemma_parity.py`, `test_genotype_dataset_contract.py`, `test_lmm_phenotype_validation.py`, `test_pipeline_phenotype_reuse.py` | BGEN reader and C decoder against the NumPy oracle; GCTA INFO oracle and filters; `-bgen`/`-p`/`-info` through the CLI and `gwas()`; GEMMA parity on the same dosages; the `GenotypeDataset` contract across formats; phenotype validation and reuse |
| **Memory & gates** | `test_memory.py`, `test_memory_gates.py`, `test_memory_chunk_coupling.py`, `test_eigendecomp_memory.py`, `test_safety_gates.py` | Memory estimation; OOM gates. `compute_chunk_size_numpy` sizing and its pipeline-buffer pricing moved to `test_chunk_sizing.py` under LMM runners |
| **CLI / API** | `test_cli.py`, `test_cli_memory.py`, `test_gwas_api.py` | Click entry point; `-lmm` flag handling; programmatic GWAS API |
| **Backend / hardware** | `test_backend_detection.py`, `test_hardware_context.py`, `test_threading.py`, `test_jlinalg_dispatch.py`, `test_force_numpy_fallback.py` | Backend autodetection; physical core count; threading limits; the `JAMMA_FORCE_NUMPY_FALLBACK` escape hatch |
| **Build support** | `test_build_support_compile_and_link.py`, `test_build_support_openmp_detect.py`, `test_build_support_packaging.py`, `test_build_support_sanitizer_override.py`, `test_check_c_extension_freshness.py`, `test_check_compile_flag_literals.py`, `test_check_file_size_limits.py`, `test_check_quiet_flags.py`, `test_check_test_timeouts.py`, `test_check_doc_anchors.py`, `test_dockerfile_provenance.py`, `test_verify_compile_invocations_match.py`, `test_c_extensions_ci.py`, `test_smoke_scripts.py`, `test_check_subsystem_coverage.py`, `test_c_include_order.py`, `test_c_lint_coverage.py`, `test_native.py` | Compile-flag and file-size invariants; OpenMP detection; wheel and container provenance; sanitizer flag injection; include order; cppcheck coverage; doc line anchors; runtime recompile |
| **Fingerprint / sanitizer harness** | `test_fingerprint_harness.py`, `test_compare_fingerprints.py`, `test_sanitizer_sentinel.py`, `test_compile_accel_sentinel_injection.py`, `test_sanitizer_workflow_yaml.py`, `test_asan_suppressions.py` | The machinery behind `fingerprint.yml` and `sanitizers.yml`. These test the gates themselves, so a broken harness cannot go green by doing nothing |
| **Validation / parity** | `test_validation.py`, `test_validation_assoc.py`, `test_validation_assoc_mode_schema.py`, `test_validate_runner_inputs.py`, `test_kinship_validation.py`, `test_demonstrate_equivalence.py` | GEMMA parity machinery; tolerance config; assoc file diff and schema-derived compared columns; the equivalence demonstration script |
| **Suite meta** | `test_conftest_tier_gate.py`, `test_fixture_manifest.py`, `test_gemma_fixture_cells.py`, `test_check_home_paths.py`, `tests/fakes/test_fakes.py` | The mandatory-tier-marker lint (§1.6), the fixture manifest, its cell table and the home-directory lint (§3.5), and the fakes' own contract tests |
| **Reference oracles** | `tests/reference/likelihood.py`, `tests/reference/stats.py`, `tests/reference/special.py` | GEMMA-literal scalar ports (CalcPPab, CalcPPPab, LogRL_dev2, alternative-model LogRL_f, CalcRLWald, CalcRLScore, CalcLRT, `f_sf`, `safe_sqrt`) and the scalar Cephes `betainc` and `chi2_sf`, all with no production caller; the batch and C paths are held to them |
| **Numerics / utilities** | `test_special.py`, `test_schema.py`, `test_snp_filter.py`, `test_snp_filter_perf.py`, `test_snp_stats.py`, `test_genotype_snp_stats.py`, `test_categorical.py`, `test_missingness.py`, `test_weights.py`, `test_prepare_common.py`, `test_telemetry.py`, `test_progress.py`, `test_hypothesis.py` | Cephes betainc / chi2_sf; data-class schemas; SNP filtering and statistics; phenotype prep; progress bars |

### 3.2 Tests to improve

| Test | Issue | Action |
|---|---|---|
| `test_jlinalg_dgemm.py`, `test_jlinalg_dsyrk.py`, `test_jlinalg_eigh.py` | Heavy parametrised boundary coverage runs by default (currently `tier0` at the module level with `@slow`/`@benchmark` carving out the expensive cases) | Consider hypothesis property tests for shape/transpose invariants |

### 3.3 Tests / files to fold

| Files | Action |
|---|---|
| ~~`test_audit_fixes.py`~~ → `test_lmm_audit.py` | Renamed via `git mv` (history preserved). Content unchanged — still an LMM-numerical-guard suite, but the name no longer reads as a one-shot scratch bin |
| ~~`test_review_fixes.py`~~ → `test_lmm_io_validation.py` | Renamed. Heterogeneous (assoc format, build_results, erfc parity, degenerate-SNP NaN); bound together by being I/O- and dispatch-validation-shaped |
| ~~`test_loco_bugs.py`~~ → `test_loco_orchestration.py` | Renamed |
| ~~`test_lmm_likelihood_dev2.py`~~ → `test_likelihood_derivatives.py` | Renamed. `dev2` is GEMMA jargon for "second derivative" (`LogRL_dev2`); the file's symbols inherit it but the file itself is named for the *behavior* (REML 2nd/3rd derivatives wrt lambda, used for `se(pve)`) |

### 3.4 Suite-wide stats (snapshot)

Snapshot at commit `26afdf8` (2026-08-29), package version 7.2.0. These
figures drift every time a file splits or folds; treat them as a snapshot,
not a gate. Each line names the exact command that produced it, so a future
reader can re-run it against the current tree.

- 117 test files, 39238 lines:
  `find tests -name 'test_*.py' ! -path '*__pycache__*' | wc -l` and
  `find tests -name 'test_*.py' ! -path '*__pycache__*' | xargs wc -l | tail -1`.
- `test_lmm_accel.py` no longer exists; `tests/lmm_accel/` holds ten modules
  by kernel family plus `_helpers.py` and `conftest.py`
  (`ls tests/lmm_accel/test_*.py | wc -l`). `test_pipeline.py` (909 lines)
  and `test_hypothesis.py` (483 lines) both stay under 1,000 lines today
  (`wc -l tests/test_pipeline.py tests/test_hypothesis.py`); their earlier
  split produced `test_pipeline_config.py` and `test_pipeline_kinship.py`,
  both of which still exist (`ls tests/test_pipeline_config.py
  tests/test_pipeline_kinship.py`).
- 98 `skip`/`skipif`/`xfail` calls:
  `grep -rE '@pytest\.mark\.skip\b|@pytest\.mark\.skipif\b|@pytest\.mark\.xfail\b|pytest\.skip\(' tests --include='*.py' | wc -l`
  (43 `skipif`, 3 `xfail`, 52 `pytest.skip(`, 0 bare `mark.skip`) — most
  legitimate (vendor LAPACK, optional fixtures).
- 11 files use real `patch`/`patch.object`/`MagicMock` calls (71
  occurrences), counted per file with
  `grep -oE '\bpatch\(|\bpatch\.object\(|MagicMock\(' <file> | wc -l` and
  summed: `test_backend_detection.py` (21), `test_incremental_writer.py`
  (13), `test_memory_gates.py` (8), `test_blas_dirs.py` (7),
  `test_telemetry.py` (6), `test_loco_numpy.py` (5), `test_lmm_unit.py` (3),
  `test_pipeline.py` (3), `test_chunk_sizing.py` (2),
  `lmm_accel/_helpers.py` (2), `test_memory.py` (1). None of the
  `tests/fakes/` files make the list: every `patch(`/`MagicMock` hit there
  is a docstring contrasting the fake with `MagicMock`, not an executable
  call, so a naive `grep -l` overcounts by nine files. The eleven real
  files sit at the boundaries catalogued in §2.2.
  `tests/test_check_forbidden_patches.py` is excluded for the same reason:
  its `patch(`/`MagicMock` text is fixture source embedded in triple-quoted
  strings for the lint script under test, not real mock usage.
- `inspect.getsource()`: zero uses (`grep -rn "getsource" tests/ | wc -l`). The ban holds.

### 3.5 Fixture manifest

[`tests/fixtures/MANIFEST.toml`](../tests/fixtures/MANIFEST.toml) tracks the
SHA-256 of every git-tracked fixture. The manifest is enforced
by two gates:

1. **Pre-commit hook** (fast):
   [`scripts/check_fixture_manifest.py`](../scripts/check_fixture_manifest.py)
   verifies on-disk hashes match, flags untracked additions, and flags
   manifest-without-disk entries.
2. **Tier0 self-test** (slow):
   [`tests/test_fixture_manifest.py`](../tests/test_fixture_manifest.py)
   runs the same check inside the test suite.

After intentionally regenerating fixtures (e.g. updating the GEMMA
reference assoc files, regenerating the kinship reference matrix), run
`uv run python scripts/check_fixture_manifest.py --write` to rebuild the
manifest. `--write` auto-extracts `GEMMA Version` and `Command Line Input`
from `.log.txt` headers, so the manifest also serves as a provenance record.

Editing or adding a fixture without updating the manifest will fail the
pre-commit gate with a `sha256 drift` message that points at the stale
hash and tells you exactly which command to run.

No tracked file may contain `/Users/<name>` or `/home/<name>`.
[`scripts/check_home_paths.py`](../scripts/check_home_paths.py) scans every
tracked file as the `no-home-paths` pre-commit hook, and
[`tests/test_check_home_paths.py`](../tests/test_check_home_paths.py) runs
the same scan in the suite.

GEMMA copies `argv[0]` into the `Command Line Input` line of each log, so
the reference generators in `tests/math_validation/` run it under the bare
name `gemma` and identify the binary by SHA-256 in `provenance.json`.

`scripts/_gemma_fixture_cells.py` builds the cell table for
`scripts/generate_gemma_fixtures.sh` from every `generation_cmd` that starts
with `gemma`. It skips `tests/fixtures/mathematical_*`, which
`scripts/mathematical_validation.py generate` produces.

### Independent flat-REML reference points

`tests/fixtures/reml_flat_optima.npz` contains eight transformed association
inputs that exposed rounded-objective optimization errors: rs0020, rs0107,
rs0167, rs0214, rs0260, rs0397, rs0427, and rs0497. They come from the audit's
50-sample masked phenotype case with MAF 0.3 and a recentered analyzed kinship.
The stored eigenvalues, covariates, phenotype, and SNP vectors are the exact
binary64 inputs to the reference calculation, avoiding platform-dependent
reconstruction by another eigensolver.

Run `python scripts/verify_reml_precision_oracle.py` in the development
environment to recompute all stationary points at 80 decimal digits. The script
uses dense two-column GLS and mpmath differentiation, imports no JAMMA numerical
code, independently brackets each maximum, and checks negative curvature and
score convergence. `mpmath` is a development dependency only. The regular tests
use the stored roots without requiring high-precision arithmetic on every run.

---

## 4. Formal models

Eight TLA+ models in `tla/` describe hand-written thread, process and file
protocols. Four Lean models in `lean/Model/` describe the integer and file-name
arithmetic those protocols depend on, and the bit-level arithmetic of the C
accelerator's log-determinant. Each model is a hand-written description of the code, not
the code. Its header comment names the source lines it follows and the
assumptions it makes. The tests named below exercise the same failures on the
real code.

### 4.1 What the results mean

- **TLC passes.** TLC, the TLA+ model checker, tried every ordering of the
  modelled steps at the listed small sizes and found none that breaks the
  property. The state total it prints is the size of that search, not a count
  of real runs.
- **Lean passes.** Lean proved the property for every input, under the listed
  assumptions. A bounded search beside each proof also tries every input up to
  the bound given in the table.
- **Mutations detected.** Each `<Name>.mutations` file lists deliberate bugs.
  The mutation runner plants each one in a copy of the model. A TLA+ mutation
  names the property that must fail; a Lean mutation must fail a bounded
  search or a theorem. This shows the checks can fail.
- An invariant is a property that holds in every reachable state. A liveness
  property says that something eventually happens. Fairness assumes that a
  thread which can run does run. An axiom is a statement taken without proof,
  and `sorry` marks an unfinished proof; the Lean checker rejects both.

### 4.2 Models

| Model | What it checks about the code | Sizes checked | Result | Tests on the real code | Report |
| --- | --- | --- | --- | --- | --- |
| `tla/ChunkPipeline` | The overlapped chunk pipeline (`lmm/chunk_pipeline.py`, `lmm/chunk_runner_numpy.py`) computes chunks in input order, each once, and reports the end only after the last one. A rotation buffer never holds two live chunks. A background error is reported only after every earlier chunk, and nothing is written after an error. Close and error unwinding finish, and the BLAS limits are restored only after the background rotation has ended. | Two buffers, as shipped; 0, 1, 3 and 5 chunks; prepare and compute failures at every chunk; an interrupt during the executor join. One further run uses one buffer. | Every two-buffer run passes. The one-buffer run breaks buffer ownership, as expected: `LmmChunkPlan` gives a pipeline two buffers, so the shipped code cannot reach it. 14 mutations detected. | `tests/test_chunk_pipeline_interrupt.py` | [chunk pipeline](formal-chunk.md) |
| `tla/JoiningThreadPool` | `JoiningThreadPoolExecutor` (`core/thread_pool.py`) returns from shutdown only after every running callable has finished, including after a failed submit, cancelled queued work or an interrupt. No callable borrows its arguments after shutdown has returned. | 1, 2 and 3 workers; 0, 1, 3 and 5 callables; normal shutdown, cancelling shutdown, and submit failure at every callable. | Every run passes. 11 mutations detected. | `tests/test_joined_pool_submit_failure.py` | [joining executor](formal-thread-pool.md) |
| `tla/LocoWorkers` | `solve_eigen_pairs` (`lmm/loco_workers.py`) yields eigenpairs in chromosome order and raises a solve error only after every earlier result. A caller that keeps pulling gets every eigenpair, unless an error is raised. At most one job per worker is outstanding. A normal close joins every started worker, frees the matrices the pool holds and keeps the BLAS limits until the solves finish. A failed thread start or BLAS entry leaves no worker running. A Ctrl-C never joins a worker, whether it lands during a pull or in the caller's loop body. Every pull and close returns. | Each pairing of 1, 2 and 3 workers with 0, 1, 3 and 5 chromosomes, in one of two caller modes: a caller that keeps pulling, or one that may stop, close or interrupt. Solve and input failures can occur at every item. Three setup-failure runs with no chromosomes. | Every run passes. 17 mutations detected. | `tests/test_loco_worker_startup.py`, `tests/test_loco_workers.py` | [LOCO workers](formal-loco.md) |
| `tla/MatrixWriter` | The native matrix writer (`io/_native_matrix_writer.py`) writes blocks in order. Each buffer serves one block at a time. A formatting failure is reported for the first failing block and nothing is written after it. The file is published only when every block was written without error, and a write without an error always publishes it. The writer returns only after it has closed the file and every formatter has finished, even when shutdown is interrupted. | 1, 2 and 3 workers; 1, 2 and the shipped `2 * workers` buffers; 0, 1, 3 and 5 blocks; no failure, failure at every block, and one later failure. | Every run passes. 15 mutations detected. | `tests/test_native_matrix_writer_interrupt.py` | [matrix writer](formal-writer.md) |
| `tla/SpawnPool` | The spawn pool for matrix text I/O (`io/_parallel_text.py`) raises a task's error only after every earlier task has succeeded. When a worker process exits, the parent stops waiting for the lost result, then kills and joins every worker before the temporary files are removed. Shutdown needs no worker to obey a signal or free a lock. | 1, 2 and 3 processes; 0, 1, 3 and 5 tasks; a task error or a worker exit at every task. | Every run passes. 7 mutations detected. | `tests/test_spawn_pool_exit.py` | [spawn pool](formal-spawn.md) |
| `tla/TimedProgress` | `timed_progress` (`core/progress.py`) never shows 100% before the work has finished successfully. The worker's result or exception, including a `BaseException`, reaches the caller. A normal return follows the worker thread's exit, and the call returns or is cancelled. An interrupted call does not wait for the worker. | An empty result, a result, an `Exception` and a `BaseException`; a stdout failure while polling; a caller interrupt. | Every run passes. 11 mutations detected. | `tests/test_timed_progress_completion.py` | [timed progress](formal-progress.md) |
| `tla/EigenCache` | The eigendecomposition cache (`lmm/eigen_io.py`, `lmm/eigen_cache.py`, `lmm/loco_eigen.py`, `utils/npy_cache.py`) accepts a cached pair only when both members hold what the generation its manifest names wrote, for the reader's cache key and sample digest. Every manifest, also after a power cut, names members that are present and whole, and its own bytes are never torn. A manifest names one generation's pairs under its writer's key and digest. A LOCO reader treats a damaged member as a miss to recompute, its cache hits change no file, and a started reader finishes. | 1, 2 and 3 writers; 1 and 2 chromosomes; per-chromosome, full LOCO and whole-genome writes; a writer killed at any step; one power cut; legacy text members; a failed sidecar write; a prior committed or torn generation; writers with another cache key or sample digest. | Every run but one passes. A legacy text member torn by a power cut before #458 passes the size-only check (`eigen_cache.py:287-288`); after a further power cut tears its sidecar, the LOCO reader raises (`CachedEigenPair.read` in `loco_eigen.py`) instead of recomputing. 23 mutations detected. | `tests/test_loco_eigen_cache.py`, `tests/test_eigen_cache_key.py` | |
| `tla/OutputBatch` | Staged family publication (`utils/atomic_publish.py`, `OutputBatch` and `staged_outputs`) never loses an original before the commit completes, also after a kill: it stays at its target or at a hidden name the next run's scan names. A normal return leaves the batch's new file at every target. A raise leaves either the whole family new or each target as it was, unless a disturbed rollback names that target. A failed with-body publishes nothing. No rollback, discard, cleanup or rename-aside step removes or replaces a file the batch did not create or back up. Every stage, reservation or backup left on disk is named in a warning, rollback note or the raised exception, and the leftover scan names every earlier run's leftover. The batch raises only for a fault, an interrupt, a failed with-body or another actor's action on its names, and every `__exit__` returns or raises. | 1, 2 and 3 targets, with and without originals and hard links; up to 2 OSErrors at every system call; up to 2 KeyboardInterrupts at every phase; a with-body failure; a kill; up to 2 creates, publishes or deletes by another actor; 2 leftovers from an earlier run. | 49 of 56 runs pass. The 7 failing runs are gaps in the shipped code, each reproduced: an interrupt at `__exit__` entry, before its `try`, leaves unnamed stages; another actor replacing a file between a check and the act that relies on it gets it clobbered (six windows, including a replaced stage published silently between :303 and :305). 35 mutations detected. | `tests/test_atomic_publish.py` | |
| `lean/Model/ChunkSlots` | The buffer index `counter % buffers` (`lmm/chunk_runner_numpy.py`) is in range, and consecutive chunks use different buffers when there are at least two. | Proved for every non-negative counter and positive buffer count. The bounded search covers counters 0 to 20 and 1 to 8 buffers. | Proved. 2 mutations detected. | | [arithmetic](formal-arithmetic.md) |
| `lean/Model/LogdetProduct` | `logdet_h_lambda` (`lmm/_lmm_logdet.h`) and `validate_eigenvalues` (`lmm/_lmm_support.c`). The bit split gives a mantissa in [1/2, 1) and an exponent whose product is exactly the input, for every positive normal double. Each lane's running product stays in [2^-17, 1] in the main loop, [2^-19, 1] after the tail and [1/4, 1] in the combine, so it never underflows. Every exponent sum fits int64 and converts to double exactly. The value passed to `log` is the exact product of the n values times one rounding factor per multiply, n + 3 in all. An eigenvalue the validator admits gives a finite `lambda * ev + 1` of at least 2^-1022 for every 0 < lambda <= l_max. | Proved for every input under these assumptions: rounding is monotone, exact on doubles and within 2^-53 relative in the normal range, none of which is proved for round-to-nearest-even here; n_samples <= 2^31 - 5; the validator and the kernel contract `lambda * ev + 1.0` the same way. The Apple clang arm64 build fuses both into `fmadd`, checked in its disassembly; gcc with `-std=c11` fuses neither. The bounded searches cover hand-picked and sampled bit patterns, lane runs to n = 128, and eigenvalues near -1/l_max for several l_max. 1,020 bit patterns and 65 whole-function inputs agree bit-for-bit with the header, fused and unfused. | Proved. 17 mutations detected. Not covered: the rounding of `log(p) + e * ln 2`; a theorem joining the admission result to the lane theorems' bit-pattern precondition; lane renormalisation is the value-level split, tied to the bit split by sampled checks only. The admission theorem assumes lambda <= l_max; `search_lambda` in `lmm/_lmm_lambda_search.h` clamps every lambda the search evaluates to l_max, which `test_edge_eigenvalue_keeps_the_l_max_peak` checks, not this model. | | |
| `lean/Model/MatrixBlocks` | The native writer's block arithmetic (`io/_native_matrix_writer.py`) gives every block at least one row, covers each row once without passing the end, terminates, fits each block in its buffer, and never uses more than the requested number of workers, or fewer than one when there is at least one row. | Proved for every non-negative row count and positive column and worker count. Assumes 32 bytes hold one formatted value. The bounded searches cover rows and block sizes 0 to 19, column counts up to 65,537, and 0 to 4 requested workers. | Proved. 5 mutations detected. | | [arithmetic](formal-arithmetic.md) |
| `lean/Model/TempNames` | The hidden names of `utils/atomic_publish.py` (`publish_temp_path`, `_family_base`, `_recovery_pattern`): every stage, backup and nested writer temp of a staged family fits in 255 bytes, for a target name of any length. The next leftover scan names each of them, never the target itself, and nothing but the family's own stage, backup and nested writer temps. `_family_base` keeps a name of up to 205 bytes and bounds a longer one. `publish_temp_path` always returns and keeps the whole stem when the result fits. | Proved for every name, assuming a 24-character lowercase hex digest, temp ids of digits and 8 hex characters, pids of at most 10 digits, and the CPython 3.11 to 3.13 `stem` and `suffix` rules. Bounded checks cover 4,032 scan candidates. 108 hand-picked and 805 generated vectors agree with the production functions on Python 3.12. | Proved. 16 mutations detected. The scan also names a doubly nested temp that carries the target's own suffix (`atomic_publish.py:371`), such as `..x.tmp.1.01234567.tmp.2.89abcdef.txt` beside `x.txt`; no shipped writer creates one, and the docstring calls these NumPy temps. | `tests/test_atomic_publish.py` | |

The per-thread writes to disjoint SNP column ranges in
`jlinalg/src/snp_stats.c` have no protocol to model. The sanitizer runs in
[§1.10](#110-running-under-sanitizers-local-repro-of-ci) cover them.

### 4.3 What a pass leaves open

TLC checked only the sizes in the table. The models treat library queues,
Futures, Events, executors and process pools as atomic operations. They do not
check memory ordering below those operations, CPython or operating-system
internals, floating-point results, or recovery from an allocation failure
during cleanup. Every liveness result assumes that tasks eventually finish and
that interrupts are finite. `JoiningThreadPool` also assumes that a worker
waiting for the Condition's mutex eventually gets it; its safety properties do
not depend on that. The Lean proofs use unbounded non-negative integers, which
match Python's. The buffer-capacity proof assumes 32 bytes per formatted value
and does not prove the native formatter. `EigenCache` checks durability as
POSIX gives it; on Windows the directory fsync is skipped (`eigen_io.py:509`).
It covers the managed cache only: eigen files a user supplies without a
manifest, digest-less manifests from older releases, and a legacy setting
that differs between the run that wrote a generation and the run that reads
it are outside the model. `OutputBatch` assumes each staged file is complete
before `__exit__`, that an inode number is not reused while the batch holds
its identity, and that a warning is logged in one step. It has no power loss,
scans leftovers for the last target only, and does not model the one-path
shortcut in `staged_outputs`, which skips the leftover scan. Its green runs
keep another actor out of the windows between a check and the act that relies
on it; the `cex-window-` runs show what happens there. The `TempNames`
proofs follow the CPython 3.11 to 3.13 `stem` and `suffix` rules; 3.14 reads
names that end in `.` or start with `..` differently, and only the vector
checks cover it. They model `re.escape` as literal text. They cover staged
families only: a temp from an unstaged publish of a name longer than 240
bytes less the pid's digit count is shortened, and a later scan of that
target does not name it. The
`.partial` names that `retain` keeps are not scanned. The sanitizer, race and
numerical tests remain necessary.

### 4.4 Rechecking

The `formal.yml` workflow reruns every model on a push or pull request that
changes `tla/`, `lean/`, the checker or the workflow. Its `tla` job runs on
everystate with no JDK, and its `lean` job builds the Lean models. Both run
`scripts/check_formal_models.py` (`--tla` or `--lean`), which runs the commands
below for every `tla/*.tla` and `lean/Model/*.lean`. It fails on a model that
lacks its `.matrix` or `.mutations` file. Every `<Spec>.matrix` must pass in
full, and every mutation must be detected. The rows that fail on purpose live
in `ChunkPipeline.cex.matrix`, `EigenCache.cex.matrix` and
`OutputBatch.cex.matrix`, and the checker's `EXPECTED_FAILURES` pins each one
to the invariant it violates. They sit apart because tlc.py skips its
every-action-fired check for a spec with a failing run. Set
`FORMAL_VERIFY_DIR` to the skill directory to run it locally.

The helper scripts belong to the `formal-verify`
skill of [agent-formal-verify](https://github.com/michael-denyer/agent-formal-verify);
`<skill-dir>` stands for the directory of that installed skill. Run from the
repository root. The TLA+ models run on
[everystate](https://github.com/mattzcarey/everystate) 0.4.6 or later, which
needs no JDK; set `EVERYSTATE` to its binary when it is not on `PATH`. Java
TLC 2.19 reports the same counts: drop `TLC_ENGINE` to use it, and set `JAVA`
to a JDK's `java` binary when `java` on `PATH` has no runtime.

```sh
TLC_ENGINE=everystate bash <skill-dir>/scripts/setup.sh tla
bash <skill-dir>/scripts/setup.sh lean "$PWD/lean"
for matrix in tla/*.matrix; do
  TLC_ENGINE=everystate bash <skill-dir>/scripts/tlc-matrix.sh "$PWD/$matrix"
done
for mutations in tla/*.mutations; do
  TLC_ENGINE=everystate python3 <skill-dir>/scripts/mutate.py "$PWD/$mutations"
done
bash <skill-dir>/scripts/lean-check.sh "$PWD/lean"
for mutations in lean/Model/*.mutations; do
  python3 <skill-dir>/scripts/mutate.py "$PWD/$mutations"
done
```

Each matrix run ends with a `SUMMARY` line, the Lean checker with a `PASS`
line, and each mutation run with a `SUMMARY` line that must report every
mutation detected. everystate appends its version, such as
`(everystate 0.4.6)`, to each `SUMMARY` line.

| Command | Last line |
| --- | --- |
| `tlc-matrix.sh` on `ChunkPipeline.matrix` | `SUMMARY 17 of 17 runs passed, 1158 distinct states in total` |
| `tlc-matrix.sh` on `JoiningThreadPool.matrix` | `SUMMARY 36 of 36 runs passed, 712608 distinct states in total` |
| `tlc-matrix.sh` on `LocoWorkers.matrix` | `SUMMARY 15 of 15 runs passed, 21224 distinct states in total` |
| `tlc-matrix.sh` on `MatrixWriter.matrix` | `SUMMARY 57 of 57 runs passed, 53473 distinct states in total` |
| `tlc-matrix.sh` on `SpawnPool.matrix` | `SUMMARY 12 of 12 runs passed, 59367 distinct states in total` |
| `tlc-matrix.sh` on `TimedProgress.matrix` | `SUMMARY 8 of 8 runs passed, 288 distinct states in total` |
| `tlc-matrix.sh` on `OutputBatch.matrix` | `SUMMARY 49 of 49 runs passed, 8 of 8 reach checks passed, 179061 distinct states in total` |
| `tlc-matrix.sh` on `EigenCache.matrix` | `SUMMARY 45 of 45 runs passed, 10 of 10 reach checks passed, 139546 distinct states in total` |
| `tlc-matrix.sh` on `ChunkPipeline.cex.matrix` | `SUMMARY 0 of 1 runs passed, 0 distinct states in total`; the one-buffer run fails `Ownership`, so the command exits 1 |
| `tlc-matrix.sh` on `EigenCache.cex.matrix` | `SUMMARY 0 of 1 runs passed, 0 distinct states in total`; `cex legacy+tear+power` fails `LocoFallsBack`, so the command exits 1 |
| `tlc-matrix.sh` on `OutputBatch.cex.matrix` | `SUMMARY 0 of 7 runs passed, 0 distinct states in total`; the 7 `cex-` runs fail, so the command exits 1 |
| `lean-check.sh` on `lean` | `PASS <path>/lean: 556 declarations checked, no unfinished proof (sorry), no added axiom, kernel replay passed, 23 witnesses checked, 0 absent, 0 unavailable, 4 properties without hypotheses` |

everystate keeps its state in memory; with
Java TLC, give concurrent runs separate temporary directories with
`JAVA_TOOL_OPTIONS=-Djava.io.tmpdir=<directory>`.

### 4.5 Citing code

The models, their matrix and mutation files, and `docs/formal-*.md` cite code
as `src/jamma/utils/atomic_publish.py::OutputBatch.stage`: the repo-relative
path, `::`, and the qualified name. `scripts/check_doc_anchors.py` fails when
the file does not define the name, and when a citation gives a line number
instead. A line number passes only with the commit it was read at attached, as
in `loco_workers.py:131-132@6ac76bd`. The check also matches an ordinary number
range such as `10-20`, so write it as "10 to 20".
