# JAMMA Configuration Reference

This document covers all configuration surfaces in JAMMA: environment variables,
CLI flags, `pyproject.toml` tool settings, BLAS backend dispatch, and the Docker
image for containerised runs.

## Environment Variables

JAMMA reads these environment variables at runtime. None are required for normal
use — the defaults are appropriate for most analyses.

Seven of them (`JAMMA_BLAS_THREADS`, `JAMMA_LOCO_WORKERS`, `JAMMA_BACKEND`,
`JAMMA_FORCE_NUMPY_FALLBACK`, `JAMMA_NO_TELEMETRY`, `JAMMA_NO_OPENMP`,
`JAMMA_SENTINEL_UB`) plus `JAMMA_SANITIZE` are parsed once per read through
`jamma.core.constants.Env.current()`, rather than each call site spelling
out its own `os.environ.get(...)`. `Env` reads fresh on every call instead of
caching a module-level singleton, so `monkeypatch.setenv`/`delenv` in tests
and a CI job's `env:` block both still take effect. `DO_NOT_TRACK` stays a
direct read in `telemetry.py`: it follows a different truthiness rule (only
`"1"` opts out) than every `JAMMA_*` toggle's presence-based one, so folding
it into `Env` would misrepresent it. `JAMMA_SANITIZE` and `JAMMA_SENTINEL_UB`
(build-time, resolved by `_build_support/build_models.py` through the shared
build facade), `JAMMA_NO_OPENMP` and `JAMMA_LIBIOMP5`
(`_build_support/openmp_detect.py`), and `CC` stay direct reads too — those
modules run under PEP 517 build isolation, or standalone before the package
is installed, and cannot import the runtime `jamma` package that `Env` lives
in without pulling in the full numpy/loguru stack they are built to avoid.

| Variable | Default | Description |
|---|---|---|
| `JAMMA_BACKEND` | `auto` | Force the compute backend: `auto`, `numpy`, or `numpy-streaming`. Auto-detect selects the C+NumPy runner, falling back to streaming when memory is insufficient. |
| `JAMMA_BLAS_THREADS` | Physical core count | Thread count for NumPy BLAS operations (eigendecomposition, matmul), through `threadpoolctl` for MKL and OpenBLAS. Accelerate on macOS ignores it. On every platform it also sets how many threads fill, mirror, form and centre a kinship matrix. |
| `JAMMA_LOCO_WORKERS` | `1` | Parallel chromosome workers for LOCO analysis. Each worker holds a full K_loco matrix (`n_samples² × 8` bytes), so increase with caution. |
| `JAMMA_NO_TELEMETRY` | *(unset)* | Set to any non-empty value (not `0`) to disable local benchmark telemetry. Merged with the CLI's `--no-telemetry` / the Python API's `no_telemetry` argument onto `PipelineConfig.no_telemetry` in `pipeline.py`; `cli.py` no longer writes this variable into `os.environ` to reach `telemetry.py`, and `append_benchmark_record` takes the resolved value as an explicit argument rather than reading the variable itself. |
| `DO_NOT_TRACK` | *(unset)* | Universal convention: set to `1` to disable JAMMA telemetry. |
| `JLINALG_NO_VENDOR_LAPACK` | *(unset)* | Set to any non-empty value (not `0`) to force `np.linalg.eigh` instead of vendor LAPACK (DSYEVD/DSYEVR) for eigendecomposition only (scope: `lmm/eigen.py`). Useful for debugging numerical differences. |
| `JLINALG_NO_VENDOR_DGEMM` | *(unset)* | Set to any non-empty value (not `0`) to leave vendor `dgemm` unwired, so `blas_has_dgemm` reports `0` while the C extension stays loaded and the rest of dispatch (`dsyrk`, DSYEVD/DSYEVR) is untouched. That is the permanent state of an LP64-only host — distro or conda numpy — which CI never reaches because PyPI numpy ships ILP64 `scipy_openblas64`. Narrower than `JAMMA_FORCE_NUMPY_FALLBACK`, which skips the `.so` import entirely. Used by `tests/test_jlinalg_dispatch.py::TestDgemmVendorGate`. |
| `JLINALG_NO_VENDOR_DSYRK` | *(unset)* | Same truthy rule. Leaves vendor `dsyrk` unwired, so `blas_has_dsyrk` reports `0` and the public `dsyrk` binds NumPy, with `dgemm` and DSYEVD/DSYEVR untouched. Test seam for the unwired-`dsyrk` contract of the raw `_jlinalg` module; used by `tests/test_jlinalg_dispatch.py::TestUnwiredRoutinesRaise`. |
| `JLINALG_NO_VENDOR_DSYEVR` | *(unset)* | Same truthy rule. Leaves vendor DSYEVR unwired, so `blas_has_dsyevr` reports `0` while DSYEVD stays wired and `driver="auto"` still runs DSYEVD. Test seam for the `eigh(K, driver="dsyevr")` contract when DSYEVR is missing; used by the same test class. |
| `JLINALG_NO_VENDOR_DSYRDB` | *(unset)* | Same truthy rule. Leaves vendor DSYRDB unwired, so `blas_has_eigh_factored` reports `0` and LOCO rotates with the eigenvector matrix as it does on every other backend. DSYEVD/DSYEVR stay wired. Use it to compare the two LOCO routes on one MKL host. |
| `JLINALG_DISPATCH_DEBUG` | *(unset)* | Set to `1` to print jlinalg BLAS dispatch diagnostics (backend detection, ILP64 status, library path) from the `jlinalg` C layer. Debug aid only. |
| `JAMMA_FORCE_NUMPY_FALLBACK` | *(unset)* | Set to any non-empty value (not `0`) to force the **entire jlinalg layer** onto its NumPy fallback path even when vendor BLAS is loaded. Wider scope than `JLINALG_NO_VENDOR_LAPACK`: also affects `dgemm`, `dsyrk`, and holds the `_lmm_accel` extension out, so `-bgen` input fails while it is set. Used by the weekly sanitizer workflow and by full numerical-divergence debugging. |
| `JAMMA_NO_OPENMP` | *(unset)* | Set to any non-empty value (not `0`) to disable OpenMP when compiling the C extension. The extension will be single-threaded. No effect on macOS, where builds do not use OpenMP. |
| `JAMMA_LIBIOMP5` | *(unset)* | **Build-time only, Linux.** Absolute path to the `libiomp5.so` the C extension links against, overriding discovery. The build fails if the path is not a file. See [Linking Intel OpenMP](#linking-intel-openmp-linux). |
| `OMP_NUM_THREADS` | Physical core count for native SNP statistics | Sets the initial jlinalg SNP statistics thread count at import. Blocks of up to 256 SNPs and the NumPy statistics fallback run serially. Association kernels have their own thread budget. |
| `JAMMA_SANITIZE` | *(unset)* | **Build-time only.** Comma-separated sanitizer list (e.g. `address,undefined`) injected into compile and link flags by `_build_support/build_models.py`. Used by `.github/workflows/sanitizers.yml`. See `docs/TESTING.md` §1.10 for local repro. |
| `JAMMA_SENTINEL_UB` | *(unset)* | **Build-time only.** When set to `1`, the shared build model injects `-DJAMMA_SENTINEL_UB`, which compiles a known heap-OOB into the `_lmm_accel` module-registration unit. Used by the sanitizer workflow's `asan-sentinel-meta-test` job to verify ASAN is actually catching bugs (distinguishes a clean run from an unwired sanitizer). |
| `JAMMA_FINGERPRINT_OUT` | *(unset)* | **Test-harness only.** Where the test suite writes the C accelerator's bit-exactness fingerprint. `scripts/run-fingerprint.sh` sets it, and `.github/workflows/fingerprint.yml` runs that script on both sides of a PR touching the accelerator. |

```bash
# Example: 4 BLAS threads, 2 LOCO workers, no telemetry
export JAMMA_BLAS_THREADS=4
export JAMMA_LOCO_WORKERS=2
export JAMMA_NO_TELEMETRY=1
jamma -lmm 1 -bfile data/my_study -loco -o output
```

**Threading note:** `JAMMA_BLAS_THREADS` controls BLAS libraries (MKL, OpenBLAS)
via `threadpoolctl` and does not affect OpenMP threads. On macOS with Apple Accelerate,
`JAMMA_BLAS_THREADS` does not limit BLAS — Accelerate provides no public thread-count API.
It does set the threads that fill, mirror, form and centre a kinship matrix. Those
steps return the same bits at any thread count. With `JAMMA_LOCO_WORKERS` above 1,
each worker centres its own matrix with that many threads.
The C extension runs on OpenMP on Linux. On macOS it starts its own threads, so a Mac
needs no `libomp`. It uses up to one thread per physical core, and JAMMA has no setting
to lower that.

When `threadpoolctl` uses thread-local MKL limits, JAMMA sets the limit on
the thread that calls LAPACK. This includes the progress bar's background
thread and each LOCO solver. The limit applies to each solve separately.
For example, two simultaneous solves with `JAMMA_BLAS_THREADS=8` can use
16 threads between them. MKL can use fewer threads for parts of a solve.
Pipelined association rotates the next chunk on a background thread while
the C extension computes the current one. That thread applies the
rotation's planned share of the cores the same way, rather than MKL's
default.

**Rerun reproducibility with MKL:** by default MKL's eigensolver returns
different last bits for one kinship matrix at different memory addresses, so two
runs on the same input can differ at rounding level. For bit-identical reruns,
set `MKL_CBWR` before Python starts: `AUTO` for one machine, `COMPATIBLE` across
different x86 CPUs at the same thread count. Intel states that these modes can
cost performance; JAMMA has not measured how much.

## CLI Flags

JAMMA's CLI is Click-based and mirrors GEMMA's flat flag interface. One of `-gk`
or `-lmm` is required.

`-gk` reads only the options its kinship computation uses. It accepts the
`-lmm`-only options (`-k`, `-d`, `-u`, `--eigen-dir`, `--cache-eigen`,
`--no-cache-eigen`, `-hwe`, `-r2`, `-lmin`, `-lmax`, `-snps`, `-widv`,
`--backend`).
It skips validation and file access for those options and logs one warning
listing the ones given on the command line. `-gk` never emits telemetry,
so it accepts `--no-telemetry` silently.

### Input and mode selection

| Flag | Type | Default | Description |
|---|---|---|---|
| `-bfile` | path | — | PLINK binary file prefix (`.bed`/`.bim`/`.fam` without extension). Exactly one of `-bfile` and `-bgen` is required. |
| `-bgen` | path | — | BGEN v1.2 file of genotype probabilities. Requires `-p`; rejects `-hwe`, and `--backend numpy` without `-loco`. |
| `-sample` | path | the `-bgen` path with suffix `.sample` | Oxford `.sample` file for `-bgen` |
| `-bgi` | path | `<bgen>.bgi` | bgenix index for `-bgen` |
| `-p` | path | — | Phenotype file: whitespace-delimited, no header, one row per sample in genotype order, `NA` and `-9` missing. Without it, phenotypes come from the `.fam`. |
| `-gk` | int | — | Kinship mode: `1` = centered, `2` = standardized. Mutually exclusive with `-lmm`. |
| `-lmm` | int | — | LMM association mode: `1` = Wald, `2` = LRT, `3` = Score, `4` = All. Mutually exclusive with `-gk`. |
| `-k` | path | — | Pre-computed kinship matrix file. Required for `-lmm` unless using `-loco` or pre-computed eigen files. |
| `-c` | path | — | Covariate file (whitespace-delimited, no header) |
| `-n` | str | `1` | Phenotype column(s) in the `-p` file, or else the `.fam` file, 1-based. Single value or space/comma-separated list: `-n 1` or `-n '1 2 3'` or `-n '1,2,3'`. |

### SNP filtering

| Flag | Type | Default | Description |
|---|---|---|---|
| `-maf` | float | `0.01` | Minor allele frequency threshold. Applies to `-gk` and `-lmm` alike, as in GEMMA. |
| `-miss` | float | `0.05` | Missing rate threshold. Applies to `-gk` and `-lmm` alike. |
| `-hwe` | float | `0.0` | HWE p-value threshold (0 = no filtering). Rejected with `-loco` and with `-bgen`. |
| `-info` | float | `0.0` | Minimum imputation INFO (GCTA `--info` over the analysed samples; 0 = no filtering). Applies to `-gk` and `-lmm` alike. Rejected with `-bfile`. |
| `-r2` | float | `0.9999` | Leaves out association SNPs that the covariates explain beyond this share, as in GEMMA. No effect with only an intercept; `1` turns it off. |
| `-snps` | path | — | SNP list file for association testing |
| `-ksnps` | path | — | SNP list file for kinship computation |

### Lambda optimization bounds

| Flag | Type | Default | Description |
|---|---|---|---|
| `-lmin` | float | `1e-5` | Minimum lambda for variance component optimization. Must be > 0. |
| `-lmax` | float | `1e5` | Maximum lambda for variance component optimization. Must be > `-lmin`. |

### Output

| Flag | Type | Default | Description |
|---|---|---|---|
| `-o` | str | `result` | Output file prefix |
| `-outdir` | path | `output` | Output directory path |
| `--legacy-text` | flag | off | Write kinship/eigen files in GEMMA text format instead of binary `.npy` |

### Eigen files

| Flag | Type | Default | Description |
|---|---|---|---|
| `-d` | path | — | Pre-computed eigenvalue file (`.eigenD.npy` or `.txt`) |
| `-u` | path | — | Pre-computed eigenvector file (`.eigenU.npy` or `.txt`) |
| `-eigen` | flag | off | Write eigenpairs. LOCO rebuilds every chromosome even with `-snps`. |
| `--cache-eigen` / `--no-cache-eigen` | flag | unset | Enable LOCO reuse and save missing requested pairs, or bypass the cache even with `--eigen-dir` set. |
| `--eigen-dir` | path | — | Enables read-only LOCO reuse on its own. Either write flag uses this directory if given and `-outdir` otherwise. |

Without these options, JAMMA runs LOCO without a cache. In Python, set
`cache_eigen=True` to enable caching or `False` to bypass it. With the default
of `None`, supplying `eigen_dir` allows reads only. An explicit `-eigen`
(`write_eigen=True`) always rebuilds the full set, even with caching off.
It is mutually exclusive with `--cache-eigen`.

JAMMA writes ordinary eigenpairs as immutable generation files, for example
`result.generation.<id>.eigenD.npy` and
`result.generation.<id>.eigenU.npy`. It writes both files before atomically
publishing `result.eigen_manifest.json`, which selects the current complete
pair. New pipeline generations include a digest of the analysed row positions
and ordered family and individual IDs. JAMMA checks this digest when reusing
either generation paths or stable names. Older pairs and externally generated
files carry no sample identity. Verify their row order before reuse.
The Python result and CLI output report the actual generation paths.
With `--legacy-text`, those reported `.txt` generation files are ordinary
GEMMA-compatible text files and can be passed directly to GEMMA.

For JAMMA input, the stable logical names `result.eigenD.npy` and
`result.eigenU.npy` (or their `.txt` forms) resolve through the sibling manifest,
even if older files with those names still exist. To supply an external GEMMA
pair with `-d` and `-u`, give it its own prefix or directory. To copy a managed
pair, copy the two generation files returned by JAMMA, or copy the manifest together
with every member it names. JAMMA retains older generation files so readers that
started before a replacement can finish. It does not currently remove those old
generations automatically.

**LOCO cache validation.** For each requested chromosome, JAMMA first checks
the full generation named by `<prefix>.loco.cache_manifest.json`, then the
individual commit in `<prefix>.loco.chr<name>.cache_manifest.json`.
`-eigen` publishes one manifest after all pairs are written. `--cache-eigen`
atomically publishes each pair as soon as both files are complete. An
interruption leaves earlier commits usable. A missing or truncated binary
member invalidates only its chromosome. Uncommitted files are ignored.
For legacy text pairs, JAMMA uses valid binary sidecars when available.
Otherwise it reads the text in memory without creating scratch files or
replacing sidecars, even with `--cache-eigen`.

Before computing kinship, JAMMA checks the free space on the cache
filesystem. `--cache-eigen` counts only missing requested pairs. A complete
hit needs no new cache space. A LOCO `-eigen` rebuild counts every pair
because previous generations stay in place. For `n` analysed samples,
each new binary pair needs about `8 × n × (n + 1)` bytes plus headers
and a manifest. The estimate includes text files alongside their binary
sidecars with `--legacy-text` and all requested kinship matrices on the
same filesystem. If the estimate exceeds free space, JAMMA stops and
reports both sizes and the cache directory. This check does not reserve
space against other writers.

The cache key covers genotype identity, the analysed sample mask, MAF,
missingness, INFO, the kinship SNP panel and the schema version. The
association SNP list can change between runs. New manifests also check
the analysed rows and ordered family and individual IDs. Older full
manifests still use their original key and mask. PLINK identity uses a
SHA-256 digest of the BIM and the BED name, size and modification time.
If you replace BED content while preserving all three, rebuild the cache
or choose a new prefix.

### Analysis modes

| Flag | Type | Default | Description |
|---|---|---|---|
| `-loco` | flag | off | Leave-one-chromosome-out analysis. Mutually exclusive with `-k`. |
| `-cat` | str | — | Categorical covariate columns, 1-indexed, space-separated (e.g., `-cat '1 3'`). JAMMA-specific extension. |
| `-widv` | path | — | Per-individual weight file (one weight per line) |

### Performance and memory

| Flag | Type | Default | Description |
|---|---|---|---|
| `--backend` | choice | `auto` | Compute backend: `auto`, `numpy`, or `numpy-streaming`. Overridden by `JAMMA_BACKEND` env var. |
| `--check-memory` / `--no-check-memory` | flag | on | Enable/disable pre-flight memory check before eigendecomposition. |
| `--mem-budget` | float | — | Memory in GB that the run is planned to fit, for the whole process. Memory that the allocator keeps after a run frees it is not counted; the [user guide](USER_GUIDE.md#memory-safety) has the settings that turn that off. The budget must cover the memory estimate, a safety margin of 10% of the estimate (at most 10 GB), and what the process held when the run started. Narrows the chunk size the batch/streaming preflight and LOCO size against (so a tight budget can shrink the plan's chunk rather than only reject it), gates `-gk` kinship accumulation and the `-eigen` driver choice, and still raises `MemoryError` if the plan cannot fit within it. The error names a budget that is enough for the step it refused. |
| `-v` / `--verbose` | flag | off | Verbose logging output |
| `--no-telemetry` | flag | off | Disable benchmark telemetry for this run (equivalent to `JAMMA_NO_TELEMETRY=1`) |
| `--version` | flag | — | Print version and backend info, then exit |

## pyproject.toml Settings

### Project metadata and dependencies

`pyproject.toml` is the single configuration file for project metadata, build
settings, and tool configuration.

```toml
[project]
name = "jamma"
version = "8.2.3"
requires-python = ">=3.11"
```

Runtime dependencies: `bed-reader>=1.0.0`, `numpy>=2.4.6`, `psutil>=5.9.0`,
`threadpoolctl>=3.0.0`, `click>=8.0.0`, `loguru>=0.7.0`, `progressbar2>=4.2.0`.

The numpy floor matches the `numpy==2.4.6` pin in `[build-system].requires`, so
a wheel never builds against newer headers than it runs on.

**scipy is intentionally excluded from runtime dependencies.** Installing scipy
would overwrite an ILP64 numpy-mkl installation with LP64 numpy, breaking large-scale
(>46k sample) eigendecomposition. scipy is available as a dev-only dependency for
test use only.

### pytest configuration

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-n 3 --randomly-seed=last --benchmark-skip --timeout=120 -m 'not slow and not tier2' --no-cov"
```

Key settings:

- `-n 3` — parallelism capped at 3 workers. Do not override with `-n auto`; it spawns too many workers and contaminates BLAS-threaded tests.
- `--randomly-seed=last` — repeatable random ordering for debugging.
- Tests are tiered: `tier0` (fast unit), `tier1` (GEMMA parity), `tier2` (scale, runs in `test-slow.yml`).

### Ruff linter and formatter

```toml
[tool.ruff]
line-length = 88
target-version = "py311"

[tool.ruff.lint]
select = [
    "E", "F", "I", "UP", "B",
    "SIM", "RUF", "C4", "PIE", "PERF", "NPY", "PT", "PTH", "BLE",
]
```

Run with `uv run ruff check .` (lint) and `uv run ruff format .` (format). See
`[tool.ruff.lint].ignore` in `pyproject.toml` for the per-rule exemptions and
the reason each one is there.

### Other tool configuration

`pyproject.toml` also configures [refurb](https://github.com/dosisod/refurb)
(`[tool.refurb]`) and [ty](https://docs.astral.sh/ty/) (`[tool.ty]`). Where
refurb and ruff implement the same rule, the decision lives once in
`[tool.refurb]` rather than in an inline `# noqa`, because ruff flags an
unrecognised code in a noqa it does not own. ty type-checks `src`, `tests`,
and `scripts` against Python 3.11, the floor of `requires-python`. Its gate is
absolute. Any error or warning fails the build.

## BLAS Backend Dispatch

JAMMA dispatches to vendor BLAS/LAPACK through the `jlinalg` C extension. The
selection order is:

| Priority | Backend | Condition |
|---|---|---|
| 1 | ILP64 MKL / OpenBLAS-ILP64 / Accelerate-ILP64 | ILP64 symbols detected by jlinalg |
| 2 | NumPy fallback (`np.linalg`, `np.matmul`) | No ILP64 vendor BLAS detected |
| — | LP64 backends | Detected but **not wired** — different FP accumulation causes result drift |

LP64 backends (e.g. standard Accelerate on macOS, standard MKL) are detected but
intentionally not used for matrix operations. LP64 uses different floating-point
accumulation order compared to ILP64, which propagates through lambda optimisation,
Pab computation, and ultimately p-values, breaking GEMMA equivalence.

**Why ILP64 matters at scale:** LP64 BLAS uses 32-bit integers for matrix
dimension parameters. At ~46,340 samples, a kinship matrix has `46340² ≈ 2.1 billion`
elements, overflowing `int32` and causing silent corruption or segfaults.
ILP64 uses 64-bit integers and handles arbitrarily large matrices.

### Eigendecomposition driver selection

`lmm.eigen_plan.plan_eigen_driver` picks a driver from the available memory
and vendor capability flags, in priority order:

1. **DSYEVD** (in-place, vendor LAPACK) — fastest; requires `O(N²)` workspace (~240 GB for 100k samples)
2. **DSYEVR** (vendor LAPACK) — lower peak memory (`O(N)` workspace, ~160 GB for 100k samples)
3. **`np.linalg.eigh`** — used when no vendor LAPACK is available, or when `JLINALG_NO_VENDOR_LAPACK` is set; holds five matrices at its peak (~85 GB for 46k samples), because it copies the kinship and returns the eigenvectors in a new array

`eigendecompose_kinship` (`lmm/eigen.py`) passes that choice through to
`jlinalg.eigh(K, driver=...)`: `driver="dsyevr"` when the plan picked DSYEVR,
`driver="auto"` otherwise. `jlinalg_eigh_c` honours it directly -- when
`driver="dsyevr"` it skips the DSYEVD attempt outright rather than trying
DSYEVD first and falling back to DSYEVR only on an allocation failure, so a
memory-constrained run never touches pages the plan did not reserve. With
vendor DSYEVR not wired, `driver="dsyevr"` raises `RuntimeError` rather than
running DSYEVD; the plan only picks DSYEVR when `blas_has_dsyevr` is set, so
the pipeline never reaches that error. `eigh`
returns the driver that actually ran as `status.driver_used`, and
`eigendecompose_kinship` logs that value (`Eigendecomp: dsyevr`), not the
planned one, since a DSYEVD allocation failure can still fall through to
DSYEVR even under `driver="auto"`.

Set `JLINALG_NO_VENDOR_LAPACK=1` to force the NumPy fallback for debugging.

### Eigenvectors as two factors in LOCO

A LOCO run eigendecomposes one kinship per chromosome and uses each set of
eigenvectors only to rotate the covariates, the phenotype and that
chromosome's tested SNPs. On a host with vendor DSYRDB and DSTEDC (MKL-ILP64),
the LOCO planner can choose a fourth driver, **DSYRDB-factored**, which leaves
the eigenvectors as `U = Q @ S` and never forms the product. Association
rotates with the two factors in turn.

`lmm.loco_eigen.eigen_pairs_for` asks for the route, and
`plan_loco_eigen_driver` grants it, only when all of these hold:

- `jlinalg.blas_has_eigh_factored` is 1.
- The run has at least `FACTORED_MIN_SAMPLES` (25,000) analysed samples.
  The two-stage reduction costs more than DSYEVD on small kinships: a
  4,000-sample scan on 48 MKL threads took 3.67 s against 1.42 s. At 25,000
  samples on 8 threads the solve and a narrow rotation took 213.9 s against
  255.8 s, and a 100,000-sample scan on 48 threads took 11.6% less wall time.
  The crossover between 4,000 and 25,000 samples is unmeasured.
- No chromosome the run solves has more than `FACTORED_MAX_SNPS_PER_SAMPLE`
  (0.5) SNPs per analysed sample. With `-snps`, only the listed SNPs count.
  The planner runs before the statistics pass, so the count comes before MAF
  and missingness filtering and can only overstate the SNPs association
  tests. Each rotated SNP column costs one extra matrix product. In a matched
  100,000-sample pair the factored solve saved 476.0 s and the extra rotation
  cost 27.2 s per 4,546 SNPs, so the two cross near 0.80 SNPs per sample.
- The run writes no eigenpairs. `write_eigen` and `--cache-eigen` store U,
  so they keep the matrix route. A read-only cache (`--eigen-dir` alone)
  reads its hits as matrices and solves its misses on either route. Cache
  files and their format are unchanged.
- Association still fits. The route holds two (N, N) matrices and one
  half-rotated chunk through association where the matrix route holds one
  matrix, and `ExecutableAssociationPlan.price` quotes that against free RAM
  and `--mem-budget`. If it does not fit, the plan is the one a run that never
  asked would get.

The solve itself peaks at three (N, N) arrays, the same as in-place DSYEVD.
The standard run, Accelerate and the NumPy fallback never take the route.
Where it is taken, results differ from the matrix route at rounding level and
stay inside `ToleranceConfig`. Set `JLINALG_NO_VENDOR_DSYRDB=1` to keep the
matrix route on a host that has DSYRDB.

### Checking the active backend

```bash
jamma --version
# prints: JAMMA version 8.2.3 (...)
#         Backend: numpy
```

```python
from jamma.jlinalg import blas_backend, blas_is_ilp64

# e.g. "MKL-ILP64", "OpenBLAS-ILP64", "Accelerate-ILP64", "numpy-fallback"
print(blas_backend)
print(blas_is_ilp64)  # 1 if ILP64, 0 if not
```

## Bit-Exactness Fingerprint Reproduce Recipe

`.github/workflows/fingerprint.yml` gates every PR touching `src/jamma/lmm/_lmm_*.c`,
`_lmm_*.h`, `_build_support/**`, or the fingerprint scripts themselves. It builds the
C accelerator on both sides of the PR (head and merge base) on one CI runner, runs
`scripts/run-fingerprint.sh` against each build, and diffs the two record files with
`scripts/compare_fingerprints.py`. There is no committed baseline, because digests
depend on the compiler and the CPU, and dev builds use `-march=native`.

To reproduce the same comparison locally:

```bash
# 1. Fingerprint the current worktree (HEAD).
rm -f src/jamma/lmm/_lmm_accel*.so
uv run python -m jamma.lmm._compile_accel
bash scripts/run-fingerprint.sh /tmp/head.txt

# 2. Fingerprint the commit you want to diff against (e.g. the merge base).
git checkout --detach <base-sha>
rm -f src/jamma/lmm/_lmm_accel*.so
uv run python -m jamma.lmm._compile_accel
bash scripts/run-fingerprint.sh /tmp/base.txt
git checkout --force -  # back to the branch

# 3. Rebuild the extension for the branch you're actually working on.
uv run python -m jamma.lmm._compile_accel

# 4. Compare.
uv run python scripts/compare_fingerprints.py /tmp/base.txt /tmp/head.txt
```

`run-fingerprint.sh` runs `tests/lmm_accel/` under the recorder plugin with `-n0`
and fixes `--randomly-seed=1234` and `--hypothesis-seed=1234` for both builds.
The seeds make test order and a local rerun of one tree reproducible. In CI,
Hypothesis loads its `ci` profile, which derandomizes each test and takes
precedence over the seed. Hypothesis also draws literals from the loaded
source, so base and head can generate different BGEN decode cases. Those
`decode_bgen_probabilities_c` records appear on one side only and are not
compared.
Dictionary results produce one key per exact field name. This
means an added or removed result field is reported as a coverage change, while
every field shared by both sides remains subject to the byte-exact gate. Keys
present on only one side (including a deleted or renamed entry point) do not fail
the comparison; a key present on both sides whose result digest differs does.
Step 2 checks out `<base-sha>` without staging the head's
`scripts/lmm_accel_fingerprint.py` first, unlike the CI job, because a local
reproduce compares two full commits rather than a head diffed against history it
does not have; if the base predates the fingerprint harness there is nothing to
compare against, same as the CI job's check.

A differing digest is the gate's finding, not by itself a defect. A change that
intends to move the last bits fails this job by design. Such a PR states the
intent, names the entry points expected to change, gives the
measured bound against the NumPy path or a high-precision reference, and shows
the GEMMA parity tier passing at the documented tolerances. `fingerprint.yml`
is not in the required-checks ruleset, so the merge is not blocked, and the
reviewer reads the red job as confirmation that only the intended keys moved.

## ILP64 numpy Installation (Linux/Windows)

Standard numpy uses LP64 BLAS, which overflows at ~46k samples. For large-scale
GWAS, install the ILP64-backed numpy from `michael-denyer/numpy-mkl`.

**Install order matters** — numpy must be installed before JAMMA to prevent a
normal `pip install jamma` from overwriting the ILP64 build:

```bash
# 1. Install runtime dependencies (no numpy yet)
pip install psutil loguru threadpoolctl click progressbar2 bed-reader

# 2. Install ILP64 numpy (force-reinstall to replace any existing LP64 build)
pip install numpy \
  --index-url https://michael-denyer.github.io/numpy-mkl \
  --force-reinstall --upgrade

# 3. Install JAMMA without deps to preserve the ILP64 numpy
pip install jamma --no-deps
# zstd-compressed BGEN on Python < 3.14 also needs: pip install 'backports-zstd>=1.7.0'
```

Omitting `--no-deps` on the final step will pull standard numpy as a transitive
dependency and overwrite the ILP64 build.

macOS does not require this procedure — Apple Accelerate provides ILP64 BLAS
natively since macOS 13.3 and JAMMA auto-detects it.

### Linking Intel OpenMP (Linux)

MKL runs its threads on Intel OpenMP (`libiomp5`). The C extension must link
the same runtime; if the build finds no `libiomp5`, it falls back to GCC's
`libgomp` and the process carries two OpenMP runtimes. The build searches, in
order:

1. `JAMMA_LIBIOMP5`, when set.
2. numpy's bundled libraries (`numpy/.libs`, `numpy.libs`, `numpy/_core/.libs`).
3. The `intel-openmp` distribution's installed files, via
   `importlib.metadata.files("intel-openmp")`.
4. `<sys.prefix>/lib`.
5. `/usr/lib`, `/usr/lib64`, `/usr/local/lib`.

The numpy-mkl Linux wheels do not bundle `libiomp5`; it comes from the
`intel-openmp` pip distribution at `<sys.prefix>/lib/libiomp5.so`. Under pip's
default build isolation, step 3 cannot see that distribution, but `sys.prefix`
is still the environment pip installs into, so step 4 finds it. Install
`intel-openmp` into the same environment before JAMMA and no extra
configuration is needed.

Set `JAMMA_LIBIOMP5` when the runtime lives outside the installing environment,
or when the build frontend isolates with a separate virtual environment
(`uv pip install`, `python -m build`), which changes `sys.prefix`. On the
Databricks image, for example:

```bash
JAMMA_LIBIOMP5=/databricks/python3/lib/libiomp5.so pip install jamma --no-deps
```

## Docker Configuration

The provided `Dockerfile` uses a pinned Python 3.12 Bookworm builder and a
pinned slim-Bookworm runtime with ILP64 NumPy (MKL). The builder compiles this
checkout's native extensions before `/usr/local` is copied into the non-root
runtime image. MKL is x86_64-only — always build and run with
`--platform linux/amd64`.

```bash
# Build
docker build --platform linux/amd64 -t jamma .

# Kinship computation
docker run --platform linux/amd64 \
  -v $(pwd)/data:/data \
  jamma -gk 1 -bfile /data/study -o kinship -outdir /data/output

# LMM association
docker run --platform linux/amd64 \
  -v $(pwd)/data:/data \
  jamma -lmm 1 -bfile /data/study -k /data/output/kinship.cXX.npy -o results -outdir /data/output
```

The Docker build installs dependencies in this order to preserve ILP64 NumPy:

1. Exact runtime and MKL packages from `docker/requirements-container.txt`
   with dependency resolution disabled
2. Exact `numpy` and `mkl-service` wheels from the custom ILP64 index, pinned in
   `docker/requirements-numpy-mkl.txt`
3. The build backend from `docker/requirements-build.txt`, kept out of the
   runtime image
4. The current checkout, built without isolation and installed with
   `--no-deps --no-index`, preserving the selected NumPy and ensuring the image
   corresponds to the source being built

Every requirements file carries a sha256 for every pin, and pip installs them with
`--require-hashes`, so a download that does not match its hash fails the build.

ILP64 is verified at build time by asserting `ilp64` appears in the BLAS name
from `numpy.show_config()`. Builds that fail this check do not produce an image.

The container runs as a non-root user (`jamma`, UID 1000) for security. The
`/data` volume is pre-created and owned by this user.

## Telemetry

JAMMA writes **local-only** benchmark data to `~/.jamma/benchmarks.jsonl` after
each `-lmm` run. No data is transmitted to any external server.

Each line records: timestamp, JAMMA version, sample/SNP counts, backend, timings
(kinship, LMM, rotation, eigendecomp), peak memory, BLAS backend, and platform.
No genotype data, phenotype data, or file paths are recorded.

To opt out:

```bash
# Per-run (CLI flag)
jamma --no-telemetry -lmm 1 -bfile data/study -k kinship.cXX.txt

# Persistent (environment variable)
export JAMMA_NO_TELEMETRY=1

# Universal convention (also disables telemetry in other tools)
export DO_NOT_TRACK=1
```

`JAMMA_NO_TELEMETRY` disables telemetry for any non-empty value (not `0`).
`DO_NOT_TRACK=1` opts out; `DO_NOT_TRACK=0` explicitly opts in.
Kinship-only mode (`-gk`) never emits telemetry regardless of these settings.
