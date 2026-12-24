# JAMMA Architecture

## System Overview

JAMMA (Highly-Accelerated Multi-method Mixed-Model Association) is a Python reimplementation of GEMMA for large-scale genome-wide association studies (GWAS). It accepts PLINK binary input (.bed/.bim/.fam) or BGEN v1.2 dosages (.bgen/.bgi/.sample), computes a kinship matrix (or accepts a pre-computed one), performs eigendecomposition of the kinship matrix, and runs linear mixed model (LMM) association tests to produce per-SNP association statistics. The primary architectural style is a layered pipeline: a Click-based CLI and a `gwas()` Python API both delegate to a shared `PipelineRunner`, which orchestrates I/O, memory estimation, eigendecomposition, and dispatch to the appropriate compute runner.

## Component Diagram

```mermaid
graph TD
    CLI["cli.py (Click CLI)"]
    API["gwas.py (Python API)"]
    Pipeline["pipeline.py (PipelineRunner)"]
    AnalysisPlan["pipeline_plan.py (Validated standard analysis)"]
    IO["io/ (PLINK, BGEN and phenotype I/O)"]
    Kinship["kinship/ (Kinship computation)"]
    Eigen["lmm/eigen.py (Eigendecomposition)"]
    Planner["lmm/association_plan.py (Policy)"]
    BatchRunner["lmm/runner_numpy.py (Batch)"]
    StreamRunner["lmm/runner_numpy_streaming.py (Streaming)"]
    ChunkRunner["lmm/chunk_runner_numpy.py (Shared chunk engine)"]
    Likelihood["lmm/likelihood.py / pab.py / uab.py / likelihood_numpy.py"]
    Stats["lmm/stats.py (batch Wald/LRT/Score)"]
    LOCO["lmm/loco.py (LOCO orchestrator)"]
    jlinalg["jlinalg/ (BLAS/LAPACK dispatch)"]
    Core["core/ (Memory, progress)"]

    CLI --> Pipeline
    API --> Pipeline
    Pipeline --> AnalysisPlan
    Pipeline --> IO
    Pipeline --> Kinship
    Pipeline --> Eigen
    Pipeline --> Planner
    Pipeline --> BatchRunner
    Pipeline --> StreamRunner
    Pipeline --> LOCO
    BatchRunner --> ChunkRunner
    StreamRunner --> ChunkRunner
    ChunkRunner --> Likelihood
    Likelihood --> Stats
    LOCO --> Planner
    LOCO --> Eigen
    LOCO --> ChunkRunner
    Kinship --> jlinalg
    Eigen --> jlinalg
    ChunkRunner --> jlinalg
    Pipeline --> Core
    Planner --> Core
```

## Data Flow

A typical LMM association run proceeds as follows:

1. **Entry point** — The user invokes `jamma -bfile data/study -k kinship.cXX.txt -lmm 1` (CLI) or calls `gwas("data/study", kinship_file="kinship.cXX.txt")` (Python API). Both paths instantiate a `PipelineConfig` and hand it to `PipelineRunner`.

2. **Data loading** — `PipelineConfig.genotypes()` parses the input into a `PlinkInput` or `BgenInput`, and `PipelineRunner` opens it once as a `GenotypeDataset` (metadata only). Phenotype vectors come from the `-p` file (`io/phenotype.py`) or, for PLINK without one, the `.fam` (`io/plink.py`). Optional covariates are loaded from `io/covariate.py`.

3. **Analysis resolution and kinship** — `PipelineConfig.source()` parses the kinship and eigen fields at construction, and `pipeline_plan.py` resolves the standard analysis and its inputs. `plan_loco_run()` in `lmm/loco.py` resolves a LOCO run. The pipeline can load eigenpairs or read a kinship matrix from disk. When computing kinship, `kinship/stream.py` streams the open `GenotypeDataset` and accumulates `K = (1/p) * X_c @ X_c.T` with `jlinalg.dsyrk`. The analysed samples determine which SNPs pass the filters. All source samples determine the means used for centering.

   Standard association can reuse statistics collected before the `-ksnps` restriction. The planner reserves five vectors (40 bytes per input SNP on 64-bit platforms) across kinship, decomposition and association. A separate read supplies HWE counts or avoids retaining the vectors when memory is tight. With supplied kinship or eigenpairs, a streaming BED run can limit the statistics read to `-snps`.

   `kinship/loco.py` computes LOCO kinship by subtraction. Its first pass sums all eligible variants and records statistics for every SNP. The association SNP list limits which chromosome sums the pass planner budgets and accumulates. Each sum includes every eligible variant on that chromosome. Later BED passes read only the current batch's surviving variants within the original block boundaries. Saving kinship requires all matrices even when only a subset is eigendecomposed. A full eigen cache rewrite covers every chromosome. Incremental caching validates each requested pair and accumulates only missing chromosomes. When all pairs hit and no matrices are requested, the statistics pass reads the selected panel. The LOCO runner maps chromosome positions into that panel and keeps global indices for dosage and metadata reads.

4. **Eigendecomposition** — Public batch and streaming runners normalize nullable inputs once to `KinshipMatrix` or `EigenPairs` in `lmm/prepare_common.py`. `EigenPairs` must already fit the analysed samples, and grouped phenotypes reuse one object. A `KinshipMatrix` is cut to them inside the caller's own matrix, once the solve has passed its memory check. A slice of a larger array has no room for the cut, so it is copied. Every path that decomposes a kinship goes through `AnalysedKinship` in `lmm/analysed_kinship.py`, which keeps the analysed samples, centres the matrix, applies `-widv` weights, and scales the eigenvectors after the solve. `lmm/eigen.py` eigendecomposes `K` via `jlinalg.eigh`, which dispatches to vendor DSYEVD (faster, O(N²) workspace) or falls back to DSYEVR (O(N) workspace) when memory is insufficient. The result is eigenvalues `D` and eigenvectors `U`. A LOCO run on MKL-ILP64 can instead keep `U` as two factors (`lmm/eigenvectors.py`), which `docs/CONFIGURATION.md` describes under "Eigenvectors as two factors in LOCO".

5. **Execution plan selection** — `lmm/association_plan.py:plan_association()` selects all association policy once: it checks available memory via `core/memory.py` and C extension availability to choose between `numpy-batch` (full genotype matrix in RAM) and `numpy-streaming` (two-pass disk streaming), or `numpy-loco` when `-loco` is set (per-chromosome runs over disk-read chunks, priced like streaming), selects the compute dispatch path, and plans conservative chunk geometry. The pipeline calls it once, prices it through `memory_preflight`, and passes the frozen `ExecutableAssociationPlan` down; runners and the LOCO chromosome loop consume the plan rather than re-deriving policy.

6. **Null model** — The rotated data `U.T @ Y` and covariates are used to optimize the variance component `lambda` via a 50-point grid search, golden section refinement and up to three safeguarded Newton steps on the analytic score (`lmm/likelihood.py`, `lmm/reml_score.py`). The MLE fit supplies the Score test weights and the LRT baseline. The REML fit supplies PVE and its standard error.

7. **Per-SNP association** — `lmm/chunk_runner_numpy.py` orchestrates the shared chunk loop (missing-value imputation, genotype rotation via `jlinalg.dgemm`, per-chunk compute, and diagnostics) for the batch, streaming, and LOCO paths. Its concerns are split across focused sibling modules: `lmm/chunk_sizing.py` (RAM-budgeted chunk size, cut to 16 chunks when the budget alone would leave too few to pipeline, the run has at most 10,000 samples, and the BLAS cannot be throttled), `lmm/chunk_kernel.py` (the one dispatch match, which builds each path's persistent C workspace and binds the call that consumes it), and `lmm/chunk_pipeline.py` (rotation/compute thread split and the overlapped pipeline). Result writing goes through the sink factories in `lmm/assoc_output.py`. The compute kernels in `lmm/compute_numpy.py` build the Pab projection matrices and compute Wald/LRT/Score statistics through the batched `lmm/likelihood_numpy.py` routines, or through `_lmm_accel` when the C extension is loaded. `lmm/stats.py` holds the batch statistics; the scalar references the tests check them against live in `tests/reference/`, and production does not call them. The `_lmm_accel` C extension accelerates the per-SNP REML/Wald inner loop.

8. **Output** — `AssocResult` records are written to a GEMMA-compatible `.assoc.txt` file via `lmm/assoc_output.py:IncrementalAssocWriter`. When `output_path` is set, results stream to disk per chunk to avoid accumulating a large in-memory list.

## Key Abstractions

| Abstraction | File | Description |
|---|---|---|
| `PipelineRunner` | `src/jamma/pipeline.py` | Orchestrates the `-lmm` pipeline; both CLI and Python API delegate here |
| `PipelineConfig` / `PipelineResult` / `KinshipResult` | `src/jamma/pipeline_config.py` | Frozen configuration and result dataclasses for the pipeline; `KinshipResult` is also re-exported from `jamma.pipeline` |
| `StandardAnalysisPlan` | `src/jamma/pipeline_plan.py` | Private validated plan of a standard run that makes its kinship and eigen source explicit |
| `LocoRun` | `src/jamma/lmm/loco_config.py` | One resolved LOCO run. `plan_loco_run()` in `lmm/loco.py` builds it for both the pipeline and `run_lmm_loco()` |
| `AnalysedSamples` | `src/jamma/pipeline_samples.py` | The phenotype columns, validated covariates, and `SampleBasis` that `-lmm` and `-gk` both analyse over |
| `gwas()` | `src/jamma/gwas.py` | Public Python API for single-call GWAS; builds a `PipelineConfig` and returns `PipelineRunner`'s `PipelineResult` |
| `ExecutionPlan` | `src/jamma/lmm/association_plan.py` | Frozen two-field summary of the selected mode (`batch`, `streaming`, or `loco`) with a human-readable reason |
| `ExecutableAssociationPlan` | `src/jamma/lmm/association_plan.py` | Frozen full plan from `plan_association()`: mode summary, dispatch path, conservative chunk geometry, and memory pricing |
| `WorkspaceSpec` | `src/jamma/lmm/workspace.py` | Kernel dimensions, thread capacity, and allocation bounds shared by the planner and workspace creation |
| `LmmConfig` | `src/jamma/lmm/schema.py` | Frozen configuration dataclass shared by all LMM runners (MAF, lambda bounds, test type, etc.) |
| `LmmRunResult` | `src/jamma/lmm/schema.py` | Return type for all runners; bundles association list, PVE estimate, and SNP count |
| `AssocResult` | `src/jamma/lmm/assoc_output.py` | Per-SNP association result dataclass matching GEMMA's output columns |
| `MODE_SPECS` / `ModeSpec` | `src/jamma/lmm/schema.py` | Single source of truth mapping `lmm_mode` integers to the tests each mode runs (`Test` flags) and its output column names and header |
| `SnpMeta` | `src/jamma/genotype/variants.py` | SNP metadata as one array per column; writers and result builders slice arrays directly, no per-SNP dicts |
| `GenotypeDataset` | `src/jamma/genotype/dataset.py` | Samples x variants behind a reader strategy (PLINK, BGEN or an in-memory matrix); every genotype consumer streams it with `blocks()`/`stats()`, and batch mode reads it once with `materialize()` |
| `ToleranceConfig` | `src/jamma/validation/tolerances.py` | Configurable tolerance thresholds for GEMMA numerical comparisons, calibrated from formal error propagation |

## Directory Structure Rationale

```text
src/jamma/
├── cli.py                  # Click CLI; maps GEMMA flags to PipelineConfig
├── gwas.py                 # Public Python API (gwas() function)
├── pipeline.py             # The -lmm path: PipelineRunner, used by CLI and API
├── pipeline_plan.py        # Private validated standard analysis and its kinship/eigen source
├── pipeline_config.py      # PipelineConfig / PipelineResult / KinshipResult dataclasses
├── pipeline_banner.py      # GEMMA-style dataset and execution-plan banners
├── pipeline_phenotype_loop.py  # Per-phenotype loop + the batch/streaming runner calls
├── pipeline_kinship.py     # The -gk path: compute a kinship matrix and write it
├── pipeline_samples.py     # The analysed-sample basis shared by -lmm and -gk
├── pipeline_memory.py      # The preflight gate: prices the plan per dispatch path and eigen driver
├── gemma_log.py            # write_gemma_log(): GEMMA-compatible .log.txt for a finished run
├── estimates.py            # Wall-clock time estimates for GWAS pipeline phases
├── _native.py              # _load_c_module(): the one runtime C-import seam, auto-recompile-once
├── _build_support/         # Canonical compile flags, source lists, and the
│   │                       # build/load seam: BuildSpec, run_build, find_c_compiler
│   ├── build_models.py     # BuildSpec values, source manifests, and flag policy
│   ├── build_execution.py  # Toolchain detection and atomic compile/link execution
│   ├── compile_and_link.py # Composition root and compatibility import surface
│   ├── find_compiler.py    # C compiler discovery for build-time and runtime recompile
│   ├── load_proof.py       # Post-link import proof shared by both dev-mode compile shims
│   └── openmp_detect.py    # OpenMP flag detection for Linux builds of the C extensions
├── core/                   # Leaf infrastructure: memory gate, progress bars,
│   │                       # threading, telemetry; imports no other jamma package
│   ├── constants.py        # Domain constants (e.g. GEMMA's -9 missing-phenotype code)
│   ├── memory.py           # RAM seam, array sizing, sufficiency check
│   ├── memory_snapshot.py  # Process RSS / free-RAM snapshots
│   ├── progress.py         # timed_progress() and progress_iterator() wrappers
│   ├── telemetry.py        # BenchmarkRecord / append_benchmark_record()
│   └── threading.py        # BLAS thread-count control via threadpoolctl
├── genotype/               # GenotypeDataset and QC over streamed PLINK or BGEN blocks
│   ├── dataset.py          # GenotypeDataset: format-neutral samples x variants, streamed in blocks
│   ├── info.py             # info_from_sums() / info_from_quantised(): GCTA --info (IMPUTE2 INFO) from BGEN probability sums
│   ├── snp_filter.py       # Per-SNP statistics, MAF/missing/monomorphism/HWE filter masks, covariate r2
│   ├── snp_stats.py        # Streamed SNP statistics (with INFO), SnpFilterSpec incl. the INFO threshold
│   └── variants.py         # SnpMeta: per-variant chr/rs/pos/alleles
├── io/                     # PLINK and BGEN genotype readers, covariate/weight loaders
│   ├── plink.py            # PlinkReader (.bed strategy), dimension checks, .fam phenotypes
│   ├── bgen.py             # BgenReader (.bgen strategy), header/.bgi/.sample parsing
│   ├── covariate.py        # GEMMA-format covariate file reader
│   ├── phenotype.py        # GEMMA -p phenotype file reader, NA/-9 missing parsing
│   ├── matrix_reader.py    # read_matrix_parallel(): multiprocess large-matrix text reader
│   ├── matrix_writer.py    # Atomic matrix text output; native default and generic fallback
│   ├── _native_matrix_writer.py # Bounded threaded formatting and ordered output
│   ├── _matrix_text.cpp    # GIL-free %.10g/tab conversion into borrowed buffers
│   ├── _compile_matrix_text.py # Optional C++17 formatter build entry point
│   ├── snp_list.py         # GEMMA-format SNP list file I/O (one RS ID per line)
│   ├── weight.py           # GEMMA-format individual weight file I/O + kinship weighting
│   └── _parallel_text.py   # Shared multiprocess text I/O helpers for matrix_reader/matrix_writer
│                          # (spawn pool, scoped temp dir, MemmapRef)
├── kinship/                # Kinship matrix computation and LOCO variants
│   ├── stream.py           # Streaming centered/standardized kinship (dsyrk), mode-selected
│   ├── loco.py             # Streaming LOCO kinship via subtraction, batch loop
│   ├── accumulation.py     # Shared selection, preprocessing, row validation, and symmetric rank-k updates
│   ├── io.py               # Kinship matrix I/O (GEMMA text format and binary .npy)
│   ├── memory.py           # estimate_kinship_memory(): streaming kinship memory price
│   └── missing.py          # Genotype imputation and centring helpers
├── jlinalg/                # Vendor BLAS/LAPACK dispatch layer with NumPy fallback
│   ├── __init__.py         # Backend discovery, reload semantics, and public facade
│   ├── _dgemm.py           # DGEMM validation and NumPy implementation
│   ├── _dsyrk.py           # DSYRK validation, NumPy implementation, scratch accounting
│   ├── _eigh.py            # Eigen contract and native/NumPy result adaptation
│   ├── _snp_stats.py       # NumPy fallback for per-SNP statistics
│   ├── _blas_dirs.py       # Vendor BLAS/LAPACK library and include directory discovery
│   ├── _compile_jlinalg.py # Dev-mode C extension compiler; calls run_build(JLINALG_SPEC)
│   ├── include/            # jlinalg.h: shared C API surface for the _jlinalg extension
│   └── src/                # C sources for _jlinalg extension (BLAS dispatch, LAPACK)
├── lmm/                    # LMM association subsystem
│   ├── schema.py           # MODE_SPECS, LmmConfig, LmmRunResult
│   ├── accel.py            # available()/require(): the one loader for _lmm_accel
│   ├── assoc_output.py     # AssocResult, IncrementalAssocWriter, build_results and the chunk sinks
│   ├── likelihood.py       # Null-model scalar REML/MLE and golden section search
│   ├── pab.py              # Pab indexing, Uab products, and Schur-complement recursion
│   ├── uab.py              # Uab/Pab/Iab batch builders in full, split and SoA layouts
│   ├── likelihood_numpy.py # NumPy batch REML/MLE evaluation and lambda optimisation
│   ├── reml_score.py       # Analytic REML/MLE scores and safeguarded refinement of optima
│   ├── stats.py            # The batch Wald/LRT/Score statistics
│   ├── analysed_kinship.py # AnalysedKinship: cut, centre, weight and decompose a kinship
│   ├── eigen.py            # Kinship eigendecomposition via jlinalg.eigh
│   ├── eigen_plan.py       # Eigen driver planning + shared sizing primitives
│   ├── eigenvectors.py     # Eigenvectors as one matrix or two factors, and rotation by either
│   ├── eigen_cache.py      # Content + parameter cache key for LOCO per-chromosome eigen
│   ├── eigen_io.py         # Eigen files (.npy / .txt); EigenGeneration members and manifests
│   ├── impute.py           # In-place mean imputation for genotype chunks
│   ├── prepare_common.py   # Typed kinship/eigen inputs, filtering, covariates, and null-model preparation
│   ├── association_plan.py # plan_association(); ExecutionPlan, ExecutableAssociationPlan
│   ├── workspace.py        # Kernel allocation contract and native sizing query
│   ├── genotype_source.py  # SampleBasis, PreparedGenotypes, bind_prepared_genotypes
│   ├── runner_numpy.py     # prepare_genotypes, shared run body (run_association, run_single), LmmRunSpec, batch entry
│   ├── runner_numpy_streaming.py  # Streaming entry (two-pass disk I/O over a GenotypeDataset)
│   ├── chunk_runner_numpy.py  # Shared NumPy chunk loop (orchestrator) for batch/streaming/LOCO
│   ├── chunk_sizing.py     # RAM-budgeted chunk-size computation
│   ├── dispatch.py         # DispatchPath: the one C-kernel path decision, from n_cvt/lmm_mode/accel
│   ├── chunk_kernel.py     # The one dispatch match: workspace + its call
│   ├── chunk_pipeline.py   # Rotation/compute thread split + overlapped pipeline driver
│   ├── loco.py             # LOCO orchestrator: per-chromosome eigen + LMM loop
│   ├── loco_config.py      # LocoConfig: LOCO-only knobs and kinship naming
│   ├── loco_eigen.py       # eigen_pairs_for(): cache-or-compute decision, cache key, manifest, artifact writes
│   ├── loco_workers.py     # Concurrent eigen solves, BLAS scope ownership and worker memory pricing
│   ├── compute_numpy.py    # Per-chunk LMM compute kernels and C workspace wrappers
│   ├── special.py          # NumPy betainc_batch (Cephes CF) and chi2_sf_batch (erfc)
│   ├── _compile_accel.py   # Dev-mode/runtime compiler; calls run_build(LMM_ACCEL_SPEC)
│   ├── _lmm_accel.c        # CPython module init; the only unit calling import_array()
│   ├── _lmm_accel_ncvt1.c  # Public n_cvt=1 workspace and chunk-compute entry points
│   ├── _lmm_accel_general.c # Public general-workspace and chunk-compute entry points
│   ├── _lmm_accel_bgen.c   # BGEN layout-2 probability decoder (zlib inflate, B-bit unpack)
│   ├── _lmm_accel_internal.h # Private declarations shared with module registration
│   ├── _lmm_parallel.h     # The parallel loop: OpenMP on Linux, its own threads on macOS
│   ├── _lmm_support.c/.h   # Shared shell: mode-input parse, thread clamp, result dict, NumPy C-API glue
│   ├── _lmm_stats.c/.h     # Wald/Score/LRT statistics kernels shared by both workspaces
│   ├── _lmm_kernels_general.c/.h  # General (n_cvt>1) likelihoods, coarse grid, and refiners
│   ├── _lmm_kernels_ncvt1.c/.h    # n_cvt=1 likelihoods, coarse grid, and refiners
│   ├── _lmm_lambda_search.h # The coarse lambda grid build and the one golden-section and Newton driver all refiners call
│   ├── _lmm_logdet.h       # logdet(H) as a mantissa product with exact exponent; hot-loop inline
│   └── _lmm_types.h        # Plain-C shared types: Pab table, lmm_tests_t mode decode
│                          #
│                          # LMM_ACCEL_SOURCES in _build_support/build_models.py is the
│                          # source list every build entry point reads; do not trust a file
│                          # list written down anywhere else, including this one.
├── utils/                  # Shared utilities (logging setup, chromosome sort key)
│   ├── atomic_publish.py   # AtomicOutput()/publish_temp_path(): sibling-temp + rename publish
│   ├── logging.py          # setup_logging(): loguru console and JSON file handlers
│   └── npy_cache.py        # read_array_artifact(): .npy / text / sidecar reader for kinship and eigen files
└── validation/             # GEMMA comparison utilities and tolerance configuration
    ├── compare.py          # Side-by-side JAMMA vs GEMMA result comparisons
    └── tolerances.py       # ToleranceConfig with calibrated per-statistic tolerances
```

## BLAS/LAPACK Dispatch Strategy

`jlinalg` is the internal linear algebra dispatch layer. It preferentially wires **ILP64 vendor BLAS** (MKL-ILP64, OpenBLAS-ILP64, or Accelerate-ILP64) into its dispatch table. LP64 backends are detected but intentionally not wired, because LP64 BLAS uses different floating-point accumulation order, causing subtle result differences that break JAMMA's GEMMA-equivalence tolerances. The dispatch priority is:

| Priority | Backend | Limit |
|---|---|---|
| 1 | ILP64 vendor BLAS (MKL, OpenBLAS, Accelerate) | 200k+ samples |
| 2 | NumPy fallback (`np.linalg`, `np.matmul`) | ~46k samples (LP64 int32 overflow risk) |
| 3 | LP64 vendor BLAS | Not wired — detected only |

The `eigh` function dispatches to DSYEVD (divide-and-conquer, faster, O(N²) workspace) and falls back to DSYEVR (MRRR algorithm, O(N) workspace) when DSYEVD workspace would exceed available memory. At 100k samples, DSYEVD requires ~240 GB; DSYEVR requires ~160 GB.

The `_lmm_accel` C extension provides the per-SNP REML/Wald inner loop. `_lmm_parallel.h` runs it in parallel on OpenMP, or on POSIX threads that each loop starts and joins in macOS builds. macOS builds link no OpenMP runtime, because a process that loads two copies of `libomp`, such as Homebrew's and PyTorch's, crashes or hangs. They do not use Grand Central Dispatch either, because it crashes in a forked child whose parent used it. The extension builds from several translation units, not one file. The `LMM_ACCEL_SOURCES` tuple in `src/jamma/_build_support/build_models.py` is the authoritative list.

Two rules govern adding a `.c` file:

1. Put it in that tuple. Both build paths read it, so the wheel and the dev rebuild pick the new source up together. Omitting it does not fail the link on macOS, which uses `-undefined dynamic_lookup`. It fails at import, or silently much later.
2. If it touches the CPython or NumPy C API, define `NO_IMPORT_ARRAY` before including `_lmm_support.h`. Only `_lmm_accel.c` calls `import_array()`. The header sets `PY_ARRAY_UNIQUE_SYMBOL`, so the C-API pointer is one shared extern rather than a per-unit copy, and a unit that forgets fails to link instead of leaving a NULL pointer to segfault on the first `PyArray_*` call. The loud failure is the design.

A separate trap, guarded by [`tests/test_c_include_order.py`](../tests/test_c_include_order.py): `_lmm_support.h` must reach `<math.h>` before anything else does, because `M_PI` is not C11 and glibc defines it only under `_XOPEN_SOURCE`, which `Python.h` sets. macOS defines `M_PI` unconditionally, so a local build and the ARM Mac CI job pass while every Linux job fails.

Native build support is split by responsibility: `_build_support/build_models.py` owns immutable source manifests and flag policy, `build_execution.py` owns toolchain discovery plus explicit compile/link attempt results and retry transitions, and `compile_and_link.py` composes them behind the stable `run_build` / `compile_extension` facade. All four compile entry points (`hatch_build.py`, `_compile_jlinalg.py`, `_compile_accel.py`, and `_compile_matrix_text.py`) consume that facade. At runtime, `jamma._native._load_c_module(spec, expected_abi)` is the one seam the native-extension callers (`jamma.lmm.accel`, `jamma.jlinalg`, and `jamma.io._native_matrix_writer`) use to import, ABI-validate, and rebuild-once via the same spec. LAPACK sources use strict IEEE 754 flags (`-O2 -fno-fast-math`) to prevent fast-math optimisations from perturbing eigendecomposition results; a pre-commit lint (`scripts/check_compile_flag_literals.py`) rejects bare flag literals outside `_build_support/`.

## C Extension Architecture

Three compiled extensions accelerate the hot paths:

| Extension | Source | Purpose |
|---|---|---|
| `jamma.jlinalg._jlinalg` | `src/jamma/jlinalg/src/` | BLAS dispatch (DGEMM, DSYRK), LAPACK dispatch (DSYEVD, DSYEVR, DSYRDB + DSTEDC), single-pass per-SNP statistics |
| `jamma.lmm._lmm_accel` | `src/jamma/lmm/_lmm_*.c` | Per-SNP REML Wald pipeline, parallel over the SNPs of a chunk |
| `jamma.io._matrix_text` | `src/jamma/io/_matrix_text.cpp` | C++17 `%.10g` text formatting for kinship and eigen matrix exports |

All three extensions gracefully degrade to NumPy or pure-Python fallbacks if compilation fails or if the ABI version mismatches (each extension checks its own `ABI_VERSION` at import). Batch-or-streaming selection does not depend on `_lmm_accel`: `plan_association()` picks streaming whenever the batch quote does not fit in memory, and honours an explicit `--backend numpy-streaming` request with or without the extension. The extension decides only the dispatch path each chunk runs.

## LOCO Mode

Leave-one-chromosome-out (LOCO) analysis is orchestrated by `lmm/loco.py`. For each chromosome `c`, a LOCO kinship matrix is derived from the full kinship numerator `S_full` via the subtraction approach: `K_loco_c = (S_full - S_c) / (p - p_c)`. This avoids recomputing kinship from scratch for each chromosome. With one worker, each `K_loco_c` is eigendecomposed and its chromosome is associated before the next matrix is pulled. Multiple workers receive owned copies and solve on daemon worker threads with at most that many in flight; a `KeyboardInterrupt` unwinds without waiting for a solve still inside LAPACK. `loco_workers.py` yields eigenpairs in chromosome order. The consumer owns all process-wide BLAS settings and nests association's scope inside its own. When MKL limits are thread-local, the thread calling LAPACK applies the requested limit for that solve. Worker input matrices are included in their driver peaks, which is what the other in-flight workers hold while association runs. Per-chromosome eigen files can be cached to `--eigen-dir` to skip repeated eigendecompositions.

## Numerical Compatibility with GEMMA

JAMMA targets exact output compatibility with GEMMA v0.98.5. Key design choices supporting this:

- The `pab.py` recursion follows GEMMA's `CalcPab` using identical index ordering (GEMMA's `GetabIndex` formula with 1-based indices).
- REML optimization uses a 50-point grid search followed by golden section refinement (`n_refine >= 20` for ~1e-5 tolerance), matching GEMMA's convergence behaviour.
- `lmm/special.py` provides NumPy `betainc_batch` (Cephes Lentz CF) and `chi2_sf_batch` (erfc) to avoid a `scipy` runtime dependency, which would overwrite ILP64 numpy with LP64 numpy on installation.
- `guard_p_yy` replaces an exactly zero projected residual with `_P_YY_ZERO_REPLACEMENT = 1e-8` before `log`, as GEMMA v0.98.5's `LogRL_f`/`LogL_f` do, and turns a negative one into NaN.
- Calibrated tolerances are documented in `src/jamma/validation/tolerances.py` and `docs/GEMMA_EQUIVALENCE.md`.
