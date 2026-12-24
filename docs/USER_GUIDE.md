# JAMMA User Guide

## Installation

### macOS (Intel or ARM)

```bash
pip install jamma
```

That's it. macOS Accelerate BLAS handles large matrices natively.

### Linux / Windows

For small datasets (<46k samples), the standard install works:

```bash
pip install jamma
```

For large-scale GWAS (>46k samples), install [numpy-mkl](https://github.com/michael-denyer/numpy-mkl) first — standard numpy uses 32-bit BLAS integers which overflow at ~46k samples. Pre-built ILP64 wheels are available for Python 3.11–3.14:

```bash
pip install psutil loguru threadpoolctl click progressbar2 bed-reader
pip install numpy \
  --index-url https://michael-denyer.github.io/numpy-mkl \
  --force-reinstall --upgrade
pip install jamma --no-deps
# zstd-compressed BGEN on Python < 3.14 also needs: pip install 'backports-zstd>=1.7.0'
```

**From Git (latest development version):**

```bash
pip install psutil loguru threadpoolctl click progressbar2 bed-reader
pip install numpy \
  --index-url https://michael-denyer.github.io/numpy-mkl \
  --force-reinstall --upgrade
pip install git+https://github.com/michael-denyer/jamma.git --no-deps
```

> **Why `--no-deps`?** JAMMA depends on `numpy>=2.4.6`, so a normal install will
> pull in standard numpy and overwrite the ILP64 build. `--no-deps` prevents this;
> you install the runtime dependencies manually instead.

### From Source (development)

```bash
git clone https://github.com/michael-denyer/jamma.git
cd jamma
uv sync
```

### Platform Support

| Platform | `pip install jamma` | Notes |
|----------|---------------------|-------|
| Linux x86_64 | Full support | ILP64 for >46k samples |
| ARM Mac (M1+) | Full support | Accelerate BLAS |
| ARM Linux | Full support | OpenBLAS |
| Intel Mac (macOS 13.3+) | Full support | Accelerate BLAS |
| Windows (10+) | Full support | ILP64 for >46k samples |
| Windows Server (2016+) | Full support | ILP64 for >46k samples |

JAMMA's heavy computation (eigendecomposition, matrix multiplication, REML optimization) is BLAS-bound. Intel MKL delivers the best throughput, particularly at scale. Apple Accelerate is a close second on Apple Silicon. OpenBLAS works correctly everywhere but is less tuned for these workloads.

### Backend Selection

JAMMA auto-detects the best available backend. Force a specific backend with:

```bash
# CLI flag
jamma -lmm 1 --backend numpy -bfile data/my_study -k kinship.cXX.npy

# Environment variable (overrides CLI flag)
export JAMMA_BACKEND=numpy
```

Priority: `JAMMA_BACKEND` env var > `--backend` flag > auto-detect (C+NumPy if C extension available, else NumPy fallback).

### Pipeline Overview

```mermaid
flowchart TD
    subgraph INPUT["INPUT"]
        direction LR
        BED[".bed/.bim/.fam<br/>or .bgen/.bgi/.sample"]
        COV["Covariates"]
        KIN_IN["Kinship (optional)"]
    end

    subgraph COMPUTE["COMPUTE PIPELINE"]
        direction TB

        subgraph PHASE1["Phase 1 — Kinship"]
            GK["Kinship Accumulation<br/>DGEMM (chunked)"]
        end

        subgraph PHASE2["Phase 2 — Eigendecomposition"]
            EIG["jlinalg.eigh<br/>DSYEVD / DSYEVR"]
        end

        subgraph PHASE3["Phase 3 — Association"]
            direction TB
            MEM{"Memory<br/>budget?"}
            BATCH["Batch Runner<br/>(genotypes in RAM)"]
            STREAM["Streaming Runner<br/>(genotypes read from disk)"]
            CEXT{"C extension<br/>available?"}
            OMP["Threads + SIMD<br/>accelerated"]
            PYFALL["Pure Python<br/>fallback"]
        end
    end

    subgraph OUTPUT["OUTPUT"]
        ASSOC[".assoc.txt"]
        LOG[".log.txt"]
    end

    INPUT --> PHASE1
    KIN_IN -.->|skip if pre-computed| PHASE2
    PHASE1 --> PHASE2
    PHASE2 --> PHASE3
    MEM -->|fits| BATCH
    MEM -->|large| STREAM
    BATCH --> CEXT
    STREAM --> CEXT
    CEXT -->|yes| OMP
    CEXT -->|no| PYFALL
    OMP --> OUTPUT
    PYFALL --> OUTPUT

    style INPUT fill:#1a1a2e,stroke:#e94560,color:#eee,stroke-width:2px
    style COMPUTE fill:#0f3460,stroke:#e94560,color:#eee,stroke-width:2px
    style OUTPUT fill:#1a1a2e,stroke:#e94560,color:#eee,stroke-width:2px

    style PHASE1 fill:#16213e,stroke:#53a8b6,color:#eee,stroke-width:2px
    style PHASE2 fill:#16213e,stroke:#f5b461,color:#eee,stroke-width:2px
    style PHASE3 fill:#16213e,stroke:#e94560,color:#eee,stroke-width:2px

    style BED fill:#53a8b6,stroke:#3d8a96,color:#fff
    style COV fill:#53a8b6,stroke:#3d8a96,color:#fff
    style KIN_IN fill:#53a8b6,stroke:#3d8a96,color:#fff

    style GK fill:#53a8b6,stroke:#3d8a96,color:#fff
    style EIG fill:#f5b461,stroke:#d4943f,color:#1a1a2e
    style MEM fill:#e94560,stroke:#c73550,color:#fff
    style BATCH fill:#7b68ae,stroke:#5a4d8a,color:#fff
    style STREAM fill:#7b68ae,stroke:#5a4d8a,color:#fff
    style CEXT fill:#e94560,stroke:#c73550,color:#fff
    style OMP fill:#2ecc71,stroke:#27ae60,color:#1a1a2e
    style PYFALL fill:#95a5a6,stroke:#7f8c8d,color:#1a1a2e

    style ASSOC fill:#2ecc71,stroke:#27ae60,color:#1a1a2e
    style LOG fill:#2ecc71,stroke:#27ae60,color:#1a1a2e
```

## Input Data Format

JAMMA reads PLINK binary format (`.bed`, `.bim`, `.fam` files), passed as the
prefix with `-bfile`:

```text
my_study.bed   # Binary genotype data
my_study.bim   # SNP information
my_study.fam   # Sample information
```

It also reads BGEN v1.2 genotype probabilities with `-bgen`. Pass exactly one
of `-bfile` and `-bgen`.

```text
imputed.bgen       # Layout 2, biallelic, unphased diploid, bit depth 1 to 16
imputed.sample     # Oxford sample file; ID_1 is the FID, ID_2 the IID
imputed.bgen.bgi   # bgenix index: bgenix -g imputed.bgen -index
```

`-sample` and `-bgi` name the other two files when they are not at these
default paths. zlib, zstd and uncompressed files decode; zstd needs the `zstd`
extra below Python 3.14 (`python -m pip install "jamma[zstd]"`).

The dosage counts the first allele of each variant: 2·P(11) + P(12). That
allele is `allele1` in `.assoc.txt`, and `af` is its mean dosage over the
analysed samples divided by 2. Chromosome X is treated as autosomal.

BGEN input has these limits:

- `-info` filters SNPs on imputation INFO (see [SNP Filtering](#snp-filtering)).
- `-hwe` is rejected, because fractional dosages fall in no HWE genotype class.
- `--backend numpy` without `-loco` is rejected, because the batch runner holds
  hard calls in memory. BGEN input always streams, and `auto` chooses streaming.
- A BGEN file carries no phenotypes, so `-p` is required (see
  [Phenotype Selection](#phenotype-selection)).
- The `.sample` row count must match the BGEN header, and when the BGEN file
  embeds sample IDs they must equal the `.sample` `ID_2` column in order.
  The `.bgi` must index as many variants as the header declares.
- Each variant read is checked against its `.bgi` entry: chromosome, position,
  rsid, allele order and block size. A stale index stops the run with an error
  naming the variant and the first field that differs; rebuild it with
  `bgenix -g imputed.bgen -index`.

## Commands

### Kinship Matrix Computation (`-gk`)

Compute genetic relatedness matrix from genotype data:

```bash
jamma -gk 1 -bfile data/my_study -o kinship -outdir output
```

**Options:**

- `-bfile PATH` — PLINK binary file prefix; exactly one of `-bfile` and `-bgen` is required
- `-bgen PATH` — BGEN v1.2 file, with `-sample PATH` and `-bgi PATH` defaulting beside it; requires `-p`
- `-p PATH` — GEMMA phenotype file (one row per sample, `NA`/`-9` missing); without it, phenotypes come from the `.fam`
- `-info FLOAT` — Minimum INFO over the analysed samples, `-bgen` only (default: 0.0, disabled)
- `-gk MODE` — Kinship type: 1 = centered, 2 = standardized
- `-ksnps PATH` — SNP list file to restrict kinship computation (one RS ID per line)
- `-n INT` — Phenotype column in the `-p` file, or else the `.fam` file (1-based, default: 1). As in GEMMA, the matrix spans every sample, and the SNP filters are measured over the samples with this phenotype present
- `-maf FLOAT` — MAF threshold (default: 0.01)
- `-miss FLOAT` — Missing rate threshold (default: 0.05)
- `--legacy-text` — Write kinship files in GEMMA text format (`.cXX.txt`) instead of binary `.npy`
- `-o PREFIX` — Output file prefix
- `-outdir DIR` — Output directory

**Note:** Monomorphic SNPs (variance = 0) are always filtered to match GEMMA behavior.

**Note:** `-gk 2` (standardized kinship) cannot be used with `-loco` mode.

**Output:**

- `output/kinship.cXX.npy` (`-gk 1`) or `output/kinship.sXX.npy` (`-gk 2`) — Kinship matrix (binary NumPy format, default)
- `output/kinship.log.txt` — Run log

Binary `.npy` is the default output format (10-100x faster I/O at scale). Use
`--legacy-text` for GEMMA-compatible text format (`.cXX.txt`):

```bash
# Default: binary .npy output (fast)
jamma -gk 1 -bfile data/my_study -o kinship -outdir output

# GEMMA-compatible text output
jamma -gk 1 -bfile data/my_study -o kinship -outdir output --legacy-text
```

The reader auto-detects format, so existing `.cXX.txt` files still work as `-k` input.

**Using GEMMA-generated files with JAMMA:**

```bash
# GEMMA produced kinship.cXX.txt — pass it directly to JAMMA
jamma -lmm 1 -bfile data/my_study -k output/kinship.cXX.txt -o assoc -outdir output

# GEMMA produced eigenvalue/eigenvector files — use -d/-u
jamma -lmm 1 -bfile data/my_study \
  -d output/result.eigenD.txt -u output/result.eigenU.txt \
  -o assoc -outdir output
```

JAMMA reads GEMMA's text formats natively (space- or tab-separated). No conversion needed.

### LMM Association Testing (`-lmm`)

Run univariate linear mixed model association tests:

```bash
jamma -lmm 1 -bfile data/my_study -k output/kinship.cXX.npy -o assoc -outdir output
```

**With covariates:**

```bash
jamma -lmm 1 -bfile data/my_study -k output/kinship.cXX.npy \
  -c covariates.txt -o assoc -outdir output
```

**Options:**

- `-bfile PATH` — PLINK binary file prefix; exactly one of `-bfile` and `-bgen` is required
- `-bgen PATH` — BGEN v1.2 file, with `-sample PATH` and `-bgi PATH` defaulting beside it; requires `-p`
- `-p PATH` — GEMMA phenotype file (one row per sample, `NA`/`-9` missing); without it, phenotypes come from the `.fam`
- `-k PATH` — Kinship matrix file (required unless `-loco` or `-d`/`-u` are used)
- `-lmm MODE` — Test type: 1 = Wald (default), 2 = LRT, 3 = Score, 4 = All
- `-c PATH` — Covariate file (GEMMA format: whitespace-delimited; a constant column is the intercept, and a column of 1s is appended when none is constant)
- `-loco` — Enable leave-one-chromosome-out analysis (mutually exclusive with `-k`)
- `-d PATH` — Pre-computed eigenvalue file (`.eigenD.npy` or `.eigenD.txt`)
- `-u PATH` — Pre-computed eigenvector file (`.eigenU.npy` or `.eigenU.txt`)
- `-eigen` — Write eigendecomposition files (`.eigenD.npy`, `.eigenU.npy`; text with `--legacy-text`)
- `-n INT|"INT INT ..."` — Phenotype column(s) in the `-p` file, or else the `.fam` file (1-based, default: 1). Multiple columns can be space- or comma-separated (e.g., `-n "1 2 3"` or `-n "1,2,3"`)
- `-snps PATH` — SNP list file to restrict association testing (one RS ID per line)
- `-ksnps PATH` — SNP list file to restrict kinship computation (one RS ID per line)
- `-hwe FLOAT` — HWE p-value threshold; exclude SNPs below this value (default: 0.0, disabled; not with `-loco` or `-bgen`)
- `-info FLOAT` — Minimum INFO over the analysed samples, `-bgen` only (default: 0.0, disabled)
- `-r2 FLOAT` — Leave out SNPs that the covariates explain beyond this share (default: 0.9999; 1 turns the filter off). See [SNP Filtering](#snp-filtering)
- `-lmin FLOAT` — Minimum lambda for optimization (default: 1e-5)
- `-lmax FLOAT` — Maximum lambda for optimization (default: 1e5)
- `-widv PATH` — Individual residual weights for kinship and observation scaling (one weight per line)
- `-cat INT [INT ...]` — Covariate column indices to one-hot encode as categorical (1-based)
- `-maf FLOAT` — MAF threshold (default: 0.01)
- `-miss FLOAT` — Missing rate threshold (default: 0.05)
- `--mem-budget GB` — Memory in GB that the run is planned to fit, for the whole process (default: none; the preflight checks against available RAM). See [Pre-flight checks](#pre-flight-checks)
- `--no-check-memory` — Disable pre-flight memory checks
- `--legacy-text` — Write kinship and eigen files in GEMMA text format instead of binary `.npy`
- `--backend auto|numpy|numpy-streaming` — Force compute backend (default: auto)
- `-v` / `--verbose` — Verbose output
- `--version` — Show version and exit

**Note:** Monomorphic SNPs (variance = 0) are always filtered to match GEMMA behavior.

**Output:**

- `output/assoc.assoc.txt` — Association results
- `output/assoc.log.txt` — Run log

## Output Format

### Association Results (`.assoc.txt`)

Tab-separated file. The first 7 columns are always present; stat columns depend on `-lmm` mode:

**Common columns (all modes):**

| Column | Description |
| ------ | ----------- |
| `chr` | Chromosome |
| `rs` | SNP identifier |
| `ps` | Position |
| `n_miss` | Number of missing genotypes |
| `allele1` | Effect allele |
| `allele0` | Reference allele |
| `af` | Allele frequency |

**Mode-specific stat columns:**

| Column | `-lmm 1` (Wald) | `-lmm 2` (LRT) | `-lmm 3` (Score) | `-lmm 4` (All) |
| ------ | :-: | :-: | :-: | :-: |
| `beta` | yes | — | yes | yes |
| `se` | yes | — | yes | yes |
| `logl_H1` | yes | yes | — | yes |
| `l_remle` | yes | — | — | yes |
| `l_mle` | — | yes | — | yes |
| `p_wald` | yes | — | — | yes |
| `p_lrt` | — | yes | — | yes |
| `p_score` | — | — | yes | yes |

Following GEMMA, `logl_H1` is the REML likelihood calculated by the Wald test
in mode 1 and the alternative-model MLE likelihood calculated by the LRT in
modes 2 and 4. The reference reader accepts legacy GEMMA layouts that
omit this diagnostic column.

Use `jamma.validation.load_assoc(path)` to read JAMMA results in file order,
including every position when several variants share an rs label.
`load_gemma_assoc(path)` enforces unique IDs for reference comparisons.
Both accept `mode=` to check the input mode and `require_logl=True` to
require the likelihood in modes 1, 2 and 4.

### Kinship Matrix

**Binary format (`.cXX.npy`, default):** NumPy binary array. 10-100x faster I/O than
text at scale. Read with `numpy.load("kinship.cXX.npy")`.

**Text format (`.cXX.txt`, with `--legacy-text`):** Space-separated N×N matrix where
N is the number of samples. Compatible with GEMMA format.

**Format auto-detection:** When you pass a `.txt` path (e.g., `-k kinship.cXX.txt`),
JAMMA checks for a `.npy` sibling file with the same stem. If a `.npy` file exists
and its modification time is at least as recent as the `.txt` file, the `.npy` is
loaded instead (much faster at scale). If the `.txt` file is newer — for example,
because you regenerated it with GEMMA — JAMMA ignores the stale `.npy` and re-parses
the text file. Passing a `.npy` path directly always loads the binary file.

**Important:** If you regenerate a `.txt` file externally (e.g., with GEMMA) and an
older `.npy` sibling exists from a previous JAMMA run, the `.npy` is automatically
skipped because the `.txt` is newer. To be safe, delete stale `.npy` files when
regenerating kinship or eigen files outside JAMMA.

## LOCO Analysis

Leave-one-chromosome-out (LOCO) analysis eliminates proximal contamination by
excluding the test chromosome's SNPs from the kinship matrix. JAMMA computes
per-chromosome LOCO kinship via streaming subtraction from a full kinship matrix,
processing one chromosome at a time for memory efficiency.

```bash
# LOCO association (kinship computed internally per chromosome)
jamma -lmm 1 -bfile data/my_study -loco -o loco_results -outdir output
```

Use `-snps` (`snps_file` in Python) to limit association tests. For example,
if the list contains one SNP on chromosome 5, JAMMA builds just one LOCO
matrix. It excludes **all** eligible SNPs on chromosome 5 and keeps those
on every other chromosome. Use `-ksnps` to restrict the kinship panel
independently. Saving kinship matrices or explicitly rebuilding the cache
with `-eigen` still produces a complete set for every chromosome.

To reuse work across scans, keep the same output prefix and cache directory.
For example, run the following command with different SNP lists.

```bash
jamma -lmm 1 -bfile data/my_study -loco -snps panel.txt \
    --cache-eigen --eigen-dir cache -o study -outdir output
```

In Python, pass `loco=True, cache_eigen=True, eigen_dir="cache"` to
`jamma.gwas`. Each missing chromosome gets its own saved eigenpair. Adding
another SNP from a cached chromosome can reuse the pair. Adding a chromosome
requires a genome-wide kinship pass and a solve for the new chromosome.
When all requested pairs are cached, JAMMA reads statistics only for the
selected variants, then reads dosages for those passing the filters.
If you also request kinship matrices, JAMMA collects statistics during
the genome-wide kinship pass and still skips the cached solves.

By default, LOCO runs without a cache. Use `--eigen-dir` alone for
read-only reuse. To run a fresh calculation with the directory still
configured, pass `--no-cache-eigen` (`cache_eigen=False` in Python).
This leaves existing pairs untouched. The separate `-eigen` command
always rebuilds the complete set.

With `--cache-eigen` or `-eigen`, omitting the directory uses the output
directory. At 100,000 analysed samples, allow **80 GB per chromosome**
for binary eigenvectors, plus space for any older generations.
JAMMA checks available space before computing missing pairs. If space
is short, choose a larger filesystem with `--eigen-dir` or reuse existing
pairs without `--cache-eigen` to compute misses without saving them.
See [cache validation and file names](CONFIGURATION.md#eigen-files).

If you call the lower-level Python API, pass zero-based column positions in
`LocoConfig.snps_indices` and `LocoConfig.ksnps_indices`. To select columns
from a Boolean mask, first convert it with `np.flatnonzero(mask)`. Keep
association positions in strictly increasing order. Kinship uses the set
of positions, so duplicates and input order have no effect.

Older cache entries for kinship panels `[0]`, `[1]` and `[0, 1]` can also
describe Boolean masks. JAMMA recomputes those panels when it encounters
an old entry. Other valid integer panels retain their existing cache keys.

**Key constraints:**

- `-loco` is mutually exclusive with `-k` (kinship is computed internally)
- `-loco` is mutually exclusive with `-gk 2` (standardized kinship not supported in LOCO mode)
- `-loco` does not support multi-phenotype (`-n "1 2 3"`). Run each phenotype separately when using `-loco`
- `-hwe` is not supported with `-loco` (HWE filtering requires a single-pass architecture)

## Eigendecomposition Reuse

For multi-phenotype workflows, eigendecomposition (O(n^3)) dominates runtime.

**Automatic reuse (recommended):** Pass multiple phenotype columns with `-n`. JAMMA
computes eigendecomposition once and reuses it across all phenotypes:

```bash
# All three phenotypes in one invocation — eigendecomp computed once
jamma -lmm 1 -bfile data/my_study -k kinship.cXX.npy \
  -n "1 2 3" -o results -outdir output
```

**Manual reuse:** Save eigendecomposition files and reload them in subsequent runs:

```bash
# First phenotype: compute kinship + eigen, save both
jamma -lmm 1 -bfile data/my_study -k kinship.cXX.npy \
  -eigen -n 1 -o pheno1 -outdir output

# Second phenotype: reuse eigendecomposition (skips kinship + eigen entirely)
jamma -lmm 1 -bfile data/my_study \
  -d output/pheno1.eigenD.npy -u output/pheno1.eigenU.npy \
  -n 2 -o pheno2 -outdir output
```

**Output files when `-eigen` is used:**

- `output/pheno1.eigenD.npy` — Eigenvalues (binary NumPy format)
- `output/pheno1.eigenU.npy` — Eigenvectors (binary NumPy format)

Use `--legacy-text` to write GEMMA-compatible text files (`.eigenD.txt`, `.eigenU.txt`)
instead. When `--legacy-text` is used with `-eigen`, JAMMA also writes `.npy` sidecar
files alongside the text files for faster subsequent reads.

The reader auto-detects format using the same sibling rule as kinship: passing a `.txt`
path checks for a newer `.npy` sibling first. See [Kinship Matrix](#kinship-matrix) for
details on the auto-detection logic.

**Note:** `--legacy-text` only affects kinship and eigen file writes. It has no effect
on association output (`.assoc.txt` is always text format).

## SNP Filtering

Restrict which SNPs are used for kinship computation and/or association testing:

```bash
# Restrict association to specific SNPs
jamma -lmm 1 -bfile data/my_study -k kinship.cXX.npy \
  -snps snp_list.txt -o filtered -outdir output

# Restrict kinship computation to specific SNPs
jamma -gk 1 -bfile data/my_study -ksnps kinship_snps.txt \
  -o kinship -outdir output

# HWE quality control
jamma -lmm 1 -bfile data/my_study -k kinship.cXX.npy \
  -hwe 0.001 -o qc -outdir output
```

**SNP list file format:** One SNP RS ID per line (first whitespace-delimited token used).

**HWE filtering:** JAMMA uses a chi-squared goodness-of-fit test (df=1) via pure NumPy.
SNPs with p-value below the threshold are excluded from association testing.
HWE filtering works on the batch and streaming backends. It is rejected with
`-loco`, and with `-bgen`, whose fractional dosages fall in no genotype class.
See [GEMMA_DIVERGENCES.md](GEMMA_DIVERGENCES.md) for differences from GEMMA's
Wigginton exact test.

**INFO filtering (BGEN only):** `-info 0.8` keeps SNPs whose imputation INFO is
at least 0.8, for kinship and association SNPs alike. INFO is GCTA's `--info`
(the IMPUTE2 information measure), recomputed from the stored probabilities
over the analysed samples, so it changes when phenotype or covariate
missingness changes the sample set. `-info` with `-bfile` is rejected: hard
calls always have INFO 1.

**Covariate r2 filtering:** a SNP that the covariates explain, such as one also
given as a covariate, has no variance left to test. With a covariate beside the
intercept, JAMMA leaves out association SNPs whose r2 with the covariates is
above 0.9999, as GEMMA does. The log reports how many. `-r2` sets another level,
and `-r2 1` keeps every SNP. Levels far below the default also leave out common
SNPs, because the intercept explains part of each SNP. See
[GEMMA_DIVERGENCES.md](GEMMA_DIVERGENCES.md#15-covariate-r2-filter--r2).

```bash
jamma -lmm 1 -bgen data/imputed.bgen -p pheno.txt -loco -maf 0.01 -info 0.8
```

## Phenotype Selection

Phenotypes come from a GEMMA `-p` file, or without one from the `.fam`. A `-p`
file is whitespace-separated with no header and one row per sample, in the
genotype file's sample order (`.fam` or `.sample`); rows are matched by
position, not by ID. `NA` and `-9` mark a missing value. A row count that
differs from the genotype sample count is an error. BGEN input requires `-p`.

```bash
jamma -lmm 1 -bfile data/my_study -p pheno.txt -n 2 -k kinship.cXX.npy
```

For .fam files with multiple phenotype columns, select which to use:

```bash
# Single phenotype (default)
jamma -lmm 1 -bfile data/my_study -k kinship.cXX.npy -n 1

# Multiple phenotypes (space-separated)
jamma -lmm 1 -bfile data/my_study -k kinship.cXX.npy -n "1 2 3"

# Multiple phenotypes (comma-separated)
jamma -lmm 1 -bfile data/my_study -k kinship.cXX.npy -n "1,2,3"
```

The `-n` flag uses 1-based indexing matching GEMMA: `-n 1` selects column 1 of
a `-p` file, or column 6 of the `.fam` (the standard phenotype); `-n 2`
selects the next column, and so on.

**Multi-phenotype mode** computes eigendecomposition once and reuses it across all
phenotypes. Each phenotype produces a separate output file with `.phenoN.` suffix
(e.g., `result.pheno1.assoc.txt`, `result.pheno2.assoc.txt`). Single-phenotype runs
produce output without the suffix (e.g., `result.assoc.txt`).

JAMMA stages all requested phenotype results together, even when it processes
them in smaller groups. LOCO stages saved kinship matrices as a separate
family. A failure during computation leaves the previous family in place.
An interrupt or memory error can leave completed association rows in
`.partial`. A header alone never replaces an earlier partial file.
If closing the interrupted file or trimming an incomplete batch fails,
JAMMA reports the temporary path and leaves any earlier partial file intact.
Check the last row of that temporary file before using it.

Allow room for the new files alongside the previous set. Before building
LOCO matrices, JAMMA warns if free space falls below the estimated size of
the kinship family. Budget separately for eigen files, association results
and temporary work space. The warning does not reserve space or stop the run.

Each replacement is atomic. On filesystems without hard links, JAMMA moves
the old file aside first, so its name can briefly disappear. If an error or
interrupt stops the sequence, JAMMA attempts to restore the previous files
and remove new ones. If rollback fails, check the error and warnings for the
affected paths and any backups that need manual recovery. An interrupt
during backup cleanup leaves the completed new family in place. If a
backup or destination has changed identity, recovery leaves the unexpected
file in place and warns you.

A crash or a concurrent reader can see a mixture of generations. With
`--cache-eigen`, LOCO publishes each new chromosome pair as it finishes,
before publishing the saved kinship family. With `-eigen`, LOCO publishes
the full cache manifest after saved kinship. The association file comes
last. A later failure leaves earlier publications in place. Wait for
success before reading results and use separate prefixes for concurrent runs.

After a killed run, inspect hidden files containing `.tmp.` beside the
outputs. A later run staging the same family warns about matching files it
can inspect. JAMMA leaves these files alone. Check for an active writer and
preserve any earlier results before removing them. For long output names,
the hidden names can contain a digest of the original filename.

Samples with missing values (NA/-9) in any selected phenotype column are excluded from
the analysis. The sample mask is the intersection across all phenotype columns,
ensuring consistent results.

**Early sample filtering:** When samples are excluded due to missing phenotype or
covariate data, JAMMA filters them before kinship computation (not after). The kinship
matrix is accumulated at (n_valid x n_valid) size directly, avoiding a full
(n_samples x n_samples) allocation. This reduces peak memory proportionally to the
number of excluded samples.

**Note:** LOCO mode (`-loco`) does not support multi-phenotype. Run each phenotype
separately when using `-loco`.

## Python API

### One-call GWAS (recommended)

The simplest way to run a complete GWAS from Python:

```python
from jamma import gwas

# With pre-computed kinship
result = gwas("data/my_study", kinship_file="data/kinship.cXX.txt")
print(f"Tested {result.n_snps_tested} SNPs in {result.timing.total_s:.1f}s")

# Compute kinship from scratch, save it for reuse
result = gwas("data/my_study", save_kinship=True, output_dir="output")

# With covariates
result = gwas(
    "data/my_study",
    kinship_file="k.txt",
    covariate_file="covars.txt",
    lmm_mode=2,  # LRT test
)

# LOCO analysis (leave-one-chromosome-out)
result = gwas("data/my_study", loco=True)

# Several phenotypes against one eigendecomposition (the CLI's -n "1 2 3")
result = gwas("data/my_study", phenotype_columns=[1, 2, 3])

# Or reuse a written eigendecomposition across separate calls
result = gwas("data/my_study", write_eigen=True, phenotype_columns=[1])
result = gwas(
    "data/my_study",
    eigenvalue_file="output/result.eigenD.npy",
    eigenvector_file="output/result.eigenU.npy",
    phenotype_columns=[2],
)

# SNP filtering and HWE QC
result = gwas(
    "data/my_study",
    kinship_file="k.txt",
    snps_file="snps.txt",
    hwe=0.001,
)

# BGEN probabilities with a -p phenotype file and an INFO filter
# (sample= and bgi= default to imputed.sample and imputed.bgen.bgi)
result = gwas(
    bgen="data/imputed.bgen",
    phenotype_file="pheno.txt",
    info=0.8,
    loco=True,
)
```

`gwas()` handles the full pipeline: load data, compute or load kinship,
eigendecompose, run LMM association, and write results. Returns the same
`PipelineResult` as `PipelineRunner.run()`: association paths, sample and SNP
counts, and a timing breakdown. Every keyword is one `PipelineConfig` field. For a single phenotype, access `result.pve_estimate` for the PVE
(proportion of variance explained) estimate and `result.pve_se` for the
standard error of PVE computed via the delta method from the REML second
derivative at the null model optimum.

For multiple phenotypes, `result.phenotype_results` retains each column's output
path, tested count, PVE, PVE standard error, and timing. The top-level PVE fields
are `None`; the top-level timing sums the work across phenotypes. Genotype
filtering and covariate preparation are shared across the common sample mask.
Each group of phenotypes shares genotype chunk rotations.

### Low-level API

For more control, use the component functions directly:

#### Kinship Computation

```python
from pathlib import Path

from jamma.genotype.dataset import GenotypeDataset
from jamma.kinship import compute_kinship_streaming

# Compute kinship directly from the PLINK binary files (no full load into RAM)
K = compute_kinship_streaming(GenotypeDataset.open_plink(Path("data/my_study")))
```

#### LMM Association

```python
from jamma.lmm import run_lmm_association_numpy
from jamma.lmm.schema import LmmConfig

# NumPy runner (loads full genotype matrix). Pass the kinship directly; the
# runner cuts K to the analysed samples and centres it in place, then overwrites
# it with the eigendecomposition, so pass K.copy() to keep the matrix. K is left
# read-only, and a second run refuses it.
run_result = run_lmm_association_numpy(
    genotypes=data.genotypes,
    phenotypes=phenotypes,
    kinship=K,
    snp_info=snp_info,  # list of dicts with chr, rs, pos, a1, a0
    config=LmmConfig(lmm_mode=1),  # 1=Wald, 2=LRT, 3=Score, 4=All
)
results = run_result.associations  # list[AssocResult]
pve = run_result.pve  # heritability estimate
pve_se = run_result.pve_se  # SE of PVE via delta method (None if flat likelihood)
```

Passing pre-computed `eigenvalues`/`eigenvectors` instead of `kinship` is still
supported, but then the caller prepares the matrix. Remove the rows and columns
of every sample with a missing phenotype or covariate, call `center_kinship(K)`,
which centres `K` in place, and eigendecompose the result. The non-REML results
(LRT, Score, PVE) are wrong for a matrix that is not centred over the analysed
samples.

The NumPy backend supports Wald, LRT, Score, all-tests modes, and LOCO. HWE filtering (`-hwe`) works on both backends, but not with `-loco` or `-bgen`.

## Large-Scale Eigendecomposition (>46k samples)

JAMMA's LMM requires eigendecomposition of the N×N kinship matrix. The default
numpy stack uses LP64 BLAS (32-bit integers), which overflows at ~46k samples
(46k × 46k = 2.1 billion elements > int32 max).

```mermaid
flowchart TD
    subgraph DETECT["BLAS DETECTION (jlinalg)"]
        direction TB
        PROBE["Probe process BLAS symbols<br/>dlsym / numpy scan"]
        PROBE --> ILP64{"ILP64<br/>backend?"}
    end

    subgraph DISPATCH["EIGENDECOMP DISPATCH"]
        direction TB
        ILP64 -->|MKL-ILP64 / Accelerate-ILP64| VENDOR["Vendor LAPACK<br/>(DSYEVD / DSYEVR)"]
        ILP64 -->|LP64 only or none| NPFALL["NumPy fallback<br/>(np.linalg.eigh)"]

        VENDOR --> DSYEVD{"DSYEVD<br/>fits in RAM?"}
        DSYEVD -->|yes| FAST["DSYEVD in-place<br/>O(N²) workspace — fast"]
        DSYEVD -->|no| DSYEVR["DSYEVR<br/>O(N) workspace — slower"]
    end

    subgraph LIMITS["SAMPLE LIMITS"]
        direction LR
        L1["LP64: ~46k max<br/>(int32 overflow)"]
        L2["ILP64: 200k+<br/>(memory-bound)"]
    end

    FAST --> LIMITS
    DSYEVR --> LIMITS
    NPFALL --> LIMITS

    style DETECT fill:#1a1a2e,stroke:#f5b461,color:#eee,stroke-width:2px
    style DISPATCH fill:#0f3460,stroke:#e94560,color:#eee,stroke-width:2px
    style LIMITS fill:#1a1a2e,stroke:#53a8b6,color:#eee,stroke-width:2px

    style PROBE fill:#f5b461,stroke:#d4943f,color:#1a1a2e
    style ILP64 fill:#e94560,stroke:#c73550,color:#fff
    style VENDOR fill:#2ecc71,stroke:#27ae60,color:#1a1a2e
    style NPFALL fill:#95a5a6,stroke:#7f8c8d,color:#1a1a2e
    style DSYEVD fill:#e94560,stroke:#c73550,color:#fff
    style FAST fill:#2ecc71,stroke:#27ae60,color:#1a1a2e
    style DSYEVR fill:#f5b461,stroke:#d4943f,color:#1a1a2e

    style L1 fill:#e74c3c,stroke:#c0392b,color:#fff
    style L2 fill:#2ecc71,stroke:#27ae60,color:#1a1a2e
```

### NumPy with MKL ILP64 (Linux / Windows)

Install numpy-mkl using the commands in [Linux / Windows](#linux--windows) above. Pre-built ILP64 wheels are available for numpy 2.4.6 (Python 3.11–3.14) and 2.5.1 (Python 3.12–3.14), Linux and Windows.

> **Note:** scipy does not support ILP64 — it hardcodes `ilp64=False` in
> `get_lapack_funcs()` ([scipy#23351](https://github.com/scipy/scipy/issues/23351)).
> JAMMA does not use scipy at runtime (it is a dev-only dependency for tests).
> JAMMA uses `jlinalg.eigh` which dispatches to vendor DSYEVD/DSYEVR via the jlinalg
> C layer, correctly using ILP64 when an ILP64 BLAS backend is available.

**Verify ILP64 is active:**

```python
import numpy as np

cfg = np.show_config(mode="dicts")
blas = cfg["Build Dependencies"]["blas"]
print(f"BLAS: {blas['name']}")  # Should show: mkl
print(f"Symbol suffix: {blas.get('symbol suffix', 'none')}")  # Should show: _64
```

**Testing the ILP64 build:**

```bash
# Run JAMMA's validation suite to confirm equivalence
uv run pytest tests/test_kinship_validation.py tests/test_validation.py \
  tests/test_validation_assoc.py -v

# Quick eigendecomposition sanity check
python -c "
import numpy as np
n = 50000  # Exceeds LP64 limit
K = np.random.randn(n, 100) @ np.random.randn(100, n)
K = (K + K.T) / 2
vals, vecs = np.linalg.eigh(K)
print(f'Eigendecomposition of {n}x{n} matrix: OK')
print(f'Top eigenvalue: {vals[-1]:.2f}')
"
```

### MKL License Note

MKL is distributed under the [Intel Simplified Software License (ISSL)](https://www.intel.com/content/www/us/en/developer/articles/tool/onemkl-license-faq.html),
which permits free redistribution with no royalty fees. However, the ISSL is **not
an open source license** — it restricts reverse engineering and decompilation, and
is not GPL-compatible.

This does not affect JAMMA itself (GPL-3.0). JAMMA calls numpy APIs (BSD
licensed) and has no direct dependency on MKL. Users who install MKL-backed numpy
wheels do so as a separate, optional runtime choice. Users requiring a pure
GPL/FOSS stack can use standard numpy with OpenBLAS (the default), which works
for datasets up to ~46k samples.

### Alternative Approaches for >46k Samples

If MKL ILP64 is not available:

1. **GPU eigendecomposition**: cuSOLVER on NVIDIA GPUs uses different integer interfaces
2. **Approximate methods**: Randomized SVD or truncated eigendecomposition
3. **Sample subsetting**: Use ~40k representative samples for kinship computation

## Performance Tips

### Platform

JAMMA's current performance optimizations target **Intel x86_64 Linux** — the
typical Databricks / HPC environment for large-scale GWAS:

- **BLAS/LAPACK**: Tuned for Intel MKL (shipped via `numpy-mkl` wheels).
  OpenBLAS works but is slower and segfaults above ~50k samples.
- **C extension**: The multi-threaded `_lmm_accel` extension provides an
  8-16x speedup over pure NumPy for the LMM compute phase on mouse_hs1940. The
  margin is largest on `-lmm 4`, where the C kernel evaluates the
  log-determinant as a mantissa product, and it grows with covariate count
  because the Pab table recursion gets more expensive.
- **ARM / Apple Silicon**: Runs correctly via Accelerate BLAS. Thread control
  (`blas_threads()`) is not available on Accelerate — Apple provides no public
  API and `VECLIB_MAXIMUM_THREADS` is only read at library load time.
  `JAMMA_BLAS_THREADS` has no effect on Accelerate, only on the threads that
  prepare a kinship matrix. The C extension runs on
  several cores and needs no `libomp`, whether it comes from a wheel or from a
  source build with Apple clang. A source build with GNU GCC runs on one core.
  Start worker processes with `spawn`, the default on macOS. In a forked child,
  Accelerate can crash if the parent already used it.

### General Tips

1. **Use the C extension** for best performance — it is auto-compiled on first use and processes SNPs on several cores
2. **Streaming mode** (`numpy-streaming`) works on all platforms and supports arbitrarily large datasets with full pipeline support (LOCO, multi-phenotype)
3. **Batch processing**: JAMMA automatically batches kinship computation
4. **Memory**: For very large datasets, the streaming backend (`numpy-streaming`) is auto-selected when batch mode won't fit in memory

## Telemetry

JAMMA collects **local-only** benchmark telemetry to help you track performance
across runs. No data is ever transmitted to any server.

### What Is Collected

Each `-lmm` run appends one JSON line to `~/.jamma/benchmarks.jsonl` with these fields:

| Field | Description |
| ----- | ----------- |
| `timestamp` | ISO 8601 UTC timestamp |
| `jamma_version` | JAMMA version string |
| `n_samples` | Number of samples analyzed |
| `n_snps` | Number of SNPs tested |
| `backend` | Runner name (`numpy-batch`, `numpy-streaming`, or `numpy-loco`) |
| `n_cvt` | Number of covariates (optional) |
| `lmm_mode` | LMM test mode: 1=Wald, 2=LRT, 3=Score, 4=All (optional) |
| `loco` | Whether LOCO mode was used (optional) |
| `kinship_s` | Kinship computation time in seconds (optional) |
| `lmm_s` | LMM computation time in seconds (optional) |
| `total_s` | Total pipeline time in seconds (optional) |
| `rotation_s` | Foreground chunk preparation and wait time in seconds, including reads and imputation and excluding work overlapped with compute (optional) |

Additional optional fields may be present depending on configuration: `n_chunks`,
`eigendecomp_s`, `peak_memory_gb`, `cpu_model`, `blas_backend`, `blas_threads`,
`total_ram_gb`, `numpy_version`, `platform`. See `jamma.core.telemetry.BenchmarkRecord`
for the full schema.

No genotype data, phenotype data, or file paths are recorded.

### Where It Is Stored

Telemetry is written to `~/.jamma/benchmarks.jsonl` as newline-delimited JSON.
Each line is independently parseable. The file is append-only; JAMMA never reads
it back. You can safely delete it at any time.

### How to Opt Out

Disable telemetry with either:

1. **CLI flag** (per-run):

   ```bash
   jamma --no-telemetry -lmm 1 -bfile data/study -k kinship.cXX.txt
   ```

2. **Environment variable** (persistent):

   ```bash
   # JAMMA-specific
   export JAMMA_NO_TELEMETRY=1

   # Or use the universal convention (also disables telemetry in other CLI tools)
   export DO_NOT_TRACK=1
   ```

`JAMMA_NO_TELEMETRY` disables telemetry for any non-empty value (not `0`).
`DO_NOT_TRACK` follows the [Do Not Track convention](https://consoledonottrack.com/):
only `DO_NOT_TRACK=1` opts out; `DO_NOT_TRACK=0` explicitly opts in.

Kinship-only mode (`-gk`) does not emit telemetry regardless of these settings.

## Environment Variables

| Variable | Default | Description |
| -------- | ------- | ----------- |
| `JAMMA_BACKEND` | auto-detect | Force backend: `auto`, `numpy`, or `numpy-streaming`. Auto-detect prefers C+NumPy, then NumPy fallback. |
| `JAMMA_BLAS_THREADS` | `physical_cores` | Thread count for NumPy BLAS operations (eigendecomp, matmul), through `threadpoolctl` for MKL and OpenBLAS, not OpenMP. Accelerate on macOS ignores it. On every platform it also sets how many threads fill, mirror, form and centre a kinship matrix. |
| `VECLIB_MAXIMUM_THREADS` | *(unset)* | Apple's Accelerate thread cap. Has no effect on the eigensolver: on Accelerate, DSYEVD runs on one core at n=5000 with `VECLIB_MAXIMUM_THREADS=18` exported before Python starts, and `JAMMA_BLAS_THREADS` cannot change that either. The `Eigendecomp:` and `Association threads:` log lines mark its BLAS limit `uncontrolled`. |
| `JAMMA_LOCO_WORKERS` | `1` | How many chromosomes `-loco` eigendecomposes at once. One worker solves in the kinship stream's own buffer, or in a copy when the run saves the kinship and drops samples. With two or more, each worker holds its own copy of one K_loco (`n^2 x 8` bytes over the analysed samples) plus the eigen driver's workspace, on top of the kinship stream's retained set. A memory gate clamps the count to what fits, also capped by the chromosome count and the physical cores, and logs the result as `LOCO workers: 4 (requested 6; 19 chromosomes; 18 cores; memory allows 4)`. Solves overlap association under one BLAS scope that the consumer thread owns, so the phases never race over the process-wide limit. Results agree with sequential execution to floating-point rounding. |
| `JAMMA_NO_TELEMETRY` | *(unset)* | Set to any non-empty value (not `0`) to disable benchmark telemetry. See [Telemetry](#telemetry). |
| `DO_NOT_TRACK` | *(unset)* | Universal telemetry opt-out convention. Set to `1` to disable JAMMA telemetry. See [Telemetry](#telemetry). |

```bash
# Example: 4 BLAS threads, 2 LOCO workers
export JAMMA_BLAS_THREADS=4
export JAMMA_LOCO_WORKERS=2
jamma -lmm 1 -bfile data/my_study -loco -o output
```

**Note:** `JAMMA_BLAS_THREADS` controls BLAS libraries (MKL, OpenBLAS) and the
threads that prepare a kinship matrix. It does not affect OpenMP
(`libgomp`/`libomp`) or macOS Accelerate, which provides no thread-count API. If you have C
extensions compiled with `-fopenmp`, use `OMP_NUM_THREADS` separately. The
`Pipeline:` banner identifies the selected backend. Counts are logged after
planning: for example, `Association threads: rotation=6 | C-ext=12` for a
pipelined 18-core run with controllable BLAS, or
`Association threads: rotation=uncontrolled (Accelerate) | C-ext=12` on
Accelerate. `LOCO workers:` reports the selected count after memory and
chromosome caps. Cached LOCO eigenpairs report zero eigen workers. The eigen phase logs its own BLAS limit.

`JAMMA_LOCO_WORKERS` matters most on macOS: Accelerate runs each DSYEVD on one
core whatever the thread setting, so a sequential `-loco` run leaves the other
cores idle during eigendecomposition. On an 18-core M5 Pro, concurrent
eigendecompositions reached 3.4x the sequential throughput at 6 workers and no
more beyond that, since the solves saturate the 6 performance cores. On Linux
with MKL or OpenBLAS each solve already uses every core, so pair the two
settings to avoid oversubscription: `JAMMA_LOCO_WORKERS=W` with
`JAMMA_BLAS_THREADS=cores/W` using the integer result of that division.
LOCO applies this BLAS limit once around the whole eigen stream; association's
own rotation budget nests inside it and solves still in flight inherit that
budget until it closes.

## Validation

JAMMA results match GEMMA within validated tolerances:

- Kinship matrices: < 1e-8 relative difference
- P-values (Wald/Score): < 1e-4 relative difference
- P-values (LRT): < 5e-3 relative difference (MLE subtraction amplification)
- Beta coefficients: < 1e-2 relative difference (lambda propagation)
- Log-likelihood (REML): < 1e-6 relative difference
- Log-likelihood (MLE/logl_H1): < 1e-6 relative difference
- Significance calls: 100% agreement at all thresholds
- Effect directions and SNP rankings: identical

### Optimizer Divergence on Weak-Signal SNPs

GEMMA uses Brent's method for lambda optimization; JAMMA uses grid search followed by
golden section refinement. Both converge to within 1e-5 of the true optimum for
strong-signal SNPs. However, weak-signal SNPs — where the optimization landscape is
flat and lambda converges near the lower bound (1e-5) — can produce slightly different
optima between the two methods. On mouse_hs1940 the MLE lambda (`l_mle`) differs
by up to ~8.4e-6 relative, with the C accelerator and with the NumPy-only backend. The quantities that drive scientific conclusions (p-values,
effect directions, significance rankings) are unaffected.

See [GEMMA_EQUIVALENCE.md](GEMMA_EQUIVALENCE.md) for empirical validation and formal error
propagation analysis.

## Memory Safety

JAMMA includes pre-flight memory checks that fail fast before OOM instead of crashing silently.

```mermaid
flowchart TD
    subgraph PREFLIGHT["PRE-FLIGHT CHECK"]
        direction TB
        EST["Estimate peak memory<br/>(eigendecomp dominates)"]
        BLAS["Detect BLAS backend<br/>+ ILP64 status"]
        EST --> GATE{"Peak + 10%<br/>≤ available?"}
        BLAS --> GATE
    end

    subgraph EIGEN_MEM["EIGENDECOMP MEMORY"]
        direction TB
        KM["K matrix<br/>8N² bytes"]
        UM["U matrix<br/>8N² bytes"]
        WK["DSYEVD workspace<br/>~8N² bytes"]
    end

    subgraph RUNTIME["RUNTIME CONTROLS"]
        direction TB
        INPLACE["In-place DSYEVD<br/>(saves 1× N²)"]
        FALLBACK["DSYEVR fallback<br/>(O(N) workspace)"]
        CHUNK["Streaming chunks<br/>O(N × chunk_size)"]
        FLUSH["Per-chunk disk flush<br/>(no list accumulation)"]
    end

    GATE -->|sufficient| EIGEN_MEM
    GATE -->|insufficient| FAIL["MemoryError<br/>(fail fast with suggestions)"]
    EIGEN_MEM --> RUNTIME

    style PREFLIGHT fill:#1a1a2e,stroke:#f5b461,color:#eee,stroke-width:2px
    style EIGEN_MEM fill:#0f3460,stroke:#e94560,color:#eee,stroke-width:2px
    style RUNTIME fill:#16213e,stroke:#2ecc71,color:#eee,stroke-width:2px

    style EST fill:#f5b461,stroke:#d4943f,color:#1a1a2e
    style BLAS fill:#f5b461,stroke:#d4943f,color:#1a1a2e
    style GATE fill:#e94560,stroke:#c73550,color:#fff
    style FAIL fill:#e74c3c,stroke:#c0392b,color:#fff

    style KM fill:#e94560,stroke:#c73550,color:#fff
    style UM fill:#e94560,stroke:#c73550,color:#fff
    style WK fill:#e94560,stroke:#c73550,color:#fff

    style INPLACE fill:#2ecc71,stroke:#27ae60,color:#1a1a2e
    style FALLBACK fill:#2ecc71,stroke:#27ae60,color:#1a1a2e
    style CHUNK fill:#2ecc71,stroke:#27ae60,color:#1a1a2e
    style FLUSH fill:#2ecc71,stroke:#27ae60,color:#1a1a2e
```

### Pre-flight Checks

By default, JAMMA estimates memory requirements before large allocations:

```bash
# Check memory estimate without running
jamma -lmm 1 -bfile data/large_study -k kinship.cXX.txt --mem-budget 64
```

If the estimate exceeds available memory, you'll get a clear error:

```text
Error: Estimated memory (128.50GB, +10.00GB margin, +0.07GB already held by this process) for numpy-streaming exceeds budget (64.0GB). Use --mem-budget 138.58 or more, or --no-check-memory to override.
```

A budget must cover three figures: the estimate, a safety margin of 10% of the
estimate (at most 10 GB), and what the process already held when the run started.
The third figure includes what the BLAS library loads on its first use. The CLI
holds about 0.07 GB (macOS) to 0.12 GB (Linux with MKL, 2026-12-23). In a Python
session, data
that is already loaded at the first call to `gwas()` or `run_lmm_loco()` counts too.
Later calls count the lowest figure read so far, because the system still counts
memory that an earlier run freed. Data loaded after the first call is not counted.
Neither are the SNP names, positions and alleles. For a PLINK dataset, each SNP takes
24 bytes for every character in the longest field of the `.bim`. That is 0.2 GB per
million SNPs if no field has more than eight characters, and 10 GB per million if one
allele has 400 bases. Reading the file takes up to twice as much.

The error names a budget that is enough for the step it refused. `-gk -eigen` checks
the eigendecomposition, then the kinship, before it computes either, so it can name
one budget for each. A budget above the named one can be faster: it allows wider
genotype chunks and more chromosomes per LOCO pass.

The system allocator and MKL can keep memory in the process after a run frees it, and
the budget does not count that, so a small run can go over it. On Linux with MKL, a
2,000-sample LOCO run used 0.32 GB on a 0.25 GB budget, and a 4,000-sample one used
0.578 GB on 0.57 GB (2026-12-23). On macOS, 2,000 samples used 0.37 GB on 0.36 GB
with LOCO, and 0.35 GB on 0.30 GB in a standard run that saved its kinship
(2026-12-24). To hold the process itself to the budget, turn that off in the
environment:

| System | Setting |
| --- | --- |
| macOS | `MallocLargeCache=0` |
| Linux | `MALLOC_MMAP_THRESHOLD_=131072` |
| MKL | `MKL_DISABLE_FAST_MM=1` |

### Controlling Memory Behavior

```bash
# Set explicit memory budget (GB)
jamma -lmm 1 ... --mem-budget 140

# Disable checks (use at your own risk)
jamma -lmm 1 ... --no-check-memory
```

### Programmatic Memory Estimation

```python
from jamma.core.memory import available_ram_gb, fits
from jamma.genotype.dataset import GenotypeEncoding
from jamma.lmm.association_plan import plan_association

# The quote the pipeline preflight gates on. plan_association reads the
# machine once to size its chunks; price() itself is pure.
plan = plan_association(
    200_000,
    95_000,
    backend="numpy-streaming",
    genotype_encoding=GenotypeEncoding.HARD_CALLS,
)
quote = plan.price(eigen=None)  # pass an EigenDriverPlan to price the decomposition
print(f"Association phase: {quote.association_gb:.1f}GB")
print(f"Available: {available_ram_gb():.1f}GB")
print(f"Sufficient: {fits(quote.total_peak_gb, available_ram_gb())}")
```

## Troubleshooting

### Memory errors on large datasets

JAMMA runs a pre-flight memory check before kinship and eigendecomposition. The
check estimates peak memory (dominated by eigendecomposition: K + U + workspace)
and applies a 10% safety margin, capped at 10 GB. When vendor DSYEVR
is available (via jlinalg BLAS dispatch), JAMMA automatically falls back from DSYEVD
(faster, O(N^2) workspace) to DSYEVR (slower, O(N) workspace) when DSYEVD won't
fit — this can increase the maximum sample count by ~40% for a given machine size.
Without vendor LAPACK, NumPy's eigensolver holds five kinship-sized matrices, about
85 GB at 46,000 samples, where in-place DSYEVD holds three.

**Approximate sample limits by machine size:**

| Machine RAM | ~Available | Max samples |
|-------------|------------|-------------|
| 512GB       | 490GB      | ~142k       |
| 256GB       | 240GB      | ~100k       |
| 128GB       | 120GB      | ~70k        |
| 64GB        | 58GB       | ~49k        |
| 32GB        | 28GB       | ~34k        |
| 16GB        | 14GB       | ~24k        |

These limits assume the streaming pipeline (CLI default). Actual limits depend on
available memory at runtime — other processes reduce headroom.

**In-place imputation:** JAMMA imputes missing genotypes in-place (no extra copy),
so imputation does not add a full genotype matrix to peak memory.

**If the pre-flight check rejects your run:**

1. **Free memory** from other processes or previous runs
2. **Use `--no-check-memory`** to bypass the check (at your own risk):

   ```bash
   jamma -gk 1 --no-check-memory -bfile data/study
   jamma -lmm 1 --no-check-memory -bfile data/study -k kinship.txt
   ```

### Results differ from GEMMA

Small numerical differences (< 1e-5) are expected due to different optimization algorithms. Scientific conclusions (significance, rankings) should be identical. If you see larger differences, please open an issue.
