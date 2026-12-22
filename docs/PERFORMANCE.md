# Performance Summary

## Standard Wald scan at 100,000 samples, 8.2.6 against 8.3.1

The 8.3.1 release tested all 100,000 SNPs on **100,000 samples × 100,000
variants** in **4,351.35 s**, **21.9% less wall time** than the 8.2.6 scan
of 5,573.65 s. Kinship accounted for 828 s of the 1,222 s saved. Peak RSS
stayed at 241 GB, and the association file matched the second 8.2.6 scan
byte for byte.

| Stage | 8.2.6, 10 Dec | 8.2.6, 11 Dec | 8.3.1, 12 Dec |
|---|---:|---:|---:|
| Kinship (s) | 1,237.25 | 1,354.30 | 409.67 |
| DSYEVD (s) | 3,387.33 | 3,750.30 | 3,131.47 |
| Association (s) | 913.57 | 952.60 | 777.74 |
| Rotation, within association (s) | 564.60 | 611.40 | 548.01 |
| Wall time (s) | 5,573.65 | 6,116.67 | 4,351.35 |
| Peak RSS (GB) | 241.12 | 241.11 | 241.15 |

Each scan ran once on its own single-node Azure Databricks
`Standard_E96ds_v6` with 48 physical cores, MKL-ILP64 and 48 threads, using
the batch path with 49,997 SNPs per full chunk. The 8.2.6 scans ran
`d00fbcf5`, which adds the ty type checker, the analytic se(pve) and
dependency updates to the release. 8.3.1 ran the published wheel. All
three used seed 42, five covariates plus an intercept and a 0.2% missing
call rate. Wall time covers the `jamma.gwas` call including output. Stage
times come from the kinship and eigendecomposition log lines and the
association timer.

The two 8.2.6 scans ran identical code and differed by 9.7% in wall time,
so one scan per build cannot attribute every second to code. The kinship
drop is far outside that spread. 8.3.1 writes each kinship accumulator
before its first update, so the kernel can back it with 2 MB pages, and
mirrors each matrix once instead of after every update. DSYEVD took 7.6%
less than in the first 8.2.6 scan, which is within the spread between
nodes.

The 8.3.1 chromosome 1 LOCO scan from the same job is the archived 8.3.1
column in [Restricted LOCO at scale](#restricted-loco-at-scale). The
rotation change in the next section was measured on a 32-core
`Standard_E64ds_v6` and has not been timed on this node type.

[Run settings, input and output hashes and stage timings](benchmarks/2026-12-12-standard-100k.json)

## Standard Wald rotation at 100,000 samples and 100,000 variants

Copying consecutive genotype columns directly into a writable float64
block reduced mean read time from **69.98 s to 21.09 s**. The two scans
using the same cached eigenpair finished **14.1% and 10.0% faster** than
their paired baselines. Mean peak RSS fell by **15.0 GB**.

| Change | Reads (s) | DGEMM (s) | Compute and write (s) | Association (s) | Wall ± SD (s) | Peak RSS (GB) |
|---|---:|---:|---:|---:|---:|---:|
| A. Baseline | 69.98 | 635.42 | 427.20 | 1,182.19 | 1,196.08 ± 18.43 | 220.57 |
| B. Balanced widths | 69.77 | 625.18 | 379.49 | 1,124.04 | 1,137.82 ± 71.79 | 187.24 |
| C. Fewer copies | 21.09 | 623.08 | 342.37 | 1,037.95 | 1,051.75 ± 18.22 | 205.58 |
| D. Both | 20.73 | 623.86 | 447.20 | 1,140.65 | 1,154.12 ± 45.19 | 177.24 |

**Keep the existing widths.** A and C processed 49,997 + 49,997 + 6
variants. With five float64 Wald outputs, 50,000 variants would cost
40,002,000,000 bytes against the 40 GB automatic chunk limit. The six
remaining variants took just 1.69 s of DGEMM in each cached baseline.
B and D used 33,334 + 33,334 + 33,332. Balancing saved another 28.3 GB
over C but increased wall time by 8.0% and 11.4% in those pairs.

One Databricks `Standard_E64ds_v6` ran A, B, C, D, D, C, B, A in fresh
processes using MKL-ILP64 and all 32 physical cores for each sequential
stage. The table shows means and sample standard deviations for wall
time, with two observations per change. Each `jamma.gwas` call includes
loading the eigenpair, testing and publishing results. Setup, synthetic
input generation and external checks are excluded. The separate cold
baseline took 5,835.29 s including kinship, DSYEVD and saving the eigenpair.
Its peak was 241.02 GB. There was no cold candidate run.

The DGEMM column times the actual rotation calls. The runner's
`rotation_s` also includes reads, imputation and foreground waits.
The mean DGEMM difference between A and C was 1.9%. Compute and write
varied by more than 100 s across scans, so the 12.1% mean wall-time
gain cannot all be attributed to rotation.

The experiment overlaid changes through `646f42bd` on the 8.3.2 Linux
wheel and rebuilt the LMM accelerator. All nine association files
matched byte for byte. PVE and its standard error matched exactly.
Against the archived 8.3.1 run, one printed beta differed by 1e-13.
All 100,000 rows passed comparison.

The initial 1,410- and 5,000-sample MKL controls had faster reads but
slower scans. A second E64 compared integrated master `1446182d` and
`ece0178e` in six alternating ACCA and CAAC blocks per shape. With
automatic sizing, all six blocks favored C at 5,000 and 12,000 samples,
with median wall-time reductions of 10.52% and 9.73%. Two comparisons
were inconclusive because the changes varied in sign. At 1,410 samples
the median was +1.45% (range −12.61% to +10.13%). At 12,000 samples with
a 1,997-variant cap it was −4.78% (range −18.79% to +13.91%).

On an 18-core M5 Pro, paired CLI runs of `1446182d` and `91c28cad`
produced identical files within each operation. Median changes ranged
from −0.42% to +0.30% across batch, streaming, full GWAS and LOCO.
All six CLI timing comparisons were inconclusive across blocks.
On a separate 12,000 × 4,000 Accelerate control capped at 1,997 SNPs,
combining the layout and balancing changes was slower than A in all
four pairs. OpenBLAS and NumPy fallback keep row-major dosages because
changing the BLAS transpose convention can change output bytes.

[Individual timings, workloads, hashes and smaller paired controls](benchmarks/2026-12-13-rotation-100k.json)

## Restricted LOCO at scale

Testing chromosome 1 on **100,000 samples × 100,000 variants** took
**31 min 15 s less wall time** and **240.0 GB less peak memory** in the
optimized run. Both runs read all 100,000 variants for kinship and tested
the same 4,546 SNPs. The association files matched byte for byte. PVE and
its standard error also matched exactly.

| Measure | Archived 8.3.1 | Optimized `4be05cf6` |
|---|---:|---:|
| Wall time | 5,643.462 s | 3,768.293 s |
| Peak RSS | 561.104 GB | 321.110 GB |
| Kinship passes | 6 | 1 |
| Chromosome matrices | 22 | 1 |
| Extra BED reads after the test | 13 (81,816 columns) | 0 |
| First pass | 575.18 s | 461.29 s |
| One DSYEVD solve | 3,418.87 s | 3,189.88 s |
| Wall time outside DSYEVD | 2,224.59 s | 578.41 s |

Each run timed one `jamma.gwas` Wald scan including output on a separate
Azure Databricks `Standard_E96ds_v6` node with 48 physical cores and
MKL-ILP64. The synthetic PLINK files and covariates had identical SHA-256
hashes. The optimized run used the 8.3.2 Linux wheel with the two changed
Python modules. The submitted source differed from `4be05cf6` only in
comments. Setup and data generation were outside the timer.

Wall time fell 33.2% and peak RSS fell 42.8%. The unchanged solver also
ran 229 s faster. With one run per build and different base releases,
the total difference cannot be attributed to chromosome selection alone.
Time outside the solve fell by 27 min 26 s. The paired checks below isolate
the change against 8.3.2 on smaller inputs.

[Run settings, input and output hashes, timings and BED reads](benchmarks/2026-12-13-loco-100k.json)

## Repeated chromosome 1 scans with an eigenpair cache

On the same 100,000 × 100,000 workload, the first scan took **3,560.664 s**
including **59.950 s** to write, sync and publish one 80 GB eigenpair.
With that pair cached, a repeat averaged **58.47 s** and ran zero
eigensolves. Reading only the 4,546 selected SNPs for statistics saved
**25.15 s (30.1%)** relative to the warm control that read statistics for all SNPs.

| Scan | Wall (s) | Peak RSS (GB) | Solves | Separate statistics columns | Dosage columns |
|---|---:|---:|---:|---:|---:|
| Cold build | 3,560.664 | 321.107 | 1 | 0 | 104,546 |
| Warm, full statistics | 83.62 | 91.33 | 0 | 100,000 | 4,546 |
| Warm, panel statistics | 58.47 | 91.24 | 0 | 4,546 | 4,546 |

The cold run accumulated genome-wide kinship and statistics together,
excluded the entire chromosome and spent 2,973.753 s in DSYEVD. The warm
runs skipped kinship and read the same 4,546 association columns. Narrowing
the statistics pass cut its mean time from 27.764 s to 1.358 s.
All five association files matched the earlier uncached result byte for byte.
PVE and its standard error matched exactly.

Each scan timed one `jamma.gwas` call including output in a fresh process
on one Azure Databricks `Standard_E96ds_v6` node with DBR 16.4 and MKL
ILP64. Warm rows are means of two runs each, in full, panel, panel, full
order. The control requested all columns from the same statistics method.
The cache was on local disk with warm OS pages after an untimed checksum.
Remote storage and cold page-cache costs can differ.

The run used the 8.3.2 Linux wheel with the changed Python modules.
Compared with the submitted code, `11f582d7` extracted the kinship stream
setup, adjusted logging and handled explicit kinship output on cache hits.
The benchmark left matrix saving off. A later update from the parent
branch changed output handling, including when the writer opens. Local
comparisons on the integrated version reproduced the submitted version's
results and read counts. The earlier uncached scan used another node
and spent 216.13 s longer in the solver alone.

[Individual timings, BED reads, I/O counters and hashes](benchmarks/2026-12-13-loco-cache-100k.json)

## Paired LOCO checks, 2026-12-12

Testing chromosome 1 on a 22-chromosome PLINK dataset took **one kinship
pass instead of six**. Both revisions read all 100,000 SNPs for kinship and
4,546 SNPs for association. At `299afb80`, five later passes read another
81,816 columns in 13 requests. At `4be05cf6`, the only accumulators were
the genome-wide sum and chromosome 1's contribution. The number of symmetric
rank-k updates fell from 41 to 11. Both runs solved one eigenproblem.

The synthetic input had 1,000 samples, 100,000 SNPs and five covariates
plus an intercept. A 0.49 GB planning budget fit four chromosomes per
batch on this host. With the default budget all 22 fit in one pass.
The mouse runs used mouse_hs1940 and the default budget.

| Association tests | Budget | 8.3.2 median | New median | Paired time change |
|---|---|---:|---:|---:|
| Synthetic, chromosome 1 | 0.49 GB | 1.355 s | 0.874 s | −36.8% |
| Synthetic, chromosome 1 | Default | 1.222 s | 0.862 s | −29.0% |
| Synthetic, one SNP on chromosome 22 | 0.49 GB | 1.055 s | 0.608 s | −42.7% |
| Synthetic, all chromosomes | 0.49 GB | 7.500 s | 7.400 s | −0.3% |
| Mouse, chromosome 5 | Default | 0.531 s | 0.346 s | −33.4% |
| Mouse, all chromosomes | Default | 3.380 s | 3.596 s | +2.7% |

Each row covers 12 pairs of fresh processes on an 18-core M5 Pro with
Accelerate-ILP64 and one LOCO worker. The order alternated within each
workload. Times cover `jamma.gwas` including output. The last column is the
median percentage change within pairs. Every restricted output matched
the corresponding unrestricted rows byte for byte. PVE and its standard
error matched across revisions for each workload.

The unrestricted mouse repeat used 24 pairs. The median change was +1.3%
for the full run and +1.0% for kinship alone. All 19 matrices and five
statistics arrays matched exactly.

[Paired timings, output hashes and work counts](benchmarks/2026-12-12-restricted-loco.json)

## Aligned process benchmarks, 2026-12-13

The [README table](../README.md#performance) reports the fastest of three
fresh processes for each operation and backend at `91c28cad`. The two
benchmark scripts ran sequentially on mouse_hs1940. All 78 standard
workflows and nine LOCO runs passed output comparison. Each LOCO run
tested 10,768 SNPs exactly once. JAMMA used one LOCO worker.

These ranges in seconds include process startup, reads and writes. The
three repetitions measure run-to-run variation on this host. Use the paired
measurements above to assess the effect of changing the rotation.

| Operation | NumPy+C (s) | NumPy+C streaming (s) |
|---|---:|---:|
| Kinship, text | 0.358–0.363 | — |
| Kinship, binary | 0.347–0.353 | — |
| Wald | 0.479–0.494 | 0.500–0.509 |
| All tests | 0.539–0.543 | 0.534–0.662 |
| Full GWAS Wald | 0.521–0.528 | 0.540–0.547 |
| Wald with four covariates | 1.012–1.024 | 1.014–1.021 |
| LOCO Wald | 3.041–3.055 | — |

[Raw repetitions, environment and commands](benchmarks/2026-12-13-rotation-mouse.json).
Earlier runs at [04be9870](benchmarks/2026-12-13-loco-cache-backends.json),
[8b0b7b90](benchmarks/2026-12-13-review.json),
[4be05cf6](benchmarks/2026-12-13-aligned.json) and
[e0b4e88d](benchmarks/2026-12-12-aligned.json) used the same protocol.

## Fewer genotype reads, 2026-12-12

On mouse_hs1940, the standard streaming Wald run went from three BED reads
to two. It read 12,226 variants to compute kinship and statistics, then
10,768 for association. The in-memory backend still loads the full matrix
but also reuses the statistics. The measurements below compare release
8.3.0 (`dc295a45`) with `e0b4e88d` on an 18-core Apple M5 Pro using
Accelerate-ILP64 and one LOCO worker.

| Workload | Runs per revision | 8.3.0 median | New median | Time saved |
|---|---:|---:|---:|---:|
| Full Wald, batch | 8 | 704 ms | 555 ms | 21% |
| Full Wald, streaming | 8 | 871 ms | 715 ms | 18% |
| Streaming with supplied eigenpairs and 108 SNPs | 8 | 181 ms | 78 ms | 57% |
| LOCO Wald limited to chromosome 5 | 4 | 3,963 ms | 536 ms | 86% |
| Five-pass LOCO kinship, 10,000 SNPs per block | 6 | 944 ms | 365 ms | 61% |
| Five-pass LOCO kinship, 2,048 SNPs per block | 6 | 947 ms | 373 ms | 61% |

These are warm Python calls in separate processes per implementation. Each
block ran the implementations in sequence and then in reverse order, rotating
the starting implementation between blocks. Timings include pipeline I/O.
The 108-SNP panel used every hundredth passing SNP and excludes creating the
eigenpairs. The chromosome 5 run used genome-wide kinship and tested 598 SNPs.
Association files, PVE and its standard error matched exactly.

The final two rows time kinship alone. A four-chromosome cap forced five
passes. The BED reader received requests for 19,683 columns in total, down
from 61,130. Physical disk traffic depends on caching. All 19 matrices and
five statistics arrays matched the single-pass reference at each block width.
The results cover these PLINK workloads on this machine. A workflow that
needs HWE counts still reads statistics separately, and whole-genome LOCO
still needs every solve.

[Interleaved timings and reader counts](benchmarks/2026-12-12-genotype-passes.json)

## Aligned process benchmarks, 2026-12-01

Revision `4b0e5cb6` was measured on mouse_hs1940. All 78 fresh-process runs passed the matrix or
association comparison. Native batch Wald took 560–617 ms and all-tests mode
took 619–681 ms across three repetitions.
[Raw timings and environment](benchmarks/2026-12-01-aligned.json).

## Matrix text output, 2026-09-14

The default `%.10g`/tab writer uses C++17 conversion with ordered Python
threads. It retains `np.savetxt` for small inputs and the process writer for
custom formats or unavailable native support.

This speeds explicit text exports. The normal pipeline retains computed
kinship in memory unless `save_kinship` is requested; saved matrices default
to binary `.npy`.

Measured on the 18-core Apple M5 Pro described below, with macOS 26.6.2,
Python 3.12.13 and NumPy 2.5.1, at revision `cca9799d`. Medians of five interleaved runs, using 18 workers for both paths:

| Matrix | Process writer | Native writer | Speedup |
|--------|----------------|---------------|---------|
| Mouse, 1,940 × 1,940 | 320ms | 13.6ms | 23.5x |
| 5,000 × 5,000 | 577ms | 65.9ms | 8.8x |
| 2,000 × 100,000 | 2.35s | 499ms | 4.7x |

The complete fresh-process mouse `-gk 1 --legacy-text` command fell from
773ms to 469ms, a 39% reduction. Every timed matrix matched `np.savetxt`
byte-for-byte; CLI outputs also had identical SHA256 digests. Validation runs
outside the timer. Timings include file creation, close, and atomic replacement,
with filesystem caching enabled and no fsync. The wide case gives the process
writer enough rows to occupy every worker.

Each thread formats at most 65,536 values per block, or one whole row when
wider. At most two output buffers per worker are in flight, each reserving
32 bytes per value. Layout or dtype conversion also happens per block. The
native path needs only the atomic output temporary file; it creates no matrix
memmap or intermediate text chunks.

Both libc++ on macOS and libstdc++ on Linux passed the 603,803-value precision
corpus, including random binary64 patterns, decimal ties, notation boundaries,
NaNs, infinities, and signed zero. Installed macOS 14-targeted and manylinux
wheels passed. Linux ASan/UBSan checks and a real SIGINT also passed. Linux
correctness was tested under x86_64 emulation; these performance measurements
are macOS results, not Databricks or a full 100,000-square matrix measurement.

```bash
uv run python scripts/bench_matrix_text.py --cases mouse square wide --cli --repetitions 5 --json /tmp/text-bench.json
uv run python scripts/smoke_test_matrix_text.py
```

[Raw repetitions, hashes, and environment](benchmarks/2026-09-14-native-text.json).

## Aligned process benchmarks, 2026-09-24

The same protocol as the 2026-09-23 run below, at revision `bea53eec`, which
adds the native matrix text writer (see "Matrix text output"). Python 3.12.13,
NumPy 2.5.1, JAMMA 8.1.0, Accelerate-ILP64 with 18 threads, GEMMA 0.98.5 in
OpenBLAS and Accelerate builds. The one-minute load average stayed between 1.1
and 2.8 on 18 cores across both scripts, against 3.2 to 8.9 on 2026-09-23.
Every backend's kinship matrix and association output matched the first
backend's within the validation tolerances.

| Operation | GEMMA (OpenBLAS) | GEMMA (Accelerate) | JAMMA NumPy | JAMMA NumPy+C | JAMMA NumPy+C (stream) | C speedup | vs GEMMA (OB) | vs GEMMA (Accel) |
|-----------|-----------------|-------------------|-------------|--------------|------------------------|-----------|---------------|------------------|
| Kinship (`-gk 1`) | 981ms | 1.2s | 765ms | 407ms | — | 1.9x | 2.4x | 2.8x |
| Kinship (`-gk 1`, default `.npy`) | — | — | 464ms | 391ms | — | 1.2x | — | — |
| LMM Wald (`-lmm 1`) | 6.9s | 4.2s | 5.9s | 520ms | 547ms | 11.4x | 13.2x | 8.1x |
| LMM All (`-lmm 4`) | 12.7s | 7.5s | 11.0s | 577ms | 571ms | 19.1x | 22.3x | 13.1x |
| Full GWAS Wald (compute kinship + association) | 7.9s | 5.4s | 6.1s | 652ms | 692ms | 9.4x | 12.1x | 8.3x |
| LMM Wald+4cov (`-lmm 1 -c`) | 26.1s | 12.4s | 15.1s | 1.1s | 1.1s | 14.2x | 24.6x | 11.7x |

| Backend | LOCO Wald | vs fastest GEMMA |
|---------|-----------|------------------|
| GEMMA (OpenBLAS) | 34.4s | 1.0x |
| GEMMA (Accelerate) | 33.3s | 1.0x |
| JAMMA NumPy+C | 3.2s | 10.6x |

| Operation | GEMMA Accelerate range (s) | JAMMA C batch range (s) |
|-----------|---------------------------|-------------------------|
| Kinship | 1.157–1.202 | 0.407–0.427 |
| Wald association | 4.226–4.257 | 0.520–0.536 |
| All-tests association | 7.489–7.528 | 0.577–0.578 |
| Full GWAS Wald | 5.380–5.453 | 0.652–0.657 |
| Wald + four covariates | 12.399–12.476 | 1.059–1.142 |
| LOCO Wald | 33.281–33.423 | 3.152–3.157 |

The text kinship row fell from 749 ms to 407 ms, within 16 ms of the binary
`.npy` row (391 ms), so the text export no longer costs meaningful time. The
other JAMMA rows are within about 5% of 2026-09-23. LOCO Wald improved from
3.4 s to 3.2 s. Raw repetitions for both scripts:
[2026-09-24-aligned.json](benchmarks/2026-09-24-aligned.json).

## Aligned process benchmarks, 2026-09-23

Measured 2026-09-23 on mouse_hs1940: 1,940 samples and 12,226 SNPs,
with 1,410 samples and 10,768 SNPs retained for association. Apple M5 Pro,
18 physical cores, macOS 27.0, Python 3.14.6, NumPy 2.5.1,
JAMMA 8.1.0 with the native C extension and Accelerate-ILP64,
and GEMMA 0.98.5 in OpenBLAS and Accelerate builds. The runtime source is
revision `0677ac9e`. Other work shared the machine. The load average was
3.2 on 18 cores at the start and 8.9 at the end of the LOCO run. This is the
local development installation, not a fresh portable-wheel installation.

| Operation | GEMMA (OpenBLAS) | GEMMA (Accelerate) | JAMMA NumPy | JAMMA NumPy+C | JAMMA NumPy+C (stream) | C speedup | vs GEMMA (OB) | vs GEMMA (Accel) |
|-----------|-----------------|-------------------|-------------|--------------|------------------------|-----------|---------------|------------------|
| Kinship (`-gk 1`) | 1.0s | 1.2s | 803ms | 749ms | — | 1.1x | 1.4x | 1.6x |
| Kinship (`-gk 1`, default `.npy`) | — | — | 496ms | 440ms | — | 1.1x | — | — |
| LMM Wald (`-lmm 1`) | 7.2s | 4.2s | 6.1s | 531ms | 579ms | 11.6x | 13.6x | 7.9x |
| LMM All (`-lmm 4`) | 13.4s | 7.5s | 8.4s | 567ms | 592ms | 14.7x | 23.7x | 13.2x |
| Full GWAS Wald (compute kinship + association) | 8.3s | 5.4s | 6.3s | 679ms | 713ms | 9.3x | 12.2x | 7.9x |
| LMM Wald+4cov (`-lmm 1 -c`) | 27.2s | 12.1s | 17.0s | 1.1s | 1.1s | 15.5x | 24.8x | 11.1x |

Best of three fresh-process runs per operation and backend, run sequentially
with backend order rotated between repetitions. This measures a warm filesystem
cache, not cold-storage performance. It includes process startup, imports,
input loading, computation and final output writing. There is no untimed JAMMA
warmup or preloaded genotype/kinship array. Ratios use unrounded times and the
faster of the JAMMA C batch and streaming backends for each operation.
The C speedup column includes startup and dispatch differences. Standalone
kinship does not use the LMM accelerator.

The required work determines which I/O belongs in each row:

- **Kinship:** both read PLINK and write the same text matrix format. JAMMA uses
  `--legacy-text` because a saved matrix is the requested result. A second
  JAMMA-only row times the shipped default, which writes the binary `.npy`
  matrix instead. GEMMA has no binary output, so that row has no counterpart
  and its GEMMA cells stay blank.
- **Association:** both read the same precomputed text kinship, PLINK and optional
  covariate files, then write association results. Kinship computation is excluded
  for both; eigendecomposition is included for both.
- **Full GWAS:** both start from PLINK and finish with association results. GEMMA
  runs `-gk 1` followed by `-lmm 1 -k`; JAMMA calls `gwas()` in a fresh Python
  process and retains kinship in memory. Avoiding intermediate kinship I/O and
  filtering samples early are workflow benefits included in the timing.
- **LOCO:** GEMMA computes each chromosome's kinship with an explicit SNP list
  excluding that chromosome, then associates only that chromosome's SNPs. JAMMA
  computes LOCO internally in one process. Both test each retained SNP once.
  GEMMA's required intermediate matrix writes and reads remain timed. Preparing
  the chromosome SNP lists is outside the timer, as is temporary-directory setup.

GEMMA 0.98.5's PLINK `CalcKin` path does not pass the `-loco`/`-ksnps`
selection to `PlinkKin`, so the benchmark uses `-snps` with an explicit
complement list for kinship. See [GEMMA's implementation](https://github.com/genetics-statistics/GEMMA/blob/v0.98.5/src/param.cpp).

| Backend | LOCO Wald | vs fastest GEMMA |
|---------|-----------|------------------|
| GEMMA (OpenBLAS) | 37.5s | 0.9x |
| GEMMA (Accelerate) | 34.2s | 1.0x |
| JAMMA NumPy+C | 3.4s | 10.1x |

The scripts reject missing/duplicate SNPs, mismatched tested SNP sets or alleles,
and effect/standard-error/p-value differences outside the existing numerical
validation tolerances. Saved kinship matrices are also compared. Validation is
outside the timing window. A failed command or comparison produces no summary
table or JSON report.

### LOCO with covariates

The LOCO row has no covariates. A chromosome-1 check with four covariates
(950 SNPs) agrees between the tools to within 3.8e-6 standard errors on every
beta, but `rs13475789` fails the 1% relative beta tolerance: GEMMA reports
`4.366448e-6`, JAMMA `4.444851e-6`, a difference of `7.8e-8` on a beta that is
1e-4 of its standard error (`0.035`, p = 0.9999). A relative tolerance is not
meaningful at zero, so `bench_loco.py --covariates` produces no table until the
beta check gains a standard-error-scaled floor.

### Reproduce

```bash
uv run python scripts/bench_all_backends.py --runs 3 --json /tmp/jamma-backends.json
uv run python scripts/bench_loco.py --runs 3 --json /tmp/jamma-loco.json
```

Run sequentially on an otherwise idle machine. Both scripts require the C
extension and auto-detect GEMMA at `~/.local/bin/gemma` and
`~/.local/bin/gemma-accelerate`. `--json` records each repetition and its exact
commands. Temporary output paths in those commands are removed after validation;
the scripts recreate equivalent directories on each invocation.

[Raw repetitions and input/build hashes](benchmarks/2026-09-23-aligned.json)
record all 87 measurements. The superseded runs are in
[2026-09-14-aligned.json](benchmarks/2026-09-14-aligned.json) and
[2026-09-09-aligned.json](benchmarks/2026-09-09-aligned.json). The checked-in report retains timings
and provenance; `--json` additionally saves the exact commands with local paths.

### Observed variation

Minimum-to-maximum ranges across the three repetitions, not confidence
intervals. The ratios above compare minima. The widest JAMMA range, for
kinship, is 17% of its minimum. The GEMMA (OpenBLAS) LOCO range, which the
table omits, is 21%.

| Operation | GEMMA Accelerate range (s) | JAMMA C batch range (s) |
|-----------|---------------------------|-------------------------|
| Kinship | 1.175–1.195 | 0.749–0.875 |
| Wald association | 4.177–4.250 | 0.531–0.571 |
| All-tests association | 7.499–7.629 | 0.567–0.574 |
| Full GWAS Wald | 5.380–5.455 | 0.679–0.697 |
| Wald + four covariates | 12.136–12.742 | 1.096–1.137 |
| LOCO Wald | 34.204–35.301 | 3.380–3.558 |

The earlier small-scale comparisons used different timing boundaries. Their
GEMMA ratios and LOCO comparisons are withdrawn; JAMMA version measurements
remain in [the historical record](PERFORMANCE_HISTORY.md). The historical
125k measurements below have not been rerun under this protocol and do not
establish a current, aligned speedup.

## LOCO resource ownership, 2026-09-09

Apple M5 Pro (18 cores), Accelerate-ILP64, NumPy 2.5.1, Python 3.12.13,
native OpenMP build. The full backend comparison ran sequentially, best of
three, first at `d4a3a67d` and then with the fix. Native Wald, All and
Wald+4cov took 302ms, 318ms and 868ms respectively, versus 311ms, 350ms
and 896ms before. These separate benchmark rounds do not establish a speedup.

Complete LOCO Wald runs used `run_lmm_loco` on mouse_hs1940, including
kinship and output writing, with memory checks and progress disabled. Each
worker count ran before/fixed/fixed/before in fresh processes, sequentially.
The table reports the mean of the two observations per version.

The first fix serialised eigen solves and association in bounded batches so
their BLAS scopes could not interleave:

| LOCO workers | Before | Batch barrier | Change |
|--------------|--------|---------------|--------|
| 1 | 3.275s | 3.179s | -2.9% |
| 6 | 1.409s | 1.864s | +32.3% |

The barrier was replaced on 2026-09-10 by one BLAS scope entered on the
consumer thread for the whole eigen stream. Workers leave shared limits alone and
association's scope nests inside the eigen scope, so the race cannot occur
and the solves overlap association again. Same machine, same ABBA protocol,
PR 361's head against the replacement:

| LOCO workers | Batch barrier | One scope | Change |
|--------------|---------------|-----------|--------|
| 1 | 3.330s | 3.351s | +0.6% |
| 6 | 2.113s | 1.568s | -25.8% |

Every association output was byte-identical across all sixteen runs. On
Accelerate `blas_threads` is a no-op, so neither fix changes thread counts
here. The difference is the barrier alone. Solves that share a process-wide
pool with association can inherit its rotation limit. With thread-local MKL
controls each solve has its own limit. Account for the number of concurrent
solves when setting [`JAMMA_BLAS_THREADS`](CONFIGURATION.md).
These timings do not predict Linux MKL/OpenBLAS performance or large-sample
memory use.

## v4.2.0 — 125k Scale (most recent full-scale benchmark)

v4.2.0 at 125,632 samples on 91,586 real SNPs. Historical wall times were 2h 29m for JAMMA and approximately 27h for GEMMA. These used different BLAS builds and have not been revalidated under the aligned benchmark protocol. 19% faster than v2.10.1 thanks to jlinalg eigendecomp and C extension LMM improvements. Eigendecomp used DSYEVR (memory-constrained fallback from DSYEVD).

**Note**: GEMMA was compiled with default OpenBLAS, not MKL. Building GEMMA against ILP64 MKL is non-trivial (requires Makefile patches and ILP64 linking for matrices >46k). The comparison reflects typical deployment: GEMMA as-distributed vs JAMMA with ILP64 numpy-mkl.

### 125k Real Data Benchmark (v4.2.0, Databricks)

Hardware: Azure E96ds_v6 (Intel Xeon Platinum 8573C, 48 physical / 96 logical cores, 672 GB RAM). numpy 2.4.2 with MKL ILP64, Python 3.12, Databricks Runtime 16.4 LTS.

| Phase | Time | % of Total |
|-------|------|-----------|
| Kinship compute | 1,591s (27 min) | 18% |
| Eigendecomp (DSYEVR) | 6,427s (1h 47m) | 72% |
| LMM (C ext) | 887s (15 min) | 10% |
| **Total** | **~8,942s (2h 29m)** | **100%** |

Throughput: 12.5 SNPs/sec (eigen+LMM), 10.2 SNPs/sec end-to-end. Peak RSS: 380.6 GB (after eigendecomp), 320.6 GB (LMM phase).

### 125k Validation: JAMMA vs GEMMA (v4.2.0)

| Metric | Result |
|--------|--------|
| **Kinship Spearman rho** | 1.00000000 |
| Kinship max abs diff | 5.00e-11 |
| Kinship mean abs diff | 1.24e-12 |
| Kinship max relative diff | 3.50e-06 |
| Kinship Frobenius relative | 1.45e-10 |
| **Association Spearman rho (-log10 p)** | 1.000000 |
| Significance agree (p < 0.05) | 91,586/91,586 (100%) |
| Significance agree (p < 5e-8) | 91,586/91,586 (100%) |
| Effect direction agreement | 100.0% |
| Max relative p-value diff | 9.14e-04 |

### Progression: 125k benchmarks across versions

All runs on the same hardware (E96ds_v6) and dataset (125,632 x 91,586).

| Phase | v4.2.0 | v2.10.1 | v2.5.6 (1 dev) | v4.2 vs v2.10 |
|-------|----------------|---------|----------------|---------------|
| Kinship compute | 1,591s | 2,047s | 2,068s | **-22%** |
| Eigendecomp | 6,427s | — | — | — |
| LMM (C ext) | 887s | — | — | — |
| Eigen+LMM | 7,314s | 8,437s | 9,365s | **-13%** |
| **Pipeline total** | **8,942s** | **11,040s** | **12,008s** | **-19%** |

v4.2.0 is 2,098s (35 min) faster than v2.10.1. Kinship is 22% faster (vendor BLAS dispatch improvements). Eigen+LMM is 13% faster despite using DSYEVR (memory-constrained fallback) instead of DSYEVD. LMM dropped from ~2,000s to 887s (C ext with 48 OpenMP threads).

### Scaling from 90k to 125k

| Phase | v2.3 (90k, 32 cores) | v4.2.0 (125k, 48 cores) |
|-------|------|-----------|
| Kinship compute | 1,440s (24 min) | 1,591s (27 min) |
| Eigendecomp | 3,114s (52 min) | 6,427s (1h 47m) |
| LMM | 1,211s (20 min) | 887s (15 min) |
| **Total** | **5,764s (96 min)** | **8,942s (2h 29m)** |

Eigendecomp dominates the increase: O(n^3) scaling from 90k->125k is ~2.1x (DSYEVR). LMM actually got faster at 125k than 90k was at v2.3 thanks to the C extension. The 126 GB eigenvector matrices exceed L3 cache, making eigendecomp memory-bandwidth bound.

### Full Pipeline Scaling (v4.6.1, 95k SNPs, 48 cores)

| Phase | 5k x 95k | 20k x 95k | 50k x 95k | 75k x 95k | 125k x 92k (real) |
|-------|----------|-----------|-----------|---------|-----------------|
| Kinship compute | 10s | 67s (1 min) | 284s (5 min) | 500s (8 min) | 1,591s (27 min)* |
| Eigendecomp | 1s | 44s | 516s (9 min) | 1,478s (25 min) | 6,427s (1h 47m)*+ |
| LMM (C ext) | 8s | 42s | 182s (3 min) | 362s (6 min) | 887s (15 min)* |
| **Total (C ext)** | **19s** | **155s (3 min)** | **988s (16 min)** | **2,353s (39 min)** | **8,942s (2h 29m)** |

*125k numbers from v4.2.0 (same hardware, not re-benchmarked). +125k used DSYEVR (memory-constrained fallback); all others used DSYEVD. Eigendecomp scales O(n^3): 516s at 50k -> 1,478s at 75k (2.9x for 1.5x samples). LMM scales roughly O(n^2) due to rotation dominance. v4.6.1 LMM is 14-16% faster than v4.2.0 at 50k-75k thanks to centralized jlinalg thread control and pthreads-based SNP stats.

---

## C Extension LMM Acceleration (NumPy Backend)

The NumPy backend includes an optional multi-source `_lmm_accel` C extension with OpenMP parallelism
that replaces the Python loop over SNPs for Wald test computation. The extension uses a
workspace API (pre-allocated per-thread buffers). The fused kernel consumes
`G.T @ U` in (n_snps, n_samples) order. On native MKL and Accelerate a
column-major genotype block exposes `G.T` as a C-contiguous view. OpenBLAS
and the NumPy fallback retain row-major input to preserve numerical results.
For a row-major block, BLAS transposes the input
with its transpose flag. Both paths write directly to the rotation buffer.
For precomputed eigenvectors supplied through Python, use an aligned,
C-contiguous float64 matrix. The native binding can otherwise make a
temporary copy of all of `U` on each call (80 GB at 100,000 samples).
The kernel computes wx/xx/xy on demand without a separate Uab buffer. Without
the C extension, every mode runs the generic full-Uab NumPy optimiser.

Mean imputation changes a private dosage block in place. A sequential run
uses one rotation output buffer and a pipelined run uses two. For Python
callers with a resident float64 genotype matrix, allow extra memory beyond
the batch estimate. It omits the temporary missing-value mask (one byte
per entry in the dosage block). Selecting sample rows can also briefly
hold both the original block and the selected copy. The
`rotation_s` field includes foreground reads, imputation and waits. Work
hidden by overlap does not contribute to it.

### C Extension Scaling (LMM timing breakdown, 95k SNPs)

| Scale    | UT@G Rotation | Compute  | LMM Total | RSS      |
|----------|---------------|----------|-----------|----------|
| 5k x 95k   | 2.8s          | 3.6s     | 11.5s     | 6.6 GB   |
| 20k x 95k  | 22.5s         | 15.2s    | 56.6s     | 27.0 GB  |
| 50k x 95k  | 125.8s        | 44.8s    | 216.8s    | 60.3 GB  |
| 75k x 95k  | 285.1s        | 61.3s    | 418.3s    | 95.1 GB  |
| 125k x 92k | 652.0s        | 93.1s    | 882.1s    | 320.6 GB |

### C Extension Scaling (LMM timing breakdown, 5k SNPs)

| Scale    | UT@G Rotation | Compute  | LMM Total | RSS      |
|----------|---------------|----------|-----------|----------|
| 5k x 5k    | 0.18s         | 0.51s    | 1.1s      | 1.0 GB   |
| 20k x 5k   | 1.17s         | 1.71s    | 4.0s      | 5.7 GB   |
| 50k x 5k   | 6.23s         | 5.23s    | 14.4s     | 24.6 GB  |
| 75k x 5k   | 13.59s        | 8.81s    | 26.9s     | 51.4 GB  |

Compute scales O(n_samples). Rotation scales O(n^2 x n_snps) and dominates at 20k+.
Both use MKL DGEMM with 48 threads.

---

## v2.0 — Production GWAS Features

v2.0 added LOCO kinship, eigendecomposition reuse, SNP filtering, HWE QC, and phenotype selection. No performance regressions from v1.4.

### New Features Performance Characteristics

| Feature | Scaling | Notes |
|---------|---------|-------|
| LOCO kinship | O(n_chr x n^2) | Linear in chromosomes; one eigendecomp per chromosome |
| Eigendecomp reuse (`-d`/`-u`) | Eliminates O(n^3) | Skips eigendecomp entirely on subsequent phenotypes |
| SNP filtering (`-snps`/`-ksnps`) | O(log n) per chunk | Searchsorted-based chunk filtering |
| HWE filtering (`-hwe`) | O(1) per SNP | Piggybacks on pass-1 streaming (no extra disk pass) |

### LOCO Scaling

LOCO analysis processes each chromosome independently: compute K_loco via streaming subtraction, eigendecompose, run LMM. Total time scales linearly with the number of chromosomes (typically 22 for human data). Each per-chromosome eigendecomp is the same O(n^3) as a standard run, so total LOCO wall time is approximately `n_chr x single_eigendecomp_time + LMM_time`.

### Test Suite

Default test suite passing (`uv run pytest tests/ -x`), which excludes `slow` and `tier2` markers per `pyproject.toml` defaults. Run `uv run pytest tests/ -x -m ""` for the full suite including slow/tier2 tests. Tolerance constants in `src/jamma/validation/tolerances.py` unchanged from v1.3 (kinship tolerance aligned to 1e-8 in v2.5.7).

---

## v1.4 — Memory Optimization and Scale Validation

v1.4 targeted memory optimization and correctness at production scale (85k+ real samples). The primary achievement is **validated GEMMA equivalence at 85,000 samples on 91,613 real SNPs** with 100% agreement on significance calls, effect directions, and SNP rankings.

### Changes Applied

| Change | Impact |
|--------|--------|
| Phase-specific LMM memory estimates | Fixed false MemoryError at 100k samples (was demanding 320GB pipeline peak when only 96GB needed) |
| Progress bar lifecycle fix | Bars complete cleanly (no hanging on final iteration) |
| Vectorized per-SNP imputation | Streaming runner imputation ~2x faster |
| Top-level `gwas()` API | Single-call Python entry point for full GWAS pipeline |
| GEMMA comparison notebook | Compare-only mode with OOM-safe kinship comparison at 85k scale |

### 90k Baseline (v2.3, Databricks)

Measured on 32-core Databricks VM with MKL ILP64, 90k synthetic samples x 90k SNPs.

| Phase | Time | % of Total |
|-------|------|-----------|
| Kinship | 1,440s (24 min) | 25% |
| Eigendecomp | 3,114s (52 min) | 54% |
| LMM Association | 1,211s (20 min) | 21% |
| **Total** | **5,764s (96 min)** | **100%** |

### 85k Real Data Validation (v1.4.3, Databricks)

JAMMA vs GEMMA on 85,000 real samples, 91,613 SNPs:

| Metric | Result |
|--------|--------|
| **Kinship Spearman rho** | 1.00000000 |
| Kinship max abs diff | 1.09e-05 |
| Kinship mean abs diff | 1.17e-07 |
| Kinship Frobenius relative | 1.52e-05 |
| **Association Spearman rho (-log10 p)** | 1.000000 |
| Significance agree (p < 0.05) | 91,613/91,613 (100%) |
| Significance agree (p < 5e-8) | 91,613/91,613 (100%) |
| Effect direction agreement | 100.0% |
| Max relative p-value diff | 2.10e-03 |

### Bottleneck Breakdown

All three pipeline phases are dominated by BLAS/LAPACK calls. No Python-level optimization can improve these:

| Phase | Bottleneck | Notes |
|-------|-----------|-------|
| Eigendecomp (54%) | LAPACK dsyevd — O(n^3) | Single call, irreducible. 90k at 32 cores ~ 3,100s |
| Kinship (25%) | vendor BLAS DSYRK (chunked) | Multi-threaded BLAS matrix multiply |
| LMM Association (21%) | C extension + OpenMP (golden section per SNP) | One DGEMM per chunk writes `G.T @ U` into the rotation buffer |

### What v1.4 Did Not Change

- **Wall-clock time**: Eigendecomp, kinship, and LMM times are unchanged from the earlier baseline. JAMMA was already operating at the hardware-limited floor for CPU eigendecomposition.
- **Thread configuration**: MKL was already running at 32 threads on Databricks. v1.4 formalized thread configuration into `blas_threads()` context managers but the runtime behavior is identical.

### Configuration Guide

| Scale | Samples | RAM Required | MKL Build | Reference |
|-------|---------|-------------|-----------|-----------|
| Small | <=10k | 8 GB | Any | |
| Medium | 10-50k | 64 GB | LP64 or ILP64 | |
| Large | 50-100k | 256 GB | ILP64 required | 85k validated (v1.4) |
| XLarge | 100-125k | 768 GB | ILP64 required | 125k validated (v4.2.0), peak ~560 GB |

RAM requirements are for the full pipeline (kinship + eigendecomp + LMM). Eigendecomp is the memory peak: K matrix (n^2 x 8 bytes) + eigenvectors (n^2 x 8 bytes) must coexist. At 125k this is ~252 GB + 252 GB = 504 GB; the process peaked at 381 GB RSS with 768 GB physical. Scaling beyond 125k on 768 GB is not feasible — at 150k the eigendecomp alone would require ~720 GB (DSYEVR), leaving nothing for LMM.

Note: with early sample filtering (phenotype missingness), `n` in these formulae is
the number of valid samples (non-missing phenotype), which may be smaller than the
BED file sample count.

### Test Suite

Full test suite passing. Kinship tolerance aligned from 1e-10 to 1e-8 in v2.5.7 to match GEMMA_EQUIVALENCE.md bounds. All other tolerance constants in `src/jamma/validation/tolerances.py` unchanged from v1.3.

---

## Kernel benchmark scripts

Two scripts time single kernels. No table in this document comes from them. Run
them one at a time on an otherwise idle machine. Both print JSON to stdout.

`scripts/bench_memory.py` measures the current checkout:

| Subcommand | Measures |
|------------|----------|
| `impute` | Time and traced peak memory of missing-genotype imputation, for C and F layouts at three missing rates |
| `snp-stats` | Time and traced peak memory of the native SNP statistics, for C and F layouts in float32 and float64. Needs the jlinalg C extension |
| `kinship` | Traced peak memory of streaming kinship on mouse_hs1940, next to the memory estimate for the same run |

`scripts/bench_mode4_shared_grid.py` compares the no-covariate association
kernel between two checkouts, in alternating ABBA and BAAB blocks. `--mode 4`,
the default, runs all tests and `--mode 1` runs Wald only. Compile the LMM C
extension in both checkouts first. The script fails if the two kernels return
different bits, so it suits only changes that must preserve results.

```bash
uv run python scripts/bench_memory.py kinship
uv run python scripts/bench_mode4_shared_grid.py --a-root /tmp/jamma-base --b-root . --threads 8
```

---

## Backend interpretation

GEMMA's OpenBLAS and Accelerate builds are reported separately. The JAMMA NumPy
column forces NumPy fallback; NumPy+C enables the native LMM and vendor BLAS
extensions. Streaming includes genotype reads within the timed process. These
measurements describe this dataset, machine and build, not a universal speedup.
