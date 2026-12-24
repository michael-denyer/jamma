# JAMMA vs GEMMA: Documented Divergences

JAMMA aims for **numerical equivalence** with GEMMA on well-formed inputs, but makes deliberate deviations for robustness in edge cases. This document catalogs each divergence with rationale.

For mathematical proofs of equivalence and empirical validation results, see
[GEMMA_EQUIVALENCE.md](GEMMA_EQUIVALENCE.md).

## Philosophy

GEMMA is the **reference implementation**, not the specification. Where GEMMA has bugs or undefined behavior, JAMMA chooses correctness over bug-compatibility. All divergences affect only degenerate/edge cases that should not occur in real GWAS data.

**Validation approach**: JAMMA passes GEMMA validation tests on real-world data within documented tolerances. Divergences manifest only in synthetic edge cases.

---

## 1. `safe_sqrt` Behavior

### GEMMA (mathfunc.cpp:122-131)

```c++
double safe_sqrt(const double d) {
  double d1 = d;
  if (fabs(d < 0.001))    // BUG: evaluates (d < 0.001) as bool, then fabs(0 or 1)
    d1 = fabs(d);         // effectively ALWAYS applies abs()
  if (d1 < 0.0)
    return nan("");
  return sqrt(d1);
}
```

**Bug**: `fabs(d < 0.001)` evaluates the comparison `d < 0.001` as a boolean (0 or 1), then takes `fabs()` of that result. Since `fabs(0)=0` and `fabs(1)=1`, the condition is effectively always true-ish. Result: `safe_sqrt(-5.0)` returns `sqrt(5.0) = 2.236`.

### JAMMA (tests/reference/stats.py)

```python
def safe_sqrt(d: float) -> float:
    if abs(d) < 0.001:
        d = abs(d)
    if d < 0.0:
        return float("nan")
    return np.sqrt(d)
```

**Behavior**: Only applies `abs()` for values in `(-0.001, 0.001)`. Large negatives return NaN.

### Divergence Impact

| Input | GEMMA | JAMMA |
|-------|-------|-------|
| `safe_sqrt(4.0)` | 2.0 | 2.0 |
| `safe_sqrt(-0.0001)` | 0.01 | 0.01 |
| `safe_sqrt(-5.0)` | **2.236** | **NaN** |

### Rationale

- Large negative variance values indicate a bug in upstream computation, not a recoverable condition
- Returning `sqrt(abs(x))` silently masks errors
- NaN propagation surfaces problems for investigation

### When This Matters

Only when `1/(tau * P_xx)` is large and negative due to:

- Degenerate SNPs (P_xx ≈ 0)
- Numerical instability in projection

---

## 2. Wald Test Guards (P_xx, Px_yy)

### GEMMA (lmm.cpp:1153-1161)

```c++
beta = P_xy / P_xx;
double tau = (double)df / Px_yy;
se = safe_sqrt(1.0 / (tau * P_xx));
p_wald = gsl_cdf_fdist_Q((P_yy - Px_yy) * tau, 1.0, df);
```

**Behavior**: No guards. Division by zero produces `inf` or `NaN` depending on numerator.

### JAMMA (`batch_calc_wald_stats_from_pab_numpy` in stats.py, shown here in scalar form)

```python
if P_xx <= 0.0:
    return float("nan"), float("nan"), float("nan")

if Px_yy == 0.0:
    Px_yy = 1e-8
```

**Behavior**:

- P_xx ≤ 0: Return NaN for all stats (SNP has no variance)
- Px_yy exact-zero guard: prevent division by zero, the same replacement
  GEMMA v0.98.5's `LogRL_f`/`LogL_f` apply to `P_yy`. v0.98.5's
  `CalcRLWald`/`CalcRLScore` have no `Px_yy` guard at all, so this
  replacement in the statistics is JAMMA-only. GEMMA master (`lmm.cpp:527`
  and `lmm.cpp:854` at the time of writing) carries an absolute floor
  instead, `if (P_yy >= 0.0 && P_yy < 1e-8) P_yy = 1e-8`, in both the
  likelihood and the statistics; JAMMA does not, because a floor breaks scale
  equivariance (see Rationale below)

### Divergence Impact

| Condition | GEMMA | JAMMA |
|-----------|-------|-------|
| P_xx = 0 (constant SNP) | beta=NaN, se=inf, p=NaN; REML logl NaN (`log(0) - log(0)`) | beta=NaN, se=NaN, p=NaN; REML logl NaN, `l_remle` = l_min |
| P_xx near 0, either sign (SNP explained by the covariates) | Not tested: `-r2` leaves the SNP out | Not tested: `-r2` leaves the SNP out; see §15 |
| Px_yy = 1e-12 | tau=1e12, se≈0 | tau=1e12, se≈0 |

### Rationale

- Constant SNPs (P_xx = 0) have no genetic variance to test
- SNPs that the covariates explain have none left after projection, only
  rounding error, so the SNP filter has to remove them before the test
- Consistent NaN is more useful than mixed inf/NaN
- Only an exact zero is replaced; an absolute floor would make results
  depend on the phenotype scale, which the LMM must not

### When This Matters

- Monomorphic SNPs (all samples have same genotype)
- SNPs with MAF below filtering threshold that slipped through
- Numerical edge cases from projection

---

## 3. REML logdet Computation

### GEMMA (lmm.cpp:835)

```c++
logdet_h += safe_log(fabs(d));
```

### JAMMA (likelihood.py, NumPy path)

```python
logdet_h = np.sum(np.log(np.abs(v_temp)))
```

### JAMMA (`_lmm_logdet.h`, C accelerator)

The C kernels compute the same sum as a product of mantissas with an exact
integer exponent. Each `v = lambda * ev + 1` is split by bit manipulation into
`m * 2^e` with `m` in `[0.5, 1)`. The mantissas multiply, renormalised every 16
elements so the product cannot underflow, the exponents add as integers, and one
`log()` at the end gives `log(prod m) + (sum e) * ln 2`. This replaces one
`log()` per sample per likelihood evaluation. That call dominated the
golden-section refinement, because neither Apple clang nor gcc without fast-math
vectorizes `log`.

### Status: **Equivalent Results, Different Method**

The NumPy path keeps `log(abs(v))`. The C path takes `v > 0` as an invariant:
`eigen.py` zeroes every eigenvalue below its threshold before the workspace is
built, and `validate_eigenvalues()` rejects non-finite eigenvalues and any that
would make `l_max * ev + 1` non-positive at the C boundary, so no sign handling
is needed. Measured against the per-element sum over
eigenvalues spread 0..55 and lambda in 1e-5..1e5 with 1410 samples, the maximum
absolute difference is 3.6e-12 on logdet values up to 1.6e4, and the maximum
relative difference is 2.1e-14. That is below every validation tolerance and
moves only the last bits of each log-likelihood. The bit-exactness fingerprint
gate reports every refinement-dependent entry point as changed when this form
lands, by design.

---

## 4. Monomorphic SNP Detection

### GEMMA (gemma.cpp:2377-2392)

```c++
// In PlinkKin() - count-based detection
int n_total = 0;
for (size_t i = 0; i < n_rows; i++) {
    if (x[i] != MISSING) {
        n_total++;
        // ... accumulate sums
    }
}
// Check for polymorphism via counts
if (n_total == 0 || n_aa == n_total || n_bb == n_total) {
    flag_poly = false;  // Monomorphic
}
```

**Behavior**: Count genotype classes (AA, AB, BB) and flag as monomorphic if only one class exists.

### JAMMA (genotype/snp_filter.py)

```python
# Variance-based detection
col_vars = np.nanvar(genotypes, axis=0)
is_polymorphic = col_vars > 0
```

**Behavior**: Compute variance and flag as monomorphic if variance == 0.

### Status: **Equivalent Results, Different Method**

Both approaches correctly identify monomorphic SNPs:

- GEMMA: Count-based (n_aa == n_total or n_bb == n_total)
- JAMMA: Variance-based (var == 0)

For biallelic SNPs with values {0, 1, 2}, both methods produce identical classification:

- Variance == 0 ⟺ all values are equal ⟺ only one genotype class exists

The variance-based approach is simpler and equally robust. A single-sample GWAS where this might differ is biologically meaningless anyway.

---

## 5. Covariate Support

### GEMMA

Supports arbitrary covariates (n_cvt >= 1).

### JAMMA

Supports arbitrary covariates (n_cvt >= 1) since v1.2.

### Status: **Aligned**

All LMM modes (Wald, LRT, Score, all-tests) work with covariates. A constant
column is treated as the intercept; when the covariate file has no constant
column, a column of 1s is appended, matching GEMMA's `CheckCvt`. A SNP that the
covariates explain is not tested; see §15.

---

## 6. Lambda Optimization: Brent vs Golden Section

### GEMMA

Uses **Brent's method** (GSL `gsl_min_fminimizer_brent`) — a hybrid algorithm
combining inverse quadratic interpolation with golden section fallback. Variable
iteration count per SNP; serial execution.

### JAMMA (likelihood_numpy.py)

Uses **grid search (50 log-spaced points) + golden section refinement (20
iterations)**. All SNPs in a chunk are optimized simultaneously in lockstep
(same bracket operation per iteration, vectorized across the SNP batch).
REML and MLE then take up to three safeguarded Newton steps using their
analytic score for each interior optimum. It stops when the score divided by local curvature
estimates a remaining log-lambda correction below 1e-10, or when no safe
improvement is available. A single step can leave a measurable error on very
flat peaks despite a tiny score residual. The derivative uses compensated weighted sums and the Schur
complement chain rule. Probes and accepted candidates stay inside the original
coarse bracket; acceptance requires negative curvature and a smaller score
residual. Monotone brackets retain their bounded golden-section estimate.

The null-model REML and MLE fits (`lmm/likelihood.py`) follow the same rule.
Each fit is one scalar problem, so `refine_null_optimum` takes the curvature
from the analytic second derivative and sums over samples with BLAS. The MLE
fit weights every Score test. `tests/test_likelihood_derivatives.py` checks
both fits against 40-digit roots at `1e-9` relative tolerance, for one, two and
four covariates.

### Unimodality Assumption

Both methods assume the REML/MLE log-likelihood is **unimodal** in log-lambda
space. This is empirically true for standard GWAS data (hundreds to hundreds of
thousands of samples, intercept + typical covariates) but is not mathematically
guaranteed. Theoretical scenarios where multimodality could arise — very small
samples (<50), extreme covariate collinearity, or lambda bounds spanning >15
orders of magnitude — are outside JAMMA's practical use case.

The golden section method has no mechanism to detect or recover from
multimodality. Brent's method also assumes unimodality but is somewhat more
robust to flat regions due to its inverse quadratic interpolation step.

**Small-sample warning.** When fewer than 50 samples enter the LMM (after
phenotype and covariate filtering), JAMMA emits a warning via
`jamma.pipeline.warn_if_small_sample()`. LMM-based GWAS has insufficient
statistical power below this scale regardless of optimizer, and this is
precisely the regime where the unimodality assumption above is most likely to
fail. The warning fires once per run from `PipelineRunner`.

### Why Not Brent?

Brent's method is inherently serial: each SNP follows a different convergence
path with a variable number of iterations. Golden section processes all SNPs in
lockstep, enabling batch vectorization across the entire SNP chunk. Replacing
golden section with Brent would require either scalar per-SNP optimization
(destroying batch vectorization, ~100x slower) or padded vectorized Brent
(wasteful, complex state machine that diverges per SNP).

### Convergence

Twenty golden-section iterations shrink a correctly retained bracket by
`0.618^20`. This is a geometric bound, not a bound on lambda error when
rounded likelihood comparisons can discard the true maximum. The September
2026 audit reproduced eight flat REML peaks whose midpoint errors exceeded the
existing `2e-5` relative tolerance. More golden-section iterations did not fix
those errors.

The analytic-score refinement recovers information lost in the objective
comparison. `tests/fixtures/reml_flat_optima.npz` stores the eight cases and
independent 80-digit stationary points. NumPy and native C are checked against
those points at `5e-6` relative tolerance. The wider
mathematical validation plan covers additional conditioning and boundary cases.
`ToleranceConfig.lambda_rtol` remains `2e-5`.

MLE shares the same failure mode. `boundary5` in
`tests/fixtures/mathematical_weights/mode4-missing-covariates` has MLE
curvature of about `-6e-5` per (log lambda)², so golden section alone stalled
about `1.4e-5` short of the stationary point, at a position that one-ulp input
noise, or a different CPU, moved by up to `4e-5`. `tests/test_mle_refinement_contract.py`
checks NumPy and native C against dense-solve MLE score roots at `1e-8`
relative tolerance, including under one-ulp eigenvalue perturbations.

The accept rule bounds Newton candidates by the coarse grid bracket, not by
the final golden-section bracket, because rounded comparisons can leave the true maximum
outside the golden-section bracket. In `reml_flat_optima.npz` it lies outside
for 5 of the 8 peaks on the native path, by up to `1.1e-3` in log lambda.
Bounding candidates by the golden-section bracket raises the worst relative
lambda error on those peaks from `1.8e-11` to `1.1e-3`.

The accept rule is not a convergence proof. For a concave objective whose
score slope changes by orders of magnitude within the probe spacing near the
peak, one accepted step can move from `0.005` to
`0.495` away from the maximum (jamma-lean-proofs `refine_can_leave_golden_bracket`),
so the worst-case bound is the coarse bracket width, about `0.94` in log
lambda. Quadratic peaks converge (`newtonLoop_affine`). On a smooth peak the
accepted step provably contracts toward the root when `L·M·(δ + e) < m²`,
where the score slope lies in `[-L, -m]` near the root and is `M`-Lipschitz,
`δ` is the probe offset and `e` the distance to the root: the candidate lands
within `M(δ + e)/m · e` of the root and the accept rule admits it (jamma-lean-proofs
`accepts_of_wellCond`, `newtonLoop_contracts`). The counterexample violates
that condition (`ceScore_not_wellCond`). The proof is in exact arithmetic, so
it does not cover score rounding. REML scores are smooth,
and on 2026-09-24 data at `8c534ed6` the error tracks peak curvature instead:

| Data | Interior SNPs | Relative lambda error above `1e-8` | Above `lambda_rtol` | Smallest \|curvature\| per (log lambda)² |
|------|---------------|-------------------------------------|---------------------|-------------------------------------------|
| Synthetic, n = 30 to 100 | 35,133 | 9 NumPy, 13 native; worst `4.1e-4` | 3 NumPy, 2 native | `4e-9` |
| Synthetic, n = 300 to 3,000 | 64,000 | 0 | 0 | `3e-2` |
| mouse_hs1940, with and without covariates | 21,536 | 0 | 0 | `48` |

The synthetic sweep covers unrelated and sibship kinship, h² of 0.05, 0.3 and
0.7, and 2,000 SNPs per configuration; errors are against a bisection root of
the analytic score. Every error above `1e-8` is on an ill-conditioned peak with
|curvature| at or below `1e-7`. There the error is about the score's
floating-point floor divided by |curvature|, `1e-11` to `1e-14` over `1e-7` or
less, and the three Newton steps oscillate within it. No rule that evaluates
the score in double precision gets below that floor. The eight reference peaks
come from a 50-sample dataset and sit in this regime. Five SNPs exceed
`lambda_rtol` (`2e-5`), yet on every failing peak the Wald p-value at JAMMA's
lambda differs from the p-value at the root by at most `6.7e-9` relative,
against `pvalue_rtol` of `1e-4`.

### Boundary Diagnostic

When the grid search maximum falls at the first or last grid point, the bracket
may not contain the true optimum. JAMMA tracks this via
`_count_lambda_boundary_hits()` in `chunk_runner_numpy.py` and emits a warning:

```text
Lambda bound convergence: 42 SNPs at l_min=1.0e-05
```

This corresponds to weak-signal SNPs where lambda converges at the optimization
bound — normal behavior that also occurs in GEMMA.

### Divergence Impact

The earlier `1.35e-3` explanation for mode-4 `logl_H1` was incorrect: that
output contained the REML likelihood while GEMMA reported the alternative-model
MLE likelihood. Mode 4 now reports the MLE likelihood already computed for LRT;
mode 1 continues to report REML. Independent dense likelihood tests enforce
both meanings. This fix changes the diagnostic column without changing the
LRT calculation.

See [GEMMA_EQUIVALENCE.md § Lambda Optimization](GEMMA_EQUIVALENCE.md#5-lambda-optimization)
for full error bounds and empirical validation results.

---

## 7. Eigendecomposition Implementation

GEMMA uses GSL (GNU Scientific Library) for eigendecomposition (always DSYEVD).
JAMMA uses `jlinalg.eigh` which dispatches to vendor DSYEVD/DSYEVR via the
jlinalg C layer, with a NumPy fallback when no vendor LAPACK is available.

**DSYEVD vs DSYEVR:** JAMMA defaults to DSYEVD (faster, O(N^2) workspace) and
falls back to DSYEVR (slower, O(N) workspace) when DSYEVD won't fit in memory.
GEMMA always uses DSYEVD. Both LAPACK drivers produce equivalent results within
backward error bounds (`O(n * eps_mach * ||K||)`). The DSYEVR fallback can
increase the maximum sample count by ~40% for a given machine size.

**Two-factor eigenvectors in LOCO:** on MKL-ILP64, a LOCO run with at least
25,000 analysed samples, whose solved chromosomes have at most half as many
SNPs as samples before MAF and missingness filtering, reduces each kinship
with DSYRDB, solves the tridiagonal problem with DSTEDC, and rotates with the two factors in place of
their product. The eigenvalues and the rotated vectors
agree with the DSYEVD route to backward-error rounding, and association output
stays inside `ToleranceConfig`. It is not bit-identical to the DSYEVD route.

**ILP64 requirement:** For large-sample GWAS (50k+), the kinship matrix exceeds
the int32 element limit (~2.1 billion elements at ~46k x 46k). jlinalg
dispatches to vendor LAPACK (ILP64 when available) and supports large matrices
without this limitation.

**Performance:** Vendor LAPACK eigh is highly optimized (multi-threaded,
vectorized). The eigendecomposition is O(n^3) and runs once per dataset. The
C extension batch SNP processing dominates runtime for large datasets.

---

## 8. HWE Test Implementation

### GEMMA

Uses the **Wigginton exact test** — a permutation-based exact test for Hardy-Weinberg equilibrium that is accurate at all sample sizes, including small cohorts.

### JAMMA

Uses a **chi-squared goodness-of-fit test** (df=1) computed via `math.erfc` (stdlib) vectorized over SNPs — no scipy dependency. The chi-squared test compares observed genotype counts to expected counts under HWE. Implementation is in `genotype/snp_filter.py:compute_hwe_pvalues`.

### Divergence Impact

| Sample Size | Divergence |
|-------------|------------|
| n > 100 | Negligible — both tests agree on filtering decisions |
| n = 30–100 | Slight p-value differences, rare disagreements near threshold |
| n < 30 | More significant differences — Wigginton exact test is more accurate |

### Rationale

The chi-squared test avoids a scipy dependency (Wigginton's exact test requires `scipy.stats`). For JAMMA's target use case (large-scale GWAS with thousands to hundreds of thousands of samples), the chi-squared approximation is indistinguishable from the exact test.

---

## 9. LOCO Kinship Computation

### GEMMA

Materializes **all** per-chromosome LOCO kinship matrices simultaneously, requiring `n_chr × n² × 8` bytes of memory.

### JAMMA

Uses **streaming subtraction**: computes the full kinship matrix K once, then derives each chromosome's LOCO kinship as `K_loco_c = (p × K - p_c × K_c) / (p - p_c)` one at a time, where K_c is the normalized kinship for chromosome c's SNPs and p_c is the SNP count for that chromosome. (Equivalently, `(S_full - S_chr) / (p - p_c)` where S are unnormalized outer-product sums.)

### Divergence Impact

| Aspect | GEMMA | JAMMA |
|--------|-------|-------|
| Math | Same formula | Same formula |
| Memory | O(n_chr × n²) | O(n²) per per-chromosome accumulator, batched to fit available RAM |
| I/O | One pass per chromosome | One pass when every per-chromosome accumulator fits alongside S_full, else one pass per chromosome batch |

### Rationale

The streaming approach produces mathematically identical LOCO kinship matrices while holding only as many per-chromosome accumulators as fit in memory alongside S_full. This is critical for large-sample GWAS where materializing 22 copies of an n×n matrix is infeasible.

---

## 10. LOCO with External Kinship

### GEMMA

GEMMA's `-loco` flag does **not** apply LOCO adjustment to an externally provided
kinship matrix (`-k`). When both `-loco` and `-k` are specified, GEMMA uses the
full kinship matrix unchanged for all chromosomes — the `-loco` flag is silently
ignored for the kinship component. This means users who pre-compute kinship
externally and then run `gemma -lmm 1 -loco -k K.txt` get standard (non-LOCO)
association results despite requesting LOCO mode.

### JAMMA

JAMMA makes `-loco` and `-k` mutually exclusive. LOCO mode always computes
kinship internally via streaming subtraction, ensuring correct per-chromosome
LOCO kinship. There is no silent fallback to non-LOCO behavior.

### Divergence Impact

| Scenario             | GEMMA                                     | JAMMA                            |
|----------------------|-------------------------------------------|----------------------------------|
| `-loco` without `-k` | Computes LOCO kinship internally          | Computes LOCO kinship internally |
| `-loco` with `-k`    | Silently uses full K (no LOCO adjustment) | Rejects with clear error         |

### Rationale

Using the full kinship matrix in LOCO mode defeats the purpose of LOCO analysis
(eliminating proximal contamination). Making this an error prevents users from
unknowingly running non-LOCO analysis.

### Validation Approach

JAMMA's LOCO integration tests use a two-step validation: (1) JAMMA computes
per-chromosome LOCO kinship matrices, (2) GEMMA runs standard LMM with each
LOCO kinship as external `-k` input. This validates that JAMMA's LOCO kinship
formula produces results numerically equivalent to GEMMA's LMM expectations.
See [`tests/test_loco_numpy.py`](../tests/test_loco_numpy.py), which compares
against the committed GEMMA reference output in
`tests/fixtures/gemma_loco/gemma_loco_chr{1,2,3}.assoc.txt`. The synthetic
PLINK binary those were generated from is committed alongside them (13 kB),
so the comparisons assert its presence with `require_fixture` and fail rather
than skip if a path is wrong (see [TESTING.md](TESTING.md) §1.11). Regenerate
the PLINK files with
[`scripts/generate_loco_synthetic.py`](../scripts/generate_loco_synthetic.py)
and the GEMMA references with
[`scripts/generate_gemma_fixtures.sh`](../scripts/generate_gemma_fixtures.sh)
(`--only 'gemma_loco_*'`), which computes the per-chromosome LOCO kinship via
`generate_loco_synthetic.py --loco-kinship` before running GEMMA.

---

## 11. Default File Format: Binary .npy vs Text

GEMMA writes kinship matrices as space-separated text (`.cXX.txt`) and eigendecomposition
as line-separated text (`.eigenD.txt`, `.eigenU.txt`). No binary format option.

JAMMA defaults to binary NumPy format (`.cXX.npy`, `.eigenD.npy`, `.eigenU.npy`). The
`--legacy-text` flag produces GEMMA-compatible text files. When `--legacy-text` is
used for eigen files, JAMMA also writes `.npy` sidecar files for faster subsequent reads.

JAMMA reads GEMMA's text formats natively. Pass GEMMA-produced `.cXX.txt` directly
to `-k`, and `.eigenD.txt`/`.eigenU.txt` to `-d`/`-u`. No conversion needed.

When a `.txt` path is passed, JAMMA checks for a `.npy` sibling with the same stem.
If the `.npy` exists and is at least as recent (by mtime) as the `.txt`, the binary
file is loaded instead. If the `.txt` is newer (e.g., regenerated by GEMMA), the
stale `.npy` is ignored and text is parsed.

| Aspect | GEMMA | JAMMA |
|--------|-------|-------|
| Default kinship format | `.cXX.txt` (text) | `.cXX.npy` (binary) |
| Default eigen format | `.eigenD.txt`, `.eigenU.txt` | `.eigenD.npy`, `.eigenU.npy` |
| Reads other format | N/A (text only) | Auto-detects both formats |
| `--legacy-text` | N/A | Produces GEMMA-compatible text |

Binary `.npy` is 10-100x faster for I/O at scale and ~50% smaller on disk. GEMMA
text compatibility is preserved via `--legacy-text` and the auto-detecting reader.

---

## 12. Early Sample Filtering in Kinship Computation

### GEMMA

GEMMA computes kinship over all samples in the PLINK `.fam` file, regardless of
phenotype or covariate missingness. SNP filtering uses the analysed samples,
while centring and imputation use all samples. Sample exclusion is applied to
the resulting matrix downstream during LMM. The full matrix is n_samples × n_samples.

### JAMMA

When `save_kinship=False` and some samples have missing phenotype or covariates,
JAMMA passes `valid_indices` to `compute_kinship_streaming`, which subsets each
genotype chunk to the valid rows after full-population preprocessing and before
accumulation. For LMM, SNP filtering uses the analysed samples regardless of
whether kinship is saved. Imputation means and centring use all BED samples.
The streaming API separates `filter_sample_indices` from output `valid_indices`;
standardization also uses all samples. The resulting kinship matrix
has shape (n_valid, n_valid) and is never expanded to n_samples × n_samples.

When `save_kinship=True`, JAMMA computes the full n_samples × n_samples kinship
so the saved file contains every sample. Reusing it preserves the SNP set selected
for the original analysis; a new phenotype mask can select different SNPs when
kinship is recomputed. Saving does not change the current analysis. The analysed submatrix is then
recentred before eigendecomposition, matching GEMMA's `CenterMatrix` step.
Saved matrices precede analysis centring and individual weighting.

### Divergence Impact

| Condition | GEMMA | JAMMA |
|-----------|-------|-------|
| All samples valid | n × n | n × n |
| Some missing, save_kinship=False | n × n (masked later) | n_valid × n_valid |
| Some missing, save_kinship=True | n × n | n × n |

The kinship values themselves are identical — only the matrix dimensions differ in
the `save_kinship=False` path. This is a memory optimization, not a numerical change.

---

## 13. LOCO `--legacy-text` Support (Resolved)

This was previously a divergence: `--legacy-text` was honored on the standard
code path but ignored on the LOCO path, so `-loco --legacy-text -eigen`
silently produced binary `.npy` artifacts instead of the GEMMA-compatible
`.cXX.txt` / `.eigenD.txt` / `.eigenU.txt` files the user asked for.

**Fixed.** `LocoConfig.legacy_text` carries the flag to `run_lmm_loco()`, which threads it
through the kinship save (filename suffix + `write_kinship_matrix`) and the
per-chromosome eigen write (`EigenGeneration.write_member`); the cache reader
follows whichever format its manifest names. `resolve_loco_config()` sets it from
`config.legacy_text`, so `-loco --legacy-text` now writes GEMMA text artifacts
on the LOCO path identically to the standard path. As with the non-LOCO path,
text mode writes the `.txt` files plus `.npy` sidecars for fast reload.

## 14. BGEN Input and the INFO Filter

### GEMMA

GEMMA reads PLINK binary files (`-bfile`) and BIMBAM text files (`-g`, with
phenotypes from `-p`). It does not read BGEN and has no imputation-quality
filter.

### JAMMA

JAMMA adds BGEN v1.2 input (`-bgen`, `-sample`, `-bgi`) and an INFO filter
(`-info`). Neither exists in GEMMA. It also reads GEMMA's `-p` phenotype file,
with either `-bfile` or `-bgen`; BGEN input requires it.

- The dosage counts the first BGEN allele, 2·P(11) + P(12), as GCTA and GEMMA's
  BIMBAM column 2 do. REGENIE and plink2 count the second allele, which flips
  `allele1`, `af` and the sign of `beta`.
- Dosages are computed in float64 from the stored B-bit integers,
  (2·q11 + q12) / (2^B − 1), and are never rounded or cast to float32. The
  float32 batch runner is therefore refused (`--backend numpy` without
  `-loco`); BGEN input always streams.
- A sample flagged missing in a variant's ploidy byte has no dosage for that
  variant. It counts toward `-miss` and is imputed with the variant's mean, as
  GEMMA treats a BIMBAM `NA`. That flag is the only source of missingness.
- Only layout 2 is read. A multi-allelic or phased variant, a bit depth above
  16, or a sample whose ploidy is not 2 stops the run with an error naming the
  variant; nothing is skipped. Uncompressed, zlib and zstd data all decode.
- INFO is GCTA's `--info`, recomputed over the analysed samples from the stored
  integer probabilities. It is not read from an imputation summary, so a
  different sample set gives a different INFO. It is not clamped, so it can be
  negative, and a monomorphic or all-missing variant gets 1, as in GCTA. The
  filter keeps SNPs with INFO >= the threshold, for kinship and association
  SNPs alike, and the LOCO eigen cache key includes the threshold when it is
  on.
- Chromosome X is treated as autosomal: no male dosage adjustment is made.
- `-hwe` is rejected with `-bgen`, because fractional dosages fall in no HWE
  genotype class. `-info` is rejected with `-bfile`, because hard calls always
  have INFO 1.

### Divergence Impact

None for PLINK input. For BGEN, GEMMA runs on BIMBAM files holding the same
decoded dosages. `tests/test_bgen_gemma_parity.py` holds `-gk 1` and
`-lmm 1`-`4` on such a pair, with fractional dosages and missing samples, to
the default `ToleranceConfig`. A BIMBAM export that rounds the dosages gives
GEMMA different inputs, so a comparison against it also measures that
rounding.

---

## 15. Covariate r2 Filter (`-r2`)

### GEMMA (gemma_io.cpp:1021-1029)

GEMMA leaves out a SNP `x` that the covariates `W` explain, when `W` has more
than one column:

```text
x'W (W'W)^-1 W'x / x'x > r2_level
```

`x` holds the dosages of the analysed samples, with a missing one set to the SNP
mean. `-r2` sets the level, 0.9999 by default. The check follows the MAF,
missingness and HWE filters, for `-lmm` and for `-gk` with `-c`.

### JAMMA (genotype/snp_filter.py, lmm/genotype_source.py)

JAMMA applies the same rule with the same default to association SNPs, for PLINK
and BGEN input, on the batch, streaming and LOCO paths. `-r2` on the command
line, `gwas(r2=)` and `LmmConfig.r2_threshold` set the level.

A SNP that is a combination of the covariates has no variance left to test.
Rounding leaves `P_xx` near zero with either sign, so without the filter such a
SNP gets NaN, or a finite `beta` with a standard error in the millions.

`x` is not centred, so the intercept explains part of every SNP, and more of it
the more common the counted allele is. A level far below the default therefore
leaves out common SNPs that have nothing to do with the covariates.

The filter reads the SNPs that passed the other filters once more. Runs with only
an intercept, and runs with `-r2 1`, skip it.

### Divergence Impact

- `-gk -c` leaves out these SNPs in GEMMA. JAMMA keeps them in the kinship
  matrix, for `-gk` and for a kinship matrix computed during `-lmm` or `-loco`.
- `-r2 1` turns the filter off in JAMMA. GEMMA still leaves out a SNP whose
  ratio rounds to more than 1.
- JAMMA rejects a level below 0. GEMMA accepts it and leaves out every SNP.

`tests/test_covariate_r2.py` compares the tested SNPs and their statistics with
GEMMA 0.98.5 at the default level and at 0.5.

---

## Summary Table

| Feature | GEMMA Behavior | JAMMA Behavior | Impact |
|---------|---------------|----------------|--------|
| safe_sqrt(-5.0) | sqrt(5.0) | NaN | Edge case only |
| P_xx = 0 | inf/NaN mix | NaN | Degenerate SNPs |
| Covariate r2 filter (`-r2`) | Association SNPs, and kinship SNPs under `-gk -c` | Association SNPs only | Same tested SNPs; see §15 |
| Px_yy exact-zero guard | v0.98.5: none in the statistics; master: absolute floor `>= 0 && < 1e-8` | replace an exact 0 with 1e-8 | Division by zero; see §2 |
| P_yy exact-zero replacement in `LogRL_f`/`LogL_f` | v0.98.5: replace an exact 0 with 1e-8; master: absolute floor `>= 0 && < 1e-8` | replace an exact 0 with 1e-8 (matches v0.98.5) | Phenotypes whose residual sum of squares falls below 1e-8; see §2 |
| logdet(H) | Sum of log(abs(v)) | NumPy: sum of log(abs(v)); C: mantissa product with exact exponent | 2.1e-14 relative; see §3 |
| Monomorphic detection | Count-based | Variance-based | Aligned (equivalent) |
| Covariates | n_cvt >= 1 | n_cvt >= 1 | Aligned (since v1.2) |
| Lambda optimizer | Brent (serial) | Golden section (batch vectorized, assumes unimodal) | < 1e-4 relative; see §6 |
| Eigendecomp library | GSL (DSYEVD only) | jlinalg vendor dispatch (DSYEVD/DSYEVR) | Large-sample support (ILP64), DSYEVR fallback |
| HWE test | Wigginton exact | Chi-squared (df=1) | Identical for large n |
| LOCO kinship | Materialized all | Streaming subtraction | Same math, lower memory |
| LOCO + external kinship | Silently uses full K | Rejects (mutual exclusion) | Correctness guard |
| Default file format | Text (`.cXX.txt`, `.eigenD.txt`) | Binary `.npy` (`--legacy-text` for text) | GEMMA files read natively |
| Early sample filtering | Kinship always n × n | Kinship at n_valid × n_valid when save_kinship=False | Memory saving only; values identical |
| LOCO + `--legacy-text` | N/A (GEMMA has no LOCO) | Honored on LOCO path — writes `.cXX.txt` / `.eigenD.txt` / `.eigenU.txt` (see §13) | Parity with standard path |
| BGEN input, `-info` | Not supported | JAMMA additions; counted allele is the first BGEN allele, float64 dosages, INFO recomputed over the analysed samples, chrX autosomal (see §14) | New input only |

---

## GEMMA Features Not Implemented

JAMMA targets full parity on the **univariate LMM workflow** — the core GWAS pipeline
that the vast majority of GEMMA users rely on. The following GEMMA features are
deliberately out of scope, either because better alternatives exist or because they
represent niche use cases.

### Not planned

| GEMMA Feature | Flag | Rationale |
|---------------|------|-----------|
| BSLMM (Bayesian sparse LMM) | `-bslmm 1/2/3` | Entirely different model class (MCMC-based). Rarely used in modern GWAS — polygenic risk score methods (LDpred2, PRS-CS) have largely replaced BSLMM for prediction. Would require a separate codebase. |
| Linear model (no random effects) | `-lm 1/2/3/4` | Trivially available via statsmodels or scipy. No kinship matrix needed — not an LMM. |
| Debug/legacy flags | `-debug`, `-legacy`, `-strict`, `-issue` | Internal GEMMA development flags, not user-facing functionality. |
| BSLMM MCMC parameters | `-w`, `-s`, `-seed`, `-rpace`, `-wpace`, `-hmin/max`, `-rmin/max`, `-pmin/max`, `-smin/max` | Only relevant if BSLMM were implemented. |
| Pace output | `-pace` | JAMMA uses progress bars with ETA instead. |
| BIMBAM genotype input | `-g`, `-a` | JAMMA reads PLINK binary and BGEN genotypes. BIMBAM is a legacy text format (~10-50x larger than PLINK binary) with no QC tooling. Convert with `plink --import-dosage file.mean.genotype --fam file.fam --make-bed --out output`. GEMMA's `-p` phenotype file is supported. |

---

## Validation Strategy

1. **Real-world data**: JAMMA matches GEMMA within tolerance on actual GWAS datasets
2. **Edge case tests**: `tests/test_hypothesis.py` verifies JAMMA's robust behavior
3. **No silent failures**: Divergences produce NaN, not silently wrong values

For full empirical validation results (small-scale and production-scale), see
[GEMMA_EQUIVALENCE.md § Empirical Results](GEMMA_EQUIVALENCE.md#empirical-results).
