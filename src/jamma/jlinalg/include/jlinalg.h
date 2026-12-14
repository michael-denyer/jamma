/**
 * jlinalg.h -- Public C API for the JAMMA vendor BLAS/LAPACK dispatch layer.
 *
 * Declares blas_dispatch_init(), vendor-dispatch functions (dgemm_ext,
 * dsyrk_ext, dsyevd_ext, dsyevr_ext),
 * eigh driver, SNP statistics, the compile-time ISA name, and thread control.
 *
 * The C layer is a thin vendor-dispatch shim; all computation is handled
 * by vendor BLAS/LAPACK or NumPy.
 *
 * ABI version bump required if any function signature or struct layout changes.
 */

#pragma once

#include <stddef.h>             /* size_t */
#include <stdint.h>             /* int32_t, int64_t -- snp_stats output types */
#include <numpy/arrayobject.h>  /* npy_intp */

/* Bump this constant whenever the public ABI changes (new fields in
 * structs, changed function signatures, etc.). pymodule.c exposes
 * this as a Python-level integer so callers can guard against ABI mismatches. */
#define JLINALG_ABI_VERSION 22

/* ---------------------------------------------------------------------------
 * External BLAS dispatch (vendor BLAS / LAPACK discovery)
 * ---------------------------------------------------------------------------
 */

/* Fortran-style dgemm function pointer type for dlopen'd BLAS */
typedef void (*jlinalg_dgemm_ilp64_fn)(
    const char *transa, const char *transb,
    const long long *m, const long long *n, const long long *k,
    const double *alpha, const double *a, const long long *lda,
    const double *b, const long long *ldb,
    const double *beta, double *c, const long long *ldc);

/* CBLAS C-interface dgemm: handles row-major natively (no A/B swap needed).
 * Preferred over Fortran interface when available -- Accelerate/MKL can
 * choose optimal algorithm for the memory layout.
 *
 * ILP64 CBLAS (e.g. Accelerate $NEWLAPACK$ILP64) uses long (64-bit on
 * LP64 platforms like macOS arm64 and Linux x86_64). */
enum { JLINALG_CblasRowMajor = 101, JLINALG_CblasNoTrans = 111, JLINALG_CblasTrans = 112 };
enum { JLINALG_CblasUpper = 121, JLINALG_CblasLower = 122 };
typedef void (*jlinalg_cblas_dgemm_ilp64_fn)(
    int order, int transa, int transb,
    long m, long n, long k,
    double alpha, const double *a, long lda,
    const double *b, long ldb,
    double beta, double *c, long ldc);

/* Fortran dsyrk: dsyrk_(uplo, trans, n, k, alpha, a, lda, beta, c, ldc) */
typedef void (*jlinalg_dsyrk_ilp64_fn)(
    const char *uplo, const char *trans,
    const long long *n, const long long *k,
    const double *alpha, const double *a, const long long *lda,
    const double *beta, double *c, const long long *ldc);

/* CBLAS dsyrk: cblas_dsyrk(order, uplo, trans, n, k, alpha, a, lda, beta, c, ldc) */
typedef void (*jlinalg_cblas_dsyrk_ilp64_fn)(
    int order, int uplo, int trans,
    long n, long k,
    double alpha, const double *a, long lda,
    double beta, double *c, long ldc);

/* LAPACK dsyevd (Fortran): dsyevd_(jobz, uplo, n, a, lda, w, work, lwork, iwork, liwork, info) */
typedef void (*jlinalg_dsyevd_ilp64_fn)(
    const char *jobz, const char *uplo,
    const long long *n, double *a, const long long *lda,
    double *w, double *work, const long long *lwork,
    long long *iwork, const long long *liwork, long long *info);

/* LAPACKE dsyevd (C interface): handles row-major natively, no manual transpose.
 * lapack_int is int for LP64 builds, long long for MKL ILP64 (int64_t for
 * OpenBLAS ILP64).  Used as fallback when Fortran ILP64 symbols are unavailable
 * -- Fortran is preferred because its suffixed symbol names (dsyevd_64_,
 * dsyevd$NEWLAPACK$ILP64) are unambiguous for LP64/ILP64. */
enum { JLINALG_LAPACK_ROW_MAJOR = 101, JLINALG_LAPACK_COL_MAJOR = 102 };
typedef long long (*jlinalg_lapacke_dsyevd_ilp64_fn)(
    int matrix_layout, char jobz, char uplo,
    long long n, double *a, long long lda, double *w);

/* LAPACK dsyevr (Fortran): dsyevr_(jobz, range, uplo, n, a, lda, vl, vu, il, iu,
 *   abstol, m, w, z, ldz, isuppz, work, lwork, iwork, liwork, info) */
typedef void (*jlinalg_dsyevr_ilp64_fn)(
    const char *jobz, const char *range, const char *uplo,
    const long long *n, double *a, const long long *lda,
    const double *vl, const double *vu, const long long *il, const long long *iu,
    const double *abstol, long long *m, double *w, double *z, const long long *ldz,
    long long *isuppz, double *work, const long long *lwork,
    long long *iwork, const long long *liwork, long long *info);

/** MKL dsyrdb (Fortran): successive band reduction of a symmetric matrix to
 * tridiagonal form. With jobz 'V' the orthogonal matrix overwrites a. */
typedef void (*jlinalg_dsyrdb_ilp64_fn)(
    const char *jobz, const char *uplo,
    const long long *n, const long long *kd, double *a, const long long *lda,
    double *d, double *e, double *tau, double *z, const long long *ldz,
    double *work, const long long *lwork, long long *info);

/** LAPACK dstedc (Fortran): divide and conquer on a symmetric tridiagonal
 * matrix. With compz 'I' the tridiagonal matrix's own eigenvectors fill z. */
typedef void (*jlinalg_dstedc_ilp64_fn)(
    const char *compz, const long long *n, double *d, double *e,
    double *z, const long long *ldz, double *work, const long long *lwork,
    long long *iwork, const long long *liwork, long long *info);

/* Initialise external BLAS dispatch: discovers system BLAS and pip MKL,
 * then selects the best candidate.
 * Called from jlinalg_init().
 * Returns 0 always (discovery failure is not fatal -- falls back to numpy). */
int blas_dispatch_init(void);

/* Returns a string identifying the active dgemm backend. Only an ILP64
 * backend is ever wired, so this is one of "MKL-ILP64", "OpenBLAS-ILP64",
 * "Accelerate-ILP64", "system-BLAS-ILP64", or "numpy-fallback".
 * Never returns NULL. */
const char *blas_backend_name(void);

/* Returns 1 if the external dgemm uses ILP64 (64-bit integer) parameters,
 * 0 if LP64 (32-bit integer) or no external dgemm was found. */
int blas_is_ilp64(void);

/* Returns 1 if an external dgemm was discovered (vendor BLAS), 0 otherwise.
 * pymodule.c exports this as blas_has_dgemm: py_dgemm raises RuntimeError
 * when it is 0, so the Python layer routes dgemm to NumPy instead. */
int blas_has_external(void);

/* ---------------------------------------------------------------------------
 * Vendor-dispatch dsyrk / dsyevd / dsyevr API
 * ---------------------------------------------------------------------------
 */

/**
 * Vendor-dispatch dsyrk: C = X @ X.T + beta*C on the lower triangle.
 * A nonzero mirror then copies the lower triangle onto the upper. Zero leaves
 * the upper triangle undefined, for a caller that mirrors once after several
 * updates. Routes to vendor dsyrk and aborts when none is wired, so callers
 * check blas_has_dsyrk() first.
 */
void jlinalg_dsyrk_ext(npy_intp N, npy_intp K,
                     const double *X, npy_intp ldx,
                     double *C, npy_intp ldc, double beta, int mirror);

/* Returns 1 if vendor dsyrk is available (CBLAS or Fortran dsyrk resolved), 0 otherwise. */
int blas_has_dsyrk(void);

/* Returns 1 if vendor dsyevd is available, 0 otherwise. */
int blas_has_dsyevd(void);

/* Returns 1 if vendor dsyevr is available, 0 otherwise. */
int blas_has_dsyevr(void);

/** Returns 1 if vendor dsyrdb and dstedc are both wired (MKL only), 0 otherwise. */
int blas_has_eigh_factored(void);

/* Returns 1 if LAPACKE C interface for dsyevd is available (MKL).
 * When true, jlinalg_dsyevd_ext uses row-major LAPACKE -- no transpose needed. */
int blas_has_lapacke_dsyevd(void);

/* Return codes for vendor-dispatch functions.
 *
 * These sentinels live at -1001..-1005, deliberately far below any value
 * LAPACK returns in its `info` argument. LAPACK reports an illegal argument i
 * as info = -i (a small negative), and a convergence failure as a small
 * positive i. The wrappers pass that raw info straight back to the caller, so
 * the sentinel band must not overlap the LAPACK negative range, or a genuine
 * "illegal argument -1" would read as JLINALG_EXT_ALLOC_FAIL and a "-2" as
 * JLINALG_EXT_UNAVAILABLE. That collision once made eigh.c fall through to
 * DSYEVR (or the NumPy fallback) on a real ABI bug instead of surfacing it. */
#define JLINALG_EXT_SUCCESS             0   /* Operation succeeded */
#define JLINALG_EXT_ALLOC_FAIL      -1001   /* Workspace allocation failed */
#define JLINALG_EXT_UNAVAILABLE     -1002   /* No vendor routine available -- use numpy fallback */
#define JLINALG_EXT_COUNT_MISMATCH  -1003   /* DSYEVR returned fewer eigenvalues than expected (ABI mismatch) */
#define JLINALG_EXT_BAD_STRIDE      -1004   /* Caller passed ldk != N or ldz != N (padded stride unsupported) */

/* Largest LAPACK argument index the wrappers can plausibly report as info = -i.
 * DSYEVR takes ~20 arguments; 100 is a comfortable ceiling. The sentinels must
 * stay strictly below -JLINALG_LAPACK_MAX_ARG so raw LAPACK info can never
 * alias one. Enforced at compile time below. */
#define JLINALG_LAPACK_MAX_ARG 100

_Static_assert(JLINALG_EXT_ALLOC_FAIL < -JLINALG_LAPACK_MAX_ARG &&
                   JLINALG_EXT_UNAVAILABLE < -JLINALG_LAPACK_MAX_ARG &&
                   JLINALG_EXT_COUNT_MISMATCH < -JLINALG_LAPACK_MAX_ARG &&
                   JLINALG_EXT_BAD_STRIDE < -JLINALG_LAPACK_MAX_ARG,
               "jlinalg sentinels must not overlap the LAPACK info argument range");

/* Vendor-dispatch dsyevd for eigh.
 * Routes to vendor dsyevd when available, else returns JLINALG_EXT_UNAVAILABLE.
 * K: N x N row-major symmetric matrix (overwritten with eigenvectors in row-major on success).
 * eigenvalues: N doubles, ascending on success.
 * Returns JLINALG_EXT_SUCCESS, JLINALG_EXT_UNAVAILABLE, JLINALG_EXT_ALLOC_FAIL,
 * positive LAPACK info on convergence failure, or negative info (-i) when
 * LAPACK reports argument i illegal (an ABI/logic bug, surfaced not swallowed). */
int jlinalg_dsyevd_ext(npy_intp N, double *K, npy_intp ldk,
                     double *eigenvalues);

/* Vendor-dispatch dsyevr for eigh (memory-pressure fallback).
 * DSYEVR uses O(N) workspace vs O(N^2) for DSYEVD.  Writes eigenvectors
 * into a separate Z buffer (does not overwrite K).
 * K: N x N row-major symmetric matrix (lower triangle used, overwritten).
 * eigenvalues: N doubles, ascending on success.
 * eigenvectors: N x N row-major output, eigenvectors as columns.
 * Returns JLINALG_EXT_SUCCESS, JLINALG_EXT_UNAVAILABLE, JLINALG_EXT_ALLOC_FAIL,
 * positive LAPACK info on convergence failure, or negative info (-i) when
 * LAPACK reports argument i illegal (an ABI/logic bug, surfaced not swallowed). */
int jlinalg_dsyevr_ext(npy_intp N, double *K, npy_intp ldk,
                     double *eigenvalues,
                     double *eigenvectors, npy_intp ldz);

#define JLINALG_EIGH_FACTORED_MIN_N 4

/**
 * jlinalg_eigh_factored_ext -- eigenvalues of symmetric K and the two factors
 * of its eigenvector matrix U = Q S, without forming the product.
 *
 * Runs vendor dsyrdb then dstedc. Q is the orthogonal matrix of the reduction
 * to tridiagonal T, and S holds the eigenvectors of T. The band width kd is
 * clamped to [2, N - 2]: MKL's dsyrdb returns info 0 with a wrong Q at band
 * widths 1 and N - 1, so N below JLINALG_EIGH_FACTORED_MIN_N has no valid
 * width and returns JLINALG_EXT_UNAVAILABLE.
 *
 * K: N x N row-major symmetric, lower triangle read. On success it holds Q
 *    transposed: K[j*N + i] is row i, column j of Q.
 * eigenvalues: N doubles, ascending on success.
 * S: N x N output, S transposed in the same layout as K.
 *
 * Every workspace is allocated before K is written, so K is unmodified when
 * the return value is JLINALG_EXT_UNAVAILABLE or JLINALG_EXT_ALLOC_FAIL.
 *
 * Returns JLINALG_EXT_SUCCESS, JLINALG_EXT_UNAVAILABLE, JLINALG_EXT_ALLOC_FAIL,
 * positive LAPACK info on convergence failure, or negative info (-i) when
 * LAPACK reports argument i illegal.
 */
int jlinalg_eigh_factored_ext(npy_intp N, npy_intp kd, double *K,
                              double *eigenvalues, double *S);

/* ---------------------------------------------------------------------------
 * Full-signature vendor dgemm dispatch
 * ---------------------------------------------------------------------------
 * These are the correct entry points for callers that need transpose flags,
 * custom leading dimensions, or alpha/beta.
 *
 * Row-major convention: C(M x N) = alpha * op(A)(M x K) * op(B)(K x N) + beta * C
 * transa/transb: 0 = no transpose, 1 = transpose.
 *
 * When no vendor BLAS is wired, jlinalg_dgemm_ext aborts, so callers check
 * blas_has_external() first.
 */

/* C = op(A) * op(B), zeroes C first. */
void jlinalg_dgemm_ext(npy_intp M, npy_intp N, npy_intp K,
                     const double *A, npy_intp lda,
                     const double *B, npy_intp ldb,
                     double *C, npy_intp ldc,
                     int transa, int transb);

/* ---------------------------------------------------------------------------
 * Thread control API
 * ---------------------------------------------------------------------------
 * jlinalg_get_n_threads: returns current thread count.
 * jlinalg_set_n_threads: sets thread count.  Returns previous count, or -1 on error.
 */
int  jlinalg_get_n_threads(void);
int  jlinalg_set_n_threads(int n);

/* ---------------------------------------------------------------------------
 * eigh status struct (populated during eigh, checked by py_eigh for warnings)
 * ---------------------------------------------------------------------------
 */
typedef struct {
    int vendor_lapack_skipped;   /* 1 if vendor LAPACK (dsyevd/dsyevr) alloc failed */
    int driver_used;             /* 1 = DSYEVD ran, 2 = DSYEVR ran, 0 = neither (numpy fallback) */
} jlinalg_eigh_status_t;

/* jlinalg_eigh_status_t.driver_used values. */
#define JLINALG_DRIVER_NONE   0
#define JLINALG_DRIVER_DSYEVD 1
#define JLINALG_DRIVER_DSYEVR 2

/* ---------------------------------------------------------------------------
 * eigh function declaration (vendor LAPACK eigendecomposition)
 * ---------------------------------------------------------------------------
 */

/**
 * jlinalg_eigh_c -- compute all eigenvalues and eigenvectors of symmetric K.
 *
 * K is N x N, row-major, lower triangle used. K is overwritten as scratch.
 * eigenvalues: caller-allocated N doubles (ascending order on return).
 * eigenvectors: caller-allocated N x N doubles, row-major. U[:,j] is the
 *               eigenvector for eigenvalues[j].
 * require_dsyevr: when nonzero, run DSYEVR only. The plan that decided a
 *                DSYEVR-sized memory footprint owns this call, so the driver
 *                that runs must match the one that was budgeted for; without
 *                vendor DSYEVR the call returns JLINALG_EXT_UNAVAILABLE
 *                rather than running DSYEVD.
 * status: if non-NULL, populated with diagnostic flags, including which
 *         driver ran (status->driver_used).
 * ldk, ldz: must equal N. Padded strides are rejected with JLINALG_EXT_BAD_STRIDE.
 *
 * Returns 0 on success, JLINALG_EXT_UNAVAILABLE if no vendor LAPACK (or no
 * vendor DSYEVR with require_dsyevr set),
 * JLINALG_EXT_ALLOC_FAIL on allocation failure, JLINALG_EXT_BAD_STRIDE if
 * ldk != N or ldz != N, positive i on convergence failure, negative -i on
 * LAPACK illegal-argument error.
 */
int jlinalg_eigh_c(npy_intp N,
                 double *K, npy_intp ldk,
                 double *eigenvalues,
                 double *eigenvectors, npy_intp ldz,
                 int require_dsyevr,
                 jlinalg_eigh_status_t *status);

/* ---------------------------------------------------------------------------
 * snp_stats: single-pass per-SNP statistics (mean, variance, miss, HWE)
 * ---------------------------------------------------------------------------
 */
void snp_stats_chunk_f32(const float *data, npy_intp n_samples, npy_intp n_snps_chunk,
                         double *means, npy_intp *miss_counts, double *variances,
                         int64_t *n_aa, int64_t *n_ab, int64_t *n_bb, int compute_hwe,
                         int is_fortran);
void snp_stats_chunk_f64(const double *data, npy_intp n_samples, npy_intp n_snps_chunk,
                         double *means, npy_intp *miss_counts, double *variances,
                         int64_t *n_aa, int64_t *n_ab, int64_t *n_bb, int compute_hwe,
                         int is_fortran);

/* ---------------------------------------------------------------------------
 * Initialisation and introspection
 * ---------------------------------------------------------------------------
 */

/**
 * jlinalg_init -- Initialise the thread count and vendor BLAS dispatch.
 * Idempotent (guarded by a static flag).
 *
 * Returns: 0 on success.
 */
int jlinalg_init(void);

/**
 * jlinalg_isa_name -- Return the SIMD ISA the extension was compiled for.
 *
 * Returns: "AVX2" when built with __AVX2__, "NEON" with __ARM_NEON,
 * otherwise "generic" (never NULL).
 */
const char *jlinalg_isa_name(void);
