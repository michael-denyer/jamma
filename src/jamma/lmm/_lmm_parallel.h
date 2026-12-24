#ifndef JAMMA_LMM_PARALLEL_H
#define JAMMA_LMM_PARALLEL_H

#if defined(_OPENMP)

#include <omp.h>

#define LMM_THREAD_RUNTIME 1
#define LMM_PRAGMA(text) _Pragma(#text)
#define PARALLEL_THREAD omp_get_thread_num()
#define PARALLEL_FOR(type, i, n, n_threads, kind)                                      \
    LMM_PRAGMA(omp parallel for schedule(kind) num_threads(n_threads))                 \
    for (type i = 0; i < (n); i++) {
#define END_PARALLEL_FOR }

#elif defined(__APPLE__) && defined(__BLOCKS__)

#include <dispatch/dispatch.h>
#include <stdatomic.h>

#define LMM_THREAD_RUNTIME 1
#define PARALLEL_THREAD ((int)lmm_worker)
#define PARALLEL_FOR(type, i, n, n_threads, kind)                                      \
    {                                                                                  \
        const long long lmm_end = (n);                                                 \
        __block atomic_llong lmm_next = 0;                                             \
        dispatch_apply((size_t)(n_threads), DISPATCH_APPLY_AUTO, ^(size_t lmm_worker) { \
            (void)lmm_worker;                                                          \
            for (;;) {                                                                 \
                const long long lmm_i =                                                \
                    atomic_fetch_add_explicit(&lmm_next, 1, memory_order_relaxed);     \
                if (lmm_i >= lmm_end) break;                                           \
                type i = (type)lmm_i;
#define END_PARALLEL_FOR                                                               \
            }                                                                          \
        });                                                                            \
    }

#else

#define LMM_THREAD_RUNTIME 0
#define PARALLEL_THREAD 0
#define PARALLEL_FOR(type, i, n, n_threads, kind) for (type i = 0; i < (n); i++) {
#define END_PARALLEL_FOR }

#endif

/**
 * Whether the loop below can use more than one thread.
 *
 *   PARALLEL_FOR(Py_ssize_t, j, n, n_threads, dynamic)
 *       int tid = PARALLEL_THREAD;
 *       ...
 *   END_PARALLEL_FOR
 *
 * The body runs once for every j in [0, n), on at most n_threads threads.
 * PARALLEL_THREAD is in [0, n_threads) and no two running bodies share it, so
 * it can index per-thread scratch. `continue` works; `return`, `break` and
 * `goto` out of the body do not.
 *
 * The last argument is an OpenMP schedule kind. macOS builds use Grand Central
 * Dispatch, which hands out one iteration at a time whatever the kind. They must
 * not use OpenMP: docs/ARCHITECTURE.md says why.
 */
enum { LMM_HAS_THREADS = LMM_THREAD_RUNTIME };

#endif
