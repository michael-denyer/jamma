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

#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>

enum { LMM_MAX_WORKERS = 256 };

/** The threads running one loop. Each takes the next worker number. */
typedef struct {
    void (^body)(int);
    atomic_int next_worker;
} lmm_team_t;

static void *lmm_join_team(void *arg)
{
    lmm_team_t *team = (lmm_team_t *)arg;
    team->body(atomic_fetch_add(&team->next_worker, 1));
    return NULL;
}

/**
 * Calls body(0), body(1), ... on the calling thread and up to n_workers - 1 new
 * threads. Fewer start if n_workers is above LMM_MAX_WORKERS or the system
 * refuses one. The loop still finishes, because the workers share one queue of
 * iterations.
 *
 * New threads work in a forked child. Grand Central Dispatch crashes there if
 * the parent used it, and Accelerate uses it for the parent's BLAS calls.
 */
static inline void lmm_run_workers(int n_workers, void (^body)(int))
{
    lmm_team_t team = {.body = body, .next_worker = 0};
    pthread_t threads[LMM_MAX_WORKERS - 1];
    int started = 0;
    while (started < n_workers - 1 && started < LMM_MAX_WORKERS - 1 &&
           pthread_create(&threads[started], NULL, lmm_join_team, &team) == 0) {
        started++;
    }
    lmm_join_team(&team);
    for (int t = 0; t < started; t++) pthread_join(threads[t], NULL);
}

#define LMM_THREAD_RUNTIME 1
#define PARALLEL_THREAD lmm_worker
#define PARALLEL_FOR(type, i, n, n_threads, kind)                                      \
    {                                                                                  \
        const long long lmm_end = (n);                                                 \
        __block atomic_llong lmm_next = 0;                                             \
        lmm_run_workers((n_threads), ^(int lmm_worker) {                               \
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
 * The last argument is an OpenMP schedule kind. macOS builds start their own
 * threads and hand out one iteration at a time whatever the kind. They must not
 * use OpenMP: docs/ARCHITECTURE.md says why.
 */
enum { LMM_HAS_THREADS = LMM_THREAD_RUNTIME };

#endif
