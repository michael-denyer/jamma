# Joining thread pool formal verification

| Target | Threads and shared variables | Wait and wake contract | Terminal state and resources | Verdict |
| --- | --- | --- | --- | --- |
| `src/jamma/core/thread_pool.py::JoiningThreadPoolExecutor` | One submit/shutdown caller; one, two or three executor workers. `_completion` mutex, `_outstanding` dictionary mapping unique tokens to pending/running, executor queue and worker PCs. Token absence means settled. The model's new/settled distinction is ghost history. | Shutdown checks the dictionary under Condition, enters an explicit wait PC and releases the lock. A settlement notifies all waiters. Spurious wakeups and SIGINT can also leave wait; shutdown reacquires and checks again. | Closed scope. Each callable's arguments stay borrowed until its finally settlement; pending cancellations must prevent a wrapper borrowing after its token disappears. | Every configuration passes. |

## Source correspondence

In `src/jamma/core/thread_pool.py::JoiningThreadPoolExecutor.submit`,
registration adds a pending token under Condition. Enqueue is an unlocked library
operation, `super().submit`. A failed submit can happen after enqueue and race a
wrapper that starts running. The `except BaseException` path removes only pending
tokens. A running callable remains outstanding until the `finally` block of
`src/jamma/core/thread_pool.py::JoiningThreadPoolExecutor.submit.run` settles it.

The wrapper, `run`, acquires Condition. An absent token raises CancelledError
before borrowing arguments; otherwise it atomically changes the dictionary value
to running. Settlement,
`src/jamma/core/thread_pool.py::JoiningThreadPoolExecutor.submit.settle`, removes
the token and notifies under one Condition critical section. Repeated pop of an absent token
is idempotent, so the counter's duplicate-decrement hazard is eliminated by the
dictionary representation.

The pending-cancellation barrier in
`src/jamma/core/thread_pool.py::JoiningThreadPoolExecutor.shutdown` removes
pending entries before calling the library's cancel operation,
`super().shutdown`. A SIGINT inside Future.cancel
can skip its callbacks; because pending tokens were already removed, that cannot
strand shutdown's outstanding set. The model separates this Condition critical
section from the unlocked library cancel phase and permits interruption between
them. Claimed but still pending wrappers recheck token membership under Condition
before they run.

Shutdown's while-loop and wait are in the same method. Its
`except KeyboardInterrupt` handler retries cleanup, and the method raises the
saved interrupt only after all borrowed callables have completed. The model records one interrupt; finite
repeated interruptions have the same retry transition. Infinite interruptions
are outside its termination assumption.

## Checked cases

`submit-error` permits success or failure at every item. Failures can occur
between registration/enqueue and return, before or after a worker claims or
starts its wrapper. `cancel` exercises shutdown's pending-token barrier and
library Future cancellation. Every configuration permits early close, spurious
wakeups and interrupted shutdown.

The checked invariants are `TypeOK`, `TokensExact`, `Ownership`,
`BorrowedRunning`, `NoBorrowAfterRelease` and `NoLeak`. Liveness checks require
blocking shutdown to return, and require whole-drive termination when the caller
eventually closes. The token dictionary must exactly describe the pending and
running jobs, with at most one worker borrowing each job.

## Fairness

A diagnostic `weak-mutex-starvation` copy changed strong acquisition fairness to
weak fairness. TLC emitted a pure starvation cycle: the main thread repeatedly
wakes spuriously, acquires Condition, checks, and waits again, while a worker in
settle-lock never acquires it. The source contains no missing notification in
that trace. Therefore `MutexFairness` explicitly gives each worker's mutex
acquisition strong fairness. Other real thread steps use weak fairness, and
spurious wakes, interrupts and caller close choices are not fair. The helper's
safety properties do not depend on this scheduling assumption.

## Runtime checks and limits

`tests/test_chunk_pipeline_interrupt.py` checks the caller's BLAS lifetime with a
real SIGINT delivered during cleanup. The writer interruption and cancellation
regressions cover the other caller and the interrupted Future.cancel path.
`tests/test_joined_pool_submit_failure.py` injects an OS worker-start failure
after enqueue, then starts a real subsequent worker. The abandoned wrapper
rejects its borrow when the old queue entry is eventually dequeued.

One caller owns submit and shutdown, as both production scopes do. Library
Future and executor queue internals are atomic abstractions. The model does not
verify Python's native mutex memory ordering, the GIL, native C call safety,
external threads cancelling Futures independently of shutdown, or arbitrary
concurrent submitters. Library cancellation callbacks are redundant for the two
callers' shutdown paths after the pending-token barrier.

The model checks `wait=True`, which both callers use when releasing borrowed
arguments. `wait=False` explicitly permits ongoing work and is outside that
resource-release guarantee. Callables eventually return or raise, and the OS
keeps the interpreter alive. Python exceptions leave a Condition context through
its normal unlock path; there is no longjmp or os._exit in the helper.

Allocations under Condition are the two dictionary assignments in `submit` and
the two dictionary comprehensions in `shutdown`. Submit allocation or
thread-start failure is represented by the cancellation path. The proof assumes
shutdown's cleanup allocations succeed; a MemoryError in either dictionary
comprehension is not handled by the KeyboardInterrupt retry and is outside this
proof. Similar catastrophic failures during exception construction, Condition
machinery, and interpreter teardown are not claimed safe.

The commands that recheck this model are in [TESTING.md](TESTING.md#4-formal-models). The deliberate bugs its checks must catch are listed in `tla/JoiningThreadPool.mutations`.
