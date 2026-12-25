# Matrix writer formal verification

| Target | Threads and shared state | Wait and wake | Terminal ownership | Verdict |
| --- | --- | --- | --- | --- |
| Native writer, [`write_native_matrix`](../src/jamma/io/_native_matrix_writer.py#L38) | Foreground and 1/2/3 executor workers; pending Future/buffer deque, next block, output order | `future.result()` waits for completion; shutdown waits for borrowed arguments | Every submitted block is written or released, then foreground closes file | Passes with the completion barrier; the original executor violates `JoinedAtReturn` during shutdown interruption |
| Publication, [`AtomicOutput.__exit__`](../src/jamma/utils/atomic_publish.py#L101) | Foreground alone owns temporary file | No application wait | Publish complete success or discard failure | Included in writer model; premature publication mutation fails |

`tla/MatrixWriter.tla` follows the calling code. Library Future/executor operations are atomic transitions. `pc="wait"` represents Future blocking. Completion enables the next foreground step. The shared executor's completion Condition needs its own protocol model; this writer model assumes that contract. Pending references and worker references alias the same buffer, while each worker has exclusive mutation rights until completion.

The model checks types, buffer ownership, queue membership, FIFO output, formatting error order, no output after errors, complete publication, publication of every write without an error, a closed file and no outstanding borrows at return, and eventual result/shutdown return. Foreground and worker steps have weak fairness; interrupts have no fairness. Each submitted formatter eventually terminates. This is an eager function, so foreground fairness excludes the caller voluntarily abandoning its execution forever.

Boundary cases cover 0/1/3/5 blocks; 1/2/3 workers; 1/2 slots and the shipped `2*workers` slot count; no formatting failure; failure at every block; and a later failure at block 3. Submission/allocation failure, write failure and interrupts may occur at the corresponding foreground phases. Shutdown may be interrupted while workers run. Smaller slot counts are hypothetical reductions. Effective worker count 1 and empty inputs use serial code in production. These rows test the calling-protocol design rather than reachable executor configurations.

## Counterexample and reproduction

Before the fix, a worker starts after submission. A submission or formatting failure enters shutdown. SIGINT interrupts `ThreadPoolExecutor.shutdown(wait=True)` while that worker still formats. The exception exits the file scope and returns to the caller with the matrix still borrowed. The reduced model trace is `Submit`, `ExternalError`, `Start`, `Shutdown`, `AbortJoin`, `Close`. `JoinedAtReturn` fails. In the current writer, `write_native_matrix` submits formatting tasks, consumes their results in order, and shuts down the pool in its `finally` block. The output file then closes and `AtomicOutput.__exit__` publishes or discards the temporary file.

This occurs at the shipped configuration, with 2 workers and 4 slots, and needs no reduced slot count. `tests/test_native_matrix_writer_interrupt.py` uses actual executor threads, a blocked formatter and actual SIGINT observed during shutdown. Before the fix it failed with `writer returned while formatter borrowed matrix`. After the fix it passed. The prior destination survives both paths.

The fix uses `JoiningThreadPoolExecutor` to record task completion separately from thread join, drain the borrows despite interrupts, then reraise the interrupt. Repeated joins alone cannot establish this on affected CPython versions, where an interrupted join can mark a still-running thread stopped.

## Assumptions and limits

This model checks block identities, not floating-point formatting, buffer capacities, short writes, disk durability or memory ordering below library synchronization. Input matrices remain stable. Ordinary cleanup succeeds, and no hostile process replaces sibling temporary paths. File close and publication errors collapse to unsuccessful publication. The model does not prove removal succeeds when the OS rejects cleanup. The process writer fallback and asynchronous exceptions inside shared-executor submission bookkeeping require separate checks.

The commands that recheck this model are in [TESTING.md](TESTING.md#4-formal-models). The deliberate bugs its checks must catch are listed in `tla/MatrixWriter.mutations`.
