# Spawn text pool verification

`run_spawn_pool` starts one process per task, at most `n_workers` at once, and
gives each its own pipe for its outcome. It shares no lock with a worker. It
waits on the pipes for 0.1 seconds at a time and checks exit codes in between. A
timeout does not fail a slow task. A worker that exits without an outcome raises
`RuntimeError`. Before temporary files are removed, the parent sends SIGKILL to
every live worker, which no process can catch, and joins it. JAMMA's
workers install no SIGTERM handler, so SIGKILL skips no cleanup.

It does not use `multiprocessing.Pool`, which can wait forever in three ways:

- `Pool.imap` replaces a worker that exits but never supplies the lost task's
  result. This happens after `SystemExit`, `os._exit` with any code, and an abrupt
  native or operating-system termination.
- `Pool.terminate` sends SIGTERM once and then joins. On macOS, a SIGTERM that
  arrives before a new process has finished `exec` runs the parent's Python-level
  handler, if it has one, and is lost. Pool may have just started that process to
  replace a dead worker.
- `Pool.terminate` takes the task queue's read lock, which an idle worker holds
  while it waits for work. If an idle worker is killed, for example by the
  kernel's out-of-memory killer, the lock is never released. This one needs no
  signal handler.

`concurrent.futures.ProcessPoolExecutor` also sends one SIGTERM and then joins.
An interrupt waits for its running tasks to finish, and a worker's `SystemExit`
is raised in the parent.

## Target and source mapping

| Target | Actors / wait | Ownership | Verdict |
|---|---|---|---|
| Spawn matrix I/O | Parent and 1, 2 or 3 processes; outcome wait with timeout | Each task borrows a disjoint memmap slice; parent retains files until every worker is joined | PASS |

`Acquire` maps to `process.start` in
`src/jamma/io/_parallel_text.py::run_spawn_pool`. `Finish`, `Fail` and `Die` map
to the worker functions passed by
`src/jamma/io/matrix_reader.py::read_matrix_parallel` and
`src/jamma/io/matrix_writer.py::write_matrix_parallel`. `Receive` and `Poll` map
to `src/jamma/io/_parallel_text.py::_receive`, which returns an outcome or
reports a dead worker, and `Terminate`, `Stop` and `Join` to
`src/jamma/io/_parallel_text.py::_stop`. The code reads each pipe as soon as it is
ready. `Receive` takes outcomes in task order because that is how the code picks
the error to raise. Without `Poll`, the failing trace claims
items 1 and 2, completes item 1, loses item 2 when its worker exits, consumes
item 1, and then stutters waiting for item 2 forever. No other worker can
supply that result. The timeout and exit-code check escape that wait.

## Checks and boundaries

The matrix checks `TypeOK`, `Own`, `Order`, `NoLeak` and eventual `Closed`.
It covers item counts 0, 1, 3 and 5 and worker counts 1, 2 and 3, with normal
completion, ordinary task errors and worker exit enabled at every item.
The reader/writer cap defaults at 32 workers; the three-worker model checks
the same protocol but does not exhaust a 32-process instance. Pipes and process
start, kill and join are abstract atomic operations. Parent
interruption can abort any result wait. There is no handwritten mutex or
condition variable in this caller.

## Reproduction and limits

`tests/test_spawn_pool_exit.py` isolates the call in a process that has its own
SIGTERM handler, bounds the wait, and verifies that no child survives. It forces
worker exits with codes zero and seven and through `SystemExit`, a worker that
ignores SIGTERM, the death of a worker whose task is done, and a Ctrl-C.

The lost SIGTERM was measured on 2026-12-23 with a Python-level handler in the
parent: 12 of 60 new processes survived an immediate SIGTERM on macOS with
Python 3.12.13, and 0 of 60 on Linux aarch64 with Python 3.12.16, where CPython
starts processes with `vfork`. With the default action, none survived on either.

The model assumes finite task computation and functioning IPC for ordinary task
results. It does not verify CPython's process start, task pickling, catastrophic
allocation failures or repeated signals inside the exception handler's
kill/join. An interrupt inside `process.start`, after the child has its task and
before the parent has recorded its process id, leaves that worker to finish its
task alone. The model checks task and file lifetime
rather than operating-system file descriptor accounting. An earlier failing
task may be skipped when a later worker dies; no ordered error guarantee is
claimed for abrupt worker death. Numerical results and memory ordering below
library synchronization remain outside these models.

The commands that recheck this model are in [TESTING.md](TESTING.md#4-formal-models). The deliberate bugs its checks must catch are listed in `tla/SpawnPool.mutations`.
