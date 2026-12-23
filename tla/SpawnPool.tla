---------------------------- MODULE SpawnPool ----------------------------
EXTENDS Naturals, Sequences, FiniteSets, TLC
(***************************************************************************
Source: src/jamma/io/_parallel_text.py::temp_dir_beside,
src/jamma/io/_parallel_text.py::run_spawn_pool,
src/jamma/io/matrix_reader.py::read_matrix_parallel and
src/jamma/io/matrix_writer.py::write_matrix_parallel. Source read at eeca6d79.
Each task runs in its own process and sends its outcome through its own pipe.
A worker here is one of the n_workers places for a process; an idle one has no
process. Process start, pipe and kill are atomic transitions. Each worker
borrows one disjoint memmap slice. Parent polling is a real timeout, not a
fairness-free spurious wake. A fatal worker exit loses its result.
Without the poll the parent waits for that result for ever, a liveness
violation; SpawnPool.mutations lists it with the other bugs the properties
detect.
Stop needs no assumption that a worker obeys a signal or frees a lock: the
parent sends SIGKILL, which no process can catch, and shares no lock with a
worker. Two mutations restore the Pool shutdown that lacked each property.
Assume finite parsing/formatting, one parent, no task-pickling/IPC failure or
further SIGINT during kill/join.
No handwritten mutex, allocation under lock, longjmp or condition variable.
Normal close is after draining; caller interruption can abort from any wait.
***************************************************************************)
CONSTANTS Items, Workers, FailAt
W == 1..Workers
I == 1..Items
VARIABLES pc, status, job, worker, delivered, stopped, resources
pool == <<status, job, worker>>
parent == <<pc, delivered, stopped, resources>>
vars == <<parent, pool>>
Init == /\ pc = "wait"
        /\ status = [i \in I |-> "queued"]
        /\ job = [w \in W |-> 0]
        /\ worker = [w \in W |-> "idle"]
        /\ delivered = <<>> /\ stopped = FALSE /\ resources = "parent"
TypeOK == /\ pc \in {"wait","terminate","join","closed"}
          /\ status \in [I -> {"queued","running","ok","error","lost","consumed","freed"}]
          /\ job \in [W -> 0..Items]
          /\ worker \in [W -> {"idle","running","dead","closed"}]
          /\ delivered \in Seq(I) /\ stopped \in BOOLEAN
          /\ resources \in {"parent","freed"}
Own == /\ \A w \in W : (worker[w] = "running") <=> (job[w] \in I)
       /\ \A w,v \in W : (job[w] # 0 /\ job[w] = job[v]) => w = v
       /\ \A i \in I : status[i] = "running" => \E w \in W : job[w] = i
Order == delivered = [k \in 1..Len(delivered) |-> k]
NoLeak == pc = "closed" =>
          (resources = "freed" /\ \A w \in W : worker[w] = "closed")

Acquire(w) == /\ pc = "wait" /\ worker[w] = "idle" /\ ~stopped
              /\ \E i \in I :
                  /\ status[i] = "queued"
                  /\ \A j \in 1..(i-1) : status[j] # "queued"
                  /\ status' = [status EXCEPT ![i] = "running"]
                  /\ job' = [job EXCEPT ![w] = i]
                  /\ worker' = [worker EXCEPT ![w] = "running"]
              /\ UNCHANGED parent
\* A running worker gives up its job with `result` and becomes `state`.
Leave(w, result, state) ==
    /\ worker[w] = "running" /\ ~stopped
    /\ status' = [status EXCEPT ![job[w]] = result]
    /\ job' = [job EXCEPT ![w] = 0]
    /\ worker' = [worker EXCEPT ![w] = state]
    /\ UNCHANGED parent
Finish(w) == Leave(w, "ok", "idle")
Fail(w) == job[w] \in FailAt /\ Leave(w, "error", "idle")
Die(w) == job[w] \in FailAt /\ Leave(w, "lost", "dead")
Receive == /\ pc = "wait" /\ Len(delivered) < Items
           /\ LET i == Len(delivered)+1 IN
                /\ status[i] = "ok"
                /\ delivered' = Append(delivered, i)
                /\ status' = [status EXCEPT ![i] = "consumed"]
           /\ UNCHANGED <<pc, job, worker, stopped, resources>>
\* The parent leaves its wait to terminate the pool.
Abort == /\ pc = "wait" /\ pc' = "terminate"
         /\ UNCHANGED <<pool, delivered, stopped, resources>>
Raise == /\ Len(delivered) < Items /\ status[Len(delivered)+1] = "error"
         /\ Abort
Poll == (\E w \in W : worker[w] = "dead") /\ Abort
Interrupt == Abort
End == Len(delivered) = Items /\ Abort
Terminate == /\ pc = "terminate" /\ stopped' = TRUE /\ pc' = "join"
             /\ UNCHANGED <<pool, delivered, resources>>
Stop(w) == /\ stopped /\ worker[w] # "closed"
           /\ worker' = [worker EXCEPT ![w] = "closed"]
           /\ status' = IF job[w] = 0 THEN status ELSE [status EXCEPT ![job[w]] = "freed"]
           /\ job' = [job EXCEPT ![w] = 0]
           /\ UNCHANGED parent
Join == /\ pc = "join"
        /\ \A w \in W : worker[w] = "closed"
        /\ pc' = "closed" /\ resources' = "freed"
        /\ status' = [i \in I |-> IF status[i] = "consumed" THEN "consumed" ELSE "freed"]
        /\ UNCHANGED <<job, worker, delivered, stopped>>
Done == /\ pc = "closed" /\ UNCHANGED vars
Next == Done \/ Receive \/ Raise \/ Poll \/ Interrupt \/ End \/ Terminate \/ Join \/
        (\E w \in W : Acquire(w) \/ Finish(w) \/ Fail(w) \/ Die(w) \/ Stop(w))
Fair == /\ WF_vars(Receive) /\ WF_vars(Raise) /\ WF_vars(Poll)
        /\ WF_vars(End) /\ WF_vars(Terminate) /\ WF_vars(Join)
        /\ \A w \in W : WF_vars(Acquire(w)) /\ WF_vars(Finish(w)) /\ WF_vars(Stop(w))
Closed == <> (pc = "closed")
Spec == Init /\ [][Next]_vars /\ Fair
=============================================================================
