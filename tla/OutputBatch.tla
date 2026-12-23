---- MODULE OutputBatch ----
(* Copyright (c) 2026 Michael Denyer
   SPDX-License-Identifier: GPL-3.0-only

   Publication protocol of OutputBatch:
   src/jamma/utils/atomic_publish.py::OutputBatch.stage,
   src/jamma/utils/atomic_publish.py::OutputBatch.__exit__,
   src/jamma/utils/atomic_publish.py::OutputBatch._commit,
   src/jamma/utils/atomic_publish.py::_warn_unsettled_outputs,
   src/jamma/utils/atomic_publish.py::_warn_about_leftovers,
   src/jamma/utils/atomic_publish.py::_save_original,
   src/jamma/utils/atomic_publish.py::_restore,
   src/jamma/utils/atomic_publish.py::_TrackedFile.capture,
   src/jamma/utils/atomic_publish.py::_TrackedFile.verify,
   src/jamma/utils/atomic_publish.py::_TrackedFile.discard,
   src/jamma/utils/atomic_publish.py::_entry,
   src/jamma/utils/atomic_publish.py::_may_exist,
   src/jamma/utils/atomic_publish.py::unlink_quietly and
   src/jamma/utils/atomic_publish.py::_LINK_UNAVAILABLE.
   Callers: src/jamma/utils/atomic_publish.py::staged_outputs from
   src/jamma/pipeline_phenotype_loop.py::run_phenotype_loop and
   src/jamma/lmm/runner_numpy.py::run_association,
   src/jamma/kinship/io.py::write_loco_kinship_matrices, and the LOCO eigen
   writers src/jamma/lmm/loco_eigen.py::_cached_source.save_then_read and
   src/jamma/lmm/loco_eigen.py::_computed_eigen_pairs.
   Source read at 86d8fdcb.

   One publishing thread runs __exit__ for N targets. dir maps each name to
   a file identity: target T, stage S, and one backup name B per target that
   a hard link, a reservation from open("xb") and a renamed-aside original
   share. ready, undo and oid are the in-memory _staged/ready/undo state;
   named holds every path that a warning, rollback note or the raised
   exception names; the ghost rbHurt holds the targets whose restore a fault
   or interrupt in rollback disturbed. Each system call and each undo or
   ready update is its own step; a check followed by the act that relies on
   it is two steps.

   Properties: TypeOK; NoSilentLoss, no owed original is lost before the
   commit completes, kill included; AllOrNothing, a return publishes the
   batch's own file at every target, also one whose stage another actor
   touched, and a raise leaves the whole family new or each target as it
   was, except a target a note or warning names whose restore a fault or
   interrupt disturbed or whose backup another actor touched;
   FailedBodyPublishesNothing, a with-body or stage() that raised leaves
   every target as it was (__exit__'s early return); NoForeignClobber;
   CleanupNamed;
   LeftoversNamed; FailsOnlyForCause; Terminates.

   Faults: an OSError at any step whose site is in FailAt, at most MaxFaults
   in all; os.link unavailable everywhere (LinkOK=FALSE) or taking effect
   and still reporting an error. A KeyboardInterrupt lands between steps of
   the phases in IntAt, at most MaxInts; for the last publish and the rename
   aside, whose next step runs in a different handler, the "took effect but
   did not return" case is its own action. Kill stops the process with no
   cleanup. The environment, a second JAMMA run or a user, may create a file
   at an absent name, publish onto a target or delete any name, at most
   EnvOps times, only on the name kinds in EnvIn.

   The passing runs leave out the sites where the code breaks a property;
   the matrix's cex runs fail on them. Another actor that deletes a stage
   after _commit's stage.verify() and creates a file at its name before the
   rename has that file published, and the call returns normally
   (AllOrNothing, run cex-window-stage). An interrupt at __exit__ entry,
   before its try, leaves stages that only the next run's scan
   names (CleanupNamed, run cex-entry-int); no try block in __exit__ can
   catch it. Terminates is checked with every site and phase.

   Assumptions. (1) Every hidden name this protocol creates, stage, backup,
   reservation and a writer's nested temp, matches _recovery_pattern of its
   family, so _warn_about_leftovers names it on the next run; the Lean target
   proves the name arithmetic, and Recoverable states it here. (2) The writer
   phase is abstracted: each staged file is complete before __exit__, or the
   with-body raises (BodyFails); AtomicOutput's nested temp belongs to the
   writer. The environment touches a stage name only after the batch
   captured its identity, since the batch adopts whatever it captures.
   (3) samestat compares file identity; inode numbers are not reused while
   the batch holds one. (4) The environment creates regular files only, so
   the S_ISREG and is_dir checks never fire. (5) _warn_unsettled_outputs and
   the handlers that name files in _save_original and the cleanup loop each
   run as one step; an interrupt inside one would drop names, which no
   Python code can prevent. (6) With EnvInWindows=FALSE the environment does not
   replace or create an entry between the batch's check and the act that
   relies on it: the rollback, discard and reservation windows, the target
   that rollback found absent before renaming the backup onto it, and the
   stage between stage.verify() and its rename in _commit, where it may
   still delete the stage but not create a file at its name.
   POSIX has no conditional rename or unlink to close them; runs window-del
   let the environment delete in every window, and the cex-window runs let
   it replace or create there.
   (7) The forward publish rename in _commit is outside NoForeignClobber: there
   is no conditional rename, so a concurrent publish between _save_original
   and that rename is overwritten, last writer wins. (8) The leftover scan
   is modelled for the last target, with Leftovers files of an earlier run;
   earlier targets are staged and written. (9) Exception messages name the
   paths they carry. OutputBatch.mutations lists the bugs the properties
   detect.
*)
EXTENDS Naturals, FiniteSets, TLC

CONSTANTS N, HasOrig, LinkOK, BodyFails, Leftovers, FailAt, MaxFaults,
          IntAt, MaxInts, EnvOps, EnvKinds, EnvIn, EnvInWindows, Kill

VARIABLES dir, pc, k, j, failed, dctx, outcome, oid, ready, undo,
          pending, found, scanState, staged, named, bput,
          nFault, nInt, nEnv, rbHurt, owed, adopted, envHurt, clobbered, touched,
          envNames

ctl == <<pc, k, j, failed, dctx, outcome>>
mem == <<oid, ready, undo>>
scanv == <<pending, found, scanState, staged>>
diag == <<named, bput>>
\* rbHurt, a ghost: the targets whose rollback a fault or interrupt disturbed.
budget == <<nFault, nInt, nEnv, rbHurt>>
ghost == <<owed, adopted, envHurt, clobbered, touched, envNames>>
vars == <<dir, ctl, mem, scanv, diag, budget, ghost>>

Ts == 1..N
Ls == 1..Leftovers
Tgt(t) == <<"T", t>>
Stg(t) == <<"S", t>>
Bak(t) == <<"B", t>>
Lft(i) == <<"L", i>>
Names == {Tgt(t) : t \in Ts} \cup {Stg(t) : t \in Ts} \cup {Bak(t) : t \in Ts}
         \cup {Lft(i) : i \in Ls}
Orig(t) == <<"o", t>>
New(t) == <<"n", t>>
Resv(t) == <<"r", t>>
Old(i) == <<"l", i>>
Env(i) == <<"e", i>>
None == <<"-", 0>>
Files == {Orig(t) : t \in Ts} \cup {New(t) : t \in Ts} \cup {Resv(t) : t \in Ts}
         \cup {Old(i) : i \in Ls} \cup {Env(i) : i \in 1..EnvOps}
Absent == <<"absent", 0>>
Nil == <<"nil", 0>>
Before(t) == IF t \in HasOrig THEN Orig(t) ELSE None
Min(S) == CHOOSE x \in S : \A y \in S : x <= y

\* A with-body that raises may do so before the last writer creates its stage.
Init ==
  /\ \E written \in IF BodyFails THEN BOOLEAN ELSE {TRUE} :
       dir = [n \in Names |->
                CASE n[1] = "T" -> Before(n[2])
                  [] n[1] = "S" -> IF n[2] = N /\ (Leftovers > 0 \/ ~written) THEN None
                                   ELSE New(n[2])
                  [] n[1] = "B" -> None
                  [] OTHER -> Old(n[2])]
  /\ pc = IF Leftovers > 0 THEN "list" ELSE "enter"
  /\ k = 1 /\ j = 0 /\ failed = FALSE /\ dctx = "none" /\ outcome = "running"
  /\ oid = None /\ ready = [t \in Ts |-> None] /\ undo = [t \in Ts |-> Absent]
  /\ pending = {} /\ found = {}
  /\ scanState = IF Leftovers > 0 THEN "running" ELSE "none"
  /\ staged = IF Leftovers > 0 THEN N - 1 ELSE N
  /\ named = {} /\ bput = [t \in Ts |-> None]
  /\ nFault = 0 /\ nInt = 0 /\ nEnv = 0 /\ rbHurt = {}
  /\ owed = {Orig(t) : t \in HasOrig} /\ adopted = {} /\ envHurt = {}
  /\ clobbered = FALSE /\ touched = {} /\ envNames = {}

\* Highest registered undo entry at or below x, as reversed(undo) visits them.
Top(x) == IF \E i \in Ts : i <= x /\ undo[i] # Absent
          THEN CHOOSE i \in Ts : /\ i <= x /\ undo[i] # Absent
                                 /\ \A m \in Ts : (m <= x /\ undo[m] # Absent) => m <= i
          ELSE 0
TopBak(x) == IF \E i \in Ts : i <= x /\ undo[i] \notin {Absent, Nil}
             THEN CHOOSE i \in Ts : /\ i <= x /\ undo[i] \notin {Absent, Nil}
                                    /\ \A m \in Ts : (m <= x /\ undo[m] \notin {Absent, Nil}) => m <= i
             ELSE 0

\* The handler region an exception raised at the current step unwinds through.
Phase == CASE pc \in {"list", "lstat"} -> "scan"
           [] pc = "enter" -> "entry"
           [] pc = "capture" -> "capture"
           [] pc \in {"verify", "saveStat", "link", "linkDel", "open", "publish"} -> "commit"
           [] pc = "reserved" -> "reserve"
           [] pc = "aside" -> "aside"
           [] pc \in {"dVerify", "dUnlink"} ->
                (CASE dctx = "res" -> "resdiscard" [] dctx = "rsd" -> "rollback"
                   [] dctx = "eld" -> "discard" [] OTHER -> "cleanup")
           [] pc \in {"rbNext", "rsStat", "rsVerify", "rsReplace", "rsUnlink", "rbNote"} -> "rollback"
           [] pc = "elNext" -> "discard"
           [] pc \in {"clNext", "clUnlink"} -> "cleanup"
           [] OTHER -> "none"

\* Where an exception goes: the scan raises out of stage(), so the with-body
\* fails; __exit__ entry precedes its try; the commit loop's except rolls
\* back; the rename aside first discards its reservation; rollback and the
\* else branch reach _warn_unsettled_outputs; cleanup leaves __exit__.
RaiseTo(p) ==
  /\ failed' = TRUE
  /\ pc' = CASE p \in {"scan", "capture"} -> "clNext"
             [] p \in {"commit", "reserve", "resdiscard"} -> "rbNext"
             [] p = "aside" -> "dVerify"
             [] p = "rollback" -> "warn"
             [] p = "discard" -> "warnDone"
             [] p \in {"entry", "cleanup"} -> "done"
  /\ k' = IF p \in {"scan", "capture"} THEN 1 ELSE k
  /\ j' = IF p \in {"commit", "reserve", "resdiscard"} THEN Top(k) ELSE j
  /\ dctx' = IF p = "aside" THEN "res" ELSE "none"
  /\ outcome' = IF p \in {"entry", "cleanup"} THEN "raised" ELSE outcome
  /\ scanState' = IF p = "scan" THEN "aborted" ELSE scanState
  /\ UNCHANGED <<pending, found, staged>>

CanFault(site) == site \in FailAt /\ nFault < MaxFaults
CanInt(p) == nInt < MaxInts /\ p \in IntAt
\* A fault in a rollback step disturbs the restore of target j; an interrupt
\* there abandons j and every target the reverse loop has still to visit.
Fault == /\ nFault' = nFault + 1 /\ UNCHANGED <<nInt, nEnv>>
         /\ rbHurt' = IF Phase = "rollback" THEN rbHurt \cup {j} ELSE rbHurt
IntHit == /\ nInt' = nInt + 1 /\ UNCHANGED <<nFault, nEnv>>
          /\ rbHurt' = IF Phase = "rollback" THEN rbHurt \cup {i \in Ts : i <= j} ELSE rbHurt
NoFault == UNCHANGED budget

Known == {New(t) : t \in Ts} \cup {Resv(t) : t \in Ts} \cup adopted
Foreign(n) == dir[n] # None /\ dir[n] \notin Known
Renamed(src, dst) == IF dir[src] = dir[dst] THEN dir
                     ELSE [dir EXCEPT ![dst] = dir[src], ![src] = None]
\* The batch removes the entry at n; record it if it held a file not its own.
Clobber(b) == /\ clobbered' = (clobbered \/ b)
              /\ UNCHANGED <<owed, adopted, envHurt, touched, envNames>>

------------------------------------------------------------------------------
\* stage() for the last target: _warn_about_leftovers, then the writer.
FinishScan(f, s) ==
  /\ named' = named \cup {Lft(i) : i \in f}
  /\ scanState' = s /\ pending' = {} /\ found' = f /\ staged' = N
  /\ dir' = [dir EXCEPT ![Stg(N)] = New(N)]
  /\ pc' = "enter"
  /\ UNCHANGED <<k, j, failed, dctx, outcome, mem, bput, ghost>>

List == /\ pc = "list"
        /\ LET seen == {i \in Ls : dir[Lft(i)] # None} IN
             IF seen = {} THEN FinishScan({}, "done")
             ELSE /\ pc' = "lstat" /\ pending' = seen /\ found' = {}
                  /\ UNCHANGED <<k, j, failed, dctx, outcome, dir, mem, scanState, staged, diag, ghost>>
        /\ NoFault

ListFails == /\ pc = "list" /\ CanFault("list") /\ Fault
             /\ FinishScan({}, "listfailed")

ScanNext(f) == IF pending = {Min(pending)} THEN FinishScan(f, "done")
               ELSE /\ pending' = pending \ {Min(pending)} /\ found' = f
                    /\ UNCHANGED <<ctl, dir, mem, scanState, staged, diag, ghost>>

ScanFound == /\ pc = "lstat" /\ dir[Lft(Min(pending))] # None
             /\ ScanNext(found \cup {Min(pending)}) /\ NoFault

ScanVanished == /\ pc = "lstat" /\ dir[Lft(Min(pending))] = None
                /\ ScanNext(found) /\ NoFault

\* _warn_about_leftovers: an lstat error other than FileNotFoundError still
\* names it.
ScanStatFails == /\ pc = "lstat" /\ CanFault("scanstat") /\ Fault
                 /\ ScanNext(found \cup {Min(pending)})

------------------------------------------------------------------------------
\* __exit__: capture each stage into ready.
Enter == /\ pc = "enter"
         /\ pc' = IF BodyFails THEN "clNext" ELSE "capture"
         /\ failed' = BodyFails /\ k' = 1
         /\ UNCHANGED <<j, dctx, outcome, dir, mem, scanv, diag, budget, ghost>>

CaptureOK == /\ pc = "capture" /\ dir[Stg(k)] # None
             /\ ready' = [ready EXCEPT ![k] = dir[Stg(k)]]
             /\ pc' = IF k = N THEN "verify" ELSE "capture"
             /\ k' = IF k = N THEN 1 ELSE k + 1
             /\ UNCHANGED <<j, failed, dctx, outcome, dir, oid, undo, scanv, diag, budget, ghost>>

CaptureFails == /\ pc = "capture"
                /\ \/ dir[Stg(k)] = None /\ NoFault
                   \/ CanFault("capture") /\ Fault
                /\ named' = named \cup {Stg(k)}
                /\ RaiseTo("capture")
                /\ UNCHANGED <<dir, mem, bput, ghost>>

\* _commit: stage.verify().
VerifyOK == /\ pc = "verify" /\ dir[Stg(k)] = ready[k]
            /\ pc' = "saveStat"
            /\ UNCHANGED <<k, j, failed, dctx, outcome, dir, mem, scanv, diag, budget, ghost>>

VerifyFails == /\ pc = "verify"
               /\ \/ dir[Stg(k)] # ready[k] /\ NoFault
                  \/ CanFault("verify") /\ Fault
               /\ named' = named \cup {Stg(k)}
               /\ RaiseTo("commit")
               /\ UNCHANGED <<dir, mem, bput, ghost>>

\* _save_original: record the original before any rename.
SaveAbsent == /\ pc = "saveStat" /\ dir[Tgt(k)] = None
              /\ undo' = [undo EXCEPT ![k] = Nil]
              /\ pc' = "publish"
              /\ UNCHANGED <<k, j, failed, dctx, outcome, dir, oid, ready, scanv, diag, budget, ghost>>

SavePresent == /\ pc = "saveStat" /\ dir[Tgt(k)] # None
               /\ oid' = dir[Tgt(k)]
               /\ undo' = [undo EXCEPT ![k] = dir[Tgt(k)]]
               /\ adopted' = adopted \cup {dir[Tgt(k)]}
               /\ owed' = owed \cup {dir[Tgt(k)]}
               /\ pc' = "link"
               /\ UNCHANGED <<k, j, failed, dctx, outcome, dir, ready, scanv, diag, budget,
                              envHurt, clobbered, touched, envNames>>

SaveFails == /\ pc = "saveStat" /\ CanFault("savestat") /\ Fault
             /\ RaiseTo("commit")
             /\ UNCHANGED <<dir, mem, diag, ghost>>

\* _save_original: os.link(target, backup).
LinkMade == /\ pc = "link" /\ LinkOK /\ dir[Bak(k)] = None /\ dir[Tgt(k)] # None
            /\ dir' = [dir EXCEPT ![Bak(k)] = dir[Tgt(k)]]
            /\ bput' = [bput EXCEPT ![k] = dir[Tgt(k)]]
            /\ pc' = "publish"
            /\ UNCHANGED <<k, j, failed, dctx, outcome, mem, scanv, named, budget, ghost>>

LinkExists == /\ pc = "link" /\ LinkOK /\ dir[Bak(k)] # None
              /\ pc' = "linkDel"
              /\ UNCHANGED <<k, j, failed, dctx, outcome, dir, mem, scanv, diag, budget, ghost>>

LinkDel == /\ pc = "linkDel"
           /\ undo' = [undo EXCEPT ![k] = Absent]
           /\ named' = named \cup {Bak(k)}
           /\ RaiseTo("commit")
           /\ UNCHANGED <<dir, oid, ready, bput, budget, ghost>>

LinkNoSource == /\ pc = "link" /\ LinkOK /\ dir[Bak(k)] = None /\ dir[Tgt(k)] = None
                /\ RaiseTo("commit")
                /\ UNCHANGED <<dir, mem, diag, budget, ghost>>

\* An errno outside _LINK_UNAVAILABLE, with or without the link in place.
LinkFails == /\ pc = "link" /\ LinkOK /\ CanFault("link") /\ Fault
             /\ \/ UNCHANGED <<dir, bput>>
                \/ /\ dir[Bak(k)] = None /\ dir[Tgt(k)] # None
                   /\ dir' = [dir EXCEPT ![Bak(k)] = dir[Tgt(k)]]
                   /\ bput' = [bput EXCEPT ![k] = dir[Tgt(k)]]
             /\ RaiseTo("commit")
             /\ UNCHANGED <<mem, named, ghost>>

\* An errno in _LINK_UNAVAILABLE reported after the link took effect.
LinkPerm == /\ pc = "link" /\ LinkOK /\ CanFault("linkperm") /\ Fault
            /\ dir[Bak(k)] = None /\ dir[Tgt(k)] # None
            /\ dir' = [dir EXCEPT ![Bak(k)] = dir[Tgt(k)]]
            /\ bput' = [bput EXCEPT ![k] = dir[Tgt(k)]]
            /\ undo' = [undo EXCEPT ![k] = Absent]
            /\ pc' = "open"
            /\ UNCHANGED <<k, j, failed, dctx, outcome, oid, ready, scanv, named, ghost>>

\* _save_original: links unavailable; del undo[target].
LinkUnavailable == /\ pc = "link" /\ ~LinkOK
                   /\ undo' = [undo EXCEPT ![k] = Absent]
                   /\ pc' = "open"
                   /\ UNCHANGED <<k, j, failed, dctx, outcome, dir, oid, ready, scanv, diag, budget, ghost>>

\* _save_original: claim the backup name exclusively.
OpenOK == /\ pc = "open" /\ dir[Bak(k)] = None
          /\ dir' = [dir EXCEPT ![Bak(k)] = Resv(k)]
          /\ bput' = [bput EXCEPT ![k] = Resv(k)]
          /\ pc' = "reserved"
          /\ UNCHANGED <<k, j, failed, dctx, outcome, mem, scanv, named, budget, ghost>>

OpenExists == /\ pc = "open" /\ dir[Bak(k)] # None
              /\ named' = named \cup {Bak(k)}
              /\ RaiseTo("commit")
              /\ UNCHANGED <<dir, mem, bput, budget, ghost>>

\* An error other than EEXIST, on a free name, creating nothing.
OpenFails == /\ pc = "open" /\ dir[Bak(k)] = None /\ CanFault("open") /\ Fault
             /\ RaiseTo("commit")
             /\ UNCHANGED <<dir, mem, diag, ghost>>

\* _save_original: fstat and close, then register the backup.
Reserve == /\ pc = "reserved"
           /\ undo' = [undo EXCEPT ![k] = oid]
           /\ pc' = "aside"
           /\ UNCHANGED <<k, j, failed, dctx, outcome, dir, oid, ready, scanv, diag, budget, ghost>>

\* Before a reservation identity exists, the handler names whatever holds
\* the backup name: a reservation, or a link that took effect.
HeldName == IF pc \in {"open", "reserved"} /\ dir[Bak(k)] # None THEN {Bak(k)} ELSE {}

ReserveFails == /\ pc = "reserved" /\ CanFault("fstat") /\ Fault
                /\ named' = named \cup HeldName
                /\ RaiseTo("reserve")
                /\ UNCHANGED <<dir, mem, bput, ghost>>

\* _save_original: rename the original onto its reservation.
AsideOK == /\ pc = "aside" /\ dir[Tgt(k)] # None
           /\ dir' = Renamed(Tgt(k), Bak(k))
           /\ bput' = [bput EXCEPT ![k] = dir[Tgt(k)]]
           /\ Clobber(dir[Tgt(k)] # dir[Bak(k)] /\ Foreign(Bak(k)))
           /\ pc' = "publish"
           /\ UNCHANGED <<k, j, failed, dctx, outcome, mem, scanv, named, budget>>

AsideInterrupted == /\ pc = "aside" /\ dir[Tgt(k)] # None /\ CanInt("aside")
                    /\ dir' = Renamed(Tgt(k), Bak(k))
                    /\ bput' = [bput EXCEPT ![k] = dir[Tgt(k)]]
                    /\ Clobber(dir[Tgt(k)] # dir[Bak(k)] /\ Foreign(Bak(k)))
                    /\ IntHit
                    /\ RaiseTo("aside")
                    /\ UNCHANGED <<mem, named>>

AsideFails == /\ pc = "aside"
              /\ \/ dir[Tgt(k)] = None /\ NoFault
                 \/ CanFault("aside") /\ Fault
              /\ RaiseTo("aside")
              /\ UNCHANGED <<dir, mem, diag, ghost>>

\* _commit: stage.path.replace(target), outside NoForeignClobber (assumption 7).
PublishOK == /\ pc = "publish" /\ dir[Stg(k)] # None
             /\ dir' = Renamed(Stg(k), Tgt(k))
             /\ pc' = IF k = N THEN "elNext" ELSE "verify"
             /\ k' = IF k = N THEN k ELSE k + 1
             /\ j' = IF k = N THEN TopBak(N) ELSE j
             /\ owed' = IF k = N THEN {} ELSE owed
             /\ UNCHANGED <<failed, dctx, outcome, mem, scanv, diag, budget,
                            adopted, envHurt, clobbered, touched, envNames>>

PublishInterrupted == /\ pc = "publish" /\ dir[Stg(k)] # None /\ CanInt("commit")
                      /\ dir' = Renamed(Stg(k), Tgt(k))
                      /\ IntHit
                      /\ RaiseTo("commit")
                      /\ UNCHANGED <<mem, diag, ghost>>

PublishFails == /\ pc = "publish"
                /\ \/ dir[Stg(k)] = None /\ NoFault
                   \/ CanFault("publish") /\ Fault
                /\ RaiseTo("commit")
                /\ UNCHANGED <<dir, mem, diag, ghost>>

------------------------------------------------------------------------------
\* _commit's except BaseException: _restore each registered target in reverse.
RbNext == /\ pc = "rbNext"
          /\ IF j = 0 THEN /\ undo' = [t \in Ts |-> Absent] /\ pc' = "warn"
             ELSE /\ pc' = "rsStat" /\ UNCHANGED undo
          /\ UNCHANGED <<k, j, failed, dctx, outcome, dir, oid, ready, scanv, diag, budget, ghost>>

\* _restore reads the target, then acts in a later step.
RsStat == /\ pc = "rsStat"
          /\ LET cur == dir[Tgt(j)]
                 act == CASE cur # None /\ undo[j] # Nil /\ cur = undo[j] -> "dVerify"
                          [] cur # None /\ cur # ready[j] -> "rbNote"
                          [] undo[j] # Nil -> "rsVerify"
                          [] cur # None -> "rsUnlink"
                          [] OTHER -> "rbNext"
             IN /\ pc' = act
                /\ dctx' = IF act = "dVerify" THEN "rsd" ELSE dctx
                /\ j' = IF act = "rbNext" THEN Top(j - 1) ELSE j
          /\ UNCHANGED <<k, failed, outcome, dir, mem, scanv, diag, budget, ghost>>

\* A failed _restore raises OSError; the except clause notes it next.
ToNote == /\ pc' = "rbNote"
          /\ UNCHANGED <<k, j, failed, dctx, outcome, dir, mem, scanv, diag, ghost>>

RsStatFails == /\ pc = "rsStat" /\ CanFault("rsstat") /\ Fault
               /\ ToNote

RsVerify == /\ pc = "rsVerify" /\ dir[Bak(j)] = undo[j]
            /\ pc' = "rsReplace"
            /\ UNCHANGED <<k, j, failed, dctx, outcome, dir, mem, scanv, diag, budget, ghost>>

RsVerifyFails == /\ pc = "rsVerify"
                 /\ \/ dir[Bak(j)] # undo[j] /\ NoFault
                    \/ CanFault("rsverify") /\ Fault
                 /\ ToNote

RsReplace == /\ pc = "rsReplace" /\ dir[Bak(j)] # None
             /\ dir' = Renamed(Bak(j), Tgt(j))
             /\ Clobber(dir[Bak(j)] # dir[Tgt(j)] /\ Foreign(Tgt(j)))
             /\ pc' = "rbNext" /\ j' = Top(j - 1)
             /\ UNCHANGED <<k, failed, dctx, outcome, mem, scanv, diag, budget>>

RsReplaceFails == /\ pc = "rsReplace"
                  /\ \/ dir[Bak(j)] = None /\ NoFault
                     \/ CanFault("rsreplace") /\ Fault
                  /\ ToNote

RsUnlink == /\ pc = "rsUnlink" /\ dir[Tgt(j)] # None
            /\ dir' = [dir EXCEPT ![Tgt(j)] = None]
            /\ Clobber(Foreign(Tgt(j)))
            /\ pc' = "rbNext" /\ j' = Top(j - 1)
            /\ UNCHANGED <<k, failed, dctx, outcome, mem, scanv, diag, budget>>

RsUnlinkFails == /\ pc = "rsUnlink"
                 /\ \/ dir[Tgt(j)] = None /\ NoFault
                    \/ CanFault("rsunlink") /\ Fault
                 /\ ToNote

\* _commit: error.add_note and logger.warning, interruptible on their own.
RbNote == /\ pc = "rbNote"
          /\ named' = named \cup {Tgt(j)} \cup (IF undo[j] = Nil THEN {} ELSE {Bak(j)})
          /\ pc' = "rbNext" /\ j' = Top(j - 1)
          /\ UNCHANGED <<k, failed, dctx, outcome, dir, mem, scanv, bput, budget, ghost>>

------------------------------------------------------------------------------
\* _TrackedFile.discard for a reservation, a restored or published
\* family's backup, or a ready stage; verify then unlink are two steps.
DName == CASE dctx = "res" -> Bak(k) [] dctx \in {"rsd", "eld"} -> Bak(j) [] OTHER -> Stg(k)
DId == CASE dctx = "res" -> Resv(k) [] dctx \in {"rsd", "eld"} -> undo[j] [] OTHER -> ready[k]
DReturn ==
  /\ pc' = CASE dctx \in {"res", "rsd"} -> "rbNext" [] dctx = "eld" -> "elNext" [] OTHER -> "clNext"
  /\ j' = CASE dctx = "res" -> Top(k) [] dctx = "rsd" -> Top(j - 1)
            [] dctx = "eld" -> TopBak(j - 1) [] OTHER -> j
  /\ k' = IF dctx = "cld" THEN k + 1 ELSE k
  /\ dctx' = "none"
  /\ UNCHANGED <<failed, outcome>>

DVerifyOK == /\ pc = "dVerify" /\ dir[DName] = DId
             /\ pc' = "dUnlink"
             /\ UNCHANGED <<k, j, failed, dctx, outcome, dir, mem, scanv, diag, budget, ghost>>

DVerifyGone == /\ pc = "dVerify" /\ dir[DName] = None
               /\ DReturn
               /\ UNCHANGED <<dir, mem, scanv, diag, budget, ghost>>

DVerifyChanged == /\ pc = "dVerify" /\ dir[DName] \notin {None, DId}
                  /\ named' = named \cup {DName}
                  /\ DReturn
                  /\ UNCHANGED <<dir, mem, scanv, bput, budget, ghost>>

DVerifyFails == /\ pc = "dVerify" /\ CanFault("dverify") /\ Fault
                /\ named' = named \cup {DName}
                /\ DReturn
                /\ UNCHANGED <<dir, mem, scanv, bput, ghost>>

DUnlink == /\ pc = "dUnlink" /\ dir[DName] # None
           /\ dir' = [dir EXCEPT ![DName] = None]
           /\ Clobber(Foreign(DName))
           /\ DReturn
           /\ UNCHANGED <<mem, scanv, diag, budget>>

DUnlinkGone == /\ pc = "dUnlink" /\ dir[DName] = None
               /\ DReturn
               /\ UNCHANGED <<dir, mem, scanv, diag, budget, ghost>>

DUnlinkFails == /\ pc = "dUnlink" /\ CanFault("dunlink") /\ Fault
                /\ named' = named \cup {DName}
                /\ DReturn
                /\ UNCHANGED <<dir, mem, scanv, bput, ghost>>

------------------------------------------------------------------------------
\* _commit's else: discard each backup after a complete commit.
ElNext == /\ pc = "elNext"
          /\ IF j = 0 THEN /\ undo' = [t \in Ts |-> Absent] /\ pc' = "warn" /\ dctx' = dctx
             ELSE /\ pc' = "dVerify" /\ dctx' = "eld" /\ UNCHANGED undo
          /\ UNCHANGED <<k, j, failed, outcome, dir, oid, ready, scanv, diag, budget, ghost>>

\* _commit's finally and _warn_unsettled_outputs. A missing backup
\* is silent after a finished commit (pc "warnDone") or once the target
\* holds the original again.
WarnFor(i) == IF undo[i] = Nil THEN {Tgt(i)}
              ELSE IF undo[i] = Absent THEN {}
              ELSE IF dir[Bak(i)] = None
                   THEN IF pc = "warnDone" \/ dir[Tgt(i)] = undo[i] THEN {} ELSE {Tgt(i)}
              ELSE {Tgt(i), Bak(i)}

Warn == /\ pc \in {"warn", "warnDone"}
        /\ named' = named \cup UNION {WarnFor(i) : i \in Ts}
        /\ pc' = "clNext" /\ k' = 1
        /\ UNCHANGED <<j, failed, dctx, outcome, dir, mem, scanv, bput, budget, ghost>>

\* __exit__'s finally: discard ready stages, unlink the others by name.
ClNext == /\ pc = "clNext"
          /\ pc' = CASE k > staged -> "done" [] ready[k] # None -> "dVerify" [] OTHER -> "clUnlink"
          /\ dctx' = IF k <= staged /\ ready[k] # None THEN "cld" ELSE dctx
          /\ outcome' = IF k > staged THEN IF failed THEN "raised" ELSE "returned" ELSE outcome
          /\ UNCHANGED <<k, j, failed, dir, mem, scanv, diag, budget, ghost>>

ClUnlink == /\ pc = "clUnlink" /\ dir[Stg(k)] # None
            /\ dir' = [dir EXCEPT ![Stg(k)] = None]
            /\ Clobber(Foreign(Stg(k)))
            /\ pc' = "clNext" /\ k' = k + 1
            /\ UNCHANGED <<j, failed, dctx, outcome, mem, scanv, diag, budget>>

ClUnlinkGone == /\ pc = "clUnlink" /\ dir[Stg(k)] = None
                /\ pc' = "clNext" /\ k' = k + 1
                /\ UNCHANGED <<j, failed, dctx, outcome, dir, mem, scanv, diag, budget, ghost>>

ClUnlinkFails == /\ pc = "clUnlink" /\ CanFault("clunlink") /\ Fault
                 /\ named' = named \cup {Stg(k)}
                 /\ pc' = "clNext" /\ k' = k + 1
                 /\ UNCHANGED <<j, failed, dctx, outcome, dir, mem, scanv, bput, ghost>>

------------------------------------------------------------------------------
\* The cleanup loop's handler names every stage still on disk.
CleanupKept == IF Phase = "cleanup"
               THEN {Stg(t) : t \in {i \in Ts : i <= staged /\ dir[Stg(i)] # None}}
               ELSE {}

\* A KeyboardInterrupt between two steps of a phase in IntAt.
Interrupt == /\ outcome = "running" /\ CanInt(Phase)
             /\ IntHit
             /\ named' = named \cup HeldName \cup CleanupKept
             /\ RaiseTo(Phase)
             /\ UNCHANGED <<dir, mem, bput, ghost>>

KillNow == /\ Kill /\ outcome = "running"
           /\ outcome' = "killed" /\ pc' = "killed"
           /\ UNCHANGED <<k, j, failed, dctx, dir, mem, scanv, diag, budget, ghost>>

\* Entries the batch checked and is about to replace or remove.
Checked == CASE pc \in {"rsVerify", "rsUnlink"} -> {Tgt(j)}
             [] pc = "rsReplace" -> {Tgt(j), Bak(j)}
             [] pc = "dUnlink" -> {DName}
             [] pc \in {"reserved", "aside"} -> {Bak(k)}
             [] OTHER -> {}
\* The stage between stage.verify() and its rename onto the target, in _commit.
StageWindow == IF pc \in {"saveStat", "link", "open", "reserved", "aside", "publish"}
               THEN {Stg(k)} ELSE {}
Guarded(kind) == IF kind = "create" THEN {n \in Checked : n[1] = "T"} \cup StageWindow
                 ELSE Checked

EnvMay(n, kind) == /\ outcome = "running" /\ nEnv < EnvOps
                   /\ kind \in EnvKinds /\ n[1] \in EnvIn
                   /\ (n[1] = "S" => ready[n[2]] # None)
                   /\ (EnvInWindows \/ n \notin Guarded(kind))
EnvMark(n) == /\ nEnv' = nEnv + 1 /\ UNCHANGED <<nFault, nInt, rbHurt>>
              /\ touched' = IF n[1] = "T" THEN touched \cup {n[2]} ELSE touched
              /\ envNames' = envNames \cup {n}
              /\ UNCHANGED <<owed, adopted, clobbered>>

EnvCreate(n) == /\ EnvMay(n, "create") /\ dir[n] = None
                /\ dir' = [dir EXCEPT ![n] = Env(nEnv + 1)]
                /\ EnvMark(n) /\ UNCHANGED envHurt
                /\ UNCHANGED <<ctl, mem, scanv, diag>>

EnvPublish(t) == /\ EnvMay(Tgt(t), "publish")
                 /\ dir' = [dir EXCEPT ![Tgt(t)] = Env(nEnv + 1)]
                 /\ envHurt' = envHurt \cup ({dir[Tgt(t)]} \ {None})
                 /\ EnvMark(Tgt(t))
                 /\ UNCHANGED <<ctl, mem, scanv, diag>>

EnvDel(n) == /\ EnvMay(n, "del") /\ dir[n] # None
             /\ dir' = [dir EXCEPT ![n] = None]
             /\ envHurt' = envHurt \cup {dir[n]}
             /\ EnvMark(n)
             /\ UNCHANGED <<ctl, mem, scanv, diag>>

Done == outcome # "running" /\ UNCHANGED vars

Batch == \/ List \/ ListFails \/ ScanFound \/ ScanVanished \/ ScanStatFails
         \/ Enter \/ CaptureOK \/ CaptureFails \/ VerifyOK \/ VerifyFails
         \/ SaveAbsent \/ SavePresent \/ SaveFails
         \/ LinkMade \/ LinkExists \/ LinkDel \/ LinkNoSource \/ LinkFails \/ LinkPerm
         \/ LinkUnavailable \/ OpenOK \/ OpenExists \/ OpenFails \/ Reserve \/ ReserveFails
         \/ AsideOK \/ AsideInterrupted \/ AsideFails
         \/ PublishOK \/ PublishInterrupted \/ PublishFails
         \/ RbNext \/ RsStat \/ RsStatFails \/ RsVerify \/ RsVerifyFails
         \/ RsReplace \/ RsReplaceFails \/ RsUnlink \/ RsUnlinkFails \/ RbNote
         \/ DVerifyOK \/ DVerifyGone \/ DVerifyChanged \/ DVerifyFails
         \/ DUnlink \/ DUnlinkGone \/ DUnlinkFails
         \/ ElNext \/ Warn \/ ClNext \/ ClUnlink \/ ClUnlinkGone \/ ClUnlinkFails

Next == \/ Batch \/ Interrupt \/ KillNow
        \/ \E n \in Names : EnvCreate(n)
        \/ \E t \in Ts : EnvPublish(t)
        \/ \E n \in Names : EnvDel(n)
        \/ Done

Spec == Init /\ [][Next]_vars /\ WF_vars(Batch)

------------------------------------------------------------------------------
PCs == {"list", "lstat", "enter", "capture", "verify", "saveStat", "link", "linkDel",
        "open", "reserved", "aside", "publish", "rbNext", "rsStat", "rsVerify",
        "rsReplace", "rsUnlink", "rbNote", "dVerify", "dUnlink", "elNext", "warn",
        "warnDone", "clNext", "clUnlink", "done", "killed"}
Undo == Files \cup {None, Absent, Nil}

TypeOK == /\ dir \in [Names -> Files \cup {None}]
          /\ pc \in PCs /\ k \in 1..(N + 1) /\ j \in 0..N /\ failed \in BOOLEAN
          /\ dctx \in {"none", "res", "rsd", "eld", "cld"}
          /\ outcome \in {"running", "returned", "raised", "killed"}
          /\ oid \in Files \cup {None} /\ ready \in [Ts -> Files \cup {None}]
          /\ undo \in [Ts -> Undo] /\ pending \subseteq Ls /\ found \subseteq Ls
          /\ scanState \in {"none", "running", "done", "listfailed", "aborted"}
          /\ staged \in {N - 1, N} /\ named \subseteq Names
          /\ bput \in [Ts -> Files \cup {None}]
          /\ nFault \in 0..MaxFaults /\ nInt \in 0..MaxInts /\ nEnv \in 0..EnvOps
          /\ rbHurt \subseteq Ts
          /\ owed \subseteq Files /\ adopted \subseteq Files /\ envHurt \subseteq Files
          /\ clobbered \in BOOLEAN /\ touched \subseteq Ts /\ envNames \subseteq Names

\* Assumption 1: every name but a target is a hidden name the next run's
\* _recovery_pattern matches.
Recoverable(n) == n[1] # "T"

\* 1. Until the commit completes, each original the batch owes, and that the
\* environment never unlinked, is at a target or at a recoverable name. This
\* holds in every state, so also after a kill.
NoSilentLoss == \A x \in owed \ envHurt :
                  \E n \in Names : dir[n] = x /\ (n[1] = "T" \/ Recoverable(n))

\* 2. A normal return publishes the batch's own file at every target, also
\* one whose stage another actor touched (stage.verify() in _commit refuses a
\* replaced stage); a raise leaves the whole family new or each target as it
\* was. Rollback may leave a target otherwise only if a note or warning names
\* it and a fault or interrupt disturbed its restore, or another actor
\* touched its backup. Targets whose name the environment touched are its
\* own outcome.
Mine(t) == t \notin touched
Excused(t) == t \in rbHurt \/ Bak(t) \in envNames
AllOrNothing ==
  /\ outcome = "returned" => \A t \in Ts : Mine(t) => dir[Tgt(t)] = New(t)
  /\ outcome = "raised" =>
       \/ \A t \in Ts : Mine(t) => dir[Tgt(t)] = New(t)
       \/ \A t \in Ts : Mine(t) => dir[Tgt(t)] = Before(t) \/ (Tgt(t) \in named /\ Excused(t))

\* 2b. A with-body that raised, or a stage() whose leftover scan raised,
\* publishes nothing: __exit__ returns before the commit, so in
\* every state each target keeps its original or stays absent.
BodyRaised == BodyFails \/ scanState = "aborted"
FailedBodyPublishesNothing == BodyRaised => \A t \in Ts : Mine(t) => dir[Tgt(t)] = Before(t)

\* 3. No rollback, discard, cleanup or rename-aside step removes or replaces
\* an entry holding a file the batch did not create or back up.
NoForeignClobber == ~clobbered

\* 4. After a return or raise, each stage, reservation or backup the batch
\* left on disk is named in a warning, note or the raised exception.
CleanupNamed == outcome \in {"returned", "raised"} =>
                  \A t \in Ts : /\ dir[Stg(t)] = New(t) => Stg(t) \in named
                                /\ (dir[Bak(t)] # None /\ dir[Bak(t)] = bput[t]) => Bak(t) \in named

\* 85b4714a, a8f85b62: a completed scan names each leftover except one the
\* environment removed ("Skip only that file").
LeftoversNamed == scanState = "done" =>
                    \A i \in Ls : Lft(i) \in named \/ Lft(i) \in envNames

\* 85b4714a: the batch raises only for an injected fault, interrupt, failed
\* body, or an environment action on one of its own names.
FailsOnlyForCause == outcome = "raised" =>
                       \/ BodyFails \/ nFault > 0 \/ nInt > 0
                       \/ \E n \in envNames : n[1] \in {"T", "S", "B"}

\* 5. Every call to __exit__ terminates.
Terminates == <>(outcome # "running")

------------------------------------------------------------------------------
\* Reach predicates for the boundary behaviours the properties rely on.
AsideHeld == \E t \in Ts : dir[Tgt(t)] = None /\ dir[Bak(t)] = Orig(t)
KilledAside == outcome = "killed" /\ AsideHeld
\* During rollback, a published target holds its original again: its stage
\* is gone and its backup consumed.
RestoredAfterPublish == /\ pc = "rbNext"
                        /\ \E t \in HasOrig : /\ undo[t] = Orig(t) /\ dir[Tgt(t)] = Orig(t)
                                              /\ dir[Stg(t)] = None /\ dir[Bak(t)] = None
\* During rollback, a published target that had no original is absent again.
UnlinkedNewTarget == /\ pc = "rbNext"
                     /\ \E t \in Ts \ HasOrig : /\ undo[t] = Nil /\ dir[Tgt(t)] = None
                                                /\ dir[Stg(t)] = None
ForeignLeftAlone == /\ outcome = "raised"
                    /\ \E t \in Ts, i \in 1..EnvOps : dir[Tgt(t)] = Env(i) /\ Tgt(t) \in named
KeptAfterInterruptedDiscard == /\ outcome = "raised"
                               /\ \A t \in Ts : dir[Tgt(t)] = New(t)
                               /\ \E t \in Ts : dir[Bak(t)] = Orig(t) /\ Bak(t) \in named
ScanSkippedVanished == /\ scanState = "done" /\ found # {}
                       /\ \E i \in Ls : Lft(i) \in envNames /\ dir[Lft(i)] = None
====
