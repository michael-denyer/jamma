---- MODULE EigenCache ----
(* Copyright (c) 2026 Michael Denyer
   SPDX-License-Identifier: GPL-3.0-only

   On-disk eigen cache generations: writers that publish a generation of
   eigenpair members through a manifest, and a reader that accepts a cached
   pair only through a committed manifest. Source read at d07f0d64.

   Sources and the steps they give:
   - src/jamma/lmm/eigen_io.py::EigenGeneration (a fresh uuid by default)
   - src/jamma/lmm/eigen_io.py::EigenGeneration.write_member (writes D then U
     through AtomicOutput, then fsyncs both)
   - src/jamma/lmm/eigen_io.py::EigenGeneration.resolve
   - src/jamma/lmm/eigen_io.py::member_record
   - src/jamma/lmm/eigen_io.py::load_manifest
   - src/jamma/lmm/eigen_io.py::_fsync_path
   - src/jamma/lmm/eigen_io.py::publish_manifest (directory fsync, then a temp
     written, fsynced and renamed)
   - src/jamma/lmm/eigen_io.py::write_eigen_files (a fresh generation per call)
   - src/jamma/lmm/eigen_io.py::eigen_manifest_path
   - src/jamma/lmm/eigen_io.py::resolve_eigen_generation
   - src/jamma/lmm/eigen_io.py::read_eigen_files (one manifest read, the sample
     digest from the generation name, then the member reads)
   - src/jamma/lmm/eigen_io.py::_member_generation
   - src/jamma/lmm/eigen_io.py::_stable_pair_identity
   - src/jamma/lmm/eigen_io.py::managed_eigen_pair_exists
   - src/jamma/lmm/eigen_io.py::_write_array (legacy text plus its .npy sidecar)
   - src/jamma/lmm/eigen_io.py::_read_array (read_only stores no sidecar)
   - src/jamma/lmm/eigen_cache.py::eigen_cache_manifest_path
   - src/jamma/lmm/eigen_cache.py::write_eigen_cache_manifest
   - src/jamma/lmm/eigen_cache.py::resolve_eigen_cache
   - src/jamma/lmm/eigen_cache.py::_member_complete
   - src/jamma/lmm/eigen_cache.py::read_eigen_cache_manifest
   - src/jamma/lmm/eigen_cache.py::eigen_cache_manifest_is_valid
   - src/jamma/utils/npy_cache.py::save_npy_atomic
   - src/jamma/utils/npy_cache.py::npy_cache_valid
   - src/jamma/utils/npy_cache.py::write_npy_cache (swallows OSError)
   - src/jamma/utils/npy_cache.py::load_npy_cache
   - src/jamma/utils/npy_cache.py::read_array_artifact (a .npy loads directly; a
     text member uses a valid sidecar or is parsed, and the sidecar is stored
     only when write_sidecar)
   - src/jamma/utils/atomic_publish.py::AtomicOutput and
     src/jamma/utils/atomic_publish.py::publish_temp_path (pid+uuid sibling
     temp, then os.replace; no fsync of its own)
   - src/jamma/lmm/loco_eigen.py::eigen_pairs_for (one generation per run)
   - src/jamma/lmm/loco_eigen.py::_cached_source
   - src/jamma/lmm/loco_eigen.py::_validated_eigen_cache (full manifest read
     once, then per chromosome the full manifest or the chromosome's own)
   - src/jamma/lmm/loco_eigen.py::_write_loco_eigen
   - src/jamma/lmm/loco_eigen.py::_cached_eigen_pairs and
     src/jamma/lmm/loco_eigen.py::_computed_eigen_pairs.load_or_solve, which
     read a hit with src/jamma/lmm/loco_eigen.py::CachedEigenPair.read
     (read_only=True)
   - src/jamma/lmm/loco_eigen.py::_computed_eigen_pairs (publishes misses only;
     a per-chromosome manifest after each member, or the full manifest after
     the last)
   - src/jamma/lmm/loco_config.py::LocoConfig.__post_init__ makes cache_eigen
     and write_eigen exclusive, and a write_eigen run reads no hits, so a run
     publishes either chromosome manifests or one full manifest.
   - Callers: src/jamma/pipeline.py::PipelineRunner.validate_inputs
     (managed_eigen_pair_exists),
     src/jamma/pipeline.py::PipelineRunner._acquire_eigendecomposition
     (read_eigen_files with read_only=False, and write_eigen_files) and
     src/jamma/pipeline_kinship.py::compute_kinship (write_eigen_files).
     Members and manifests share one directory, and no eigen member is enrolled
     in an OutputBatch: in loco_eigen.py only
     src/jamma/lmm/loco_eigen.py::_save_loco_kinship stages in one, and it
     stages kinship.

   Shared state: member files mem[<<generation, chromosome, kind>>], their
   legacy .npy sidecars side, manifests mf (slot 0 is the whole-genome or full
   LOCO manifest, slot c the LOCO manifest of chromosome c), and the
   directory's durable view mfDur/mfPend and each member's entry and data
   durability. Writers own wpc, wc, gen; the reader owns rpc, rc, rfull, hit,
   got, rpost.

   Assumptions:
   - Storage follows POSIX with no ordering between operations: a rename is
     durable only after an fsync of its directory and file data only after an
     fsync of the file. At power loss each rename not yet durable survives or
     not, independently, and unsynced data survives whole or is torn
     (missing, empty or short). Data of full length that was never written is
     not injected. A cache's members and manifests share one directory, so
     publish_manifest's directory fsync covers all of them.
   - A temp write plus its rename is one step; temps are never read. Member
     names are write-once (fresh generation ids) and no code path deletes or
     rewrites a member, so a reader's check then read is no race and the D
     and U checks are one step.
   - The cache key is the hash of its components, so equal keys stand for
     equal components. Each writer uses one key and digest for its run;
     writers in OtherKey or OtherDig use values other than the reader's.
   - Every manifest records a sample digest, as every writer since 11f582d7
     does. A digest-less full LOCO manifest from an older release is
     accepted on its key alone by design
     (src/jamma/lmm/loco_eigen.py::_validated_eigen_cache.validated); the key
     pins the analysed-row mask but not the fid/iid that basis_digest hashes.
     Row-count, shape, finiteness and schema checks fold into the digest.
   - Prior="ok" starts with a committed, durable generation 0 matching the
     reader. Prior="torn" tears its chromosome-1 eigenvector .npy, as a power
     cut before #458 could. Text members are checked only for size > 0
     (src/jamma/lmm/eigen_cache.py::_member_complete), so with Legacy a torn
     text member passes that check and fails its parse when read. Run cex
     legacy+tear+power
     shows the LOCO reader then raises instead of recomputing.
   - A run is a writer (write_eigen full rewrite in FullWriters, cache_eigen
     per-chromosome publication otherwise, or write_eigen_files when Whole) or
     the one reader. A cache_eigen run's read phase is the reader and its
     writes for misses a writer. Kill stops a writer at any step; a write
     error is the same, since AtomicOutput discards its temp. write_npy_cache
     may fail silently (SideFail). The is_file guard in
     src/jamma/lmm/eigen_cache.py::write_eigen_cache_manifest cannot fail here
     and is omitted.
   - The LOCO reader's misses are recomputed and not followed further. The
     whole-genome reader reads with read_only=False and stores sidecars;
     managed_eigen_pair_exists only precedes that read, which resolves the
     manifest again.
   - Power loss happens at most once, kills every running process, and a run
     not yet started may start afterwards. A killed reader is a prefix of a
     modelled run: its only write is the whole-genome sidecar store, one
     atomic step (save_npy_atomic).
   - Weak fairness covers each started writer's steps and the reader's steps;
     starts, kills and power loss have none.

   EigenCache.mutations lists the bugs the properties detect. *)
EXTENDS Integers, FiniteSets

CONSTANTS NW, NChr, FullWriters, OtherKey, OtherDig, Whole, Legacy, SideFail,
          Kill, PowerLoss, Prior

ASSUME /\ NW \in 1..3 /\ NChr \in 1..2
       /\ FullWriters \subseteq 1..NW
       /\ OtherKey \subseteq 1..NW /\ OtherDig \subseteq 1..NW
       /\ Whole => NChr = 1
       /\ Prior \in {"none", "ok", "torn"}
       /\ SideFail => Legacy

Writers == 1..NW
Gens == 0..NW
Chroms == 1..NChr
Kinds == {"D", "U"}
Files == Gens \X Chroms \X Kinds
Slots == IF Whole THEN {0} ELSE 0..NChr
NoHit == -1

RKey == "k1"
RDig == "s1"
KeyOf(g) == IF g \in OtherKey THEN "k2" ELSE "k1"
DigOf(g) == IF g \in OtherDig THEN "s2" ELSE "s1"
FullMode(w) == Whole \/ w \in FullWriters

Mf(g, key, dig, parts) == [gen |-> g, key |-> key, dig |-> dig, parts |-> parts, sync |-> TRUE]
NoMf == Mf(-1, "", "", {})
Torn == Mf(-2, "", "", {})
PriorMf == Mf(0, RKey, RDig, Chroms)

\* Member states: absent, then volatile or synced data under a pending or
\* durable directory entry, or torn by a power cut.
MemSt == {"none", "vp", "sp", "vd", "sd", "torn"}
Readable(st) == st \in {"vp", "sp", "vd", "sd"}
Fsync(st) == CASE st = "vp" -> "sp" [] st = "vd" -> "sd" [] OTHER -> st
DirFlush(st) == CASE st = "vp" -> "vd" [] st = "sp" -> "sd" [] OTHER -> st

VARIABLES mem, side, mf, mfDur, mfPend, wpc, wc, gen,
          rpc, rc, rfull, hit, got, rpost, crashed
disk == <<mem, side, mf, mfDur, mfPend>>
writers == <<wpc, wc, gen>>
reader == <<rpc, rc, rfull, hit, got, rpost>>
vars == <<disk, writers, reader, crashed>>

Init == /\ mem = [x \in Files |->
                    IF x[1] = 0 /\ Prior # "none"
                    THEN [st |-> IF Prior = "torn" /\ x[2] = 1 /\ x[3] = "U" THEN "torn" ELSE "sd", by |-> 0]
                    ELSE [st |-> "none", by |-> x[1]]]
        /\ side = [x \in Files |-> IF Legacy /\ x[1] = 0 /\ Prior # "none" THEN "ok" ELSE "none"]
        /\ mf = [s \in Slots |-> IF s = 0 /\ Prior # "none" THEN PriorMf ELSE NoMf]
        /\ mfDur = mf
        /\ mfPend = [s \in Slots |-> {}]
        /\ wpc = [w \in Writers |-> "idle"]
        /\ wc = [w \in Writers |-> 1]
        /\ gen = [w \in Writers |-> w]
        /\ rpc = "idle" /\ rc = 1 /\ rfull = NoMf
        /\ hit = [c \in Chroms |-> NoHit]
        /\ got = [c \in Chroms |-> [gen |-> NoHit, by |-> {}]]
        /\ rpost = FALSE /\ crashed = FALSE

Live(w) == wpc[w] \notin {"idle", "done", "dead"}
Here(w, k) == <<gen[w], wc[w], k>>
SideOutcomes == IF ~Legacy THEN {"none"} ELSE IF SideFail THEN {"ok", "none"} ELSE {"ok"}
\* The chromosomes a published manifest names: every one for a full rewrite,
\* the one just written for an incremental run.
Parts(w) == IF FullMode(w) THEN Chroms ELSE {wc[w]}

\* A run builds one generation with a fresh id.
WStart(w) ==
  /\ wpc[w] = "idle"
  /\ wpc' = [wpc EXCEPT ![w] = "d"]
  /\ wc' = [wc EXCEPT ![w] = 1]
  /\ gen' = [gen EXCEPT ![w] = w]
  /\ UNCHANGED <<disk, reader, crashed>>

\* write_member publishes one member through a temp and a rename; legacy text
\* also stores a sidecar that write_npy_cache may fail to write.
PutMember(w, k, next) ==
  /\ mem' = [mem EXCEPT ![Here(w, k)] = [st |-> "vp", by |-> w]]
  /\ \E s \in SideOutcomes : side' = [side EXCEPT ![Here(w, k)] = s]
  /\ wpc' = [wpc EXCEPT ![w] = next]
  /\ UNCHANGED <<mf, mfDur, mfPend, wc, gen, reader, crashed>>

WriteD(w) == wpc[w] = "d" /\ PutMember(w, "D", "u")

WriteU(w) == wpc[w] = "u" /\ PutMember(w, "U", "sync")

\* An incremental run writes only the chromosomes its read found missing.
WSkip(w) ==
  /\ wpc[w] = "d" /\ ~FullMode(w)
  /\ IF wc[w] = NChr
     THEN wpc' = [wpc EXCEPT ![w] = "done"] /\ UNCHANGED wc
     ELSE wc' = [wc EXCEPT ![w] = @ + 1] /\ UNCHANGED wpc
  /\ UNCHANGED <<disk, gen, reader, crashed>>

\* write_member fsyncs both members before it returns. A full rewrite then
\* writes the next chromosome; every other run publishes now.
Sync(w) ==
  /\ wpc[w] = "sync"
  /\ mem' = [x \in Files |-> IF x \in {Here(w, "D"), Here(w, "U")} THEN [mem[x] EXCEPT !.st = Fsync(@)] ELSE mem[x]]
  /\ IF FullMode(w) /\ wc[w] < NChr
     THEN wpc' = [wpc EXCEPT ![w] = "d"] /\ wc' = [wc EXCEPT ![w] = @ + 1]
     ELSE wpc' = [wpc EXCEPT ![w] = "dir"] /\ UNCHANGED wc
  /\ UNCHANGED <<side, mf, mfDur, mfPend, gen, reader, crashed>>

\* publish_manifest first fsyncs the directory, which makes every rename in it
\* durable, members and earlier manifests alike.
Dir(w) ==
  /\ wpc[w] = "dir"
  /\ mem' = [x \in Files |-> [mem[x] EXCEPT !.st = DirFlush(@)]]
  /\ mfDur' = mf
  /\ mfPend' = [s \in Slots |-> {}]
  /\ wpc' = [wpc EXCEPT ![w] = "rename"]
  /\ UNCHANGED <<side, mf, wc, gen, reader, crashed>>

\* Then it writes and fsyncs a temp and renames it onto the manifest. The
\* rename stays pending until the directory's next fsync.
Rename(w) ==
  /\ wpc[w] = "rename"
  /\ LET s == IF FullMode(w) THEN 0 ELSE wc[w]
         v == [gen |-> gen[w], key |-> KeyOf(w), dig |-> DigOf(w),
               parts |-> Parts(w), sync |-> TRUE]
     IN /\ mf' = [mf EXCEPT ![s] = v]
        /\ mfPend' = [mfPend EXCEPT ![s] = @ \cup {v}]
  /\ IF FullMode(w) \/ wc[w] = NChr
     THEN wpc' = [wpc EXCEPT ![w] = "done"] /\ UNCHANGED wc
     ELSE wpc' = [wpc EXCEPT ![w] = "d"] /\ wc' = [wc EXCEPT ![w] = @ + 1]
  /\ UNCHANGED <<mem, side, mfDur, gen, reader, crashed>>

\* A writer is killed, or a write raises, at any step.
KillW(w) ==
  /\ Kill /\ Live(w)
  /\ wpc' = [wpc EXCEPT ![w] = "dead"]
  /\ UNCHANGED <<disk, wc, gen, reader, crashed>>

\* eigen_cache_manifest_is_valid plus the sample-digest check of
\* _validated_eigen_cache; a missing or torn manifest reads as None.
Valid(v, s) == /\ v.gen \in Gens
               /\ v.key = RKey
               /\ \/ v.dig = RDig
                  \/ s = 0 /\ v.dig = ""

\* _member_complete: a .npy member must map whole, a text member need only be
\* non-empty.
PreCheck(st) == IF Legacy THEN st # "none" ELSE Readable(st)
Usable(v, c) == /\ v.gen \in Gens /\ c \in v.parts
                /\ \A k \in Kinds : PreCheck(mem[<<v.gen, c, k>>].st)

RStart ==
  /\ rpc = "idle"
  /\ rpc' = IF Whole THEN "whole" ELSE "full"
  /\ rpost' = crashed
  /\ UNCHANGED <<disk, writers, rc, rfull, hit, got, crashed>>

\* The LOCO reader reads and validates the full manifest once.
RFull ==
  /\ rpc = "full"
  /\ rfull' = IF Valid(mf[0], 0) THEN mf[0] ELSE NoMf
  /\ rpc' = "pick" /\ rc' = 1
  /\ UNCHANGED <<disk, writers, hit, got, rpost, crashed>>

Advance == IF rc = NChr THEN rpc' = "read" /\ rc' = 1 ELSE rpc' = "pick" /\ rc' = rc + 1

\* Each chromosome comes from the full manifest when its pair resolves there,
RPick ==
  /\ rpc = "pick"
  /\ IF Usable(rfull, rc)
     THEN hit' = [hit EXCEPT ![rc] = rfull.gen] /\ Advance
     ELSE rpc' = "chr" /\ UNCHANGED <<hit, rc>>
  /\ UNCHANGED <<disk, writers, rfull, got, rpost, crashed>>

\* else from one read of its own manifest, else it is a miss to recompute.
RChr ==
  /\ rpc = "chr"
  /\ LET v == mf[rc] IN
       hit' = [hit EXCEPT ![rc] = IF Valid(v, rc) /\ Usable(v, rc) THEN v.gen ELSE NoHit]
  /\ Advance
  /\ UNCHANGED <<disk, writers, rfull, got, rpost, crashed>>

\* The whole-genome reader resolves the stable pair through one manifest read
\* and requires the sample digest recorded in the generation name. Without a
\* readable manifest it reads stable names no managed writer creates.
RWhole ==
  /\ rpc = "whole"
  /\ LET v == mf[0] IN
       IF v.gen \in Gens /\ v.dig = RDig
       THEN hit' = [hit EXCEPT ![1] = v.gen] /\ rpc' = "read"
       ELSE rpc' = "error" /\ UNCHANGED hit
  /\ UNCHANGED <<disk, writers, rc, rfull, got, rpost, crashed>>

\* A member reads from a usable sidecar or from its own bytes; a missing or
\* torn member raises.
MemberOK(x) == (Legacy /\ side[x] = "ok") \/ Readable(mem[x].st)
\* LOCO hits read with read_only=True; the whole-genome read stores sidecars.
ReadOnly == ~Whole
Restock(g, c) == [x \in Files |-> IF ~ReadOnly /\ Legacy /\ x[1] = g /\ x[2] = c THEN "ok" ELSE side[x]]
Finish == IF rc = NChr THEN rpc' = "done" /\ UNCHANGED rc ELSE rc' = rc + 1 /\ UNCHANGED rpc

\* read_eigen_files reads both members of each hit in chromosome order.
RRead ==
  /\ rpc = "read"
  /\ LET g == hit[rc] IN
       IF g = NoHit
       THEN Finish /\ UNCHANGED <<side, got>>
       ELSE IF \A k \in Kinds : MemberOK(<<g, rc, k>>)
       THEN /\ got' = [got EXCEPT ![rc] = [gen |-> g, by |-> {mem[<<g, rc, k>>].by : k \in Kinds}]]
            /\ side' = Restock(g, rc)
            /\ Finish
       ELSE rpc' = "error" /\ UNCHANGED <<side, got, rc>>
  /\ UNCHANGED <<mem, mf, mfDur, mfPend, writers, rfull, hit, rpost, crashed>>

PendingFiles == {x \in Files : mem[x].st \in {"vp", "sp"}}
VolatileFiles == {x \in Files : mem[x].st \in {"vp", "vd"}}
AfterCrash(x, gone, torn) ==
  IF x \in gone THEN [mem[x] EXCEPT !.st = "none"]
  ELSE IF Readable(mem[x].st) THEN [mem[x] EXCEPT !.st = IF x \in torn THEN "torn" ELSE "sd"]
  ELSE mem[x]
\* A manifest comes back as its durable value or any rename since; one whose
\* data was not fsynced may come back torn.
Survivors(s) == UNION {IF v.sync THEN {v} ELSE {v, Torn} : v \in {mfDur[s]} \cup mfPend[s]}

\* Power loss: pending renames and unsynced data may be lost, every running
\* process dies, and sidecar data, never fsynced, survives or is torn.
Crash ==
  /\ PowerLoss /\ ~crashed
  /\ \E gone \in SUBSET PendingFiles, torn \in SUBSET VolatileFiles :
       mem' = [x \in Files |-> AfterCrash(x, gone, torn)]
  /\ \E keep \in BOOLEAN :
       side' = [x \in Files |-> IF side[x] = "ok" /\ ~keep THEN "torn" ELSE side[x]]
  /\ mf' \in {f \in [Slots -> UNION {Survivors(s) : s \in Slots}] : \A s \in Slots : f[s] \in Survivors(s)}
  /\ mfDur' = mf'
  /\ mfPend' = [s \in Slots |-> {}]
  /\ wpc' = [w \in Writers |-> IF Live(w) THEN "dead" ELSE wpc[w]]
  /\ rpc' = IF rpc \in {"idle", "done", "error"} THEN rpc ELSE "dead"
  /\ crashed' = TRUE
  /\ UNCHANGED <<wc, gen, rc, rfull, hit, got, rpost>>

Ended == /\ \A w \in Writers : wpc[w] \in {"done", "dead"}
         /\ rpc \in {"done", "error", "dead"}
Done == Ended /\ UNCHANGED vars

WriterStep(w) == WriteD(w) \/ WriteU(w) \/ WSkip(w) \/ Sync(w) \/ Dir(w) \/ Rename(w)
ReaderStep == RFull \/ RPick \/ RChr \/ RWhole \/ RRead

Next == \/ \E w \in Writers : \/ WStart(w) \/ WriteD(w) \/ WriteU(w) \/ WSkip(w)
                              \/ Sync(w) \/ Dir(w) \/ Rename(w) \/ KillW(w)
        \/ RStart \/ RFull \/ RPick \/ RChr \/ RWhole \/ RRead
        \/ Crash \/ Done

Spec == /\ Init /\ [][Next]_vars
        /\ \A w \in Writers : WF_vars(WriterStep(w))
        /\ WF_vars(ReaderStep)

MfVals == [gen : -2..NW, key : {"", "k1", "k2"}, dig : {"", "s1", "s2"},
           parts : SUBSET Chroms, sync : BOOLEAN]
TypeOK ==
  /\ mem \in [Files -> [st : MemSt, by : Gens]]
  /\ side \in [Files -> {"none", "ok", "torn"}]
  /\ mf \in [Slots -> MfVals] /\ mfDur \in [Slots -> MfVals]
  /\ mfPend \in [Slots -> SUBSET MfVals]
  /\ wpc \in [Writers -> {"idle", "d", "u", "sync", "dir", "rename", "done", "dead"}]
  /\ wc \in [Writers -> Chroms] /\ gen \in [Writers -> Gens]
  /\ rpc \in {"idle", "full", "pick", "chr", "whole", "read", "done", "error", "dead"}
  /\ rc \in Chroms /\ rfull \in MfVals
  /\ hit \in [Chroms -> Gens \cup {NoHit}]
  /\ got \in [Chroms -> [gen : Gens \cup {NoHit}, by : SUBSET Gens]]
  /\ rpost \in BOOLEAN /\ crashed \in BOOLEAN

Accepted(c) == got[c].gen \in Gens
\* The pair was computed for the inputs the reader asked for. The
\* whole-genome manifest has no key; only its sample digest is checked.
Matches(g) == DigOf(g) = RDig /\ (Whole \/ KeyOf(g) = RKey)
\* A generation this model's writers published, or a prior one left whole.
Trusted(g) == g \in Writers \/ (g = 0 /\ Prior = "ok")
Named(v) == {<<v.gen, c, k>> : c \in v.parts, k \in Kinds}

\* (1) An accepted pair's members both hold what the generation the manifest
\* named wrote, for the reader's key and sample digest.
AcceptedSound == \A c \in Chroms : Accepted(c) =>
                    /\ got[c].by = {got[c].gen}
                    /\ Matches(got[c].gen)
\* (1, 2, 5) Every manifest, also after power loss, names members that are
\* present and whole: a killed writer leaves the committed generation
\* readable, and no writer names a generation before its members are whole.
CommittedComplete == \A s \in Slots : Trusted(mf[s].gen) =>
                       \A x \in Named(mf[s]) : Readable(mem[x].st)
\* The manifest's own bytes are never torn: its data is flushed before the
\* rename that publishes it.
ManifestWhole == \A s \in Slots : mf[s] # Torn
\* (3) A manifest names one generation's pairs, each still as that
\* generation's writer wrote it, under that writer's key and digest; a
\* chromosome manifest names exactly its own pair.
ManifestCoherent == \A s \in Slots : mf[s].gen \in Gens =>
                      /\ s # 0 => mf[s].parts = {s}
                      /\ mf[s].key = KeyOf(mf[s].gen)
                      /\ mf[s].dig = DigOf(mf[s].gen)
                      /\ \A x \in Named(mf[s]) : mem[x].by = mf[s].gen
\* A damaged LOCO member is a miss to recompute, not an error on first read.
LocoFallsBack == ~Whole => rpc # "error"

\* (4) A LOCO reader's steps change no file.
ReadOnlyHits == [][(~Whole /\ reader' # reader /\ UNCHANGED crashed) => UNCHANGED disk]_vars
\* A started reader finishes: it accepts, falls back or fails.
ReaderEnds == [](rpc # "idle" => <>(rpc \in {"done", "error", "dead"}))

\* States the properties depend on, for the matrix's reach checks.
PostCrashHit == rpost /\ \E c \in Chroms : Accepted(c)
TornMember == \E x \in Files : x[1] # 0 /\ mem[x].st = "torn"
OldAfterKill == /\ \E w \in Writers : wpc[w] = "dead" /\ mem[<<w, 1, "D">>].st # "none"
                /\ \E c \in Chroms : got[c].gen = 0
RacingRenames == \E s \in Slots : Cardinality(mfPend[s]) = 2
DamagedMiss == Prior = "torn" /\ rpc = "done" /\ hit[1] = NoHit
TextReparse == Legacy /\ \E c \in Chroms :
                 Accepted(c) /\ \E k \in Kinds : side[<<got[c].gen, c, k>>] # "ok"
ChrReuseAfterKill == \E c \in Chroms : /\ got[c].gen \in Writers \ FullWriters
                                       /\ wpc[got[c].gen] = "dead"
OverlapCommit == /\ rfull.gen \in Gens /\ mf[0].gen \in Gens /\ mf[0].gen # rfull.gen
                 /\ got[1].gen = rfull.gen
WholeHit == Whole /\ got[1].gen \in Writers
MixedHit == \E c, d \in Chroms : got[c].gen = 0 /\ got[d].gen \in Writers
====
