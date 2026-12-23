import Std.Tactic
/-!
# Temporary, stage, backup and recovery names

Source: src/jamma/utils/atomic_publish.py::_NAME_MAX,
src/jamma/utils/atomic_publish.py::_TEMP_OVERHEAD,
src/jamma/utils/atomic_publish.py::_TEMP_ID,
src/jamma/utils/atomic_publish.py::AtomicOutput.__init__,
src/jamma/utils/atomic_publish.py::publish_temp_path,
src/jamma/utils/atomic_publish.py::_family_base,
src/jamma/utils/atomic_publish.py::OutputBatch.stage,
src/jamma/utils/atomic_publish.py::_recovery_pattern,
src/jamma/utils/atomic_publish.py::_warn_about_leftovers (pattern construction and
`fullmatch`) and src/jamma/utils/atomic_publish.py::_save_original.
Writers nest `AtomicOutput(stage)` in
src/jamma/io/_native_matrix_writer.py::write_native_matrix,
src/jamma/io/matrix_writer.py::write_matrix_parallel,
src/jamma/lmm/assoc_output.py::IncrementalAssocWriter.__enter__,
src/jamma/lmm/eigen_io.py::_save_eigenvalues_text and
src/jamma/lmm/eigen_io.py::publish_manifest, and
`AtomicOutput(stage, suffix=".npy")` in
src/jamma/utils/npy_cache.py::save_npy_atomic and
src/jamma/utils/npy_cache.py::write_npy_cache.
Source read at 86d8fdcb.

Abstraction and assumptions:
- A name is the `List Char` of `path.name`; the parent directory never enters a name.
  `bytes` is `len(os.fsencode(name))`, the UTF-8 length. Lean's `Char` excludes
  surrogates, so names holding undecodable bytes (`surrogateescape`) are not modelled.
- `stem[:-1]` drops the last character, as Python's code-point slice does.
- Integers are Python ints: lengths are `Nat`, `room` is `Int` because it goes negative
  for a long suffix. `shortenRev` returns `none` for a loop that never exits.
- `PurePath.stem` and `PurePath.suffix` follow CPython 3.11-3.13 (`0 < i < len(name) - 1`
  around `name.rfind('.')`), the semantics of the repository's 3.12 environment.
  CPython 3.14 strips leading dots first and accepts a trailing-dot suffix, so names
  ending in `.` or starting with `..` render differently there.
- `str(os.getpid())` and `uuid.uuid4().hex[:8]` are a `TempId`: a nonempty string of
  ASCII digits and 8 lowercase hex characters (`IdShape`). `_TEMP_OVERHEAD` assumes at
  most 10 digits (pid 4294967295); Linux `pid_max` is at most 4194304 and macOS 99999.
- `digest name` stands for `hashlib.blake2s(os.fsencode(name), digest_size=12).hexdigest()`
  and is kept opaque: theorems assume only that it is 24 lowercase hex characters
  (`IsHexDigest`), and the precision theorem that a long name does not contain its own
  digest.
- `_recovery_pattern` with `re.fullmatch` is modelled by `recoveryMatch`, a matcher over
  the parts the pattern concatenates: literal (escaped) stem, name and suffix, and
  `_TEMP_ID`. `[0-9]+` must take a whole digit run because `.` is not a digit, so each
  alternative has at most one match and the matcher needs no backtracking.
- Property 4 (`leftover_precise`, from 67ae8996, c7e181f1 and c002c098) describes each
  name the scan matches as a name `publish_temp_path` builds with its whole stem
  (`wholeTemp`), so it needs no length bound: APFS accepts names over 255 UTF-8 bytes.
  Its ids are any `IdShape`, as `[0-9]+` accepts any digit run; it does not claim a pid
  is a live one. The fourth alternative takes the base's own suffix, so for a target other
  than `.npy` it also names the temp of a writer nested in the stage that passes that
  suffix, which no shipped writer does (`..x.tmp.1.01234567.tmp.2.89abcdef.txt` beside
  `x.txt`).
-/

namespace TempNames

abbrev Name := List Char

/-- `len(os.fsencode(name))`. -/
def bytes (name : Name) : Nat := (name.map Char.utf8Size).sum

/-- `_NAME_MAX`. -/
def NAME_MAX : Nat := 255

/-- `_TEMP_OVERHEAD = len("..tmp.4294967295.01234567")`. -/
def TEMP_OVERHEAD : Nat := bytes "..tmp.4294967295.01234567".toList

/-- `[0-9a-f]` in `_TEMP_ID`. -/
def isHex (c : Char) : Bool := c.isDigit || ('a' ≤ c && c ≤ 'f')

def tmpMark : Name := ['.', 't', 'm', 'p', '.']
def npy : Name := ['.', 'n', 'p', 'y']
def jamma : Name := ['j', 'a', 'm', 'm', 'a', '-']

/-- The pid and uuid parts of one temp name. -/
structure TempId where
  pid : Name
  hex : Name
deriving DecidableEq, Repr

/-- `f".tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"` in `publish_temp_path`, before the
suffix. -/
def TempId.text (i : TempId) : Name := tmpMark ++ i.pid ++ '.' :: i.hex

/-- `str(os.getpid())` and `uuid.uuid4().hex[:8]` have this shape. -/
def IdShape (i : TempId) : Prop :=
  i.pid ≠ [] ∧ i.pid.all Char.isDigit = true ∧ i.hex.length = 8 ∧ i.hex.all isHex = true

instance (i : TempId) : Decidable (IdShape i) := by unfold IdShape; infer_instance

/-- `hashlib.blake2s(..., digest_size=12).hexdigest()` has this shape. -/
def IsHexDigest (d : Name) : Prop := d.length = 24 ∧ d.all isHex = true

instance (d : Name) : Decidable (IsHexDigest d) := by unfold IsHexDigest; infer_instance

/-- Split at `name.rfind('.')` into the parts before and after the last dot. -/
def splitLastDot : Name → Option (Name × Name)
  | [] => none
  | c :: cs =>
    match splitLastDot cs with
    | some (a, t) => some (c :: a, t)
    | none => if c = '.' then some ([], cs) else none

/-- `PurePath.suffix` (CPython 3.11-3.13): `name[i:]` when `0 < i < len(name) - 1`. -/
def pathSuffix (name : Name) : Name :=
  match splitLastDot name with
  | some (a, t) => if a ≠ [] ∧ t ≠ [] then '.' :: t else []
  | none => []

/-- `PurePath.stem` (CPython 3.11-3.13): `name[:i]` when `0 < i < len(name) - 1`. -/
def pathStem (name : Name) : Name :=
  match splitLastDot name with
  | some (a, t) => if a ≠ [] ∧ t ≠ [] then a else name
  | none => name

/-- `publish_temp_path`'s shortening loop on the reversed stem, where
`stem = stem[:-1]` drops the head:
`while stem and len(os.fsencode(stem)) > room`. `none` is a loop that never exits. -/
def shortenRev (room : Int) : Name → Option Name
  | [] => some []
  | c :: r => if room < bytes (c :: r) then shortenRev room r else some (c :: r)

def shorten (room : Int) (stem : Name) : Option Name :=
  (shortenRev room stem.reverse).map List.reverse

/-- `stem = path.stem if suffix else path.name` in `publish_temp_path`. -/
def tempStem (name suffix : Name) : Name := if suffix = [] then name else pathStem name

/-- `publish_temp_path(path, suffix=suffix)`, the name it returns. -/
def publishTempPath (name suffix : Name) (i : TempId) : Option Name :=
  let tail := i.text ++ suffix
  let room : Int := NAME_MAX - bytes ('.' :: tail)
  (shorten room (tempStem name suffix)).map fun stem => '.' :: (stem ++ tail)

/-- `_family_base`. -/
def familyBase (digest : Name → Name) (name : Name) : Name :=
  let limit := NAME_MAX - 2 * TEMP_OVERHEAD
  if bytes name ≤ limit then name
  else
    let short := jamma ++ digest name
    if bytes (short ++ pathSuffix name) ≤ limit then short ++ pathSuffix name else short

/-- `OutputBatch.stage`. -/
def stageName (digest : Name → Name) (target : Name) (i : TempId) : Option Name :=
  let base := familyBase digest target
  publishTempPath base (pathSuffix base) i

/-- `_save_original`: `publish_temp_path(_family_base(target))`. -/
def backupName (digest : Name → Name) (target : Name) (k : TempId) : Option Name :=
  publishTempPath (familyBase digest target) [] k

/-- A writer's `AtomicOutput(stage, suffix=writer)` inside a stage. -/
def nestedName (digest : Name → Name) (target : Name) (i : TempId) (writer : Name)
    (j : TempId) : Option Name :=
  (stageName digest target i).bind fun stage => publishTempPath stage writer j

/-- The stage, backup and nested writer temp that one batch can leave beside `target`. -/
def tempNames (digest : Name → Name) (target : Name) (i j k : TempId) (writer : Name) :
    List Name :=
  [stageName digest target i, backupName digest target k,
    nestedName digest target i writer j].filterMap id

/-- Remove a literal prefix. -/
def dropPrefix : Name → Name → Option Name
  | [], n => some n
  | _ :: _, [] => none
  | c :: p, d :: n => if c = d then dropPrefix p n else none

/-- `_TEMP_ID`, `\.tmp\.[0-9]+\.[0-9a-f]{8}`, consumed from the front. -/
def dropTempId (n : Name) : Option Name :=
  match dropPrefix tmpMark n with
  | none => none
  | some r =>
    match r.dropWhile Char.isDigit with
    | '.' :: h =>
      if r.takeWhile Char.isDigit ≠ [] ∧ (h.take 8).length = 8 ∧ (h.take 8).all isHex = true
      then some (h.drop 8) else none
    | _ => none

/-- `re.fullmatch(_recovery_pattern(base), n)`:
`\.(?:{stem}{ID}{suffix}|{name}{ID}|\.{stem}{ID}{suffix}{ID}|\.{stem}{ID}{ID}{suffix})`. -/
def recoveryMatch (base n : Name) : Bool :=
  let stem := pathStem base
  let suffix := pathSuffix base
  let one := (dropPrefix ('.' :: stem) n).bind dropTempId
  let two := (dropPrefix ('.' :: '.' :: stem) n).bind dropTempId
  one.bind (dropPrefix suffix) == some [] ||
  ((dropPrefix ('.' :: base) n).bind dropTempId) == some [] ||
  ((two.bind (dropPrefix suffix)).bind dropTempId) == some [] ||
  ((two.bind dropTempId).bind (dropPrefix suffix)) == some []

/-- `_warn_about_leftovers`: the base pattern, and the target's own when
`base != path`. -/
def leftoverMatch (digest : Name → Name) (target n : Name) : Bool :=
  let base := familyBase digest target
  recoveryMatch base n || (base != target && recoveryMatch target n)

/-- The name `publish_temp_path(path, suffix=suffix)` returns when it keeps the whole stem
(`publishTempPath_keeps_fitting_stem`). -/
def wholeTemp (name suffix : Name) (i : TempId) : Name :=
  '.' :: (tempStem name suffix ++ (i.text ++ suffix))

/-- The temps of `b`'s family for ids `i` and `j`, each with its whole stem: the stage
`publish_temp_path(b, suffix=b.suffix)`, the backup `publish_temp_path(b)`, and the temp of
a writer nested in the stage that passes no suffix (a text writer) or the family's own
suffix (`np.save`'s `.npy` for a `.npy` target). -/
def familyTemps (b : Name) (i j : TempId) : List Name :=
  [wholeTemp b (pathSuffix b) i, wholeTemp b [] i,
    wholeTemp (wholeTemp b (pathSuffix b) i) [] j,
    wholeTemp (wholeTemp b (pathSuffix b) i) (pathSuffix b) j]

/-- `n` is a temp of `b`'s family for some pid and uuid of the shape `_TEMP_ID` accepts. -/
def FamilyTemp (b n : Name) : Prop :=
  ∃ i j : TempId, IdShape i ∧ IdShape j ∧ n ∈ familyTemps b i j

/-! ## Bounded checks -/

/-- A stand-in digest for evaluation; the theorems quantify over every digest. -/
def fakeDigest (_ : Name) : Name := "0123456789abcdef01234567".toList

#guard TEMP_OVERHEAD = 25
#guard NAME_MAX - 2 * TEMP_OVERHEAD = 205
#guard IsHexDigest (fakeDigest [])

def rep (n : Nat) (c : Char) : Name := List.replicate n c

/-- Target names at every length boundary: 205/206 for `_family_base`, 175/176-byte
suffixes for keeping the suffix, 230 and 255 for one and two ids, and 2-, 3- and 4-byte
characters on both sides of those limits. Names over 255 bytes are included because the
naming functions accept any `Path`. -/
def gridTargets : List Name :=
  let bodies : List Name :=
    ([0, 1, 2, 30, 170, 171, 200, 201, 202, 204, 205, 206, 207, 216, 226, 230, 231, 239, 240,
      241, 246, 250, 251, 254, 255, 256, 300].map fun n => rep n 'p') ++
    ([67, 68, 69, 83, 85].map fun n => rep n '界') ++
    ([50, 51, 52, 63].map fun n => rep n '😀') ++ [rep 102 'é', rep 103 'é']
  let suffixes : List Name :=
    [[], ".txt".toList, npy, ['.'], ".a".toList, ".界".toList, '.' :: rep 174 's',
      '.' :: rep 175 's', '.' :: rep 240 's']
  let plain := bodies.flatMap fun b => suffixes.map fun s => b ++ s
  (plain ++ plain.map ('.' :: ·) ++
    [".study.txt".toList, "..foo".toList, "foo.".toList, "...".toList, "a..b".toList,
      "result.pheno1.assoc.txt".toList, "result.loco.cXX.chr1.npy".toList]).filter
    fun n => n ≠ [] ∧ n ≠ ['.'] ∧ n ≠ ['.', '.']

def gridIds : List (TempId × TempId × TempId) :=
  let lo : TempId := ⟨['0'], "00000000".toList⟩
  let hi : TempId := ⟨"4294967295".toList, "ffffffff".toList⟩
  let mid : TempId := ⟨"4194304".toList, "0123abcd".toList⟩
  [(lo, lo, lo), (hi, hi, hi), (hi, lo, mid), (lo, hi, hi)]

/-- Properties 1-3 at one grid point. -/
def gridOk (target : Name) (ids : TempId × TempId × TempId) (writer : Name) : Bool :=
  let (i, j, k) := ids
  let names := tempNames fakeDigest target i j k writer
  names.length == 3 &&
  names.all (fun n => bytes n ≤ NAME_MAX) &&
  (!(writer == [] || pathSuffix target == npy) || names.all (leftoverMatch fakeDigest target)) &&
  !leftoverMatch fakeDigest target target &&
  bytes (familyBase fakeDigest target) ≤ NAME_MAX - 2 * TEMP_OVERHEAD &&
  (!(bytes target ≤ NAME_MAX - 2 * TEMP_OVERHEAD) || familyBase fakeDigest target == target)

def gridPoints : List (Name × (TempId × TempId × TempId) × Name) :=
  gridTargets.flatMap fun t => gridIds.flatMap fun ids => [(t, ids, []), (t, ids, npy)]

def badGrid : List (Name × (TempId × TempId × TempId) × Name) :=
  gridPoints.filter fun (t, ids, w) => !gridOk t ids w

#eval badGrid.length   -- 0
#guard badGrid.isEmpty

/-- A direct `publish_temp_path(target, suffix)` from a single-file publish, or from a
writer before `_family_base`, as the target's own pattern must name it. -/
def directOk (target suffix : Name) (i : TempId) : Bool :=
  match publishTempPath target suffix i with
  | some n => leftoverMatch fakeDigest target n
  | none => false

-- Reach: the search contains an exactly-255-byte nested temp, a shortened base, a base
-- that drops its suffix, a truncating publish and an intact full-name temp of a long target.
#guard gridPoints.any fun (t, (i, j, k), w) =>
  (tempNames fakeDigest t i j k w).any fun n => bytes n == NAME_MAX
#guard gridTargets.any fun t => familyBase fakeDigest t != t
#guard gridTargets.any fun t =>
  familyBase fakeDigest t != t && pathSuffix (familyBase fakeDigest t) == [] && pathSuffix t != []
#guard gridPoints.any fun (t, (i, j, _), w) =>
  match stageName fakeDigest t i with
  | some s => match publishTempPath s w j with
    | some n => decide (bytes n < bytes ('.' :: (tempStem s w ++ j.text ++ w)))
    | none => false
  | none => false
#guard gridPoints.any fun (t, (i, _, _), _) =>
  familyBase fakeDigest t != t && directOk t [] i

/-- Full-name temps that `publish_temp_path` kept intact and the scan misses. -/
def badDirect : List Name :=
  gridTargets.filter fun t => gridIds.any fun (i, _, _) =>
    [[], pathSuffix t].any fun s =>
      decide (bytes ('.' :: (tempStem t s ++ i.text ++ s)) ≤ NAME_MAX) && !directOk t s i

#eval badDirect.length   -- 0
#guard badDirect.isEmpty

/-- Outside property 2: a single-file publish of a long target truncates its temp, and the
scan names neither the truncated full name nor the base form. -/
def truncatedDirect : List Name :=
  gridTargets.filter fun t => gridIds.any fun (i, _, _) => !directOk t [] i

#eval truncatedDirect.length
#guard truncatedDirect.contains (rep 246 'p' ++ ".txt".toList)

/-! ### Property 4: the scan names only the family's own temps -/

/-- Ids at both ends of `_TEMP_ID`, and a pid longer than any real one, which `[0-9]+`
still accepts. -/
def precisionIds : List (TempId × TempId) :=
  let lo : TempId := ⟨['0'], "00000000".toList⟩
  let hi : TempId := ⟨"4294967295".toList, "ffffffff".toList⟩
  let long : TempId := ⟨"123456789012345678901234567890".toList, "0123abcd".toList⟩
  [(lo, hi), (hi, lo), (long, long)]

/-- Targets from the fix commits' tests, odd dots, and both sides of `_family_base`'s limit. -/
def precisionTargets : List Name :=
  ["x.txt".toList, "x".toList, "result.loco.cXX.chr1.npy".toList,
    "result.pheno1.assoc.txt".toList, ".study.txt".toList, "foo.".toList, "..foo".toList,
    "a..b".toList, rep 205 'p', rep 206 'p', rep 201 'p' ++ ".txt".toList,
    rep 216 'p' ++ ".txt".toList, rep 251 'p' ++ npy, rep 68 '界' ++ npy]

/-- Names a scan of `t` must judge: every family temp of `t`, of its base, of its stem as a
target of its own, of the stem with another format's suffix, and of nearby families
(`chr10` beside `chr1`, `{name}x.txt`), each also with text after its last id and without
its leading dot. -/
def candidates (t : Name) : List Name :=
  let near : List Name :=
    [t, familyBase fakeDigest t, pathStem t, pathStem t ++ ".txt".toList, pathStem t ++ npy,
      pathStem t ++ '0' :: pathSuffix t, pathStem t ++ 'x' :: pathSuffix t, t ++ npy]
  let temps := near.flatMap fun u => precisionIds.flatMap fun (i, j) => familyTemps u i j
  temps ++ temps.map (· ++ ['x']) ++ temps.map List.tail

/-- `FamilyTemp b n` over the bounded ids. -/
def familyIn (b n : Name) : Bool :=
  precisionIds.any fun (i, j) => (familyTemps b i j).contains n

/-- Candidates the scan names that are no family temp of the base or the long full name. -/
def namedOutsideFamily : List (Name × Name) :=
  precisionTargets.flatMap fun t =>
    let base := familyBase fakeDigest t
    ((candidates t).filter fun n =>
      leftoverMatch fakeDigest t n && !(familyIn base n || (base != t && familyIn t n))).map
      fun n => (t, n)

#eval namedOutsideFamily.length   -- 0
#guard namedOutsideFamily.isEmpty

-- Reach: every layout of every base is a candidate and named, including a 30-digit pid,
-- and so is every full-name layout of a target `_family_base` shortened.
#guard precisionTargets.all fun t => precisionIds.all fun (i, j) =>
  (familyTemps (familyBase fakeDigest t) i j).all fun n =>
    (candidates t).contains n && leftoverMatch fakeDigest t n
#guard precisionTargets.any fun t => familyBase fakeDigest t != t &&
  precisionIds.all fun (i, j) => (familyTemps t i j).all (leftoverMatch fakeDigest t)

-- Near misses, as the real pattern judges them: the temp of a target `x`, another
-- format's stage with the same stem, a backup with text after its id, and the lookalikes
-- from the tests of 67ae8996 and c002c098.
#guard !leftoverMatch fakeDigest "x.txt".toList ".x.tmp.1.01234567".toList
#guard !leftoverMatch fakeDigest "x.txt".toList ".x.tmp.1.01234567.npy".toList
#guard !leftoverMatch fakeDigest "x.txt".toList ".x.txt.tmp.1.01234567x".toList
#guard !leftoverMatch fakeDigest "result.loco.cXX.chr1.npy".toList
  ".result.loco.cXX.chr1.tmp.11.eeeeeeee.txt".toList
#guard !leftoverMatch fakeDigest "result.loco.cXX.chr1.npy".toList
  ".result.loco.cXX.chr10.tmp.11.dddddddd.npy".toList
#guard !leftoverMatch fakeDigest (rep 216 'p' ++ ".txt".toList)
  ('.' :: (rep 216 'p' ++ "x.txt.tmp.42.89abcdef".toList))
-- The fourth alternative uses the target's own suffix, so for a `.txt` target it also
-- names a writer temp that passes `.txt`, which no shipped writer leaves.
#guard leftoverMatch fakeDigest "x.txt".toList "..x.tmp.1.01234567.tmp.2.89abcdef.txt".toList

/-! ## Lemmas -/

private theorem bytes_cons (c : Char) (l : Name) : bytes (c :: l) = c.utf8Size + bytes l := by
  simp [bytes]

private theorem bytes_append (a b : Name) : bytes (a ++ b) = bytes a + bytes b := by
  simp [bytes, List.sum_append]

private theorem bytes_reverse (a : Name) : bytes a.reverse = bytes a := by
  simp [bytes, List.map_reverse, List.sum_reverse]

private theorem dot_size : '.'.utf8Size = 1 := by decide

private theorem ascii_size (c : Char) (h : c.val ≤ 127) : c.utf8Size = 1 := by
  simp only [Char.utf8Size]
  split
  · rfl
  · exact absurd h ‹_›

private theorem hex_size (c : Char) (h : isHex c = true) : c.utf8Size = 1 := by
  apply ascii_size
  simp only [isHex, Char.isDigit, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with h | h
  · exact UInt32.le_trans h.2 (by decide)
  · exact UInt32.le_trans h.2 (by decide)

private theorem digit_hex (c : Char) (h : c.isDigit = true) : isHex c = true := by
  simp [isHex, h]

private theorem bytes_of_hex (l : Name) (h : l.all isHex = true) : bytes l = l.length := by
  induction l with
  | nil => rfl
  | cons c l ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    rw [bytes_cons, hex_size c h.1, ih h.2, List.length_cons]
    omega

private theorem bytes_of_digits (l : Name) (h : l.all Char.isDigit = true) :
    bytes l = l.length := by
  apply bytes_of_hex
  simp only [List.all_eq_true] at h ⊢
  exact fun c hc => digit_hex c (h c hc)

private theorem text_bytes (i : TempId) (h : IdShape i) : bytes i.text = 14 + i.pid.length := by
  obtain ⟨_, hd, hl, hh⟩ := h
  simp only [TempId.text, bytes_append, bytes_cons, bytes_of_digits _ hd, bytes_of_hex _ hh, hl,
    dot_size]
  have : bytes tmpMark = 5 := by decide
  omega

private theorem limit_eq : NAME_MAX - 2 * TEMP_OVERHEAD = 205 := by decide

private theorem shortenRev_isSome (room : Int) (r : Name) : (shortenRev room r).isSome = true := by
  induction r with
  | nil => rfl
  | cons c r ih =>
    simp only [shortenRev]
    split
    · exact ih
    · rfl

private theorem shortenRev_fits (room : Int) (hr : 0 ≤ room) (r : Name) :
    ∃ s, shortenRev room r = some s ∧ (bytes s : Int) ≤ room := by
  induction r with
  | nil => exact ⟨[], rfl, by simp [bytes]; omega⟩
  | cons c r ih =>
    simp only [shortenRev]
    split
    · exact ih
    · exact ⟨c :: r, rfl, by omega⟩

private theorem shortenRev_keeps (room : Int) (r : Name) (h : (bytes r : Int) ≤ room) :
    shortenRev room r = some r := by
  cases r with
  | nil => rfl
  | cons c r =>
    simp only [shortenRev]
    split
    · omega
    · rfl

private theorem shortenRev_empties (room : Int) (h : room < 0) (r : Name) :
    shortenRev room r = some [] := by
  induction r with
  | nil => rfl
  | cons c r ih =>
    simp only [shortenRev]
    split
    · exact ih
    · omega

/-- The exact name `publish_temp_path` returns whenever the ids and suffix fit. -/
private theorem publishTempPath_le (name suffix : Name) (i : TempId)
    (htail : bytes ('.' :: (i.text ++ suffix)) ≤ NAME_MAX) (n : Name)
    (h : publishTempPath name suffix i = some n) : bytes n ≤ NAME_MAX := by
  simp only [publishTempPath, shorten] at h
  obtain ⟨s, hs, hb⟩ := shortenRev_fits (NAME_MAX - bytes ('.' :: (i.text ++ suffix)))
    (by omega) (tempStem name suffix).reverse
  rw [hs] at h
  simp only [Option.map_some, Option.some.injEq] at h
  subst h
  simp only [bytes_cons, bytes_append, bytes_reverse] at hb htail ⊢
  omega

private theorem splitLastDot_none (t : Name) (h : '.' ∉ t) : splitLastDot t = none := by
  induction t with
  | nil => rfl
  | cons c t ih =>
    simp only [List.mem_cons, not_or] at h
    simp only [splitLastDot, ih h.2]
    split
    · exact absurd ‹c = '.'›.symm h.1
    · rfl

private theorem splitLastDot_append (a t : Name) (h : '.' ∉ t) :
    splitLastDot (a ++ '.' :: t) = some (a, t) := by
  induction a with
  | nil => simp [splitLastDot, splitLastDot_none t h]
  | cons c a ih => simp [splitLastDot, ih]

private theorem no_dot_of_none (t : Name) (h : splitLastDot t = none) : '.' ∉ t := by
  induction t with
  | nil => simp
  | cons c t ih =>
    simp only [splitLastDot] at h
    split at h
    · simp at h
    · split at h
      · simp at h
      · simp only [List.mem_cons, not_or]
        exact ⟨fun e => ‹¬c = '.'› e.symm, ih ‹_›⟩

private theorem splitLastDot_spec (n a t : Name) (h : splitLastDot n = some (a, t)) :
    n = a ++ '.' :: t ∧ '.' ∉ t := by
  induction n generalizing a with
  | nil => simp [splitLastDot] at h
  | cons c cs ih =>
    simp only [splitLastDot] at h
    split at h
    · rename_i a' t' e
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      obtain ⟨h1, h2⟩ := ih a' e
      exact ⟨by simp [h1], h2⟩
    · rename_i e
      split at h
      · simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        exact ⟨by simp [‹c = '.'›], no_dot_of_none cs e⟩
      · simp at h

private theorem stem_append_suffix (n : Name) : pathStem n ++ pathSuffix n = n := by
  unfold pathStem pathSuffix
  cases h : splitLastDot n with
  | none => simp
  | some p =>
    obtain ⟨a, t⟩ := p
    by_cases hc : a ≠ [] ∧ t ≠ []
    · dsimp only; rw [ite_eq_left hc, ite_eq_left hc]
      exact (splitLastDot_spec n a t h).1.symm
    · simp [hc]

private theorem suffix_shape (n : Name) :
    pathSuffix n = [] ∨ ∃ t, pathSuffix n = '.' :: t ∧ t ≠ [] ∧ '.' ∉ t := by
  unfold pathSuffix
  cases h : splitLastDot n with
  | none => simp
  | some p =>
    obtain ⟨a, t⟩ := p
    by_cases hc : a ≠ [] ∧ t ≠ []
    · dsimp only; rw [ite_eq_left hc]
      exact Or.inr ⟨t, rfl, hc.2, (splitLastDot_spec n a t h).2⟩
    · simp [hc]

private theorem split_valid (a t : Name) (ha : a ≠ []) (ht : t ≠ []) (h : '.' ∉ t) :
    pathSuffix (a ++ '.' :: t) = '.' :: t ∧ pathStem (a ++ '.' :: t) = a := by
  simp [pathSuffix, pathStem, splitLastDot_append a t h, ha, ht]

private theorem stem_of_no_suffix (n : Name) (h : pathSuffix n = []) : pathStem n = n := by
  have := stem_append_suffix n
  rw [h, List.append_nil] at this
  exact this

private theorem tempStem_own (n : Name) : tempStem n (pathSuffix n) = pathStem n := by
  unfold tempStem
  split
  · exact (stem_of_no_suffix n ‹_›).symm
  · rfl

private theorem bytes_suffix_le (n : Name) : bytes (pathStem n) + bytes (pathSuffix n) = bytes n := by
  rw [← bytes_append, stem_append_suffix]

private theorem npy_parts : npy = '.' :: ['n', 'p', 'y'] ∧ ['n', 'p', 'y'] ≠ [] ∧
    '.' ∉ ['n', 'p', 'y'] := by decide

private theorem npy_suffix (a : Name) (ha : a ≠ []) :
    pathSuffix (a ++ npy) = npy ∧ pathStem (a ++ npy) = a := by
  obtain ⟨e, ht, hn⟩ := npy_parts
  rw [e]
  exact split_valid a _ ha ht hn

private theorem digest_bytes (d : Name) (hd : IsHexDigest d) : bytes (jamma ++ d) = 30 := by
  rw [bytes_append, bytes_of_hex d hd.2, hd.1]
  decide

private theorem no_dot_short (d : Name) (hd : IsHexDigest d) : '.' ∉ jamma ++ d := by
  intro h
  rcases List.mem_append.mp h with h | h
  · exact absurd h (by decide)
  · have := List.all_eq_true.mp hd.2 '.' h
    exact absurd this (by decide)

/-- A shortened base keeps a `.npy` suffix. -/
private theorem familyBase_npy (digest : Name → Name) (target : Name)
    (hd : IsHexDigest (digest target)) (hs : pathSuffix target = npy) :
    pathSuffix (familyBase digest target) = npy := by
  unfold familyBase
  simp only
  split
  · exact hs
  · rw [hs, ite_eq_left (by rw [bytes_append, digest_bytes _ hd, limit_eq]; decide)]
    exact (npy_suffix _ (by simp [jamma])).1

private theorem dropPrefix_append (p r : Name) : dropPrefix p (p ++ r) = some r := by
  induction p with
  | nil => rfl
  | cons c p ih => simp [dropPrefix, ih]

private theorem dropPrefix_self (p : Name) : dropPrefix p p = some [] := by
  simpa using dropPrefix_append p []

private theorem dropPrefix_spec (p n r : Name) (h : dropPrefix p n = some r) : n = p ++ r := by
  induction p generalizing n with
  | nil => simp only [dropPrefix, Option.some.injEq] at h; simp [h]
  | cons c p ih =>
    cases n with
    | nil => simp [dropPrefix] at h
    | cons d n =>
      simp only [dropPrefix] at h
      split at h
      · rw [ih n h, ‹c = d›]
        rfl
      · simp at h

private theorem takeWhile_digits (d rest : Name) (hd : d.all Char.isDigit = true) :
    (d ++ '.' :: rest).takeWhile Char.isDigit = d := by
  induction d with
  | nil => simp [show Char.isDigit '.' = false by decide]
  | cons c d ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hd
    simp [hd.1, ih hd.2]

private theorem dropWhile_digits (d rest : Name) (hd : d.all Char.isDigit = true) :
    (d ++ '.' :: rest).dropWhile Char.isDigit = '.' :: rest := by
  induction d with
  | nil => simp [show Char.isDigit '.' = false by decide]
  | cons c d ih =>
    simp only [List.all_cons, Bool.and_eq_true] at hd
    simp [hd.1, ih hd.2]

private theorem dropTempId_text (i : TempId) (h : IdShape i) (rest : Name) :
    dropTempId (i.text ++ rest) = some rest := by
  obtain ⟨hp, hd, hl, hh⟩ := h
  have e : i.text ++ rest = tmpMark ++ (i.pid ++ '.' :: (i.hex ++ rest)) := by
    simp [TempId.text]
  rw [e]
  unfold dropTempId
  rw [dropPrefix_append]
  simp only [dropWhile_digits _ _ hd, takeWhile_digits _ _ hd, List.take_left' hl,
    List.drop_left' hl]
  simp [hp, hl, hh]

private theorem dropTempId_spec (n r : Name) (h : dropTempId n = some r) :
    r.length + 15 ≤ n.length := by
  unfold dropTempId at h
  split at h
  · simp at h
  · rename_i m hm
    have hn := dropPrefix_spec _ _ _ hm
    have hsplit := List.takeWhile_append_dropWhile (p := Char.isDigit) (l := m)
    split at h
    · rename_i hx hdw
      split at h
      · rename_i hc
        simp only [Option.some.injEq] at h
        subst h
        have h8 : 8 ≤ hx.length := by
          have := hc.2.1
          simp only [List.length_take] at this
          omega
        have h1 : 1 ≤ (m.takeWhile Char.isDigit).length := by
          cases hw : m.takeWhile Char.isDigit with
          | nil => exact absurd hw hc.1
          | cons _ _ => simp
        rw [hdw] at hsplit
        have hm' := congrArg List.length hsplit
        simp only [List.length_append, List.length_cons] at hm'
        rw [hn]
        simp only [tmpMark, List.length_append, List.length_cons, List.length_nil,
          List.length_drop]
        omega
      · simp at h
    · simp at h

private theorem bind_some {α β : Type} {o : Option α} {f : α → Option β} {b : β}
    (h : o.bind f = some b) : ∃ a, o = some a ∧ f a = some b :=
  Option.bind_eq_some_iff.mp h

/-- Every name a recovery pattern accepts is at least 16 characters longer than the name
the pattern was built from, and contains every prefix of that name's stem. -/
private theorem recoveryMatch_spec (base n : Name) (h : recoveryMatch base n = true) :
    base.length + 16 ≤ n.length ∧ ∀ w, w <+: pathStem base → w <:+: n := by
  have parts := congrArg List.length (stem_append_suffix base)
  rw [List.length_append] at parts
  have inStem : ∀ (p : Name) w, w <+: pathStem base → w <:+: p ++ pathStem base := by
    intro p w ⟨t, ht⟩
    exact ⟨p, t, by rw [← ht, List.append_assoc]⟩
  have inBase : ∀ w, w <+: pathStem base → w <:+: '.' :: base := by
    intro w ⟨t, ht⟩
    refine ⟨['.'], t ++ pathSuffix base, ?_⟩
    have e := stem_append_suffix base
    rw [← ht] at e
    calc ['.'] ++ w ++ (t ++ pathSuffix base) = '.' :: (w ++ t ++ pathSuffix base) := by simp
      _ = '.' :: base := by rw [e]
  unfold recoveryMatch at h
  simp only [Bool.or_eq_true, beq_iff_eq] at h
  rcases h with ((h | h) | h) | h
  · obtain ⟨m1, h1, h2⟩ := bind_some h
    obtain ⟨m0, h0, ht⟩ := bind_some h1
    have e0 := dropPrefix_spec _ _ _ h0
    have l1 := dropTempId_spec _ _ ht
    have e2 := dropPrefix_spec _ _ _ h2
    subst e0
    refine ⟨?_, fun w hw => (inStem ['.'] w hw).trans (List.prefix_append _ _).isInfix⟩
    simp only [e2, List.length_append, List.length_cons, List.length_nil] at l1 ⊢
    omega
  · obtain ⟨m0, h0, ht⟩ := bind_some h
    have e0 := dropPrefix_spec _ _ _ h0
    have l1 := dropTempId_spec _ _ ht
    subst e0
    refine ⟨?_, fun w hw => (inBase w hw).trans (List.prefix_append _ _).isInfix⟩
    simp only [List.length_append, List.length_cons, List.length_nil] at l1 ⊢
    omega
  · obtain ⟨m2, h2, ht2⟩ := bind_some h
    obtain ⟨m1, h1, hx⟩ := bind_some h2
    obtain ⟨m0, h0, ht⟩ := bind_some h1
    have e0 := dropPrefix_spec _ _ _ h0
    have l0 := dropTempId_spec _ _ ht
    have ex := dropPrefix_spec _ _ _ hx
    have l2 := dropTempId_spec _ _ ht2
    subst e0
    refine ⟨?_, fun w hw => (inStem ['.', '.'] w hw).trans (List.prefix_append _ _).isInfix⟩
    simp only [ex, List.length_append, List.length_cons, List.length_nil] at l0 l2 ⊢
    omega
  · obtain ⟨m2, h2, hx⟩ := bind_some h
    obtain ⟨m1, h1, ht2⟩ := bind_some h2
    obtain ⟨m0, h0, ht⟩ := bind_some h1
    have e0 := dropPrefix_spec _ _ _ h0
    have l0 := dropTempId_spec _ _ ht
    have ex := dropPrefix_spec _ _ _ hx
    have l2 := dropTempId_spec _ _ ht2
    subst e0
    refine ⟨?_, fun w hw => (inStem ['.', '.'] w hw).trans (List.prefix_append _ _).isInfix⟩
    simp only [ex, List.length_append, List.length_cons, List.length_nil] at l0 l2 ⊢
    omega

private theorem dropTempId_only (i : TempId) (hi : IdShape i) : dropTempId i.text = some [] := by
  simpa using dropTempId_text i hi []

private theorem match_stage (base : Name) (i : TempId) (hi : IdShape i) :
    recoveryMatch base ('.' :: (pathStem base ++ (i.text ++ pathSuffix base))) = true := by
  have h1 := dropPrefix_append ('.' :: pathStem base) (i.text ++ pathSuffix base)
  simp only [List.cons_append] at h1
  unfold recoveryMatch
  simp only [h1, Option.bind_some, dropTempId_text i hi, dropPrefix_self, beq_self_eq_true,
    Bool.true_or]

private theorem match_backup (base : Name) (k : TempId) (hk : IdShape k) :
    recoveryMatch base ('.' :: (base ++ k.text)) = true := by
  have h1 := dropPrefix_append ('.' :: base) k.text
  simp only [List.cons_append] at h1
  unfold recoveryMatch
  simp only [h1, Option.bind_some, dropTempId_only k hk, beq_self_eq_true, Bool.true_or,
    Bool.or_true]

private theorem match_nested (base : Name) (i j : TempId) (hi : IdShape i) (hj : IdShape j) :
    recoveryMatch base
      ('.' :: '.' :: (pathStem base ++ (i.text ++ (pathSuffix base ++ j.text)))) = true := by
  have h1 :=
    dropPrefix_append ('.' :: '.' :: pathStem base) (i.text ++ (pathSuffix base ++ j.text))
  simp only [List.cons_append] at h1
  unfold recoveryMatch
  simp only [h1, Option.bind_some, dropTempId_text i hi, dropPrefix_append, dropTempId_only j hj,
    beq_self_eq_true, Bool.true_or, Bool.or_true]

private theorem match_binary (base : Name) (i j : TempId) (hi : IdShape i) (hj : IdShape j) :
    recoveryMatch base
      ('.' :: '.' :: (pathStem base ++ (i.text ++ (j.text ++ pathSuffix base)))) = true := by
  have h1 :=
    dropPrefix_append ('.' :: '.' :: pathStem base) (i.text ++ (j.text ++ pathSuffix base))
  simp only [List.cons_append] at h1
  unfold recoveryMatch
  simp only [h1, Option.bind_some, dropTempId_text i hi, dropTempId_text j hj, dropPrefix_self,
    beq_self_eq_true, Bool.or_true]

private theorem leftover_of_base (digest : Name → Name) (target n : Name)
    (h : recoveryMatch (familyBase digest target) n = true) : leftoverMatch digest target n = true := by
  simp [leftoverMatch, h]

private theorem leftover_of_target (digest : Name → Name) (target n : Name)
    (h : recoveryMatch target n = true) : leftoverMatch digest target n = true := by
  unfold leftoverMatch
  by_cases hb : familyBase digest target = target
  · simp [hb, h]
  · simp [hb, h]

/-- `_TEMP_ID` consumed from the front is exactly one temp id of the shape it accepts. -/
private theorem dropTempId_inv (n r : Name) (h : dropTempId n = some r) :
    ∃ i, IdShape i ∧ n = i.text ++ r := by
  unfold dropTempId at h
  split at h
  · simp at h
  · rename_i m hm
    have hn := dropPrefix_spec _ _ _ hm
    have hsplit := List.takeWhile_append_dropWhile (p := Char.isDigit) (l := m)
    split at h
    · rename_i hx hdw
      split at h
      · rename_i hc
        simp only [Option.some.injEq] at h
        subst h
        obtain ⟨d, hd⟩ : ∃ d, d = m.takeWhile Char.isDigit := ⟨_, rfl⟩
        rw [← hd] at hc hsplit
        rw [hdw] at hsplit
        refine ⟨⟨d, hx.take 8⟩, ⟨hc.1, by rw [hd]; exact List.all_takeWhile, ?_, hc.2.2⟩, ?_⟩
        · simpa using hc.2.1
        · rw [hn, ← hsplit]
          simp [TempId.text]
      · simp at h
    · simp at h

private theorem wholeTemp_own (b : Name) (i : TempId) :
    wholeTemp b (pathSuffix b) i = '.' :: (pathStem b ++ (i.text ++ pathSuffix b)) := by
  rw [wholeTemp, tempStem_own]

private theorem wholeTemp_none (b : Name) (i : TempId) :
    wholeTemp b [] i = '.' :: (b ++ i.text) := by
  simp [wholeTemp, tempStem]

/-- A writer that passes the family's own suffix keeps the stage's stem and both ids. -/
private theorem wholeTemp_nested_own (b : Name) (i j : TempId) :
    wholeTemp (wholeTemp b (pathSuffix b) i) (pathSuffix b) j =
      '.' :: '.' :: (pathStem b ++ (i.text ++ (j.text ++ pathSuffix b))) := by
  rw [wholeTemp_own]
  rcases suffix_shape b with h | ⟨t, h, ht, hn⟩
  · rw [h]
    simp [wholeTemp, tempStem]
  · rw [h]
    have e : '.' :: (pathStem b ++ (i.text ++ '.' :: t)) =
        ('.' :: (pathStem b ++ i.text)) ++ '.' :: t := by simp
    have parts := split_valid ('.' :: (pathStem b ++ i.text)) t (by simp) ht hn
    simp only [wholeTemp, tempStem, reduceCtorEq, ite_false]
    rw [e, parts.2]
    simp

/-- Every name a recovery pattern accepts is one of the four temps of its base's family. -/
private theorem recoveryMatch_family (b n : Name) (h : recoveryMatch b n = true) :
    FamilyTemp b n := by
  unfold recoveryMatch at h
  simp only [Bool.or_eq_true, beq_iff_eq] at h
  rcases h with ((h | h) | h) | h
  · obtain ⟨m1, h1, h2⟩ := bind_some h
    obtain ⟨m0, h0, ht⟩ := bind_some h1
    obtain ⟨i, hi, e1⟩ := dropTempId_inv _ _ ht
    have e0 := dropPrefix_spec _ _ _ h0
    have e2 := dropPrefix_spec _ _ _ h2
    have e : n = wholeTemp b (pathSuffix b) i := by
      rw [wholeTemp_own, e0, e1, e2]
      simp
    exact ⟨i, i, hi, hi, by simp [familyTemps, e]⟩
  · obtain ⟨m0, h0, ht⟩ := bind_some h
    obtain ⟨i, hi, e1⟩ := dropTempId_inv _ _ ht
    have e0 := dropPrefix_spec _ _ _ h0
    have e : n = wholeTemp b [] i := by
      rw [wholeTemp_none, e0, e1]
      simp
    exact ⟨i, i, hi, hi, by simp [familyTemps, e]⟩
  · obtain ⟨m2, h2, ht2⟩ := bind_some h
    obtain ⟨m1, h1, hx⟩ := bind_some h2
    obtain ⟨m0, h0, ht⟩ := bind_some h1
    obtain ⟨i, hi, e1⟩ := dropTempId_inv _ _ ht
    obtain ⟨j, hj, e3⟩ := dropTempId_inv _ _ ht2
    have e0 := dropPrefix_spec _ _ _ h0
    have e2 := dropPrefix_spec _ _ _ hx
    have e : n = wholeTemp (wholeTemp b (pathSuffix b) i) [] j := by
      rw [wholeTemp_none, wholeTemp_own, e0, e1, e2, e3]
      simp
    exact ⟨i, j, hi, hj, by simp [familyTemps, e]⟩
  · obtain ⟨m2, h2, hx⟩ := bind_some h
    obtain ⟨m1, h1, ht2⟩ := bind_some h2
    obtain ⟨m0, h0, ht⟩ := bind_some h1
    obtain ⟨i, hi, e1⟩ := dropTempId_inv _ _ ht
    obtain ⟨j, hj, e3⟩ := dropTempId_inv _ _ ht2
    have e0 := dropPrefix_spec _ _ _ h0
    have e2 := dropPrefix_spec _ _ _ hx
    have e : n = wholeTemp (wholeTemp b (pathSuffix b) i) (pathSuffix b) j := by
      rw [wholeTemp_nested_own, e0, e1, e3, e2]
      simp
    exact ⟨i, j, hi, hj, by simp [familyTemps, e]⟩

/-! ## Theorems -/

/-- `publish_temp_path` always returns: the shortening loop stops at an empty stem. -/
theorem publishTempPath_returns (name suffix : Name) (i : TempId) :
    (publishTempPath name suffix i).isSome = true := by
  simp only [publishTempPath, shorten, Option.isSome_map]
  exact shortenRev_isSome _ _

/-- A name that fits keeps its whole stem. -/
theorem publishTempPath_keeps_fitting_stem (name suffix : Name) (i : TempId)
    (hfit : bytes ('.' :: (tempStem name suffix ++ i.text ++ suffix)) ≤ NAME_MAX) :
    publishTempPath name suffix i = some ('.' :: (tempStem name suffix ++ (i.text ++ suffix))) := by
  have hb : ((bytes (tempStem name suffix).reverse : Nat) : Int) ≤
      (NAME_MAX : Int) - (bytes ('.' :: (i.text ++ suffix)) : Int) := by
    simp only [bytes_cons, bytes_append, bytes_reverse] at hfit ⊢
    omega
  simp only [publishTempPath, shorten, shortenRev_keeps _ _ hb, Option.map_some,
    List.reverse_reverse]

/-- Every temp name fits 255 bytes when the ids and suffix alone fit. -/
theorem publishTempPath_fits (name suffix : Name) (i : TempId)
    (htail : bytes ('.' :: (i.text ++ suffix)) ≤ NAME_MAX) :
    ∃ n, publishTempPath name suffix i = some n ∧ bytes n ≤ NAME_MAX := by
  obtain ⟨s, hs, _⟩ := shortenRev_fits (NAME_MAX - bytes ('.' :: (i.text ++ suffix)))
    (by omega) (tempStem name suffix).reverse
  have h : publishTempPath name suffix i = some ('.' :: (s.reverse ++ (i.text ++ suffix))) := by
    simp only [publishTempPath, shorten, hs, Option.map_some]
  exact ⟨_, h, publishTempPath_le name suffix i htail _ h⟩

/-- A suffix too long for any stem empties the stem and returns a name over 255 bytes. -/
theorem publishTempPath_overlong (name suffix : Name) (i : TempId)
    (hlong : NAME_MAX < bytes ('.' :: (i.text ++ suffix))) :
    publishTempPath name suffix i = some ('.' :: (i.text ++ suffix)) := by
  have hr : (NAME_MAX : Int) - (bytes ('.' :: (i.text ++ suffix)) : Int) < 0 := by omega
  simp only [publishTempPath, shorten, shortenRev_empties _ hr, Option.map_some,
    List.reverse_nil, List.nil_append]

/-- `_family_base` keeps a name of at most `255 - 2 * _TEMP_OVERHEAD` bytes. -/
theorem familyBase_keeps (digest : Name → Name) (name : Name)
    (hfit : bytes name ≤ NAME_MAX - 2 * TEMP_OVERHEAD) :
    familyBase digest name = name := by
  unfold familyBase
  exact ite_eq_left hfit

/-- Every base fits `255 - 2 * _TEMP_OVERHEAD` bytes. -/
theorem familyBase_fits (digest : Name → Name) (name : Name) (hd : IsHexDigest (digest name)) :
    bytes (familyBase digest name) ≤ NAME_MAX - 2 * TEMP_OVERHEAD := by
  have hs := digest_bytes _ hd
  unfold familyBase
  dsimp only
  split
  · assumption
  · split
    · assumption
    · rw [hs, limit_eq]
      decide

private theorem stage_exact (digest : Name → Name) (target : Name) (i : TempId)
    (hd : IsHexDigest (digest target)) (hi : IdShape i) (pi : i.pid.length ≤ 10) :
    stageName digest target i = some ('.' :: (pathStem (familyBase digest target) ++
      (i.text ++ pathSuffix (familyBase digest target)))) := by
  have hb := familyBase_fits digest target hd
  have sb := bytes_suffix_le (familyBase digest target)
  have ti := text_bytes i hi
  rw [limit_eq] at hb
  show publishTempPath (familyBase digest target) (pathSuffix (familyBase digest target)) i = _
  rw [← tempStem_own]
  apply publishTempPath_keeps_fitting_stem
  rw [tempStem_own]
  simp only [bytes_cons, bytes_append, dot_size, ti]
  unfold NAME_MAX
  omega

private theorem nested_text_exact (digest : Name → Name) (target : Name) (i j : TempId)
    (hd : IsHexDigest (digest target)) (hi : IdShape i) (pi : i.pid.length ≤ 10)
    (hj : IdShape j) (pj : j.pid.length ≤ 10) :
    nestedName digest target i [] j = some ('.' :: '.' :: (pathStem (familyBase digest target) ++
      (i.text ++ (pathSuffix (familyBase digest target) ++ j.text)))) := by
  have hb := familyBase_fits digest target hd
  have sb := bytes_suffix_le (familyBase digest target)
  have ti := text_bytes i hi
  have tj := text_bytes j hj
  rw [limit_eq] at hb
  unfold nestedName
  rw [stage_exact digest target i hd hi pi, Option.bind_some,
    publishTempPath_keeps_fitting_stem _ [] j (by
      simp only [tempStem, ↓reduceIte, bytes_cons, bytes_append, dot_size, ti, tj, List.append_nil]
      unfold NAME_MAX; omega)]
  simp [tempStem]

private theorem nested_npy_exact (digest : Name → Name) (target : Name) (i j : TempId)
    (hd : IsHexDigest (digest target)) (hi : IdShape i) (pi : i.pid.length ≤ 10)
    (hj : IdShape j) (pj : j.pid.length ≤ 10) (hs : pathSuffix target = npy) :
    nestedName digest target i npy j = some ('.' :: '.' :: (pathStem (familyBase digest target) ++
      (i.text ++ (j.text ++ pathSuffix (familyBase digest target))))) := by
  have hb := familyBase_fits digest target hd
  have sb := bytes_suffix_le (familyBase digest target)
  have hn := familyBase_npy digest target hd hs
  have ti := text_bytes i hi
  have tj := text_bytes j hj
  have b4 : bytes npy = 4 := by decide
  rw [limit_eq] at hb
  rw [hn, b4] at sb
  have split : '.' :: (pathStem (familyBase digest target) ++ (i.text ++ npy)) =
      ('.' :: (pathStem (familyBase digest target) ++ i.text)) ++ npy := by simp
  have parts := npy_suffix ('.' :: (pathStem (familyBase digest target) ++ i.text)) (by simp)
  have ts : tempStem ('.' :: (pathStem (familyBase digest target) ++ (i.text ++ npy))) npy =
      '.' :: (pathStem (familyBase digest target) ++ i.text) := by
    rw [split]
    simp only [tempStem, show npy ≠ [] by decide, ite_false]
    exact parts.2
  unfold nestedName
  rw [stage_exact digest target i hd hi pi, hn, Option.bind_some,
    publishTempPath_keeps_fitting_stem _ npy j (by
      rw [ts]; simp only [bytes_cons, bytes_append, dot_size, ti, tj, b4]
      unfold NAME_MAX; omega), ts]
  simp

/-- Property 1: every stage, backup and nested writer temp fits 255 bytes, for every
target name and pids of at most 10 digits. -/
theorem tempNames_fit (digest : Name → Name) (target writer : Name) (i j k : TempId)
    (hd : IsHexDigest (digest target))
    (hi : IdShape i) (pi : i.pid.length ≤ 10) (hj : IdShape j) (pj : j.pid.length ≤ 10)
    (hk : IdShape k) (pk : k.pid.length ≤ 10) (hw : writer = [] ∨ writer = npy) :
    ∀ n ∈ tempNames digest target i j k writer, bytes n ≤ NAME_MAX := by
  intro n hn
  rw [tempNames, List.mem_filterMap] at hn
  obtain ⟨o, ho, hon⟩ := hn
  simp only [id] at hon
  subst hon
  have hb := familyBase_fits digest target hd
  have sb := bytes_suffix_le (familyBase digest target)
  have ti := text_bytes i hi
  have tj := text_bytes j hj
  have tk := text_bytes k hk
  rw [limit_eq] at hb
  simp only [List.mem_cons, List.not_mem_nil, or_false] at ho
  rcases ho with h | h | h
  · refine publishTempPath_le _ _ i ?_ n h.symm
    simp only [bytes_cons, bytes_append, dot_size, ti]
    unfold NAME_MAX; omega
  · refine publishTempPath_le _ _ k ?_ n h.symm
    simp only [bytes_cons, dot_size, tk, List.append_nil]
    unfold NAME_MAX; omega
  · obtain ⟨s, _, hs⟩ := bind_some h.symm
    refine publishTempPath_le s writer j ?_ n hs
    have b4 : bytes npy = 4 := by decide
    rcases hw with rfl | rfl
    · simp only [bytes_cons, dot_size, tj, List.append_nil]
      unfold NAME_MAX; omega
    · simp only [bytes_cons, bytes_append, dot_size, tj, b4]
      unfold NAME_MAX; omega

/-- Property 2: the next scan names every stage, backup and nested writer temp. A NumPy
writer nests only in a `.npy` target's stage (`sidecar_npy_path`, `save_npy_atomic`). -/
theorem tempNames_named (digest : Name → Name) (target writer : Name) (i j k : TempId)
    (hd : IsHexDigest (digest target))
    (hi : IdShape i) (pi : i.pid.length ≤ 10) (hj : IdShape j) (pj : j.pid.length ≤ 10)
    (hk : IdShape k) (pk : k.pid.length ≤ 10)
    (hw : writer = [] ∨ (writer = npy ∧ pathSuffix target = npy)) :
    ∀ n ∈ tempNames digest target i j k writer, leftoverMatch digest target n = true := by
  intro n hn
  rw [tempNames, List.mem_filterMap] at hn
  obtain ⟨o, ho, hon⟩ := hn
  simp only [id] at hon
  subst hon
  simp only [List.mem_cons, List.not_mem_nil, or_false] at ho
  apply leftover_of_base
  rcases ho with h | h | h
  · rw [stage_exact digest target i hd hi pi, Option.some.injEq] at h
    rw [h]
    exact match_stage _ i hi
  · -- `_save_original` names the backup after the base, with no suffix.
    have hb := familyBase_fits digest target hd
    have tk := text_bytes k hk
    have ts : tempStem (familyBase digest target) [] = familyBase digest target := by
      simp [tempStem]
    rw [limit_eq] at hb
    unfold backupName at h
    rw [publishTempPath_keeps_fitting_stem (familyBase digest target) [] k (by
      rw [ts]; simp only [bytes_cons, bytes_append, dot_size, tk, List.append_nil]
      unfold NAME_MAX; omega), ts, List.append_nil, Option.some.injEq] at h
    rw [h]
    exact match_backup _ k hk
  · rcases hw with rfl | ⟨rfl, hs⟩
    · rw [nested_text_exact digest target i j hd hi pi hj pj, Option.some.injEq] at h
      rw [h]
      exact match_nested _ i j hi hj
    · rw [nested_npy_exact digest target i j hd hi pi hj pj hs, Option.some.injEq] at h
      rw [h]
      exact match_binary _ i j hi hj

/-- A temp that `publish_temp_path(target, suffix)` returns with the whole name, as a
single-file publish or a writer before `_family_base` leaves it, is named. -/
theorem intact_direct_temps_named (digest : Name → Name) (target suffix : Name) (i : TempId)
    (hi : IdShape i) (hs : suffix = [] ∨ suffix = pathSuffix target)
    (hfit : bytes ('.' :: (tempStem target suffix ++ i.text ++ suffix)) ≤ NAME_MAX) :
    ∀ n, publishTempPath target suffix i = some n → leftoverMatch digest target n = true := by
  intro n hn
  rw [publishTempPath_keeps_fitting_stem target suffix i hfit, Option.some.injEq] at hn
  subst hn
  apply leftover_of_target
  rcases hs with rfl | rfl
  · have ts : tempStem target [] = target := by simp [tempStem]
    rw [ts, List.append_nil]
    exact match_backup target i hi
  · rw [tempStem_own]
    exact match_stage target i hi

/-- Property 3: the scan never names the target itself, unless a long target's name holds
its own BLAKE2s digest. -/
theorem target_not_named (digest : Name → Name) (target : Name)
    (hd : IsHexDigest (digest target))
    (hown : NAME_MAX - 2 * TEMP_OVERHEAD < bytes target → ¬ digest target <:+: target) :
    leftoverMatch digest target target = false := by
  have own : recoveryMatch target target = false := by
    cases h : recoveryMatch target target
    · rfl
    · have := (recoveryMatch_spec target target h).1
      omega
  unfold leftoverMatch
  by_cases hb : familyBase digest target = target
  · simp [hb, own]
  · have hlong : NAME_MAX - 2 * TEMP_OVERHEAD < bytes target := by
      rcases Nat.lt_or_ge (NAME_MAX - 2 * TEMP_OVERHEAD) (bytes target) with h | h
      · exact h
      · exact absurd (familyBase_keeps digest target h) hb
    have fromBase : recoveryMatch (familyBase digest target) target = false := by
      cases h : recoveryMatch (familyBase digest target) target
      · rfl
      · have stem := (recoveryMatch_spec _ _ h).2 _ (List.prefix_refl _)
        have short : pathStem (jamma ++ digest target) = jamma ++ digest target := by
          simp [pathStem, splitLastDot_none _ (no_dot_short _ hd)]
        -- `_family_base` hashed the long name: its stem is `jamma-` and the digest.
        have base : pathStem (familyBase digest target) = jamma ++ digest target := by
          unfold familyBase
          simp only
          rw [ite_eq_right (by omega)]
          split
          · rcases suffix_shape target with h | ⟨t, h, ht, hn⟩
            · rw [h, List.append_nil]
              exact short
            · rw [h]
              exact (split_valid _ t (by simp [jamma]) ht hn).2
          · exact short
        rw [base] at stem
        exact absurd ((List.suffix_append jamma (digest target)).isInfix.trans stem)
          (hown hlong)
    simp [own, fromBase]

/-- Property 4: the scan names only the family's own temps. Every name it matches is the
stage, backup or nested writer temp of the family base, or of the full name when
`_family_base` shortened it, for some pid and uuid. Another format's temp with the same
stem, a nearby family's temp and a temp-shaped name with text after an id are not named. -/
theorem leftover_precise (digest : Name → Name) (target n : Name)
    (h : leftoverMatch digest target n = true) :
    FamilyTemp (familyBase digest target) n ∨
      (familyBase digest target ≠ target ∧ FamilyTemp target n) := by
  unfold leftoverMatch at h
  simp only [Bool.or_eq_true, Bool.and_eq_true, bne_iff_ne, ne_eq] at h
  rcases h with h | ⟨hb, h⟩
  · exact Or.inl (recoveryMatch_family _ n h)
  · exact Or.inr ⟨hb, recoveryMatch_family _ n h⟩

/-! ## Witnesses: every theorem's hypotheses hold together on concrete values -/

private def wId : TempId := ⟨"4294967295".toList, "0123abcd".toList⟩

private theorem publishTempPath_keeps_fitting_stem.witness :
    ∃ (name : Name), ∃ (suffix : Name), ∃ (i : TempId),
      bytes ('.' :: (tempStem name suffix ++ i.text ++ suffix)) ≤ NAME_MAX :=
  ⟨"out.txt".toList, ".txt".toList, wId, by decide⟩

private theorem publishTempPath_fits.witness :
    ∃ (_name : Name), ∃ (suffix : Name), ∃ (i : TempId),
      bytes ('.' :: (i.text ++ suffix)) ≤ NAME_MAX :=
  ⟨"out.txt".toList, [], wId, by decide⟩

private theorem publishTempPath_overlong.witness :
    ∃ (_name : Name), ∃ (suffix : Name), ∃ (i : TempId),
      NAME_MAX < bytes ('.' :: (i.text ++ suffix)) :=
  ⟨"x".toList, '.' :: rep 60 '😀', wId, by decide⟩

private theorem familyBase_keeps.witness :
    ∃ (_digest : Name → Name), ∃ (name : Name), bytes name ≤ NAME_MAX - 2 * TEMP_OVERHEAD :=
  ⟨fakeDigest, "out.txt".toList, by decide⟩

private theorem familyBase_fits.witness :
    ∃ (digest : Name → Name), ∃ (name : Name), IsHexDigest (digest name) :=
  ⟨fakeDigest, "out.txt".toList, by decide⟩

private theorem tempNames_fit.witness :
    ∃ (digest : Name → Name), ∃ (target : Name), ∃ (writer : Name), ∃ (i : TempId),
      ∃ (j : TempId), ∃ (k : TempId), ∃ (n : Name),
      IsHexDigest (digest target) ∧ IdShape i ∧ i.pid.length ≤ 10 ∧ IdShape j ∧
        j.pid.length ≤ 10 ∧ IdShape k ∧ k.pid.length ≤ 10 ∧ (writer = [] ∨ writer = npy) ∧
        n ∈ tempNames digest target i j k writer :=
  ⟨fakeDigest, "x.a".toList, npy, wId, wId, wId,
    (nestedName fakeDigest "x.a".toList wId npy wId).getD [], by decide⟩

private theorem tempNames_named.witness :
    ∃ (digest : Name → Name), ∃ (target : Name), ∃ (writer : Name), ∃ (i : TempId),
      ∃ (j : TempId), ∃ (k : TempId), ∃ (n : Name),
      IsHexDigest (digest target) ∧ IdShape i ∧ i.pid.length ≤ 10 ∧ IdShape j ∧
        j.pid.length ≤ 10 ∧ IdShape k ∧ k.pid.length ≤ 10 ∧
        (writer = [] ∨ (writer = npy ∧ pathSuffix target = npy)) ∧
        n ∈ tempNames digest target i j k writer :=
  ⟨fakeDigest, "k.npy".toList, npy, wId, wId, wId,
    (nestedName fakeDigest "k.npy".toList wId npy wId).getD [], by decide⟩

private theorem intact_direct_temps_named.witness :
    ∃ (_digest : Name → Name), ∃ (target : Name), ∃ (suffix : Name), ∃ (i : TempId),
      ∃ (n : Name), IdShape i ∧ (suffix = [] ∨ suffix = pathSuffix target) ∧
        bytes ('.' :: (tempStem target suffix ++ i.text ++ suffix)) ≤ NAME_MAX ∧
        publishTempPath target suffix i = some n :=
  ⟨fakeDigest, "out.txt".toList, ".txt".toList, wId,
    (publishTempPath "out.txt".toList ".txt".toList wId).getD [], by decide⟩

private theorem target_not_named.witness :
    ∃ (digest : Name → Name), ∃ (target : Name),
      IsHexDigest (digest target) ∧
        (NAME_MAX - 2 * TEMP_OVERHEAD < bytes target → ¬ digest target <:+: target) :=
  ⟨fakeDigest, rep 52 '😀', by decide⟩

private theorem leftover_precise.witness :
    ∃ (digest : Name → Name), ∃ (target : Name), ∃ (n : Name),
      leftoverMatch digest target n = true :=
  ⟨fakeDigest, "x.txt".toList, ".x.tmp.1.01234567.txt".toList, by decide⟩

/-! ## Differential vectors -/

structure Input where
  target : Name
  i : TempId
  j : TempId
  k : TempId
deriving Repr

def ids (pid hex : String) : TempId := ⟨pid.toList, hex.toList⟩

def vectors : List Input :=
  let lo := ids "0" "00000000"
  let hi := ids "4294967295" "ffffffff"
  let linux := ids "4194304" "0123abcd"
  let mac := ids "99999" "89abcdef"
  let names : List Name :=
    ["result.pheno1.assoc.txt".toList, "result.loco.cXX.chr1.npy".toList,
      "result.loco.cXX.chr1.txt".toList, "out.txt".toList, ".study.txt".toList,
      "foo.".toList, "..foo".toList, "a..b".toList, "x".toList,
      rep 205 'p', rep 206 'p', rep 201 'p' ++ ".txt".toList, rep 202 'p' ++ ".txt".toList,
      rep 201 'p' ++ npy, rep 202 'p' ++ npy, rep 216 'p' ++ ".txt".toList,
      rep 226 'p' ++ ".txt".toList, rep 227 'p' ++ ".txt".toList,
      rep 238 'p' ++ ".assoc.txt".toList, rep 246 'p' ++ ".txt".toList,
      rep 251 'p' ++ npy, rep 255 'p', rep 256 'p', rep 300 'p',
      rep 83 '界' ++ npy, rep 68 '界' ++ npy, rep 67 '界' ++ npy, rep 51 '😀' ++ ".a".toList,
      rep 103 'é', rep 30 'p' ++ '.' :: rep 174 's', rep 30 'p' ++ '.' :: rep 175 's',
      rep 2 'x' ++ '.' :: rep 240 's', rep 2 'x' ++ '.' :: rep 229 's',
      rep 2 'x' ++ '.' :: rep 230 's', rep 204 'p' ++ ['.'], ['.'] ++ rep 204 'p']
  names.flatMap fun t => [⟨t, lo, lo, lo⟩, ⟨t, hi, hi, hi⟩, ⟨t, linux, mac, hi⟩]

/-- Return output `i` of SplitMix64 from seed 0, so every build draws the same inputs. -/
def splitMix (i : Nat) : UInt64 :=
  let z := (i.toUInt64 + 1) * 0x9E3779B97F4A7C15
  let z := (z ^^^ (z >>> 30)) * 0xBF58476D1CE4E5B9
  let z := (z ^^^ (z >>> 27)) * 0x94D049BB133111EB
  z ^^^ (z >>> 31)

/-- Return a number below `2 ^ bits` from outputs `i` and `i + 1`: a bit length from 0 to
`bits`, then a value of that length. One draw in eight takes the largest value of its
length. -/
def draw (bits i : Nat) : Nat :=
  let a := (splitMix i).toNat
  let length := a % (bits + 1)
  if a / (bits + 1) % 8 = 0 then 2 ^ length - 1 else (splitMix (i + 1)).toNat % 2 ^ length

/-- Characters of 1 to 4 UTF-8 bytes, with `.` for suffixes; no `/` or NUL, which a
`Path` name cannot hold. -/
def alphabet : List Char :=
  ['p', 'Q', '.', '-', '_', '0', '9', 'a', 'f', 'é', 'ß', '界', '€', '😀', 'n', '.']

def drawName (seed : Nat) : Name :=
  (List.range (draw 9 seed)).map fun m =>
    alphabet.getD ((splitMix (2 ^ 40 + 1024 * seed + m)).toNat % alphabet.length) 'p'

def hexDigits : List Char := "0123456789abcdef".toList

/-- A pid over the full 64-bit range, past the 10 digits `_TEMP_OVERHEAD` assumes. -/
def drawId (seed : Nat) : TempId :=
  ⟨(toString (draw 64 seed)).toList,
    (List.range 8).map fun m => hexDigits.getD ((splitMix (2 ^ 41 + 8 * seed + m)).toNat % 16) '0'⟩

/-- Inputs drawn from a fixed seed. Only names a `Path` cannot hold are skipped. -/
def generated : List Input :=
  ((List.range 1000).map fun k =>
    (⟨drawName (10 * k), drawId (10 * k + 2), drawId (10 * k + 4), drawId (10 * k + 6)⟩ : Input)).filter
    fun v => v.target ≠ [] ∧ v.target ≠ ['.'] ∧ v.target ≠ ['.', '.']

def render (o : Option Name) : String :=
  match o with
  | some n => String.ofList n
  | none => "<none>"

def flag (b : Bool) : String := if b then "1" else "0"

/-- Print each input and the model's names and scan verdicts, tab-separated: target,
the three ids, base, stage, backup, nested text temp, nested `.npy` temp, the target's
direct text, `.npy` and own-suffix temps, then the verdict for each of those seven
names and for the target itself. -/
def printVectors (inputs : List Input) : IO Unit := do
  for v in inputs do
    let base := familyBase fakeDigest v.target
    let names := [stageName fakeDigest v.target v.i, backupName fakeDigest v.target v.k,
      nestedName fakeDigest v.target v.i [] v.j, nestedName fakeDigest v.target v.i npy v.j,
      publishTempPath v.target [] v.i, publishTempPath v.target npy v.i,
      publishTempPath v.target (pathSuffix v.target) v.i]
    let verdicts := (names.map fun o => match o with
      | some n => flag (leftoverMatch fakeDigest v.target n)
      | none => "-") ++ [flag (leftoverMatch fakeDigest v.target v.target)]
    let fields := [String.ofList v.target, String.ofList v.i.pid, String.ofList v.i.hex,
      String.ofList v.j.pid, String.ofList v.j.hex, String.ofList v.k.pid, String.ofList v.k.hex,
      String.ofList base] ++ names.map render ++ [String.join verdicts]
    IO.println ("VECTOR\t" ++ "\t".intercalate fields)

-- The generated vectors are only counted here; the Lean brief prints them to a file.
#eval do
  IO.println s!"VECTORS {vectors.length} hand-picked, {generated.length} generated"
  printVectors vectors

end TempNames
