import Std.Tactic
/-!
# LogdetProduct

Source: src/jamma/lmm/_lmm_logdet.h:31-38 (`logdet_frexp_bits`) and 59-92
(`logdet_h_lambda`), src/jamma/lmm/_lmm_support.c:74-100 (`validate_eigenvalues`,
one eigenvalue per call here). Context only: src/jamma/lmm/_lmm_lambda_search.h:31-128,
which chooses the lambdas passed to `logdet_h_lambda` and clamps each to l_max
in `search_lambda`.
Source read at 0e7be3db.

Assumptions:
- A double is its IEEE binary64 bit pattern, a `Nat` below 2^64 (sign bit, biased
  exponent E, fraction F). The bit operations are transcribed literally on it.
- Exponent accumulators are C `int64_t`, modelled as `Int`; property 3 proves they
  stay far inside int64.
- The loop index is C `int`, modelled as `Nat`. `i + 4 <= n_samples` overflows `int`
  once n_samples >= 2^31 - 4, so the model matches the C for n_samples <= 2^31 - 5.
- Every floating multiply and `lambda * ev + 1.0` is an abstract rounding
  `rnd : Rat → Rat`, a parameter. Its IEEE properties are theorem hypotheses:
  `Monotone`, `FixesDoubles`, `RelErr` (normal range, unit roundoff 2^-53), and for the
  unfused validator form one pointwise fact that `rnd (lambda * ev)` is a double.
- Round to nearest overflows to an infinity exactly when |x| >= 2^1024 - 2^970
  (`overflowBound`); below it the result is finite.
- The C renormalises a lane by the same bit split. Lanes are values here, so the
  renormalisation is `frexpQ`, the value-level split p = m * 2^e with m in [1/2, 1).
  `split_exact` is the bit-level fact it stands for; `#guard`s check that `frexpQ`
  and the bit split agree on the hand-picked and generated patterns.
- `lambda * ev + 1.0` is either contracted to one rounding (`fused = true`, clang's
  default fp-contract) or rounded twice (`fused = false`, gcc -std=c11).
-/

namespace LogdetProduct

/-! ## The bit split -/

/-- `_lmm_logdet.h:32-38`. Returns the pattern of `m` and `*e`. -/
def logdet_frexp_bits (u : Nat) : Nat × Int :=
  let e : Int := (((u >>> 52) &&& 0x7ff : Nat) : Int) - 1022
  let m : Nat := (u &&& 0x800fffffffffffff) ||| (1022 <<< 52)
  (m, e)

/-- Sign bit of a pattern. -/
def signBit (u : Nat) : Nat := u >>> 63
/-- Biased exponent field E. -/
def bexp (u : Nat) : Nat := (u >>> 52) % 2048
/-- Fraction field F. -/
def frac (u : Nat) : Nat := u % 2 ^ 52

/-- A finite positive normal double: sign 0 and 1 ≤ E ≤ 2046. -/
def PosNormal (u : Nat) : Prop := u < 2 ^ 64 ∧ signBit u = 0 ∧ 1 ≤ bexp u ∧ bexp u ≤ 2046
instance (u : Nat) : Decidable (PosNormal u) := by unfold PosNormal; infer_instance

/-- Value of a sign-0 normal pattern: (1 + F/2^52) * 2^(E-1023) = (2^52 + F) * 2^(E-1075). -/
def value (u : Nat) : Rat := ((2 ^ 52 + frac u : Nat) : Rat) * (2 : Rat) ^ ((bexp u : Int) - 1075)

/-- Mantissa value and exponent of element pattern `u`, as `logdet_h_lambda` uses them. -/
def mant (u : Nat) : Rat := value (logdet_frexp_bits u).1
def ex (u : Nat) : Int := (logdet_frexp_bits u).2

/-! ## Rounding -/

def qabs (x : Rat) : Rat := if x < 0 then -x else x

/-- Round to nearest gives ±inf exactly when |x| reaches this bound. -/
def overflowBound : Rat := 2 ^ 1024 - 2 ^ 970

/-- Every finite double: M * 2^k with |M| < 2^53 and -1074 ≤ k ≤ 971. -/
def Representable (x : Rat) : Prop :=
  ∃ M : Int, ∃ k : Int, M.natAbs < 2 ^ 53 ∧ -1074 ≤ k ∧ k ≤ 971 ∧ x = (M : Rat) * (2 : Rat) ^ k

def Monotone (rnd : Rat → Rat) : Prop := ∀ x y, x ≤ y → rnd x ≤ rnd y
def FixesDoubles (rnd : Rat → Rat) : Prop := ∀ x, Representable x → rnd x = x
def RelErr (rnd : Rat → Rat) : Prop :=
  ∀ x, 1 / 2 ^ 1022 ≤ qabs x → qabs x < overflowBound → qabs (rnd x - x) ≤ qabs x / 2 ^ 53

/-- Value-level split of a lane: p * 2^e = m * 2^k with m in [1/2, 1). -/
def normQ : Nat → Rat → Int → Rat × Int
  | 0, p, e => (p, e)
  | f + 1, p, e =>
    if p < 1 / 2 then normQ f (2 * p) (e - 1)
    else if 1 ≤ p then normQ f (p / 2) (e + 1)
    else (p, e)

def frexpQ (p : Rat) : Rat × Int := normQ 1100 p 0

/-! ## `logdet_h_lambda`, `_lmm_logdet.h:59-92` -/

structure Lanes where
  p0 : Rat
  p1 : Rat
  p2 : Rat
  p3 : Rat
  e0 : Int
  e1 : Int
  e2 : Int
  e3 : Int

/-- A lane state with the lane values and exponent sums it held. -/
structure Step where
  s : Lanes
  vals : List Rat
  exps : List Int

/-- One main-loop iteration at index `i`, `_lmm_logdet.h:67-77`. -/
def mainStep (rnd : Rat → Rat) (u : Nat → Nat) (i : Nat) (s : Lanes) : Step :=
  let q0 := rnd (s.p0 * mant (u i))
  let q1 := rnd (s.p1 * mant (u (i + 1)))
  let q2 := rnd (s.p2 * mant (u (i + 2)))
  let q3 := rnd (s.p3 * mant (u (i + 3)))
  let f0 := s.e0 + ex (u i)
  let f1 := s.e1 + ex (u (i + 1))
  let f2 := s.e2 + ex (u (i + 2))
  let f3 := s.e3 + ex (u (i + 3))
  if i &&& 60 = 60 then
    let r0 := frexpQ q0
    let r1 := frexpQ q1
    let r2 := frexpQ q2
    let r3 := frexpQ q3
    let g0 := f0 + r0.2
    let g1 := f1 + r1.2
    let g2 := f2 + r2.2
    let g3 := f3 + r3.2
    ⟨⟨r0.1, r1.1, r2.1, r3.1, g0, g1, g2, g3⟩,
      [q0, q1, q2, q3, r0.1, r1.1, r2.1, r3.1], [f0, f1, f2, f3, g0, g1, g2, g3]⟩
  else
    ⟨⟨q0, q1, q2, q3, f0, f1, f2, f3⟩, [q0, q1, q2, q3], [f0, f1, f2, f3]⟩

/-- `for (; i + 4 <= n_samples; i += 4)`, `_lmm_logdet.h:66`. Returns the exit index. -/
def mainLoop (rnd : Rat → Rat) (u : Nat → Nat) (n : Nat) : Nat → Nat → Lanes → Nat × Step
  | 0, i, s => (i, ⟨s, [], []⟩)
  | fuel + 1, i, s =>
    if i + 4 ≤ n then
      let r := mainStep rnd u i s
      let t := mainLoop rnd u n fuel (i + 4) r.s
      (t.1, ⟨t.2.s, r.vals ++ t.2.vals, r.exps ++ t.2.exps⟩)
    else (i, ⟨s, [], []⟩)

/-- `for (; i < n_samples; i++)` on lane 0, `_lmm_logdet.h:79-82`. -/
def tailLoop (rnd : Rat → Rat) (u : Nat → Nat) (n : Nat) :
    Nat → Nat → Rat → Int → Rat × Int × List Rat × List Int
  | 0, _, p, e => (p, e, [], [])
  | fuel + 1, i, p, e =>
    if i < n then
      let q := rnd (p * mant (u i))
      let f := e + ex (u i)
      let t := tailLoop rnd u n fuel (i + 1) q f
      (t.1, t.2.1, q :: t.2.2.1, f :: t.2.2.2)
    else (p, e, [], [])

structure Result where
  p : Rat
  e : Int
  mainVals : List Rat
  tailVals : List Rat
  combineVals : List Rat
  exps : List Int

/-- `logdet_h_lambda` up to `log(p) + (double)e * LN2`: the `p` and `e` that reach
`log`, every lane value held per stage, and every exponent sum held.
`u i` is the pattern of `lambda * eigenvalues[i] + 1.0`. -/
def logdet_h_lambda (rnd : Rat → Rat) (u : Nat → Nat) (n : Nat) : Result :=
  let m := mainLoop rnd u n n 0 ⟨1, 1, 1, 1, 0, 0, 0, 0⟩
  let s := m.2.s
  let t := tailLoop rnd u n n m.1 s.p0 s.e0
  let p0 := t.1
  let eA := t.2.1 + s.e1
  let eB := eA + s.e2
  let eC := eB + s.e3
  let r0 := frexpQ p0
  let r1 := frexpQ s.p1
  let r2 := frexpQ s.p2
  let r3 := frexpQ s.p3
  let eD := eC + r0.2
  let eE := eD + r1.2
  let eF := eE + r2.2
  let eG := eF + r3.2
  let q01 := rnd (r0.1 * r1.1)
  let c1 := frexpQ q01
  let eH := eG + c1.2
  let q12 := rnd (c1.1 * r2.1)
  let c2 := frexpQ q12
  let eI := eH + c2.2
  let p := rnd (c2.1 * r3.1)
  { p := p, e := eI, mainVals := m.2.vals, tailVals := t.2.2.1,
    combineVals := [r0.1, r1.1, r2.1, r3.1, q01, c1.1, q12, c2.1, p],
    exps := m.2.exps ++ t.2.2.2 ++ [eA, eB, eC, eD, eE, eF, eG, eH, eI] }

/-! ## Properties -/

/-- Property 2: the tight lane bounds per stage. -/
def LaneRange (r : Result) : Prop :=
  (∀ x ∈ r.mainVals, 1 / 2 ^ 17 ≤ x ∧ x ≤ 1) ∧
  (∀ x ∈ r.tailVals, 1 / 2 ^ 19 ≤ x ∧ x ≤ 1) ∧
  (∀ x ∈ r.combineVals, 1 / 4 ≤ x ∧ x ≤ 1)
instance (r : Result) : Decidable (LaneRange r) := by unfold LaneRange; infer_instance

/-- Property 3: every exponent sum held is below 2^53 in magnitude, so int64 and exact as a double. -/
def ExpFits (r : Result) : Prop := ∀ x ∈ r.exps, -2 ^ 53 < x ∧ x < 2 ^ 53
instance (r : Result) : Decidable (ExpFits r) := by unfold ExpFits; infer_instance

/-- ∏_{i<n} v_i. -/
def prodV (u : Nat → Nat) : Nat → Rat
  | 0 => 1
  | i + 1 => prodV u i * value (u i)

/-- ∏ (1 + δ). -/
def prodOnePlus : List Rat → Rat
  | [] => 1
  | d :: ds => (1 + d) * prodOnePlus ds

/-! ## `validate_eigenvalues`, `_lmm_support.c:74-100`, and `lambda * ev + 1.0` -/

inductive Dbl where
  | fin (x : Rat)
  | inf (neg : Bool)
  | nan
deriving Repr, DecidableEq

def Dbl.isfinite : Dbl → Bool
  | .fin _ => true
  | _ => false

/-- C `d <= 0.0`. -/
def Dbl.le0 : Dbl → Bool
  | .fin x => decide (x ≤ 0)
  | .inf neg => neg
  | .nan => false

def Dbl.val : Dbl → Rat
  | .fin x => x
  | _ => 0

/-- Round an exact result, overflowing to an infinity. -/
def roundD (rnd : Rat → Rat) (x : Rat) : Dbl :=
  if qabs x < overflowBound then .fin (rnd x) else .inf (decide (x < 0))

def addOne (rnd : Rat → Rat) : Dbl → Dbl
  | .fin d => roundD rnd (d + 1)
  | .inf neg => .inf neg
  | .nan => .nan

/-- `a * b + 1.0` for finite doubles a, b, contracted to one rounding or rounded twice. -/
def mulAddOne (fused : Bool) (rnd : Rat → Rat) (a b : Rat) : Dbl :=
  if fused then roundD rnd (a * b + 1) else addOne rnd (roundD rnd (a * b))

/-- The checks `validate_eigenvalues` applies to one eigenvalue; `true` admits it. -/
def validate_eigenvalue (fused : Bool) (rnd : Rat → Rat) (l_max : Rat) (ev : Dbl) : Bool :=
  if !ev.isfinite then false else
  let v_max := mulAddOne fused rnd l_max ev.val
  if !v_max.isfinite || v_max.le0 then false else true

/-! ## Concrete binary64 rounding, for the bounded search and the vectors only -/

/-- k with a = r * 2^k and r in [1/2, 1), for a > 0, from the bit lengths. -/
def fastExp (a : Rat) : Int :=
  let k0 : Int := (a.num.natAbs.log2 : Int) - (a.den.log2 : Int)
  if 1 ≤ a / (2 : Rat) ^ k0 then k0 + 1 else k0

/-- Round to nearest, ties to even, onto the doubles; `roundD` handles overflow. -/
def rne (x : Rat) : Rat :=
  if x = 0 then 0 else
  let a := qabs x
  let q : Int := max (fastExp a - 53) (-1074)
  let N := a / (2 : Rat) ^ q
  let f := N.floor
  let rem := N - f
  let R : Int := if 1 / 2 < rem ∨ (rem = 1 / 2 ∧ f % 2 = 1) then f + 1 else f
  let y := (R : Rat) * (2 : Rat) ^ q
  if x < 0 then -y else y

/-- Pattern of a finite double. -/
def toBits (x : Rat) : Nat :=
  let s : Nat := if x < 0 then 2 ^ 63 else 0
  let a := qabs x
  if a = 0 then s else
  let k := fastExp a
  if k ≤ -1022 then s + (a * 2 ^ 1074).floor.toNat
  else s + (k + 1022).toNat * 2 ^ 52 + ((a / (2 : Rat) ^ (k - 53)).floor - 2 ^ 52).toNat

/-- Any pattern as a double. -/
def fromBits (u : Nat) : Dbl :=
  let neg := signBit u % 2 = 1
  let sgn : Rat := if neg then -1 else 1
  if bexp u = 2047 then (if frac u = 0 then .inf neg else .nan)
  else if bexp u = 0 then .fin (sgn * (frac u : Rat) / 2 ^ 1074)
  else .fin (sgn * value u)

def dbl (u : Nat) : Rat := (fromBits u).val

/-! ## Bounded search -/

/-- 1.0: m = 1/2, e = 1, the smallest factor. Eigenvalue 0 gives it. -/
def ONE : Nat := 0x3FF0000000000000
/-- 2 - 2^-52: m = 1 - 2^-53, the largest factor. -/
def MAXM : Nat := 0x3FFFFFFFFFFFFFFF
/-- 1.5: m = 3/4. -/
def MID : Nat := 0x3FF8000000000000

/-- Output `i` of SplitMix64 from seed 0. -/
def splitMix (i : Nat) : UInt64 :=
  let z := (i.toUInt64 + 1) * 0x9E3779B97F4A7C15
  let z := (z ^^^ (z >>> 30)) * 0xBF58476D1CE4E5B9
  let z := (z ^^^ (z >>> 27)) * 0x94D049BB133111EB
  z ^^^ (z >>> 31)

/-- A seeded positive normal pattern, uniform over E in [1, 2046] and F. -/
def randPos (i : Nat) : Nat := (splitMix i).toNat % (2046 * 2 ^ 52) + 2 ^ 52

/-- Element sequences: constant extremes, every word over {1/2, 3/4, 1 - 2^-53} up to
length 6, and seeded positive normal patterns. -/
def words : Nat → List (List Nat)
  | 0 => [[]]
  | k + 1 => (words k).flatMap fun w => [ONE :: w, MID :: w, MAXM :: w]

def listFn (w : List Nat) (i : Nat) : Nat := w.getD i ONE

def badConst : List (Nat × Nat) :=
  [ONE, MAXM].flatMap fun c => (List.range 201).filterMap fun n =>
    if LaneRange (logdet_h_lambda id (fun _ => c) n) ∧ LaneRange (logdet_h_lambda rne (fun _ => c) n)
    then none else some (c, n)

def badWords : List (List Nat) :=
  ((List.range 7).flatMap words).filter fun w =>
    !(decide (LaneRange (logdet_h_lambda id (listFn w) w.length)) &&
      decide (LaneRange (logdet_h_lambda rne (listFn w) w.length)))

def badRandom : List Nat :=
  (List.range 160).filter fun n =>
    !decide (LaneRange (logdet_h_lambda rne (fun i => randPos (1000 * n + i)) n))

#eval (badConst, badWords, badRandom)
#guard badConst.isEmpty
#guard badWords.isEmpty
#guard badRandom.isEmpty

def minOf (xs : List Rat) : Rat := xs.foldl min 1

-- Reach: the bounds are attained. Eigenvalue 0 everywhere (v = 1.0, m = 1/2):
-- n = 64 holds 2^-16 at i = 60, so the header's open interval (2^-16, 1] is false;
-- n = 128 holds 2^-17 at i = 124 before the renormalisation; n = 127 leaves lane 0 at
-- 2^-19 after three tail multiplies; n = 0 combines four 1/2 lanes to 1/4.
#guard (logdet_h_lambda rne (fun _ => ONE) 64).mainVals.contains (1 / 2 ^ 16)
#guard minOf (logdet_h_lambda rne (fun _ => ONE) 128).mainVals = 1 / 2 ^ 17
#guard minOf (logdet_h_lambda rne (fun _ => ONE) 127).tailVals = 1 / 2 ^ 19
#guard minOf (logdet_h_lambda rne (fun _ => ONE) 0).combineVals = 1 / 4
#guard (logdet_h_lambda rne (fun _ => MAXM) 4).mainVals.contains (1 - 1 / 2 ^ 53)

/-- Exact arithmetic (`rnd = id`): p * 2^e is the product of the v_i. -/
def exactProduct (u : Nat → Nat) (n : Nat) : Bool :=
  let r := logdet_h_lambda id u n
  r.p * (2 : Rat) ^ r.e == prodV u n

#guard (List.range 140).all fun n => exactProduct (fun _ => ONE) n
#guard (List.range 140).all fun n => exactProduct (fun i => randPos (7000 * n + i)) n
#guard (List.range 140).all fun n => decide (ExpFits (logdet_h_lambda rne (fun i => randPos (9000 * n + i)) n))

/-- Property 5 on concrete binary64: admitted ev gives a finite v ≥ 2^-1022. -/
def AdmitsPositive (fused : Bool) (l_max lam : Rat) (ev : Dbl) : Bool :=
  !validate_eigenvalue fused rne l_max ev ||
    match mulAddOne fused rne lam ev.val with
    | .fin v => decide (1 / 2 ^ 1022 ≤ v)
    | _ => false

def nearby (x : Rat) : List Rat :=
  let b := toBits x
  [x, dbl (b + 1), dbl (b - 1), dbl (b + 2), dbl (b - 2)]

def lmaxSet : List Rat := [1, 3, 100000, 2 ^ 1000, 1 / 2 ^ 1000]

def lamSet (l : Rat) : List Rat := [l, dbl (toBits l - 1), rne (l / 3), 1 / 2 ^ 1074, rne (1 / 100000)]

def evSet (l : Rat) : List Dbl :=
  (([0, 1, -1, -1 / 2, 1 / 2 ^ 1074, -1 / 2 ^ 1074, dbl 0x7FEFFFFFFFFFFFFF, -dbl 0x7FEFFFFFFFFFFFFF] : List Rat) ++
    nearby (-rne (1 / l)) ++ nearby (-rne (1 / 3)) ++ nearby (rne (dbl 0x7FEFFFFFFFFFFFFF / l))).map .fin ++
  [.inf false, .inf true, .nan]

def badAdmits : List (Bool × Rat × Rat × Dbl) :=
  [false, true].flatMap fun fused => lmaxSet.flatMap fun l => (lamSet l).flatMap fun lam =>
    (evSet l).filterMap fun ev =>
      if 0 < lam ∧ lam ≤ l ∧ !AdmitsPositive fused l lam ev then some (fused, l, lam, ev) else none

#eval badAdmits
#guard badAdmits.isEmpty
-- Reach: the search admits eigenvalues just above -1/l_max, where v is smallest.
#guard (lmaxSet.all fun l => (nearby (-rne (1 / l))).any fun x =>
  validate_eigenvalue true rne l (.fin x) && validate_eigenvalue false rne l (.fin x))

/- A mixed build, validator contracted and kernel rounding twice, is not covered:
l_max = lambda = 3, ev = -fl(1/3). The validator sees 3 * ev + 1 = 2^-54 > 0; the kernel
rounds 3 * ev to -1 and returns v = 0. -/

/-! ## Differential vectors -/

/-- Hand-picked patterns for `logdet_frexp_bits`, across the whole 64-bit width. -/
def vectors : List Nat :=
  [0, 1, ONE, MAXM, MID, 0x0010000000000000, 0x7FEFFFFFFFFFFFFF, 0x7FF0000000000000,
   0x7FF8000000000000, 0x8000000000000000, 0xBFF0000000000000, 0xFFFFFFFFFFFFFFFF,
   0x000FFFFFFFFFFFFF, 0x3FE0000000000000, 0x3FEFFFFFFFFFFFFF, 0x4000000000000000,
   0x7FE0000000000000, 0x0020000000000000, 0x800FFFFFFFFFFFFF, 0xFFEFFFFFFFFFFFFF]

/-- A number below `2 ^ bits` from outputs `i` and `i + 1`, as in the template. -/
def draw (bits i : Nat) : Nat :=
  let a := (splitMix i).toNat
  let length := a % (bits + 1)
  if a / (bits + 1) % 8 = 0 then 2 ^ length - 1 else (splitMix (i + 1)).toNat % 2 ^ length

/-- 64-bit draws restricted to the documented domain, sign 0 and 1 ≤ E ≤ 2046. -/
def generated : List Nat :=
  (((List.range 20000).map fun k => draw 64 (2 * k)).filter fun u =>
    signBit u = 0 && 1 ≤ bexp u && bexp u ≤ 2046).take 1000

def printVectors (inputs : List Nat) : IO Unit := do
  for u in inputs do
    let r := logdet_frexp_bits u
    IO.println s!"VECTOR u={u} m={r.1} e={r.2}"

-- `frexpQ`, the lane renormalisation, agrees with the bit split on positive normals.
#guard ((vectors ++ generated.take 300).filter fun u => decide (PosNormal u)).all fun u =>
  frexpQ (value u) == (mant u, ex u)

#eval do
  IO.println s!"VECTORS {vectors.length} hand-picked, {generated.length} generated"
  printVectors vectors

/-! End-to-end vectors: `logdet_h_lambda` on eigenvalues, with `rne` and libm `log`. -/

structure E2E where
  lam : Nat
  evs : List Nat

/-- `log(p) + (double)e * LN2`, rounded twice or contracted. -/
def finalBits (fused : Bool) (p : Rat) (e : Int) : Nat :=
  let logp := dbl (Float.log (Float.ofBits (toBits p).toUInt64)).toBits.toNat
  let ln2 := dbl 0x3FE62E42FEFA39EF
  if fused then toBits (rne ((e : Rat) * ln2 + logp)) else toBits (rne (logp + rne ((e : Rat) * ln2)))

/-- The model's return value, with the elements rounded as `fused` says. -/
def modelResult (fused : Bool) (c : E2E) : Nat :=
  let lam := dbl c.lam
  let us := c.evs.map fun b => toBits (mulAddOne fused rne lam (dbl b)).val
  let r := logdet_h_lambda rne (listFn us) us.length
  finalBits fused r.p r.e

def admittedBoth (lam : Rat) (b : Nat) : Bool :=
  validate_eigenvalue true rne lam (fromBits b) && validate_eigenvalue false rne lam (fromBits b)

def e2eVectors : List E2E :=
  [⟨ONE, []⟩, ⟨ONE, List.replicate 127 0⟩, ⟨ONE, List.replicate 128 0⟩,
   ⟨toBits 3, [toBits (-rne (1 / 3)), 0, toBits 2, toBits (-rne (1 / 3))]⟩,
   ⟨toBits 100000, ((nearby (-rne (1 / 100000)) ++
      (List.range 200).map fun (i : Nat) => rne ((i : Rat) / 7 - 1 / 100000)).map toBits).filter
      (admittedBoth 100000)⟩]

/-- Lambda over every positive finite pattern; eigenvalues drawn over 64 bits and kept
when `validate_eigenvalues` admits them at l_max = lambda under both roundings. -/
def e2eGenerated : List E2E :=
  (List.range 60).map fun k =>
    let lam := (splitMix (100000 + 1000 * k)).toNat % (2047 * 2 ^ 52 - 1) + 1
    let n := (splitMix (100001 + 1000 * k)).toNat % 301
    let cands := (List.range (8 * n + 8)).map fun j => draw 64 (200000 + 4000 * k + 2 * j)
    ⟨lam, (cands.filter (admittedBoth (dbl lam))).take n⟩

def printE2E (inputs : List E2E) : IO Unit := do
  for c in inputs do
    IO.println s!"E2E lam={c.lam} n={c.evs.length} evs={",".intercalate (c.evs.map toString)} unfused={modelResult false c} fused={modelResult true c}"

#eval IO.println s!"E2E {e2eVectors.length} hand-picked, {e2eGenerated.length} generated"

/-! ## Theorems -/

private theorem testBit_1022_high (k : Nat) (hk : 10 ≤ k) : (1022 : Nat).testBit k = false := by
  apply Nat.testBit_lt_two_pow
  have : 2 ^ 10 ≤ 2 ^ k := Nat.pow_le_pow_right (by decide) hk
  omega

private theorem split_m_eq (u : Nat) (hu : u < 2 ^ 64) :
    (u &&& 0x800fffffffffffff) ||| (1022 <<< 52) =
      2 ^ 63 * (u / 2 ^ 63) + (2 ^ 52 * 1022 + u % 2 ^ 52) := by
  apply Nat.eq_of_testBit_eq
  intro j
  have hmask : (0x800fffffffffffff : Nat) = 2 ^ 63 * 1 + (2 ^ 52 - 1) := by decide
  have hF : u % 2 ^ 52 < 2 ^ 52 := Nat.mod_lt _ (by decide)
  rw [Nat.testBit_or, Nat.testBit_and, hmask, Nat.testBit_shiftLeft,
    Nat.testBit_two_pow_mul_add _ (show 2 ^ 52 - 1 < 2 ^ 63 by decide),
    Nat.testBit_two_pow_mul_add _ (show 2 ^ 52 * 1022 + u % 2 ^ 52 < 2 ^ 63 by omega),
    Nat.testBit_two_pow_mul_add _ hF, Nat.testBit_two_pow_sub_one, Nat.testBit_mod_two_pow,
    Nat.testBit_div_two_pow]
  by_cases h52 : j < 52
  · have h63 : j < 63 := by omega
    have h0 : j - 52 = 0 := by omega
    simp [h52, h63, h0]
  · by_cases h63 : j < 63
    · simp [h52, h63]
      intro _
      omega
    · by_cases h64 : j = 63
      · subst h64
        simp [testBit_1022_high 11 (by omega)]
      · have hj : 64 ≤ j := by omega
        have hu' : u.testBit j = false := Nat.testBit_lt_two_pow
          (Nat.lt_of_lt_of_le hu (Nat.pow_le_pow_right (by decide) hj))
        have e1 : j - 63 + 63 = j := by omega
        simp [h63, e1, hu', testBit_1022_high (j - 52) (by omega)]

/-- Property 1, bit level, for every 64-bit pattern: sign and fraction kept, E' = 1022,
e = E - 1022. -/
theorem split_bits (u : Nat) (hu : u < 2 ^ 64) :
    (logdet_frexp_bits u).1 < 2 ^ 64 ∧ signBit (logdet_frexp_bits u).1 = signBit u ∧
    bexp (logdet_frexp_bits u).1 = 1022 ∧ frac (logdet_frexp_bits u).1 = frac u ∧
    (logdet_frexp_bits u).2 = (bexp u : Int) - 1022 := by
  have hm := split_m_eq u hu
  have hmask : ∀ x : Nat, x &&& 0x7ff = x % 2048 := fun x =>
    Nat.and_two_pow_sub_one_eq_mod x 11
  have h1 : (logdet_frexp_bits u).1 = 2 ^ 63 * (u / 2 ^ 63) + (2 ^ 52 * 1022 + u % 2 ^ 52) := by
    simp only [logdet_frexp_bits]; exact hm
  have h2 : (logdet_frexp_bits u).2 = ((u >>> 52 &&& 0x7ff : Nat) : Int) - 1022 := rfl
  rw [h1, h2]
  clear h1 h2 hm
  simp only [signBit, bexp, frac, hmask, Nat.shiftRight_eq_div_pow]
  simp only [Nat.reducePow] at *
  refine ⟨?_, ?_, ?_, ?_, trivial⟩
  · omega
  · omega
  · omega
  · omega


/-- Property 1, values: on a positive normal pattern the split is exact. -/
theorem split_exact (u : Nat) (hu : PosNormal u) :
    -1021 ≤ (logdet_frexp_bits u).2 ∧ (logdet_frexp_bits u).2 ≤ 1024 ∧
    1 / 2 ≤ value (logdet_frexp_bits u).1 ∧ value (logdet_frexp_bits u).1 < 1 ∧
    value (logdet_frexp_bits u).1 * (2 : Rat) ^ (logdet_frexp_bits u).2 = value u := by
  obtain ⟨hu64, _, hE1, hE2⟩ := hu
  -- Derived here from the transcription rather than from `split_bits`, so a change to
  -- `logdet_frexp_bits` breaks this proof too.
  have h1 : (logdet_frexp_bits u).1 = 2 ^ 63 * (u / 2 ^ 63) + (2 ^ 52 * 1022 + u % 2 ^ 52) := by
    simp only [logdet_frexp_bits]; exact split_m_eq u hu64
  have h2 : (logdet_frexp_bits u).2 = ((u >>> 52 &&& 0x7ff : Nat) : Int) - 1022 := rfl
  have hmask : ∀ x : Nat, x &&& 0x7ff = x % 2048 := fun x => Nat.and_two_pow_sub_one_eq_mod x 11
  have hu' : u < 18446744073709551616 := hu64
  have hbm : bexp (logdet_frexp_bits u).1 = 1022 := by
    rw [h1]; simp only [bexp, Nat.shiftRight_eq_div_pow, Nat.reducePow]; omega
  have hfm : frac (logdet_frexp_bits u).1 = frac u := by
    rw [h1]; simp only [frac, Nat.reducePow]; omega
  have he : (logdet_frexp_bits u).2 = (bexp u : Int) - 1022 := by
    rw [h2]; simp only [bexp, hmask]
  have hF : frac u < 2 ^ 52 := Nat.mod_lt _ (by decide)
  have hc1 : (2 ^ 52 : Rat) ≤ ((2 ^ 52 + frac u : Nat) : Rat) := by
    have : (2 ^ 52 : Nat) ≤ 2 ^ 52 + frac u := by omega
    exact_mod_cast this
  have hc2 : ((2 ^ 52 + frac u : Nat) : Rat) < 2 ^ 53 := by
    have : 2 ^ 52 + frac u < 2 ^ 53 := by omega
    exact_mod_cast this
  have hvm : value (logdet_frexp_bits u).1 = ((2 ^ 52 + frac u : Nat) : Rat) * ((2 : Rat) ^ (53 : Nat))⁻¹ := by
    unfold value
    rw [hbm, hfm]
    have : ((1022 : Nat) : Int) - 1075 = -((53 : Nat) : Int) := by omega
    rw [this, Rat.zpow_neg, Rat.zpow_natCast]
  refine ⟨by omega, by omega, ?_, ?_, ?_⟩
  · rw [hvm]; grind
  · rw [hvm]; grind
  · unfold value
    rw [hbm, hfm, he, Rat.mul_assoc, ← Rat.zpow_add (by decide)]
    congr 2
    omega


private theorem two_pow_pos' (a : Nat) : (0 : Rat) < 2 ^ a := Rat.pow_pos (by decide)

private theorem inv_pow_pos (a : Nat) : (0 : Rat) < 1 / 2 ^ a := by
  have := two_pow_pos' a
  have h := Rat.inv_pos.mpr this
  grind

private theorem inv_pow_succ (a : Nat) : (1 : Rat) / 2 ^ (a + 1) = 1 / 2 ^ a / 2 := by
  have := two_pow_pos' a
  rw [Rat.pow_succ]
  grind

private theorem inv_pow_le (a b : Nat) (h : a ≤ b) : (1 : Rat) / 2 ^ b ≤ 1 / 2 ^ a := by
  induction b with
  | zero => have : a = 0 := by omega
            subst this; exact Rat.le_refl
  | succ b ih =>
    by_cases hab : a = b + 1
    · subst hab; exact Rat.le_refl
    · have := ih (by omega)
      have := inv_pow_pos b
      rw [inv_pow_succ]
      grind

private theorem inv_pow_le_one (a : Nat) : (1 : Rat) / 2 ^ a ≤ 1 := by
  have := inv_pow_le 0 a (by omega)
  have h0 : (1 : Rat) / 2 ^ 0 = 1 := by rw [Rat.pow_zero]; grind
  grind

/-- Lane value range [2^-a, 1]. -/
private def InR (a : Nat) (x : Rat) : Prop := 1 / 2 ^ a ≤ x ∧ x ≤ 1

private theorem rep_inv_pow (k : Nat) (hk : k ≤ 1074) : Representable (1 / 2 ^ k) := by
  refine ⟨1, -(k : Int), by decide, by omega, by omega, ?_⟩
  rw [Rat.zpow_neg, Rat.zpow_natCast]
  have := two_pow_pos' k
  grind

private theorem rep_one : Representable 1 :=
  ⟨1, 0, by decide, by decide, by decide, by rw [Rat.zpow_zero]; grind⟩

private theorem mant_range (w : Nat) (h : PosNormal w) : 1 / 2 ≤ mant w ∧ mant w < 1 :=
  ⟨(split_exact w h).2.2.1, (split_exact w h).2.2.2.1⟩

private theorem mant_value (w : Nat) (h : PosNormal w) : mant w * (2 : Rat) ^ ex w = value w :=
  (split_exact w h).2.2.2.2

private theorem lane_mul (rnd : Rat → Rat) (hmono : Monotone rnd) (hfix : FixesDoubles rnd)
    (a : Nat) (ha : a ≤ 1073) (p : Rat) (hp : InR a p) (w : Nat) (hw : PosNormal w) :
    InR (a + 1) (rnd (p * mant w)) := by
  obtain ⟨hp1, hp2⟩ := hp
  obtain ⟨hm1, hm2⟩ := mant_range w hw
  have hpos := inv_pow_pos a
  have h1 : p * (1 / 2) ≤ p * mant w := Rat.mul_le_mul_of_nonneg_left hm1 (by grind)
  have h2 : p * mant w ≤ 1 * mant w := Rat.mul_le_mul_of_nonneg_right hp2 (by grind)
  have hlo : 1 / 2 ^ (a + 1) ≤ p * mant w := by rw [inv_pow_succ]; grind
  have hhi : p * mant w ≤ 1 := by grind
  have r1 := hmono _ _ hlo
  have r2 := hmono _ _ hhi
  rw [hfix _ (rep_inv_pow (a + 1) (by omega))] at r1
  rw [hfix 1 rep_one] at r2
  exact ⟨r1, r2⟩


private theorem normQ_exact (f : Nat) (p : Rat) (e : Int) :
    (normQ f p e).1 * (2 : Rat) ^ (normQ f p e).2 = p * (2 : Rat) ^ e := by
  induction f generalizing p e with
  | zero => simp [normQ]
  | succ f ih =>
    simp only [normQ]
    split
    · rw [ih, show e = (e - 1) + 1 by omega, Rat.zpow_add_one (by decide)]
      simp only [show e - 1 + 1 - 1 = e - 1 by omega]
      grind
    · split
      · rw [ih, Rat.zpow_add_one (by decide)]
        grind
      · rfl

private theorem normQ_exp (f : Nat) (p : Rat) (e : Int) :
    e - f ≤ (normQ f p e).2 ∧ (normQ f p e).2 ≤ e + f := by
  induction f generalizing p e with
  | zero => simp [normQ]
  | succ f ih =>
    simp only [normQ]
    split
    · have := ih (2 * p) (e - 1); omega
    · split
      · have := ih (p / 2) (e + 1); omega
      · simp only; omega

private theorem normQ_range (f : Nat) : ∀ (F : Nat) (p : Rat) (e : Int), f + 2 ≤ F → InR f p →
    1 / 2 ≤ (normQ F p e).1 ∧ (normQ F p e).1 < 1 := by
  induction f with
  | zero =>
    intro F p e hF hp
    obtain ⟨h1, h2⟩ := hp
    have hp1 : p = 1 := by rw [Rat.pow_zero] at h1; grind
    subst hp1
    obtain ⟨F, rfl⟩ : ∃ G, F = G + 2 := ⟨F - 2, by omega⟩
    simp only [normQ]
    have : ¬ (1 : Rat) < 1 / 2 := by grind
    have h2 : (1 : Rat) ≤ 1 := Rat.le_refl
    simp only [this, h2, ite_true, ite_false]
    cases F with
    | zero => simp only [normQ]; grind
    | succ G =>
      simp only [normQ]
      have a1 : ¬ (1 : Rat) / 2 < 1 / 2 := by grind
      have a2 : ¬ (1 : Rat) ≤ 1 / 2 := by grind
      simp only [a1, a2, ite_false]
      grind
  | succ f ih =>
    intro F p e hF hp
    obtain ⟨h1, h2⟩ := hp
    obtain ⟨G, rfl⟩ : ∃ G, F = G + 1 := ⟨F - 1, by omega⟩
    simp only [normQ]
    split
    · apply ih G (2 * p) (e - 1) (by omega)
      rw [inv_pow_succ] at h1
      constructor <;> grind
    · split
      · have hp1 : p = 1 := by grind
        subst hp1
        obtain ⟨H, rfl⟩ : ∃ H, G = H + 1 := ⟨G - 1, by omega⟩
        simp only [normQ]
        have a1 : ¬ (1 : Rat) / 2 < 1 / 2 := by grind
        have a2 : ¬ (1 : Rat) ≤ 1 / 2 := by grind
        simp only [a1, a2, ite_false]
        grind
      · simp only; constructor <;> grind

private theorem frexpQ_range (a : Nat) (ha : a ≤ 1098) (p : Rat) (hp : InR a p) :
    1 / 2 ≤ (frexpQ p).1 ∧ (frexpQ p).1 < 1 :=
  normQ_range a 1100 p 0 (by omega) hp

private theorem frexpQ_exact (p : Rat) : (frexpQ p).1 * (2 : Rat) ^ (frexpQ p).2 = p := by
  have := normQ_exact 1100 p 0
  simp only [frexpQ]
  rw [this, Rat.zpow_zero]; grind

private theorem frexpQ_exp (p : Rat) : -1100 ≤ (frexpQ p).2 ∧ (frexpQ p).2 ≤ 1100 := by
  have := normQ_exp 1100 p 0
  simp only [frexpQ]; omega

private theorem renorm_test (i : Nat) (h : i % 4 = 0) : (i &&& 60 = 60) ↔ (i / 4) % 16 = 15 := by
  have h1 : i &&& 60 = (i % 64) &&& 60 := by
    rw [← Nat.and_two_pow_sub_one_eq_mod i 6, Nat.and_assoc]; rfl
  rw [h1]
  have h2 : (i / 4) % 16 = (i % 64) / 4 := by omega
  rw [h2]
  have h3 : i % 64 < 64 := Nat.mod_lt _ (by decide)
  have h4 : (i % 64) % 4 = 0 := by omega
  generalize i % 64 = r at h3 h4
  revert r
  decide

private def LB (a : Nat) (s : Lanes) : Prop := InR a s.p0 ∧ InR a s.p1 ∧ InR a s.p2 ∧ InR a s.p3

private theorem InR.weaken {a b : Nat} {x : Rat} (h : InR a x) (hab : a ≤ b) : InR b x :=
  ⟨Rat.le_trans (inv_pow_le a b hab) h.1, h.2⟩

private theorem half_InR {x : Rat} (h1 : 1 / 2 ≤ x) (h2 : x < 1) : InR 1 x := by
  refine ⟨?_, by grind⟩
  have : (1 : Rat) / 2 ^ 1 = 1 / 2 := by rw [Rat.pow_succ, Rat.pow_zero]; grind
  grind

private theorem mainStep_bounds (rnd : Rat → Rat) (hmono : Monotone rnd) (hfix : FixesDoubles rnd)
    (u : Nat → Nat) (i : Nat) (s : Lanes) (hi : i % 4 = 0)
    (hs : LB ((i / 4) % 16 + 1) s) (hu : ∀ k, k < 4 → PosNormal (u (i + k))) :
    (∀ x ∈ (mainStep rnd u i s).vals, InR 17 x) ∧
    LB (((i + 4) / 4) % 16 + 1) (mainStep rnd u i s).s := by
  obtain ⟨h0, h1, h2, h3⟩ := hs
  have hj : (i / 4) % 16 + 1 ≤ 16 := by omega
  have q0 := lane_mul rnd hmono hfix _ (by omega) _ h0 (u i) (by simpa using hu 0 (by omega))
  have q1 := lane_mul rnd hmono hfix _ (by omega) _ h1 (u (i + 1)) (hu 1 (by omega))
  have q2 := lane_mul rnd hmono hfix _ (by omega) _ h2 (u (i + 2)) (hu 2 (by omega))
  have q3 := lane_mul rnd hmono hfix _ (by omega) _ h3 (u (i + 3)) (hu 3 (by omega))
  dsimp only [mainStep]
  split
  · rename_i hr
    have hj15 := (renorm_test i hi).mp hr
    have r0 := frexpQ_range _ (by omega) _ q0
    have r1 := frexpQ_range _ (by omega) _ q1
    have r2 := frexpQ_range _ (by omega) _ q2
    have r3 := frexpQ_range _ (by omega) _ q3
    have hk : ((i + 4) / 4) % 16 + 1 = 1 := by omega
    refine ⟨?_, ?_⟩
    · intro x hx
      simp only [List.mem_cons, List.mem_nil_iff, or_false] at hx
      rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
      · exact q0.weaken (by omega)
      · exact q1.weaken (by omega)
      · exact q2.weaken (by omega)
      · exact q3.weaken (by omega)
      · exact (half_InR r0.1 r0.2).weaken (by omega)
      · exact (half_InR r1.1 r1.2).weaken (by omega)
      · exact (half_InR r2.1 r2.2).weaken (by omega)
      · exact (half_InR r3.1 r3.2).weaken (by omega)
    · rw [hk]
      exact ⟨half_InR r0.1 r0.2, half_InR r1.1 r1.2, half_InR r2.1 r2.2, half_InR r3.1 r3.2⟩
  · rename_i hr
    have hj15 : (i / 4) % 16 ≠ 15 := fun h => hr ((renorm_test i hi).mpr h)
    have hk : ((i + 4) / 4) % 16 + 1 = (i / 4) % 16 + 1 + 1 := by omega
    refine ⟨?_, ?_⟩
    · intro x hx
      simp only [List.mem_cons, List.mem_nil_iff, or_false] at hx
      rcases hx with rfl | rfl | rfl | rfl
      · exact q0.weaken (by omega)
      · exact q1.weaken (by omega)
      · exact q2.weaken (by omega)
      · exact q3.weaken (by omega)
    · rw [hk]
      exact ⟨q0, q1, q2, q3⟩

private theorem mainLoop_index (rnd : Rat → Rat) (u : Nat → Nat) (n : Nat) :
    ∀ f i s, i % 4 = 0 → i ≤ n → n < i + 4 * f + 4 →
      (mainLoop rnd u n f i s).1 % 4 = 0 ∧ i ≤ (mainLoop rnd u n f i s).1 ∧
      (mainLoop rnd u n f i s).1 ≤ n ∧ n < (mainLoop rnd u n f i s).1 + 4 := by
  intro f
  induction f with
  | zero => intro i s h1 h2 h3; simp only [mainLoop]; omega
  | succ f ih =>
    intro i s h1 h2 h3
    simp only [mainLoop]
    split
    · have := ih (i + 4) (mainStep rnd u i s).s (by omega) (by omega) (by omega)
      simp only; omega
    · simp only; omega

private theorem mainLoop_bounds (rnd : Rat → Rat) (hmono : Monotone rnd) (hfix : FixesDoubles rnd)
    (u : Nat → Nat) (n : Nat) :
    ∀ f i s, i % 4 = 0 → LB ((i / 4) % 16 + 1) s → (∀ j, i ≤ j → j < n → PosNormal (u j)) →
      (∀ x ∈ (mainLoop rnd u n f i s).2.vals, InR 17 x) ∧
      LB (((mainLoop rnd u n f i s).1 / 4) % 16 + 1) (mainLoop rnd u n f i s).2.s := by
  intro f
  induction f with
  | zero => intro i s _ hs _; simp only [mainLoop]; exact ⟨by simp, hs⟩
  | succ f ih =>
    intro i s hi hs hu
    simp only [mainLoop]
    split
    · rename_i hg
      have hst := mainStep_bounds rnd hmono hfix u i s hi hs
        (fun k hk => hu (i + k) (by omega) (by omega))
      have ht := ih (i + 4) (mainStep rnd u i s).s (by omega) hst.2
        (fun j h1 h2 => hu j (by omega) h2)
      refine ⟨?_, ht.2⟩
      intro x hx
      rcases List.mem_append.mp hx with hx | hx
      · exact hst.1 x hx
      · exact ht.1 x hx
    · exact ⟨by simp, hs⟩

private theorem tailLoop_bounds (rnd : Rat → Rat) (hmono : Monotone rnd) (hfix : FixesDoubles rnd)
    (u : Nat → Nat) (n : Nat) :
    ∀ f i p e a, a + (n - i) ≤ 1073 → InR a p → (∀ j, i ≤ j → j < n → PosNormal (u j)) →
      (∀ x ∈ (tailLoop rnd u n f i p e).2.2.1, InR (a + (n - i)) x) ∧
      InR (a + (n - i)) (tailLoop rnd u n f i p e).1 := by
  intro f
  induction f with
  | zero => intro i p e a _ hp _; simp only [tailLoop]; exact ⟨by simp, hp.weaken (by omega)⟩
  | succ f ih =>
    intro i p e a ha hp hu
    simp only [tailLoop]
    split
    · rename_i hi
      have hq := lane_mul rnd hmono hfix a (by omega) p hp (u i) (hu i (by omega) hi)
      have ht := ih (i + 1) (rnd (p * mant (u i))) (e + ex (u i)) (a + 1) (by omega) hq
        (fun j h1 h2 => hu j (by omega) h2)
      have he : a + 1 + (n - (i + 1)) = a + (n - i) := by omega
      rw [he] at ht
      refine ⟨?_, ht.2⟩
      intro x hx
      simp only [List.mem_cons] at hx
      rcases hx with rfl | hx
      · exact hq.weaken (by omega)
      · exact ht.1 x hx
    · exact ⟨by simp, hp.weaken (by omega)⟩

private theorem prod_quarter {x y : Rat} (hx : 1 / 2 ≤ x ∧ x < 1) (hy : 1 / 2 ≤ y ∧ y < 1) :
    1 / 4 ≤ x * y ∧ x * y < 1 := by
  have h1 : x * (1 / 2) ≤ x * y := Rat.mul_le_mul_of_nonneg_left hy.1 (by grind)
  have h2 : x * y ≤ 1 * y := Rat.mul_le_mul_of_nonneg_right (by grind) (by grind)
  constructor <;> grind

private theorem quarter_eq : (1 : Rat) / 2 ^ 2 = 1 / 4 := by
  rw [Rat.pow_succ, Rat.pow_succ, Rat.pow_zero]; grind

private theorem round_quarter (rnd : Rat → Rat) (hmono : Monotone rnd) (hfix : FixesDoubles rnd)
    {x : Rat} (h : 1 / 4 ≤ x ∧ x < 1) : InR 2 (rnd x) := by
  have r1 := hmono _ _ h.1
  have r2 := hmono _ _ (Rat.le_of_lt h.2)
  have hq := rep_inv_pow 2 (by omega)
  rw [quarter_eq] at hq
  rw [hfix _ hq] at r1
  rw [hfix 1 rep_one] at r2
  exact ⟨by rw [quarter_eq]; exact r1, r2⟩

/-- Property 2: every lane value held is in [2^-17, 1] in the main loop, [2^-19, 1] after
the tail and [1/4, 1] through the final combine, all far above 2^-1022. -/
theorem lane_range (rnd : Rat → Rat) (hmono : Monotone rnd) (hfix : FixesDoubles rnd)
    (u : Nat → Nat) (n : Nat) (hu : ∀ i, i < n → PosNormal (u i)) :
    LaneRange (logdet_h_lambda rnd u n) := by
  have one : InR 1 1 := ⟨inv_pow_le_one 1, Rat.le_refl⟩
  have hidx := mainLoop_index rnd u n n 0 ⟨1, 1, 1, 1, 0, 0, 0, 0⟩ (by omega) (by omega) (by omega)
  have hb := mainLoop_bounds rnd hmono hfix u n n 0 ⟨1, 1, 1, 1, 0, 0, 0, 0⟩ (by omega)
    ⟨one, one, one, one⟩ (fun j _ h => hu j h)
  simp only [LaneRange, logdet_h_lambda]
  generalize mainLoop rnd u n n 0 ⟨1, 1, 1, 1, 0, 0, 0, 0⟩ = m at hidx hb ⊢
  obtain ⟨hmain, l0, l1, l2, l3⟩ := hb
  have ht := tailLoop_bounds rnd hmono hfix u n n m.1 m.2.s.p0 m.2.s.e0 _ (by omega) l0
    (fun j _ h => hu j h)
  generalize tailLoop rnd u n n m.1 m.2.s.p0 m.2.s.e0 = t at ht ⊢
  obtain ⟨htail, hp0⟩ := ht
  have r0 := frexpQ_range _ (by omega) _ hp0
  have r1 := frexpQ_range _ (by omega) _ l1
  have r2 := frexpQ_range _ (by omega) _ l2
  have r3 := frexpQ_range _ (by omega) _ l3
  have q01 := round_quarter rnd hmono hfix (prod_quarter r0 r1)
  have c1 := frexpQ_range _ (by omega) _ q01
  have q12 := round_quarter rnd hmono hfix (prod_quarter c1 r2)
  have c2 := frexpQ_range _ (by omega) _ q12
  have pp := round_quarter rnd hmono hfix (prod_quarter c2 r3)
  have q2 : ∀ x, InR 2 x → 1 / 4 ≤ x ∧ x ≤ 1 := fun x h => ⟨by rw [← quarter_eq]; exact h.1, h.2⟩
  have hf : ∀ x : Rat, 1 / 2 ≤ x ∧ x < 1 → 1 / 4 ≤ x ∧ x ≤ 1 := fun x h => ⟨by grind, by grind⟩
  refine ⟨hmain, fun x hx => (htail x hx).weaken (by omega), ?_⟩
  intro x hx
  simp only [List.mem_cons, List.mem_nil_iff, or_false] at hx
  rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · exact hf _ r0
  · exact hf _ r1
  · exact hf _ r2
  · exact hf _ r3
  · exact q2 _ q01
  · exact hf _ c1
  · exact q2 _ q12
  · exact hf _ c2
  · exact q2 _ pp

private theorem ex_bound (w : Nat) : -1022 ≤ ex w ∧ ex w ≤ 1025 := by
  have h : (w >>> 52) &&& 0x7ff < 2 ^ 11 := Nat.and_lt_two_pow _ (by decide)
  simp only [ex, logdet_frexp_bits]
  omega

private def EB (b : Int) (s : Lanes) : Prop :=
  -b ≤ s.e0 ∧ s.e0 ≤ b ∧ -b ≤ s.e1 ∧ s.e1 ≤ b ∧ -b ≤ s.e2 ∧ s.e2 ≤ b ∧ -b ≤ s.e3 ∧ s.e3 ≤ b

private theorem mainStep_exps (rnd : Rat → Rat) (u : Nat → Nat) (i : Nat) (s : Lanes)
    (hs : EB (1100 * i) s) :
    (∀ x ∈ (mainStep rnd u i s).exps, -(1100 * ((i : Int) + 4)) ≤ x ∧ x ≤ 1100 * ((i : Int) + 4)) ∧
    EB (1100 * ((i : Int) + 4)) (mainStep rnd u i s).s := by
  have a0 := ex_bound (u i)
  have a1 := ex_bound (u (i + 1))
  have a2 := ex_bound (u (i + 2))
  have a3 := ex_bound (u (i + 3))
  have b0 := frexpQ_exp (rnd (s.p0 * mant (u i)))
  have b1 := frexpQ_exp (rnd (s.p1 * mant (u (i + 1))))
  have b2 := frexpQ_exp (rnd (s.p2 * mant (u (i + 2))))
  have b3 := frexpQ_exp (rnd (s.p3 * mant (u (i + 3))))
  unfold EB at hs
  dsimp only [mainStep]
  split
  · refine ⟨?_, ?_⟩
    · intro x hx
      simp only [List.mem_cons, List.mem_nil_iff, or_false] at hx
      rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> omega
    · unfold EB; dsimp only; omega
  · refine ⟨?_, ?_⟩
    · intro x hx
      simp only [List.mem_cons, List.mem_nil_iff, or_false] at hx
      rcases hx with rfl | rfl | rfl | rfl <;> omega
    · unfold EB; dsimp only; omega

private theorem mainLoop_exps (rnd : Rat → Rat) (u : Nat → Nat) (n : Nat) :
    ∀ f i s, i ≤ n → EB (1100 * i) s →
      (∀ x ∈ (mainLoop rnd u n f i s).2.exps, -(1100 * (n : Int)) ≤ x ∧ x ≤ 1100 * n) ∧
      EB (1100 * (mainLoop rnd u n f i s).1) (mainLoop rnd u n f i s).2.s ∧
      (mainLoop rnd u n f i s).1 ≤ n := by
  intro f
  induction f with
  | zero => intro i s hi hs; simp only [mainLoop]; exact ⟨by simp, hs, hi⟩
  | succ f ih =>
    intro i s hi hs
    simp only [mainLoop]
    split
    · rename_i hg
      have hst := mainStep_exps rnd u i s hs
      have ht := ih (i + 4) (mainStep rnd u i s).s hg (by simpa using hst.2)
      refine ⟨?_, ht.2⟩
      intro x hx
      rcases List.mem_append.mp hx with hx | hx
      · have := hst.1 x hx; omega
      · exact ht.1 x hx
    · exact ⟨by simp, hs, hi⟩

private theorem tailLoop_exps (rnd : Rat → Rat) (u : Nat → Nat) (n : Nat) :
    ∀ f i p e, i ≤ n → -(1100 * (i : Int)) ≤ e → e ≤ 1100 * i →
      (∀ x ∈ (tailLoop rnd u n f i p e).2.2.2, -(1100 * (n : Int)) ≤ x ∧ x ≤ 1100 * n) ∧
      -(1100 * (n : Int)) ≤ (tailLoop rnd u n f i p e).2.1 ∧
      (tailLoop rnd u n f i p e).2.1 ≤ 1100 * n := by
  intro f
  induction f with
  | zero =>
    intro i p e hi h1 h2
    simp only [tailLoop]
    exact ⟨by simp, by omega, by omega⟩
  | succ f ih =>
    intro i p e hi h1 h2
    simp only [tailLoop]
    split
    · rename_i hlt
      have a := ex_bound (u i)
      have ht := ih (i + 1) (rnd (p * mant (u i))) (e + ex (u i)) (by omega) (by omega) (by omega)
      refine ⟨?_, ht.2⟩
      intro x hx
      simp only [List.mem_cons] at hx
      rcases hx with rfl | hx
      · omega
      · exact ht.1 x hx
    · refine ⟨by simp, ?_, ?_⟩ <;> simp only <;> omega

/-- Property 3: every exponent sum fits int64 with |e| < 2^53, for any element patterns. -/
theorem exponent_fits (rnd : Rat → Rat) (u : Nat → Nat) (n : Nat) (hn : n ≤ 2 ^ 31 - 1) :
    ExpFits (logdet_h_lambda rnd u n) := by
  have hb := mainLoop_exps rnd u n n 0 ⟨1, 1, 1, 1, 0, 0, 0, 0⟩ (by omega)
    (by unfold EB; dsimp only; omega)
  simp only [ExpFits, logdet_h_lambda]
  generalize mainLoop rnd u n n 0 ⟨1, 1, 1, 1, 0, 0, 0, 0⟩ = m at hb ⊢
  obtain ⟨hmain, hs, hi⟩ := hb
  unfold EB at hs
  have ht := tailLoop_exps rnd u n n m.1 m.2.s.p0 m.2.s.e0 hi (by omega) (by omega)
  generalize tailLoop rnd u n n m.1 m.2.s.p0 m.2.s.e0 = t at ht ⊢
  obtain ⟨htail, he1, he2⟩ := ht
  have b0 := frexpQ_exp t.1
  have b1 := frexpQ_exp m.2.s.p1
  have b2 := frexpQ_exp m.2.s.p2
  have b3 := frexpQ_exp m.2.s.p3
  generalize frexpQ t.1 = r0 at b0 ⊢
  generalize frexpQ m.2.s.p1 = r1 at b1 ⊢
  generalize frexpQ m.2.s.p2 = r2 at b2 ⊢
  generalize frexpQ m.2.s.p3 = r3 at b3 ⊢
  have c1 := frexpQ_exp (rnd (r0.1 * r1.1))
  generalize frexpQ (rnd (r0.1 * r1.1)) = k1 at c1 ⊢
  have c2 := frexpQ_exp (rnd (k1.1 * r2.1))
  generalize frexpQ (rnd (k1.1 * r2.1)) = k2 at c2 ⊢
  have hn' : (n : Int) ≤ 2 ^ 31 - 1 := by omega
  intro x hx
  simp only [List.mem_append, List.mem_cons, List.mem_nil_iff, or_false] at hx
  rcases hx with (hx | hx) | hx
  · have := hmain x hx; omega
  · have := htail x hx; omega
  · rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> omega

private theorem qabs_nonneg_eq {x : Rat} (h : 0 ≤ x) : qabs x = x := by
  unfold qabs; split <;> grind

private theorem qabs_neg_eq {x : Rat} (h : x < 0) : qabs x = -x := by
  unfold qabs; split <;> grind

private theorem rep_zero : Representable 0 :=
  ⟨0, 0, by decide, by decide, by decide, by rw [Rat.zpow_zero]; grind⟩

private theorem one_le_overflow : (1 : Rat) < overflowBound := by
  unfold overflowBound; grind

/-- A double-grid value above -1 is at least 2^-1022 above it. -/
private theorem grid (M k : Int) (B : Nat) (hB : B ≤ 1022) (hM : M.natAbs < 2 ^ B)
    (hx : -1 < (M : Rat) * (2 : Rat) ^ k) : 1 / 2 ^ 1022 ≤ (M : Rat) * (2 : Rat) ^ k + 1 := by
  have hlo := inv_pow_le_one 1022
  have hpk : (0 : Rat) < (2 : Rat) ^ k := Rat.zpow_pos (by decide)
  by_cases hM0 : 0 ≤ M
  · have : (0 : Rat) ≤ (M : Rat) := Rat.intCast_nonneg.mpr hM0
    have : (0 : Rat) ≤ (M : Rat) * (2 : Rat) ^ k := Rat.mul_nonneg this (Rat.le_of_lt hpk)
    grind
  · have hMr : (M : Rat) ≤ -1 := by
      have := (Rat.intCast_le_intCast (a := M) (b := -1)).mpr (by omega)
      simpa using this
    by_cases hk : 0 ≤ k
    · exfalso
      obtain ⟨t, rfl⟩ : ∃ t : Nat, k = t := ⟨k.toNat, by omega⟩
      rw [Rat.zpow_natCast] at hx
      have h1 : (1 : Rat) ≤ 2 ^ t := by
        have h0 := inv_pow_le_one t
        have hp := two_pow_pos' t
        have h := Rat.mul_le_mul_of_nonneg_right h0 (Rat.le_of_lt hp)
        grind
      have h2 : (M : Rat) * 2 ^ t ≤ -1 * 2 ^ t :=
        Rat.mul_le_mul_of_nonneg_right hMr (Rat.le_of_lt (two_pow_pos' t))
      grind
    · obtain ⟨j, hj⟩ : ∃ j : Nat, k = -(j : Int) := ⟨(-k).toNat, by omega⟩
      subst hj
      rw [Rat.zpow_neg, Rat.zpow_natCast] at hx ⊢
      have hP := two_pow_pos' j
      have hPi : (0 : Rat) < ((2 : Rat) ^ j)⁻¹ := Rat.inv_pos.mpr hP
      have hcast : (((M + 2 ^ j : Int)) : Rat) = (M : Rat) + (2 : Rat) ^ j := by
        rw [Rat.intCast_add, Rat.intCast_pow]; rfl
      have heq : (M : Rat) * ((2 : Rat) ^ j)⁻¹ + 1 =
          (((M + 2 ^ j : Int)) : Rat) * ((2 : Rat) ^ j)⁻¹ := by
        rw [hcast]; grind
      have hNpos : 0 < M + 2 ^ j := by
        apply Rat.intCast_pos.mp
        have h3 : (0 : Rat) < (((M + 2 ^ j : Int)) : Rat) * ((2 : Rat) ^ j)⁻¹ := by
          rw [← heq]; grind
        apply Classical.byContradiction
        intro hc
        have hc' : (((M + 2 ^ j : Int)) : Rat) ≤ 0 := by grind
        have := Rat.mul_le_mul_of_nonneg_right hc' (Rat.le_of_lt hPi)
        grind
      rw [heq]
      by_cases hj : j ≤ 1022
      · have hN1 : (1 : Rat) ≤ (((M + 2 ^ j : Int)) : Rat) := by
          have := (Rat.intCast_le_intCast (a := 1) (b := M + 2 ^ j)).mpr (by omega)
          simpa using this
        have h4 := Rat.mul_le_mul_of_nonneg_right hN1 (Rat.le_of_lt hPi)
        have h5 := inv_pow_le j 1022 hj
        grind
      · have hBj : 2 ^ B ≤ 2 ^ (j - 1) := Nat.pow_le_pow_right (by decide) (by omega)
        have hjj : (2 : Int) ^ j = 2 * 2 ^ (j - 1) := by
          rw [show j = (j - 1) + 1 by omega, Int.pow_succ]
          simp only [show j - 1 + 1 - 1 = j - 1 by omega]
          grind
        have hMB : -((2 : Int) ^ B) < M := by
          have : ((M.natAbs : Nat) : Int) < ((2 ^ B : Nat) : Int) := by exact_mod_cast hM
          push_cast at this
          omega
        have hBj' : (2 : Int) ^ B ≤ 2 ^ (j - 1) := by exact_mod_cast hBj
        have hN : (2 : Int) ^ (j - 1) ≤ M + 2 ^ j := by omega
        have hNr : (2 : Rat) ^ (j - 1) ≤ (((M + 2 ^ j : Int)) : Rat) := by
          have := (Rat.intCast_le_intCast (a := 2 ^ (j - 1)) (b := M + 2 ^ j)).mpr hN
          rw [Rat.intCast_pow] at this
          simpa using this
        have h4 := Rat.mul_le_mul_of_nonneg_right hNr (Rat.le_of_lt hPi)
        have hjr : (2 : Rat) ^ j = 2 * 2 ^ (j - 1) := by
          rw [show j = (j - 1) + 1 by omega, Rat.pow_succ]
          simp only [show j - 1 + 1 - 1 = j - 1 by omega]
          grind
        have hq := two_pow_pos' (j - 1)
        have h6 : (2 : Rat) ^ (j - 1) * ((2 : Rat) ^ j)⁻¹ = 1 / 2 := by rw [hjr]; grind
        have h7 : (1 : Rat) / 2 ^ 1022 ≤ 1 / 2 := by
          have := inv_pow_le 1 1022 (by omega)
          have e : (1 : Rat) / 2 ^ 1 = 1 / 2 := by rw [Rat.pow_succ, Rat.pow_zero]; grind
          grind
        exact Rat.le_trans h7 (by rw [← h6]; exact h4)

private theorem rnd_pos_imp (rnd : Rat → Rat) (hmono : Monotone rnd) (hfix : FixesDoubles rnd)
    {y : Rat} (h : ¬ rnd y ≤ 0) : 0 < y := by
  apply Classical.byContradiction
  intro hc
  have h1 := hmono y 0 (by grind)
  rw [hfix 0 rep_zero] at h1
  exact h h1

private theorem rnd_ge (rnd : Rat → Rat) (hmono : Monotone rnd) (hfix : FixesDoubles rnd)
    {y c : Rat} (hc : Representable c) (h : c ≤ y) : c ≤ rnd y := by
  have := hmono _ _ h
  rwa [hfix c hc] at this

private theorem rep_mul {a b : Rat} (ha : Representable a) (hb : Representable b) :
    ∃ M k : Int, M.natAbs < 2 ^ 106 ∧ a * b = (M : Rat) * (2 : Rat) ^ k := by
  obtain ⟨Ma, ka, hMa, -, -, rfl⟩ := ha
  obtain ⟨Mb, kb, hMb, -, -, rfl⟩ := hb
  refine ⟨Ma * Mb, ka + kb, ?_, ?_⟩
  · rw [Int.natAbs_mul]
    have : Ma.natAbs * Mb.natAbs < 2 ^ 53 * 2 ^ 53 := Nat.mul_lt_mul'' hMa hMb
    simpa [← Nat.pow_add] using this
  · rw [Rat.intCast_mul, Rat.zpow_add (by decide)]
    grind

/-- Property 5: an admitted eigenvalue gives a finite v ≥ 2^-1022 for 0 < lambda ≤ l_max,
when the validator and the kernel round `x * ev + 1.0` the same way. -/
theorem admitted_positive (fused : Bool) (rnd : Rat → Rat) (hmono : Monotone rnd)
    (hfix : FixesDoubles rnd) (l_max lam : Rat) (ev : Dbl)
    (hlam : Representable lam) (hev : ∀ x, ev = .fin x → Representable x)
    (hd : ∀ x, ev = .fin x → qabs (lam * x) < overflowBound → Representable (rnd (lam * x)))
    (hadm : validate_eigenvalue fused rnd l_max ev = true) (hpos : 0 < lam) (hle : lam ≤ l_max) :
    ∃ x v, ev = .fin x ∧ mulAddOne fused rnd lam x = .fin v ∧ 1 / 2 ^ 1022 ≤ v := by
  cases ev with
  | inf neg => simp [validate_eigenvalue, Dbl.isfinite] at hadm
  | nan => simp [validate_eigenvalue, Dbl.isfinite] at hadm
  | fin x =>
    have hx := hev x rfl
    have hdx := hd x rfl
    refine ⟨x, ?_⟩
    simp only [validate_eigenvalue, Dbl.isfinite, Dbl.val] at hadm
    have hlo := inv_pow_le_one 1022
    have hrep := rep_inv_pow 1022 (by omega)
    have hΩ := one_le_overflow
    have hl0 : 0 < l_max := by grind
    cases fused with
    | true =>
      simp only [mulAddOne, ite_true] at hadm ⊢
      by_cases hc : qabs (l_max * x + 1) < overflowBound
      · simp [roundD, hc, Dbl.le0] at hadm
        have hp := rnd_pos_imp rnd hmono hfix hadm
        rw [qabs_nonneg_eq (by grind)] at hc
        by_cases hx0 : 0 ≤ x
        · have h1 : lam * x ≤ l_max * x := Rat.mul_le_mul_of_nonneg_right hle hx0
          have h2 : 0 ≤ lam * x := Rat.mul_nonneg (by grind) hx0
          have hk : qabs (lam * x + 1) < overflowBound := by
            rw [qabs_nonneg_eq (by grind)]; grind
          refine ⟨rnd (lam * x + 1), trivial, by simp [roundD, hk], ?_⟩
          have := rnd_ge rnd hmono hfix rep_one (show (1 : Rat) ≤ lam * x + 1 by grind)
          exact Rat.le_trans hlo this
        · have h1 : l_max * x ≤ lam * x := by
            have := Rat.mul_le_mul_of_nonneg_right hle (show (0 : Rat) ≤ -x by grind)
            grind
          have h2 : lam * x < 0 := by
            have := Rat.mul_lt_mul_of_pos_left (show x < 0 by grind) hpos
            grind
          have hk : qabs (lam * x + 1) < overflowBound := by
            rw [qabs_nonneg_eq (by grind)]; grind
          refine ⟨rnd (lam * x + 1), trivial, by simp [roundD, hk], ?_⟩
          obtain ⟨M, k, hM, hMk⟩ := rep_mul hlam hx
          have hg := grid M k 106 (by omega) hM (by rw [← hMk]; grind)
          rw [← hMk] at hg
          exact rnd_ge rnd hmono hfix hrep hg
      · simp [roundD, hc] at hadm
    | false =>
      simp only [mulAddOne, Bool.false_eq_true, ite_false] at hadm ⊢
      by_cases hc : qabs (l_max * x) < overflowBound
      · simp only [roundD, hc, ite_true, addOne] at hadm
        by_cases hc2 : qabs (rnd (l_max * x) + 1) < overflowBound
        · simp [hc2, Dbl.le0] at hadm
          have hp := rnd_pos_imp rnd hmono hfix hadm
          rw [qabs_nonneg_eq (by grind)] at hc2
          by_cases hx0 : 0 ≤ x
          · have h1 : lam * x ≤ l_max * x := Rat.mul_le_mul_of_nonneg_right hle hx0
            have h2 : 0 ≤ lam * x := Rat.mul_nonneg (by grind) hx0
            have hk : qabs (lam * x) < overflowBound := by
              rw [qabs_nonneg_eq h2]; rw [qabs_nonneg_eq (by grind)] at hc; grind
            have d1 := hmono _ _ h1
            have d0 := rnd_ge rnd hmono hfix rep_zero h2
            have hk2 : qabs (rnd (lam * x) + 1) < overflowBound := by
              rw [qabs_nonneg_eq (by grind)]; grind
            refine ⟨rnd (rnd (lam * x) + 1), trivial, by simp [roundD, hk, hk2, addOne], ?_⟩
            have := rnd_ge rnd hmono hfix rep_one (show (1 : Rat) ≤ rnd (lam * x) + 1 by grind)
            exact Rat.le_trans hlo this
          · have h1 : l_max * x ≤ lam * x := by
              have := Rat.mul_le_mul_of_nonneg_right hle (show (0 : Rat) ≤ -x by grind)
              grind
            have h2 : lam * x < 0 := by
              have := Rat.mul_lt_mul_of_pos_left (show x < 0 by grind) hpos
              grind
            have hk : qabs (lam * x) < overflowBound := by
              rw [qabs_neg_eq h2]; rw [qabs_neg_eq (by grind)] at hc; grind
            have d1 := hmono _ _ h1
            have d0 := hmono _ _ (Rat.le_of_lt h2)
            rw [hfix 0 rep_zero] at d0
            have hk2 : qabs (rnd (lam * x) + 1) < overflowBound := by
              rw [qabs_nonneg_eq (by grind)]; grind
            refine ⟨rnd (rnd (lam * x) + 1), trivial, by simp [roundD, hk, hk2, addOne], ?_⟩
            obtain ⟨M, k, hM, -, -, hMk⟩ := hdx hk
            have hg := grid M k 53 (by omega) hM (by rw [← hMk]; grind)
            rw [← hMk] at hg
            exact rnd_ge rnd hmono hfix hrep hg
        · simp [hc2] at hadm
      · simp [roundD, hc, addOne] at hadm

private theorem qabs_le_iff {d c : Rat} : qabs d ≤ c ↔ -c ≤ d ∧ d ≤ c := by
  unfold qabs; split <;> constructor <;> intro h <;> grind

private theorem round_err (rnd : Rat → Rat) (hrel : RelErr rnd) (x : Rat)
    (hx0 : 1 / 2 ^ 1022 ≤ x) (hx1 : x < 1) :
    ∃ δ, qabs δ ≤ 1 / 2 ^ 53 ∧ rnd x = x * (1 + δ) := by
  have hxp : 0 < x := by have := inv_pow_pos 1022; grind
  have hq : qabs x = x := qabs_nonneg_eq (Rat.le_of_lt hxp)
  have hr := hrel x (by rw [hq]; exact hx0) (by rw [hq]; have := one_le_overflow; grind)
  rw [hq, qabs_le_iff] at hr
  have hxi : (0 : Rat) < x⁻¹ := Rat.inv_pos.mpr hxp
  have hxx : x * x⁻¹ = 1 := Rat.mul_inv_cancel x (by grind)
  refine ⟨(rnd x - x) * x⁻¹, ?_, ?_⟩
  · rw [qabs_le_iff]
    have h1 := Rat.mul_le_mul_of_nonneg_right hr.1 (Rat.le_of_lt hxi)
    have h2 := Rat.mul_le_mul_of_nonneg_right hr.2 (Rat.le_of_lt hxi)
    have e1 : -(x / 2 ^ 53) * x⁻¹ = -(1 / 2 ^ 53) := by grind
    have e2 : x / 2 ^ 53 * x⁻¹ = 1 / 2 ^ 53 := by grind
    rw [e1] at h1
    rw [e2] at h2
    exact ⟨h1, h2⟩
  · grind

private theorem lane_mul_err (rnd : Rat → Rat) (hrel : RelErr rnd)
    (a : Nat) (ha : a ≤ 1021) (p : Rat) (hp : InR a p) (w : Nat) (hw : PosNormal w) :
    ∃ δ, qabs δ ≤ 1 / 2 ^ 53 ∧ rnd (p * mant w) * (2 : Rat) ^ ex w = p * value w * (1 + δ) := by
  obtain ⟨hp1, hp2⟩ := hp
  obtain ⟨hm1, hm2⟩ := mant_range w hw
  have hmv : mant w * (2 : Rat) ^ ex w = value w := mant_value w hw
  have hpos := inv_pow_pos a
  have h1 : p * (1 / 2) ≤ p * mant w := Rat.mul_le_mul_of_nonneg_left hm1 (by grind)
  have h2 : p * mant w ≤ 1 * mant w := Rat.mul_le_mul_of_nonneg_right hp2 (by grind)
  have hlo : 1 / 2 ^ (a + 1) ≤ p * mant w := by rw [inv_pow_succ]; grind
  have hlo' := Rat.le_trans (inv_pow_le (a + 1) 1022 (by omega)) hlo
  obtain ⟨δ, hδ, hr⟩ := round_err rnd hrel (p * mant w) hlo' (by grind)
  refine ⟨δ, hδ, ?_⟩
  rw [hr, ← hmv]
  grind

private theorem prodOnePlus_append (a b : List Rat) :
    prodOnePlus (a ++ b) = prodOnePlus a * prodOnePlus b := by
  induction a with
  | nil => simp [prodOnePlus]
  | cons d a ih => simp only [List.cons_append, prodOnePlus, ih]; grind

private def Deltas (ds : List Rat) : Prop := ∀ d ∈ ds, qabs d ≤ 1 / 2 ^ 53

private theorem Deltas.append {a b : List Rat} (ha : Deltas a) (hb : Deltas b) : Deltas (a ++ b) := by
  intro d hd
  rcases List.mem_append.mp hd with h | h
  · exact ha d h
  · exact hb d h

private def LP (s : Lanes) : Rat :=
  s.p0 * (2 : Rat) ^ s.e0 * (s.p1 * (2 : Rat) ^ s.e1) * (s.p2 * (2 : Rat) ^ s.e2) *
    (s.p3 * (2 : Rat) ^ s.e3)

private theorem two_ne_zero' : (2 : Rat) ≠ 0 := by decide

private theorem mainStep_prod (rnd : Rat → Rat)
    (hrel : RelErr rnd) (u : Nat → Nat) (i : Nat) (s : Lanes)
    (hs : LB ((i / 4) % 16 + 1) s) (hu : ∀ k, k < 4 → PosNormal (u (i + k))) :
    ∃ d0 d1 d2 d3, Deltas [d0, d1, d2, d3] ∧
      LP (mainStep rnd u i s).s = LP s * (value (u i) * (1 + d0)) * (value (u (i + 1)) * (1 + d1)) *
        (value (u (i + 2)) * (1 + d2)) * (value (u (i + 3)) * (1 + d3)) := by
  obtain ⟨h0, h1, h2, h3⟩ := hs
  have u0 : PosNormal (u i) := by simpa using hu 0 (by omega)
  obtain ⟨d0, hd0, e0⟩ := lane_mul_err rnd hrel _ (by omega) _ h0 (u i) u0
  obtain ⟨d1, hd1, e1⟩ := lane_mul_err rnd hrel _ (by omega) _ h1 (u (i + 1)) (hu 1 (by omega))
  obtain ⟨d2, hd2, e2⟩ := lane_mul_err rnd hrel _ (by omega) _ h2 (u (i + 2)) (hu 2 (by omega))
  obtain ⟨d3, hd3, e3⟩ := lane_mul_err rnd hrel _ (by omega) _ h3 (u (i + 3)) (hu 3 (by omega))
  refine ⟨d0, d1, d2, d3, ?_, ?_⟩
  · intro d hd
    simp only [List.mem_cons, List.mem_nil_iff, or_false] at hd
    rcases hd with rfl | rfl | rfl | rfl <;> assumption
  · have k0 := frexpQ_exact (rnd (s.p0 * mant (u i)))
    have k1 := frexpQ_exact (rnd (s.p1 * mant (u (i + 1))))
    have k2 := frexpQ_exact (rnd (s.p2 * mant (u (i + 2))))
    have k3 := frexpQ_exact (rnd (s.p3 * mant (u (i + 3))))
    dsimp only [mainStep]
    split
    · simp only [LP, Rat.zpow_add two_ne_zero']
      grind
    · simp only [LP, Rat.zpow_add two_ne_zero']
      grind

private theorem mainLoop_prod (rnd : Rat → Rat) (hmono : Monotone rnd) (hfix : FixesDoubles rnd)
    (hrel : RelErr rnd) (u : Nat → Nat) (n : Nat) :
    ∀ f i s ds, i % 4 = 0 → LB ((i / 4) % 16 + 1) s → (∀ j, i ≤ j → j < n → PosNormal (u j)) →
      ds.length = i → Deltas ds → LP s = prodV u i * prodOnePlus ds →
      ∃ ds', ds'.length = (mainLoop rnd u n f i s).1 ∧ Deltas ds' ∧
        LP (mainLoop rnd u n f i s).2.s = prodV u (mainLoop rnd u n f i s).1 * prodOnePlus ds' := by
  intro f
  induction f with
  | zero => intro i s ds _ _ _ hl hd hp; simp only [mainLoop]; exact ⟨ds, hl, hd, hp⟩
  | succ f ih =>
    intro i s ds hi hs hu hl hd hp
    simp only [mainLoop]
    split
    · rename_i hg
      have hu4 : ∀ k, k < 4 → PosNormal (u (i + k)) := fun k hk => hu (i + k) (by omega) (by omega)
      have hst := mainStep_bounds rnd hmono hfix u i s hi hs hu4
      obtain ⟨d0, d1, d2, d3, hD, hP⟩ := mainStep_prod rnd hrel u i s hs hu4
      apply ih (i + 4) (mainStep rnd u i s).s (ds ++ [d0, d1, d2, d3]) (by omega) hst.2
        (fun j h1 h2 => hu j (by omega) h2) (by simp [hl]) (hd.append hD)
      rw [hP, hp, prodOnePlus_append]
      simp only [prodV, prodOnePlus]
      grind
    · exact ⟨ds, hl, hd, hp⟩

private theorem tailLoop_prod (rnd : Rat → Rat) (hmono : Monotone rnd) (hfix : FixesDoubles rnd)
    (hrel : RelErr rnd) (u : Nat → Nat) (n : Nat) (R : Rat) :
    ∀ f i p e a ds, a + (n - i) ≤ 1021 → InR a p → (∀ j, i ≤ j → j < n → PosNormal (u j)) →
      n - i ≤ f → i ≤ n → ds.length = i → Deltas ds →
      p * (2 : Rat) ^ e * R = prodV u i * prodOnePlus ds →
      ∃ ds', ds'.length = n ∧ Deltas ds' ∧
        (tailLoop rnd u n f i p e).1 * (2 : Rat) ^ (tailLoop rnd u n f i p e).2.1 * R =
          prodV u n * prodOnePlus ds' := by
  intro f
  induction f with
  | zero =>
    intro i p e a ds _ _ _ hf hi hl hd hp
    have : i = n := by omega
    subst this
    simp only [tailLoop]
    exact ⟨ds, hl, hd, hp⟩
  | succ f ih =>
    intro i p e a ds ha hp hu hf hi hl hd hP
    simp only [tailLoop]
    split
    · rename_i hlt
      have hw := hu i (by omega) hlt
      have hq := lane_mul rnd hmono hfix a (by omega) p hp (u i) hw
      obtain ⟨δ, hδ, he⟩ := lane_mul_err rnd hrel a (by omega) p hp (u i) hw
      apply ih (i + 1) _ _ (a + 1) (ds ++ [δ]) (by omega) hq (fun j h1 h2 => hu j (by omega) h2)
        (by omega) (by omega) (by simp [hl])
        (hd.append (by intro d hd; simp only [List.mem_cons, List.mem_nil_iff, or_false] at hd; subst hd; exact hδ))
      rw [prodOnePlus_append, Rat.zpow_add two_ne_zero']
      simp only [prodV, prodOnePlus]
      grind
    · have : i = n := by omega
      subst this
      exact ⟨ds, hl, hd, hP⟩

/-- Property 4: p * 2^e is the exact product times one (1 + δ) per rounded multiply. -/
theorem product_error (rnd : Rat → Rat) (hmono : Monotone rnd) (hfix : FixesDoubles rnd)
    (hrel : RelErr rnd) (u : Nat → Nat) (n : Nat) (hu : ∀ i, i < n → PosNormal (u i)) :
    ∃ ds : List Rat, ds.length = n + 3 ∧ (∀ d ∈ ds, qabs d ≤ 1 / 2 ^ 53) ∧
      (logdet_h_lambda rnd u n).p * (2 : Rat) ^ (logdet_h_lambda rnd u n).e =
        prodV u n * prodOnePlus ds := by
  have one : InR 1 1 := ⟨inv_pow_le_one 1, Rat.le_refl⟩
  have hidx := mainLoop_index rnd u n n 0 ⟨1, 1, 1, 1, 0, 0, 0, 0⟩ (by omega) (by omega) (by omega)
  have hb := mainLoop_bounds rnd hmono hfix u n n 0 ⟨1, 1, 1, 1, 0, 0, 0, 0⟩ (by omega)
    ⟨one, one, one, one⟩ (fun j _ h => hu j h)
  have hpm := mainLoop_prod rnd hmono hfix hrel u n n 0 ⟨1, 1, 1, 1, 0, 0, 0, 0⟩ [] (by omega)
    ⟨one, one, one, one⟩ (fun j _ h => hu j h) rfl (by intro d hd; simp at hd)
    (by simp only [LP, prodV, prodOnePlus, Rat.zpow_zero]; grind)
  simp only [logdet_h_lambda]
  generalize mainLoop rnd u n n 0 ⟨1, 1, 1, 1, 0, 0, 0, 0⟩ = m at hidx hb hpm ⊢
  obtain ⟨ds, hl, hD, hP⟩ := hpm
  obtain ⟨_, l0, l1, l2, l3⟩ := hb
  have htb := tailLoop_bounds rnd hmono hfix u n n m.1 m.2.s.p0 m.2.s.e0 _ (by omega) l0
    (fun j _ h => hu j h)
  have ht := tailLoop_prod rnd hmono hfix hrel u n
    (m.2.s.p1 * (2 : Rat) ^ m.2.s.e1 * (m.2.s.p2 * (2 : Rat) ^ m.2.s.e2) *
      (m.2.s.p3 * (2 : Rat) ^ m.2.s.e3))
    n m.1 m.2.s.p0 m.2.s.e0 _ ds (by omega) l0 (fun j _ h => hu j h) (by omega) (by omega) hl hD
    (by rw [← hP]; simp only [LP]; grind)
  generalize tailLoop rnd u n n m.1 m.2.s.p0 m.2.s.e0 = t at ht htb ⊢
  obtain ⟨ds2, hl2, hD2, hP2⟩ := ht
  obtain ⟨_, hp0⟩ := htb
  have hp0' : InR 19 t.1 := hp0.weaken (by omega)
  have r0 := frexpQ_range _ (by omega) _ hp0'
  have r1 := frexpQ_range _ (by omega) _ l1
  have r2 := frexpQ_range _ (by omega) _ l2
  have r3 := frexpQ_range _ (by omega) _ l3
  have k0 := frexpQ_exact t.1
  have k1 := frexpQ_exact m.2.s.p1
  have k2 := frexpQ_exact m.2.s.p2
  have k3 := frexpQ_exact m.2.s.p3
  generalize frexpQ t.1 = x0 at r0 k0 ⊢
  generalize frexpQ m.2.s.p1 = x1 at r1 k1 ⊢
  generalize frexpQ m.2.s.p2 = x2 at r2 k2 ⊢
  generalize frexpQ m.2.s.p3 = x3 at r3 k3 ⊢
  have qlo : (1 : Rat) / 2 ^ 1022 ≤ 1 / 4 := by
    have := inv_pow_le 2 1022 (by omega); rw [quarter_eq] at this; exact this
  have p01 := prod_quarter r0 r1
  obtain ⟨da, had, ea⟩ := round_err rnd hrel _ (Rat.le_trans qlo p01.1) p01.2
  have q01 := round_quarter rnd hmono hfix p01
  have c1r := frexpQ_range _ (by omega) _ q01
  have c1k := frexpQ_exact (rnd (x0.1 * x1.1))
  generalize frexpQ (rnd (x0.1 * x1.1)) = y1 at c1r c1k ⊢
  have p12 := prod_quarter c1r r2
  obtain ⟨db, hdb, eb⟩ := round_err rnd hrel _ (Rat.le_trans qlo p12.1) p12.2
  have q12 := round_quarter rnd hmono hfix p12
  have c2r := frexpQ_range _ (by omega) _ q12
  have c2k := frexpQ_exact (rnd (y1.1 * x2.1))
  generalize frexpQ (rnd (y1.1 * x2.1)) = y2 at c2r c2k ⊢
  have p23 := prod_quarter c2r r3
  obtain ⟨dc, hdc, ec⟩ := round_err rnd hrel _ (Rat.le_trans qlo p23.1) p23.2
  refine ⟨ds2 ++ [da, db, dc], by simp [hl2], hD2.append ?_, ?_⟩
  · intro d hd
    simp only [List.mem_cons, List.mem_nil_iff, or_false] at hd
    rcases hd with rfl | rfl | rfl <;> assumption
  · rw [ea] at c1k
    rw [eb] at c2k
    rw [ec, prodOnePlus_append]
    simp only [Rat.zpow_add two_ne_zero', prodOnePlus]
    grind

/-! ## Witnesses: every theorem's hypotheses hold together. `rnd = id` is exact
arithmetic, which meets the three rounding hypotheses; it is not binary64. -/

private theorem id_monotone : Monotone id := fun _ _ h => h
private theorem id_fixes : FixesDoubles id := fun _ _ => rfl
private theorem id_relerr : RelErr id := by
  intro x _ _
  have h : qabs (id x - x) = 0 := by unfold qabs; split <;> simp only [id] <;> grind
  rw [h]
  have : 0 ≤ qabs x := by unfold qabs; split <;> grind
  have hp := two_pow_pos' 53
  have : 0 ≤ qabs x / 2 ^ 53 := by
    have := Rat.mul_le_mul_of_nonneg_right this (Rat.le_of_lt (Rat.inv_pos.mpr hp))
    grind
  exact this

private theorem split_bits.witness : ∃ (u : Nat), u < 2 ^ 64 := ⟨ONE, by decide⟩

private theorem split_exact.witness : ∃ (u : Nat), PosNormal u := ⟨ONE, by decide⟩

private theorem lane_range.witness :
    ∃ (rnd : Rat → Rat), ∃ (u : Nat → Nat), ∃ (n : Nat),
      Monotone rnd ∧ FixesDoubles rnd ∧ ∀ i, i < n → PosNormal (u i) :=
  ⟨id, fun _ => ONE, 128, id_monotone, id_fixes, fun _ _ => (by decide : PosNormal ONE)⟩

private theorem exponent_fits.witness :
    ∃ (_rnd : Rat → Rat), ∃ (_u : Nat → Nat), ∃ (n : Nat), n ≤ 2 ^ 31 - 1 :=
  ⟨id, fun _ => ONE, 2 ^ 31 - 1, by decide⟩

private theorem product_error.witness :
    ∃ (rnd : Rat → Rat), ∃ (u : Nat → Nat), ∃ (n : Nat),
      Monotone rnd ∧ FixesDoubles rnd ∧ RelErr rnd ∧ ∀ i, i < n → PosNormal (u i) :=
  ⟨id, fun _ => ONE, 128, id_monotone, id_fixes, id_relerr, fun _ _ => (by decide : PosNormal ONE)⟩

private theorem admitted_positive.witness :
    ∃ (fused : Bool), ∃ (rnd : Rat → Rat), ∃ (l_max : Rat), ∃ (lam : Rat), ∃ (ev : Dbl),
      Monotone rnd ∧ FixesDoubles rnd ∧ Representable lam ∧
      (∀ x, ev = .fin x → Representable x) ∧
      (∀ x, ev = .fin x → qabs (lam * x) < overflowBound → Representable (rnd (lam * x))) ∧
      validate_eigenvalue fused rnd l_max ev = true ∧ 0 < lam ∧ lam ≤ l_max := by
  have hΩ := one_le_overflow
  have h0 : qabs ((1 : Rat) * 0) < overflowBound := by
    rw [qabs_nonneg_eq (by grind)]; grind
  have h1 : qabs (id ((1 : Rat) * 0) + 1) < overflowBound := by
    rw [qabs_nonneg_eq (by simp; grind)]; simp; grind
  refine ⟨false, id, 1, 1, .fin 0, id_monotone, id_fixes, rep_one, ?_, ?_, ?_, by grind, by grind⟩
  · intro x hx; cases hx; exact rep_zero
  · intro x hx _; cases hx; simpa using rep_zero
  · simp only [validate_eigenvalue, Dbl.isfinite, Dbl.val, mulAddOne, roundD, addOne, h0, h1,
      ite_true, Bool.false_eq_true, ite_false]
    simp only [Dbl.le0, id, Bool.not_true, Bool.false_or, decide_eq_true_eq]
    grind

end LogdetProduct
