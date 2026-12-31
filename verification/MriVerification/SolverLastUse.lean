import Std.Tactic

/-!
Last-use invariant for #173, matching the first loop of
`runtime/common/list.h::Compiled::place`. An event contains exactly the array
IDs reported by both `Node::reads` and `Node::writes`, including duplicate
mentions. The abstract encoding reserves 0 for NONE and timestamps step j
as j+1. Retained inputs and outputs extend to the exclusive end sentinel.

The later ordinary-cell fits predicate uses *inclusive* lifetime spans.
The second part states exactly what its one allowed endpoint overlap implies.
It does not prove that operation kinds marked "inside" actually read before
overwriting, that a source is complete, or that special solve/room overlays,
asynchronous execution, allocation, or ownership are safe.
-/

set_option warningAsError true

namespace MriVerification.SolverLastUse

variable {V : Type u} [DecidableEq V]

/-- Overwrite the prior last-touch value on every matching chronological step. -/
def scan (v : V) : List (List V) → Nat → Nat → Nat
  | [], _, old => old
  | xs :: rest, i, old =>
      scan v rest (i + 1) (if v ∈ xs then i else old)

/-- Declarative maximum of all matching event times, zero for no event. -/
def maxTouch (v : V) : List (List V) → Nat → Nat
  | [], _ => 0
  | xs :: rest, i =>
      max (if v ∈ xs then i else 0) (maxTouch v rest (i + 1))

/-- The scan is not merely an upper bound: it finds the exact latest touch,
provided the preexisting value precedes the remaining chronological events. -/
theorem scan_is_max (v : V) (events : List (List V)) (i old : Nat)
    (h : old ≤ i) :
    scan v events i old = max old (maxTouch v events i) := by
  induction events generalizing i old with
  | nil => simp [scan, maxTouch]
  | cons xs rest ih =>
    by_cases hx : v ∈ xs
    · simp only [scan, maxTouch, if_pos hx]
      rw [ih (i + 1) i (by omega)]
      omega
    · simp only [scan, maxTouch, if_neg hx]
      rw [ih (i + 1) old (by omega)]
      omega

/-- A scan initialized before the first event never reaches the exclusive end. -/
theorem scan_lt_end (v : V) (events : List (List V)) (i old : Nat)
    (h : old < i) : scan v events i old < i + events.length := by
  induction events generalizing i old with
  | nil => simpa [scan] using h
  | cons xs rest ih =>
    have next : (if v ∈ xs then i else old) < i + 1 := by split <;> omega
    have hh := ih (i + 1) (if v ∈ xs then i else old) next
    simp only [scan, List.length_cons]
    omega

/-- An event at an offset within the chronological list mentions the array. -/
def touchesAt (v : V) : List (List V) → Nat → Prop
  | [], _ => False
  | xs :: _, 0 => v ∈ xs
  | _ :: rest, k + 1 => touchesAt v rest k

omit [DecidableEq V] in
theorem touch_lt_length (v : V) (events : List (List V)) (k : Nat)
    (h : touchesAt v events k) : k < events.length := by
  induction events generalizing k with
  | nil => simp [touchesAt] at h
  | cons xs rest ih =>
    cases k with
    | zero => simp
    | succ k =>
      have hr : touchesAt v rest k := h
      have hh := ih k hr
      simp only [List.length_cons]
      omega

/-- Every access is no later than its declarative last-touch value. -/
theorem touch_le_max (v : V) (events : List (List V)) (i k : Nat)
    (h : touchesAt v events k) :
    i + k ≤ maxTouch v events i := by
  induction events generalizing i k with
  | nil => simp [touchesAt] at h
  | cons xs rest ih =>
    cases k with
    | zero =>
      have hx : v ∈ xs := h
      simp only [maxTouch, if_pos hx, Nat.add_zero]
      exact Nat.le_max_left _ _
    | succ k =>
      have hr : touchesAt v rest k := h
      have hh := ih (i + 1) k hr
      simp only [maxTouch]
      omega

theorem no_touch_after_last (v : V) (events : List (List V)) (i k : Nat)
    (h : touchesAt v events k) :
    i + k ≤ scan v events i 0 := by
  rw [scan_is_max v events i 0 (Nat.zero_le i)]
  exact Nat.le_trans (touch_le_max v events i k h) (Nat.le_max_right _ _)

/-- Non-lent inputs and outputs are retained through the end sentinel. -/
def retire (eventLast endTime : Nat) (retained : Bool) : Nat :=
  if retained then endTime else eventLast

theorem no_touch_after_retire (v : V) (events : List (List V))
    (i k : Nat) (retained : Bool) (h : touchesAt v events k) :
    i + k ≤ retire (scan v events i 0) (i + events.length) retained := by
  cases retained
  · simpa [retire] using no_touch_after_last v events i k h
  · have hh := touch_lt_length v events k h
    simp [retire]; omega

/-- The encoded sentinel is reached exactly for retained arrays. The starting
timestamp is positive: this is the native scan begun at step 0, shifted by one. -/
theorem end_iff_retained (v : V) (events : List (List V))
    (i : Nat) (hi : 0 < i) (retained : Bool) :
    retire (scan v events i 0) (i + events.length) retained = i + events.length ↔
      retained = true := by
  have hh := scan_lt_end v events i 0 hi
  cases retained <;> simp [retire, Nat.ne_of_lt hh]

/-- Exact ordinary-cell fits predicate, with signed times because inputs may
start at native -1. The source span's start must strictly precede its end
for the endpoint exception; `inside` denotes the native op-kind predicate. -/
def ordinaryFits (oldFrom oldTo newFrom newTo : Int) (inside : Prop) : Prop :=
  oldTo < newFrom ∨ newTo < oldFrom ∨ (inside ∧ oldFrom < oldTo ∧ oldTo = newFrom)

/-- If both arrays are alive at a common time, their overlap is restricted to
the single explicitly authorized handoff endpoint. This is not a proof of
the operation's correctness under in-place access. -/
theorem overlap_is_handoff (oldFrom oldTo newFrom newTo t : Int) (inside : Prop)
    (fits : ordinaryFits oldFrom oldTo newFrom newTo inside)
    (oldLive : oldFrom ≤ t ∧ t ≤ oldTo) (newLive : newFrom ≤ t ∧ t ≤ newTo) :
    inside ∧ oldFrom < oldTo ∧ t = oldTo ∧ t = newFrom := by
  rcases fits with h | h | ⟨h, before, same⟩
  · omega
  · omega
  · exact ⟨h, before, by omega, by omega⟩

/-- Special spent-input fits: the source already lives from -1; a SUM can
read its final value at the same time the receiving span begins. -/
def spentInputFits (oldTo newFrom : Int) (isSum : Prop) : Prop :=
  oldTo < newFrom ∨ (oldTo = newFrom ∧ isSum)

theorem spent_overlap_is_sum (oldTo newFrom t : Int) (isSum : Prop)
    (fits : spentInputFits oldTo newFrom isSum)
    (oldLive : t ≤ oldTo) (newLive : newFrom ≤ t) :
    isSum ∧ t = oldTo ∧ t = newFrom := by
  rcases fits with h | ⟨same, h⟩
  · omega
  · exact ⟨h, by omega, by omega⟩

end MriVerification.SolverLastUse

-- Expected standard axioms from the Nat/Int arithmetic and extant list proofs.
-- The native access diagnostic also checks the guard messages on Lean 4.19.
/-- info: 'MriVerification.SolverLastUse.scan_is_max' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SolverLastUse.scan_is_max

/-- info: 'MriVerification.SolverLastUse.scan_lt_end' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SolverLastUse.scan_lt_end

/-- info: 'MriVerification.SolverLastUse.touch_lt_length' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SolverLastUse.touch_lt_length

/-- info: 'MriVerification.SolverLastUse.touch_le_max' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SolverLastUse.touch_le_max

/-- info: 'MriVerification.SolverLastUse.no_touch_after_last' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SolverLastUse.no_touch_after_last

/-- info: 'MriVerification.SolverLastUse.no_touch_after_retire' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SolverLastUse.no_touch_after_retire

/-- info: 'MriVerification.SolverLastUse.end_iff_retained' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SolverLastUse.end_iff_retained

/-- info: 'MriVerification.SolverLastUse.overlap_is_handoff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SolverLastUse.overlap_is_handoff

/-- info: 'MriVerification.SolverLastUse.spent_overlap_is_sum' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SolverLastUse.spent_overlap_is_sum
