import MriVerification.VectorAccess

/-! LLVM 18 interleaved masked loads and stores. Each of four complex
columns contributes two physical lanes. The vector trip count rounds up,
so the final packet can have inactive lanes on the last row. -/

set_option warningAsError true

namespace MriVerification.MaskedAccess

open ViewBounds ParallelAccess VectorAccess

/-- The mask limit and the scalar and vector exits are independent operands. -/
def matchesLoop (a : Layout) (limit : Nat) (l : Loop) :=
  a.agreesLoop l && decide (a.vectorEnd = (a.cols + 3) / 4 * 4 ∧
    a.tailStart = none ∧ limit = a.cols)

def Starts (a : Layout) (start : Nat) : Prop :=
  start % 4 = 0 ∧ start < a.vectorEnd

/-- A splat of the packet index is ORed with [0,1,2,3], then compared
unsigned. The mask shuffle duplicates each bit for real and imaginary. -/
def enabled (limit start physical : Nat) : Prop :=
  (start ||| (physical / 2)) < limit

theorem trip {a : Layout} {limit : Nat} {l : Loop} (ok : matchesLoop a limit l) :
    0 < a.vectorEnd ∧ a.vectorEnd % 4 = 0 ∧
    a.cols ≤ a.vectorEnd ∧ a.vectorEnd < a.cols + 4 ∧ a.vectorEnd < 2^63 ∧
    ∀ start, Starts a start → start < a.cols := by
  simp only [matchesLoop, Layout.agreesLoop, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨⟨_, lo, hi, _⟩, _⟩, stop, _⟩ := ok
  unfold Starts
  refine ⟨by omega, by omega, by omega, by omega, by omega, ?_⟩
  intros
  omega

/-- The disjoint flag is valid, including for masked-off lanes. -/
theorem disjoint {start i : Nat} (aligned : start % 4 = 0) (lane : i < 4) :
    start &&& i = 0 ∧ start ||| i = start + i := by
  have small : i < 2^2 := lane
  constructor
  · have h := Nat.and_lt_two_pow start small
    rw [← Nat.mod_eq_of_lt h, Nat.and_mod_two_pow]
    change start % 4 &&& i % 4 = 0
    rw [aligned, Nat.zero_and]
  · have h := Nat.two_pow_add_eq_or_of_lt small (start / 4)
    rw [show 2^2 * (start / 4) = start by omega] at h
    exact h.symm

/-- Exactly the in-row lanes are active. In particular a disabled lane
has no memory event under the LLVM masked intrinsic contract. -/
theorem active {a : Layout} {limit : Nat} {l : Loop} (ok : matchesLoop a limit l)
    {start physical : Nat} (packet : Starts a start) (lane : physical < 8) :
    enabled limit start physical ↔ start + physical / 2 < a.cols := by
  simp only [matchesLoop, Bool.and_eq_true, decide_eq_true_eq] at ok
  unfold enabled
  rw [(disjoint packet.1 (show physical / 2 < 4 by omega)).2, ok.2.2.2]

theorem coverage {a : Layout} {limit : Nat} {l : Loop} (ok : matchesLoop a limit l)
    {col component : Nat} (valid : col < a.cols) (part : component < 2) :
    ∃ start physical, Starts a start ∧ physical < 8 ∧ enabled limit start physical ∧
      start + physical / 2 = col ∧ physical % 2 = component ∧
      ∀ s j, Starts a s → j < 8 → s + j / 2 = col → j % 2 = component →
        s = start ∧ j = physical := by
  obtain ⟨_, _, bound, _⟩ := trip ok
  have packet : Starts a (col / 4 * 4) := ⟨by omega, by omega⟩
  have lane : col % 4 * 2 + component < 8 := by omega
  refine ⟨_, _, packet, lane, (active ok packet lane).2 (by omega), by omega, by omega, ?_⟩
  intro s j other _ _ _
  unfold Starts at other
  omega

/-- For a masked operation the mask bit is indexed by the physical
element width, four bytes for floats and two for compact weights. -/
theorem whole {a : Layout} {limit : Nat} {l : Loop} (ok : matchesLoop a limit l)
    (u : Buffer) {row start offset : Nat} (packet : Starts a start)
    (r : row < a.rows) (fits : offset < 4 * u.width)
    (onLane : enabled limit start (offset / (u.width / 2))) :
    ∃ s ∈ l.store :: l.loads, ∃ i < min 4 (a.cols - start), ∃ b,
      Access s.view (s.atIter (point row (start + i))) b
        (u.byte a row start offset) ∧
      (u.byte a row start offset).2 < s.capacity ∧
      (u.byte a row start offset).2 < 2^63 := by
  have lane : offset / (u.width / 2) < 8 := by
    cases u <;> simp only [Buffer.width] at * <;> omega
  have col := (active ok packet lane).1 onLane
  apply wholeWithin (Bool.and_eq_true_iff.mp ok).1 u _ r
  all_goals cases u <;> simp only [Buffer.width] at * <;> omega

/-- A conflict branches to an ordinary scalar loop beginning at zero. -/
theorem fallback {a : Layout} {limit : Nat} {l : Loop} (ok : matchesLoop a limit l)
    (u : Buffer) {row col offset : Nat} (r : row < a.rows) (c : col < a.cols)
    (fits : offset < u.width) :
    ∃ s ∈ l.store :: l.loads, ∃ i < 1, ∃ b,
      Access s.view (s.atIter (point row (col + i))) b
        (u.byte a row col offset) ∧
      (u.byte a row col offset).2 < s.capacity ∧
      (u.byte a row col offset).2 < 2^63 := by
  exact wholeWithin (Bool.and_eq_true_iff.mp ok).1 u (show col + 1 ≤ a.cols from c) r
    (by simpa only [Nat.one_mul] using fits)

end MriVerification.MaskedAccess
