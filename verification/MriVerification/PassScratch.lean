import MriVerification.ViewBounds

/-!
Working arrays of an unstripped compose::Part. A worker receives 'work'
complex64 entries. Pass numbers are inclusive at both ends of a lifetime,
so an input read and an output store of the same pass cannot reuse a slot.
-/
set_option warningAsError true

namespace MriVerification.PassScratch

open ViewBounds

structure Slot where
  offset : Nat
  size : Nat
  first : Nat
  last : Nat
  deriving DecidableEq, Repr

def apart (a b : Slot) : Bool :=
  decide (a.last < b.first ∨ b.last < a.first ∨ a.offset + a.size ≤ b.offset ∨
    b.offset + b.size ≤ a.offset)

def valid (work : Nat) (slots : List Slot) : Bool :=
  slots.all (fun a => decide (a.first ≤ a.last ∧ 0 < a.size ∧ a.offset + a.size ≤ work)) &&
    decide (slots.Pairwise fun a b => apart a b = true)

/-- A byte of a worker's arena, relative to the beginning of the full
scratch allocation. Each slot contains complex64 entries. -/
def Touch (work worker pass : Nat) (a : Slot) (byte : Nat) : Prop :=
  a.first ≤ pass ∧ pass ≤ a.last ∧
  (worker * work + a.offset) * 8 ≤ byte ∧
  byte < (worker * work + a.offset + a.size) * 8

theorem arena {work slots worker pass a byte}
    (ok : valid work slots) (mem : a ∈ slots) (t : Touch work worker pass a byte) :
    worker * work * 8 ≤ byte ∧ byte < (worker + 1) * work * 8 := by
  simp only [valid, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at ok
  have bound := ok.1 a mem
  unfold Touch at t
  rw [Nat.succ_mul]
  omega

theorem bounded {work slots worker pass a byte workers capacity base}
    (ok : valid work slots) (mem : a ∈ slots) (t : Touch work worker pass a byte)
    (w : worker < workers) (fits : workers * work * 8 ≤ capacity)
    (machine : base + capacity ≤ 2^64) :
    byte < capacity ∧ base + byte < 2^64 := by
  have endAt := (arena ok mem t).2
  have le := Nat.mul_le_mul_right work (show worker + 1 ≤ workers from w)
  omega

/-- Workers may be processing different passes and different parts. -/
theorem workers_separate {work xs ys u v p q a b byte}
    (left : valid work xs) (right : valid work ys) (ma : a ∈ xs) (mb : b ∈ ys)
    (ta : Touch work u p a byte) (tb : Touch work v q b byte) : u = v := by
  have ra := arena left ma ta
  have rb := arena right mb tb
  rcases Nat.lt_trichotomy u v with h | h | h
  · have := Nat.mul_le_mul_right work (show u + 1 ≤ v from h)
    omega
  · exact h
  · have := Nat.mul_le_mul_right work (show v + 1 ≤ u from h)
    omega

/-- Distinct live arrays within one part cannot alias. A pass operating
in place deliberately refers to the same array on both sides. -/
theorem live_separate {work slots worker pass byte i j}
    (ok : valid work slots) (hi : i < slots.length) (hj : j < slots.length)
    (a : Touch work worker pass slots[i] byte)
    (b : Touch work worker pass slots[j] byte) : i = j := by
  have pairs := List.pairwise_iff_getElem.mp (of_decide_eq_true (Bool.and_eq_true_iff.mp ok).2)
  unfold Touch at a b
  rcases Nat.lt_trichotomy i j with h | h | h
  · have := pairs i j hi hj h
    simp only [apart, decide_eq_true_eq] at this
    omega
  · exact h
  · have := pairs j i hj hi h
    simp only [apart, decide_eq_true_eq] at this
    omega

def fitsSide (a : Slot) (pass : Nat) (v : View) : Bool :=
  decide (a.first ≤ pass ∧ pass ≤ a.last) && v.fits (a.size * 8) (2^64)

/-- The window of a pass is a strided view relative to its working array.
A successful view check connects lowered side offsets to the slot. -/
theorem side {a : Slot} {v : View} {i k r pass}
    (ok : fitsSide a pass v) (access : Access v i k r) (work worker : Nat) :
    Touch work worker pass a ((worker * work + a.offset) * 8 + r.2) := by
  simp only [fitsSide, Bool.and_eq_true, decide_eq_true_eq] at ok
  have := (in_bounds ok.2 access).1
  unfold Touch
  omega

-- A slot can be reused one pass after its last read, never on that pass.
example : valid 12 [⟨0, 8, 0, 1⟩, ⟨8, 4, 1, 2⟩, ⟨0, 8, 2, 3⟩] := by decide
example : ¬ valid 12 [⟨0, 8, 0, 1⟩, ⟨7, 4, 1, 2⟩] := by decide
example : ¬ valid 11 [⟨8, 4, 1, 2⟩] := by decide
example : ¬ fitsSide ⟨0, 8, 0, 1⟩ 2 ⟨0, 0, 8, [(8, 1)]⟩ := by decide
example : ¬ fitsSide ⟨0, 8, 0, 1⟩ 1 ⟨0, 8, 8, [(8, 1)]⟩ := by decide

end MriVerification.PassScratch
