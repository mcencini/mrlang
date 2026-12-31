/-!
Private scratch or a borrowed boundary image for ordinary dense passes.
Offsets and capacities count complex64 entries. Pass numbers are inclusive.
At a boundary shared by two lifetimes the kernel must support in-place use.
-/
set_option warningAsError true

namespace MriVerification.PassBorrow

inductive Home where
  | input | output
  deriving DecidableEq, Repr

structure Policy where
  lent : Option Nat
  lodged : Option Nat
  spends : Bool
  adds : Bool
  strip : Bool
  deriving Repr

/-- Output has priority. The input belongs to the caller unless explicitly
made available. Accumulation needs the output's previous contents. -/
def choose (p : Policy) : Option (Nat × Home) :=
  if p.strip then none
  else if !p.adds && p.lodged.isSome then p.lodged.map (·, .output)
  else if p.spends then p.lent.map (·, .input)
  else none

theorem permissions {p : Policy} {i h} (sel : choose p = some (i, h)) :
    p.strip = false ∧
    ((h = .input ∧ p.spends = true ∧ p.lent = some i) ∨
     (h = .output ∧ p.adds = false ∧ p.lodged = some i)) := by
  unfold choose at sel
  split at sel
  · contradiction
  · rename_i bare
    refine ⟨Bool.eq_false_iff.mpr bare, ?_⟩
    split at sel
    · rename_i used
      obtain ⟨j, hj, eq⟩ := Option.map_eq_some'.mp sel
      cases eq
      simp only [Bool.and_eq_true, Bool.not_eq_true'] at used
      exact .inr ⟨rfl, used.1, hj⟩
    · split at sel
      · rename_i spends
        obtain ⟨j, hj, eq⟩ := Option.map_eq_some'.mp sel
        cases eq
        exact .inl ⟨rfl, spends, hj⟩
      · contradiction

/-- End of the old value's lifetime and beginning of the new value's. -/
def ordered (finish start : Nat) (inPlace : Bool) : Bool :=
  decide (finish < start ∨ (finish = start ∧ inPlace = true))

theorem boundary {finish start inPlace} (ok : ordered finish start inPlace)
    {read write : Nat} (old : read ≤ finish) (new : start ≤ write) :
    read < write ∨ (read = write ∧ inPlace = true) := by
  unfold ordered at ok
  rcases of_decide_eq_true ok with lt | ⟨eq, supported⟩
  · exact .inl (by omega)
  · rcases Nat.lt_or_ge read write with lt | ge
    · exact .inl lt
    · exact .inr ⟨by omega, supported⟩

/-- Check each working array against its actual selected backing. Capacity
is the extent of the backing allocation including any prefix. -/
def fits (offset size capacity : Nat) : Bool :=
  decide (0 < size ∧ offset + size ≤ capacity ∧ capacity * 8 < 2^64)

theorem byte_bound {offset size capacity i byte : Nat}
    (ok : fits offset size capacity) (index : i < size) (lane : byte < 8) :
    offset * 8 ≤ (offset + i) * 8 + byte ∧
    (offset + i) * 8 + byte < capacity * 8 ∧ (offset + i) * 8 + byte < 2^64 := by
  simp only [fits, decide_eq_true_eq] at ok
  omega

-- Reject an unconsented loan, clobbering an accumulation, a short
-- workspace, a late reader and an unsupported in-place boundary.
example : choose ⟨some 0, none, false, false, false⟩ = none := by decide
example : choose ⟨none, some 1, true, true, false⟩ = none := by decide
example : choose ⟨some 0, some 0, true, false, true⟩ = none := by decide
example : ¬ fits 8 4 11 := by decide
example : ¬ ordered 2 1 true := by decide
example : ¬ ordered 1 1 false := by decide

end MriVerification.PassBorrow
