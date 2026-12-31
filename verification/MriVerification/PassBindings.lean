import MriVerification.ViewBounds

/-!
Access certificates for the ordinary, out-of-place CPU passes of
runtime/common/compose.h. Use one address space and absolute byte addresses
so different bases into a common allocation cannot hide a write overlap.
The owner list must be obtained independently of the factor addresses.
-/
set_option warningAsError true

namespace MriVerification.PassBindings

open ViewBounds

structure Allocation where
  base : Nat
  bytes : Nat
  deriving DecidableEq, Repr

structure Binding where
  address : Nat
  width : Nat
  axes : List Axis
  deriving DecidableEq, Repr

def Binding.view (b : Binding) : View := ⟨0, b.address, b.width, b.axes⟩

def covers (a : Allocation) (b : Binding) : Bool :=
  decide (a.base ≤ b.address) && b.view.fits (a.base + a.bytes) (2^64)

def accepts (src : Allocation) (input : Binding) (owners : List Allocation) (reads : List Binding)
    (dst : Allocation) (out : Binding) : Bool :=
  covers src input && separate input.view out.view &&
    covers dst out && out.view.writable &&
    reads.all fun b => owners.any (fun a => covers a b) && separate b.view out.view

def Inside (a : Allocation) (p : Nat) : Prop :=
  a.base ≤ p ∧ p < a.base + a.bytes ∧ p < 2^64

theorem covered {a b i k p} (ok : covers a b)
    (r : Access b.view i k (0, p)) : Inside a p := by
  obtain ⟨lo, fit⟩ := Bool.and_eq_true_iff.mp ok
  exact ⟨Nat.le_trans (of_decide_eq_true lo) (interval r).2.1, in_bounds fit r⟩

theorem input_safe {src input owners reads dst out i k p}
    (ok : accepts src input owners reads dst out)
    (r : Access input.view i k (0, p)) :
    Inside src p ∧ ∀ j l, ¬ Access out.view j l (0, p) := by
  simp only [accepts, Bool.and_eq_true] at ok
  obtain ⟨⟨⟨⟨fit, sep⟩, _⟩, _⟩, _⟩ := ok
  exact ⟨covered fit r, fun _ _ z => disjoint sep r z rfl⟩

/-- Each weight read has a live allocation witness and cannot be clobbered by
any output store, even with repeated or broadcast factors. -/
theorem read_safe {src input owners reads dst out b i k p}
    (ok : accepts src input owners reads dst out) (member : b ∈ reads)
    (r : Access b.view i k (0, p)) :
    (∃ a ∈ owners, Inside a p) ∧ ∀ j l, ¬ Access out.view j l (0, p) := by
  simp only [accepts, Bool.and_eq_true, List.all_eq_true, List.any_eq_true] at ok
  obtain ⟨⟨a, ha, bound⟩, sep⟩ := ok.2 b member
  exact ⟨⟨a, ha, covered bound r⟩, fun _ _ z => disjoint sep r z rfl⟩

/-- A byte of the destination belongs to only one logical output lane. -/
theorem write_safe {src input owners reads dst out i j k l p}
    (ok : accepts src input owners reads dst out)
    (r : Access out.view i k (0, p)) (s : Access out.view j l (0, p)) :
    Inside dst p ∧ i = j ∧ k = l := by
  simp only [accepts, Bool.and_eq_true] at ok
  exact ⟨covered ok.1.1.2 r, unique_byte ok.1.2 r s⟩

-- A broadcast pair read, adjacent input/output slices, then three
-- rejected plans (missing owner, aliased output, overlapping stores).
private def test (owners : List Allocation) (out : Binding) : Bool :=
  accepts ⟨64, 32⟩ ⟨64, 8, [(2, 1)]⟩ owners [⟨128, 4, [(2, 0)]⟩] ⟨64, 32⟩ out

example : test [⟨128, 4⟩] ⟨80, 8, [(2, 1)]⟩ := by decide
example : ¬ test [] ⟨80, 8, [(2, 1)]⟩ := by decide
example : ¬ test [⟨128, 4⟩] ⟨72, 8, [(2, 1)]⟩ := by decide
example : ¬ test [⟨128, 4⟩] ⟨80, 8, [(2, 0)]⟩ := by decide

end MriVerification.PassBindings
