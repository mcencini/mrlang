import Std.Tactic

/-!
Physical slice offsets in _tape._Cells.filled, measured in elements
of the common dtype. Logical ownership across steps is separate
(SolverOverlay). Assume the tensor allocation of the specified size
succeeds and each lender has the same number of elements.
-/

set_option warningAsError true

namespace MriVerification.OverlayCapacity

/-- Each borrower starts at zero. Contiguous lenders occupy the prefix
of length count * n. The longest of all requests sets the block size. -/
def capacity (count n : Nat) (requests : List Nat) : Nat :=
  requests.foldr max (count * n)

theorem exact_size (count n limit : Nat) (requests : List Nat) :
    capacity count n requests ≤ limit ↔
      count * n ≤ limit ∧ ∀ size ∈ requests, size ≤ limit := by
  induction requests with
  | nil => simp [capacity]
  | cons a rest ih =>
    change max a (capacity count n rest) ≤ limit ↔ _
    rw [Nat.max_le, ih]
    simp only [List.mem_cons]
    constructor
    · rintro ⟨le, room, all⟩
      refine ⟨room, ?_⟩
      intro size member
      rcases member with h | h
      · exact h ▸ le
      · exact all size h
    · rintro ⟨room, all⟩
      exact ⟨all a (Or.inl rfl), room, fun i h => all i (Or.inr h)⟩

theorem borrower_bound (count n size : Nat) (requests : List Nat)
    (member : size ∈ requests) :
    size ≤ capacity count n requests :=
  ((exact_size count n _ requests).mp (Nat.le_refl _)).2 size member

theorem lender_slice (count n j : Nat) (requests : List Nat) (index : j < count) :
    j * n + n = (j + 1) * n ∧
    (j + 1) * n ≤ capacity count n requests := by
  have room := ((exact_size count n _ requests).mp (Nat.le_refl _)).1
  exact ⟨(Nat.succ_mul j n).symm, Nat.le_trans (Nat.mul_le_mul_right n index) room⟩

/-- Distinct lenders may be accessed simultaneously, including when
the borrower requires a larger allocation than the lender prefix. -/
theorem lender_separation (n i j a b : Nat) (before : i < j)
    (left : a < n) :
    i * n + a < j * n + b := by
  have h := Nat.mul_le_mul_right n before
  rw [Nat.succ_mul] at h
  omega

/-- Turning a valid element slice into byte offsets preserves the bound. -/
theorem byte_bound (start len block i width byte : Nat)
    (fits : start + len ≤ block) (entry : i < len) (part : byte < width) :
    (start + i) * width + byte < block * width := by
  have h := Nat.mul_le_mul_right width (show start + i + 1 ≤ block by omega)
  rw [Nat.succ_mul] at h
  omega

end MriVerification.OverlayCapacity

/-- info: 'MriVerification.OverlayCapacity.exact_size' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.OverlayCapacity.exact_size

/-- info: 'MriVerification.OverlayCapacity.borrower_bound' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.OverlayCapacity.borrower_bound

/-- info: 'MriVerification.OverlayCapacity.lender_slice' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.OverlayCapacity.lender_slice

/-- info: 'MriVerification.OverlayCapacity.lender_separation' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.OverlayCapacity.lender_separation

/-- info: 'MriVerification.OverlayCapacity.byte_bound' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.OverlayCapacity.byte_bound
