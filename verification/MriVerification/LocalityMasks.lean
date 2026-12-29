import Mathlib.Data.Finset.Card
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset

/-!
Candidate for #173/#230/#289. The separating masks of uncertainty._apart
give a criterion for block locality in real coordinates. The criterion
uses ALL supported cotangent weights, not a random draw from each mask.
Distinct channels/quadratures may share a voxel label. No claim about
roundoff, RNG, the actual unranking algorithm, or structural dependence
away from the given operating point.
-/

open scoped BigOperators

set_option warningAsError true

namespace MriVerification.LocalityMasks

variable {V K I O : Type*} [DecidableEq K]

/-- Every ordered pair of distinct voxels is separated by some mask. -/
def Separates (code : V → Finset K) : Prop :=
  ∀ a b, a ≠ b → ∃ k, k ∈ code a ∧ k ∉ code b

/-- Distinct equal-cardinality codes are an antichain, hence separate
every ordered pair. This assumes distinctness and cardinality, rather
than claiming that native integer unranking establishes them. -/
theorem equal_card_separates (code : V → Finset K) (size : ℕ)
    (injective : Function.Injective code) (same : ∀ a, (code a).card = size) :
    Separates code := by
  classical
  intro a b different
  by_contra missing
  have subset : code a ⊆ code b := by
    intro k hk
    by_contra absent
    exact missing ⟨k, hk, absent⟩
  have cards : (code b).card ≤ (code a).card := by
    rw [same b, same a]
  exact different (injective (Finset.eq_of_subset_of_card_le subset cards))

/-- The real-coordinate Jacobian has no entries between distinct voxel
labels. Within a voxel it can be an arbitrary rectangular channel block. -/
def Local (src : I → V) (dst : O → V) (J : O → I → ℝ) : Prop :=
  ∀ o i, dst o ≠ src i → J o i = 0

/-- The transpose maps every cotangent supported on a mask to a vector
supported on the same mask. Quantification over weights is essential. -/
def ZeroOutside [Fintype O] (code : V → Finset K) (src : I → V)
    (dst : O → V) (J : O → I → ℝ) : Prop :=
  ∀ (k : K) (w : O → ℝ), (∀ o, k ∉ code (dst o) → w o = 0) →
    ∀ i, k ∉ code (src i) → (∑ o, J o i * w o) = 0

/-- Under separation, universal support preservation is equivalent to
block locality. One basis cotangent isolates any proposed off-block
entry. A single observed weighted sum per mask does not give the premise. -/
theorem local_iff_zero_outside [Fintype O] (code : V → Finset K)
    (src : I → V) (dst : O → V) (J : O → I → ℝ) (sep : Separates code) :
    Local src dst J ↔ ZeroOutside code src dst J := by
  classical
  constructor
  · intro local k w supported i outside
    apply Finset.sum_eq_zero
    intro o _
    by_cases inside : k ∈ code (dst o)
    · have different : dst o ≠ src i := by
        intro same
        exact outside (same ▸ inside)
      rw [local o i different, zero_mul]
    · rw [supported o inside, mul_zero]
  · intro zero o i different
    obtain ⟨k, inside, outside⟩ := sep (dst o) (src i) different
    let w : O → ℝ := fun q => if q = o then 1 else 0
    have supported : ∀ q, k ∉ code (dst q) → w q = 0 := by
      intro q absent
      have neq : q ≠ o := by
        intro same
        subst q
        exact absent inside
      simp [w, neq]
    have h := zero k w supported i outside
    simpa [w, mul_ite] using h

end MriVerification.LocalityMasks

-- Candidate expected axiom messages, UNCHECKED until actual pinned Lean CI.
-- Review any difference; never weaken these to admit a new axiom.
/-- info: 'MriVerification.LocalityMasks.equal_card_separates' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.LocalityMasks.equal_card_separates

/-- info: 'MriVerification.LocalityMasks.local_iff_zero_outside' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.LocalityMasks.local_iff_zero_outside
