import Mathlib.Data.Complex.Module
import Mathlib.Data.Complex.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Algebra.Star.BigOperators
import Mathlib.Data.Fintype.Basic

/-!
# The rules for products that hold for any operator

What NormalRules.cpp does to `mri.compose` and `mri.sum` without looking at
data. Spaces are arbitrary modules over ℂ. An operator is a map that is linear
over the *real* numbers, as `mri.real_part` and the Jacobian of a model with real
parameters are no more than that; where a rule needs more, the theorem says so,
and `complex_number_does_not_move` shows that the guard is needed.

An adjoint is used only through what the compiler is told (`isometry`,
`coisometry`, a unitary transform), as a hypothesis on two maps. Diagonal weights
on finite tensors are at the end. No statement is about rounding.
-/

open scoped BigOperators

set_option warningAsError true

namespace MriVerification.ProductRules

section Operators

variable {X Y Z W : Type*}
  [AddCommGroup X] [Module ℂ X] [AddCommGroup Y] [Module ℂ Y]
  [AddCommGroup Z] [Module ℂ Z] [AddCommGroup W] [Module ℂ W]

/-- `CancelInverses`: `L U^H U R = L R` for an isometry `U`. With the two roles
exchanged it is the rule for a coisometry. -/
theorem cancel_inverses (L : X →ₗ[ℝ] W) (R : Z →ₗ[ℝ] X) (U : X →ₗ[ℝ] Y)
    (Uh : Y →ₗ[ℝ] X) (h : ∀ x, Uh (U x) = x) (z : Z) :
    L (Uh (U (R z))) = L (R z) := by rw [h]

/-- `GatherNumbers`: a real number goes through any operator to the front. -/
theorem real_number_moves (A : X →ₗ[ℝ] Y) (r : ℝ) (x : X) : A (r • x) = r • A x :=
  A.map_smul r x

/-- A complex number does not: the real part does not commute with `i`. The
compiler leaves such a number where it is. -/
theorem complex_number_does_not_move :
    ∃ (A : ℂ →ₗ[ℝ] ℂ) (z x : ℂ), A (z * x) ≠ z * A x := by
  refine ⟨⟨⟨fun x => (x.re : ℂ), fun x y => by simp⟩, fun r x => by simp⟩,
    Complex.I, 1, ?_⟩
  simp [Complex.ext_iff]

/-- `ShareEnds`: `a L V R + b L W R = L (a V + b W) R` for real `a`, `b`. -/
theorem share_ends (L : Y →ₗ[ℝ] W) (R : Z →ₗ[ℝ] X) (V V' : X →ₗ[ℝ] Y) (a b : ℝ)
    (z : Z) : a • L (V (R z)) + b • L (V' (R z)) = L ((a • V + b • V') (R z)) := by
  simp

/-- `OpenSums`: complex numbers of a sum multiply those of the sum inside it. -/
theorem open_sums {ι : Type*} (s : Finset ι) (a : ℂ) (b : ι → ℂ) (y : ι → Y) :
    a • ∑ i ∈ s, b i • y i = ∑ i ∈ s, (a * b i) • y i := by
  simp only [Finset.smul_sum, smul_smul]

/-- `GatherTerms`: a term's own number in front joins the one it has in the sum,
and equal terms are one. Neither needs the operator to be complex linear. -/
theorem gather_terms (a b c : ℂ) (y : Y) : a • y + b • (c • y) = (a + b * c) • y := by
  rw [smul_smul, ← add_smul]

/-- `IntoUnits`: what is on both sides of a sum over units goes into every term,
the real part of a model included. -/
theorem into_units {ι : Type*} (s : Finset ι) (L : Y →ₗ[ℝ] W) (R : Z →ₗ[ℝ] X)
    (T : ι → X →ₗ[ℝ] Y) (z : Z) :
    L (∑ u ∈ s, T u (R z)) = ∑ u ∈ s, L (T u (R z)) := map_sum L _ s

/-- `AlikeAlongAxes`, also the transforms `VolumeIntoPlanes` leaves out: a
transform is `G` over the axes that are kept after `H` over the others. Weights
that do not vary along the axes of `H` commute with it, and `H` is unitary. -/
theorem alike_along_axes (G : X →ₗ[ℝ] Y) (Gh : Y →ₗ[ℝ] X) (H : X →ₗ[ℝ] X)
    (Hh : X →ₗ[ℝ] X) (K : Y →ₗ[ℝ] Y) (D : Y →ₗ[ℝ] Y)
    (unitary : ∀ x, Hh (H x) = x)
    (apart : ∀ x, G (H x) = K (G x)) (apartAdjoint : ∀ y, Gh (K y) = H (Gh y))
    (alike : ∀ y, D (K y) = K (D y)) (x : X) :
    Hh (Gh (D (G (H x)))) = Gh (D (G x)) := by
  rw [apart, alike, apartAdjoint, unitary]

end Operators

section Weights

variable {c n t : ℕ}

/-- `CoilEnergy`: `C^H C` for maps with an entry for every coil. -/
theorem coil_energy (w : Fin c → Fin n → ℂ) (x : Fin n → ℂ) (v : Fin n) :
    ∑ k, star (w k v) * (w k v * x v) = (∑ k, star (w k v) * w k v) * x v := by
  simp only [Finset.sum_mul, mul_assoc]

/-- Maps all coils share count once for every coil. Their energy summed over an
axis of size one does not, so the rule has to refuse them. -/
theorem shared_coil_energy (w : Fin n → ℂ) (x : Fin n → ℂ) (v : Fin n) :
    ∑ _k : Fin c, star (w v) * (w v * x v) = c * (star (w v) * w v * x v) := by
  simp [mul_assoc]

/-- `WeightsAround`: pointwise weights around others are one. -/
theorem weights_around (s d : Fin n → ℂ) (x : Fin n → ℂ) (v : Fin n) :
    star (s v) * (d v * (s v * x v)) = star (s v) * d v * s v * x v := by ring

/-- The product of weights and their conjugate around real ones is real, which is
why the compiler may keep it as such. -/
theorem weights_around_real (s d : ℂ) (h : star d = d) :
    star (star s * d * s) = star s * d * s := by
  simp only [star_mul, star_star, h]; ring

/-- `SideBySide`: weights all terms have in front, a mask, are applied to the sum
of the terms, behind the weights each has. -/
theorem mask_leaves_the_sum (m : Fin n → ℂ) (b : Fin t → Fin n → ℂ)
    (y : Fin t → Fin n → ℂ) (v : Fin n) :
    ∑ l, b l v * (m v * y l v) = m v * ∑ l, b l v * y l v := by
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun l _ => by ring

/-- `SumIntoSamples`: terms with weights `w` of their own behind a basis `b`, added up,
are one basis over terms and coefficients together.  `b` may be another one at every
sample; without a basis there is one coefficient, and `b` is one. -/
theorem terms_into_the_basis (w : Fin t → Fin n → ℂ) (b : Fin n → Fin k → ℂ)
    (x : Fin t → Fin k → Fin n → ℂ) (v : Fin n) :
    ∑ l, w l v * ∑ c, b v c * x l c v =
      ∑ i : Fin t × Fin k, w i.1 v * b v i.2 * x i.1 i.2 v := by
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun c _ => by ring

/-- `SubspaceGram` with a basis `b` of its own at every sample: the matrix of a sample
takes the basis there, and no other sample. -/
theorem gram_of_a_sample (b : Fin n → Fin t → Fin k → ℂ) (m : Fin n → Fin t → ℂ)
    (x : Fin k → Fin n → ℂ) (v : Fin n) (i : Fin k) :
    ∑ f, star (b v f i) * (star (m v f) * (m v f * ∑ j, b v f j * x j v)) =
      ∑ j, (∑ f, star (b v f i) * b v f j * (star (m v f) * m v f)) * x j v := by
  simp only [Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun f _ => by ring

end Weights

end MriVerification.ProductRules

-- The assumptions are part of what is checked: a `sorry` would show here.
/-- info: 'MriVerification.ProductRules.cancel_inverses' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProductRules.cancel_inverses

/-- info: 'MriVerification.ProductRules.real_number_moves' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProductRules.real_number_moves

/-- info: 'MriVerification.ProductRules.complex_number_does_not_move' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProductRules.complex_number_does_not_move

/-- info: 'MriVerification.ProductRules.share_ends' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProductRules.share_ends

/-- info: 'MriVerification.ProductRules.open_sums' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProductRules.open_sums

/-- info: 'MriVerification.ProductRules.gather_terms' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProductRules.gather_terms

/-- info: 'MriVerification.ProductRules.into_units' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProductRules.into_units

/-- info: 'MriVerification.ProductRules.alike_along_axes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProductRules.alike_along_axes

/-- info: 'MriVerification.ProductRules.coil_energy' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProductRules.coil_energy

/-- info: 'MriVerification.ProductRules.shared_coil_energy' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProductRules.shared_coil_energy

/-- info: 'MriVerification.ProductRules.weights_around' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProductRules.weights_around

/-- info: 'MriVerification.ProductRules.weights_around_real' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProductRules.weights_around_real

/-- info: 'MriVerification.ProductRules.mask_leaves_the_sum' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProductRules.mask_leaves_the_sum

/-- info: 'MriVerification.ProductRules.terms_into_the_basis' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProductRules.terms_into_the_basis

/-- info: 'MriVerification.ProductRules.gram_of_a_sample' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ProductRules.gram_of_a_sample
