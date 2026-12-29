import MriVerification.ShortTransforms
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.GeomSum
import Mathlib.Data.Matrix.Kronecker
import Mathlib.Analysis.SpecialFunctions.Complex.Log

/-!
# Convolutions as products between transforms

The rules `NufftNormal` and `KernelsIntoMaps` of NormalRules.cpp. The normal operator
of samples off the grid depends on the distance of two places alone, and kernels in
k-space on that of two samples, so either is a product on the other side of a
transform. `e` is as in ShortTransforms.lean. Exact sums: how the function on the grid
is computed from the samples (a gridding, to a tolerance) is not part of this.
-/

open scoped BigOperators ComplexConjugate

set_option warningAsError true

namespace MriVerification.Convolutions

open MriVerification.ShortTransforms

variable {e : ℚ → ℂ}

/-- `exp (-2πi x)` is one for whole turns only. -/
theorem one_exp (x : ℚ) (h : Complex.exp (-(2 * Real.pi * Complex.I * x)) = 1) :
    ∃ n : ℤ, x = n := by
  obtain ⟨n, hn⟩ := Complex.exp_eq_one_iff.mp h
  refine ⟨-n, ?_⟩
  have hpi : (2 * Real.pi * Complex.I : ℂ) ≠ 0 := Complex.two_pi_I_ne_zero
  have : (x : ℂ) = ((-n : ℤ) : ℂ) := by
    apply mul_left_cancel₀ hpi
    push_cast
    linear_combination -hn
  exact_mod_cast this

/-- The transform over `P` points is unitary up to its scale. -/
theorem orthogonal (he : Turn e) (h1 : ∀ x, e x = 1 → ∃ n : ℤ, x = n) {P : ℕ}
    (hP : P ≠ 0) (a : ℤ) :
    ∑ q : Fin P, e ((q : ℕ) * a / P) = if (P : ℤ) ∣ a then (P : ℂ) else 0 := by
  have hP' : (P : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr hP
  have pow (q : ℕ) : e (q * a / P) = e (a / P) ^ q := by
    induction q with
    | zero => simpa using he.whole 0
    | succ q ih =>
      rw [pow_succ, ← ih, ← he.add]
      congr 1
      push_cast
      ring
  simp only [pow, Fin.sum_univ_eq_sum_range fun q => e (a / P) ^ q]
  split_ifs with h
  · obtain ⟨c, rfl⟩ := h
    have : (((P : ℤ) * c : ℤ) : ℚ) / P = (c : ℤ) := by
      push_cast
      field_simp
    rw [this, he.whole]
    simp
  · have hne : e (a / P) ≠ 1 := fun hx => h <| by
      obtain ⟨n, hn⟩ := h1 _ hx
      refine ⟨n, ?_⟩
      rw [div_eq_iff hP'] at hn
      have : a = n * (P : ℤ) := by exact_mod_cast hn
      rw [this, mul_comm]
    have hroot : e (a / P) ^ P = 1 := by
      rw [← pow]
      have : (P : ℚ) * a / P = (a : ℤ) := by field_simp
      rw [this, he.whole]
    rw [geom_sum_eq hne, hroot, sub_self, zero_div]

/-- A sum over distances `t`, transformed on a grid of `P` points, is `t` between two
places again, where the grid tells the distances in `D` apart: `d₀` in `D` is the only
one that is `a = r - r'` but for a multiple of `P`, and `t` is the same there. -/
theorem convolution_on_grid (he : Turn e) (h1 : ∀ x, e x = 1 → ∃ n : ℤ, x = n) {P : ℕ}
    (hP : P ≠ 0) (D : Finset ℤ) (t : ℤ → ℂ) (a d₀ : ℤ) (hd : d₀ ∈ D)
    (h : ∀ d ∈ D, (P : ℤ) ∣ d - a ↔ d = d₀) (ht : t d₀ = t a) :
    (1 / P : ℂ) * ∑ q : Fin P, e (-((q : ℕ) * a / P)) *
      ∑ d ∈ D, t d * e ((q : ℕ) * d / P) = t a := by
  have hP' : (P : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hP
  have each (d : ℤ) : ∑ q : Fin P, e (-((q : ℕ) * a / P)) * (t d * e ((q : ℕ) * d / P)) =
      t d * if (P : ℤ) ∣ d - a then (P : ℂ) else 0 := by
    rw [← orthogonal he h1 hP, Finset.mul_sum]
    refine Finset.sum_congr rfl fun q _ => ?_
    have : ((q : ℕ) : ℚ) * ((d - a : ℤ) : ℚ) / P =
        -((q : ℕ) * a / P) + (q : ℕ) * d / P := by push_cast; ring
    rw [this, he.add]
    ring
  simp only [Finset.mul_sum (s := D)]
  rw [Finset.sum_comm, Finset.sum_congr rfl fun d _ => each d,
    Finset.sum_eq_single d₀]
  · rw [if_pos ((h d₀ hd).mpr rfl), ht]
    field_simp
  · intro d hdD hne
    rw [if_neg fun hx => hne ((h d hdD).mp hx), mul_zero]
  · exact fun hx => absurd hd hx

/-- Zero-filling to `2 n - 1` points or more tells all distances in an image of `n`
apart. -/
theorem zero_filled (he : Turn e) (h1 : ∀ x, e x = 1 → ∃ n : ℤ, x = n) {n P : ℕ}
    (hn : 0 < n) (hP : 2 * n - 1 ≤ P) (t : ℤ → ℂ) (r r' : Fin n) :
    (1 / P : ℂ) * ∑ q : Fin P, e (-((q : ℕ) * (((r : ℕ) - (r' : ℕ) : ℤ) : ℚ) / P)) *
      ∑ d ∈ Finset.Ioo (-(n : ℤ)) n, t d * e ((q : ℕ) * d / P) =
        t ((r : ℕ) - (r' : ℕ)) := by
  have hr := r.isLt
  have hr' := r'.isLt
  refine convolution_on_grid he h1 (by omega) _ t _ ((r : ℕ) - (r' : ℕ))
    (by simp only [Finset.mem_Ioo]; omega) (fun d hd => ⟨fun h => ?_, fun h => ?_⟩) rfl
  · rw [Finset.mem_Ioo] at hd
    have := Int.eq_zero_of_abs_lt_dvd h (by rw [abs_lt]; omega)
    omega
  · simp [h]

/-- Where every sample is on the image's own grid, what is between two places has the
period `n`, and nothing is filled. -/
theorem on_the_grid (he : Turn e) (h1 : ∀ x, e x = 1 → ∃ n : ℤ, x = n) {n : ℕ}
    (hn : 0 < n) (t : ℤ → ℂ) (period : ∀ d c, t (d + n * c) = t d) (a : ℤ) :
    (1 / n : ℂ) * ∑ q : Fin n, e (-((q : ℕ) * a / n)) *
      ∑ d ∈ Finset.Ico (0 : ℤ) n, t d * e ((q : ℕ) * d / n) = t a := by
  have hn' : (0 : ℤ) < n := by exact_mod_cast hn
  refine convolution_on_grid he h1 hn.ne' _ t a (a % n)
    (Finset.mem_Ico.mpr ⟨Int.emod_nonneg _ hn'.ne', Int.emod_lt_of_pos _ hn'⟩)
    (fun d hd => ?_) ?_
  · rw [Finset.mem_Ico] at hd
    rw [← Int.emod_emod_of_dvd a dvd_rfl, ← Int.emod_eq_emod_iff_emod_sub_eq_zero.trans
      Int.dvd_iff_emod_eq_zero.symm, Int.emod_emod, Int.emod_eq_of_lt hd.1 hd.2]
  · have := period (a % n) (a / n)
    rw [Int.emod_add_ediv] at this
    exact this.symm

/-- The grid of twice the size by its even and its odd frequencies (`mri.units`). -/
theorem by_parity {n : ℕ} (f : ℕ → ℂ) :
    ∑ q ∈ Finset.range (2 * n), f q =
      ∑ u ∈ Finset.range 2, ∑ q ∈ Finset.range n, f (2 * q + u) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Nat.mul_succ, Finset.sum_range_succ, Finset.sum_range_succ, ih]
    simp only [Finset.sum_range_succ _ n, Finset.sum_range_succ, Finset.sum_range_zero,
      add_zero, zero_add]
    ring

/-- Those of one parity are the frequencies of the image's own grid under a linear
phase, half a frequency for the odd ones (`mri.phase`). -/
theorem half_a_frequency (he : Turn e) {n : ℕ} (hn : n ≠ 0) (q u r : ℤ) :
    e ((2 * q + u) * r / (2 * n)) = e (q * r / n) * e (u * r / (2 * n)) := by
  have : (n : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr hn
  rw [← he.add]
  congr 1
  field_simp
  ring

/-- `KernelsIntoMaps`: kernels that run over the edges (`wrap`), then the adjoint
transform, whose entries are a character `χ` of the grid's places, then the maps. It
is one sum over the coils of the transformed samples, with maps that took the
kernels in. The grid may have any number of axes. -/
theorem kernels_into_maps {G κ : Type*} [Fintype G] [AddCommGroup G] [Fintype κ]
    (χ : G → ℂ) (add : ∀ a b, χ (a + b) = χ a * χ b) (O : Finset G)
    (W : G → κ → κ → ℂ) (C : κ → ℂ) (k : κ → G → ℂ) :
    ∑ c, conj (C c) * ∑ g, χ g * ∑ o ∈ O, ∑ d, W o c d * k d (g + o) =
      ∑ d, (∑ c, conj (C c) * ∑ o ∈ O, W o c d * χ (-o)) * ∑ g, χ g * k d g := by
  have shift (o : G) (d : κ) :
      ∑ g, χ g * k d (g + o) = χ (-o) * ∑ g, χ g * k d g := by
    rw [← Equiv.sum_comp (Equiv.addRight o) fun g => χ g * k d g, Finset.mul_sum]
    refine Finset.sum_congr rfl fun g _ => ?_
    have : χ (-o) * χ (g + o) = χ g := by rw [← add]; congr 1; abel
    simp only [Equiv.coe_addRight]
    rw [← mul_assoc, this]
  have inner (c : κ) : ∑ g, χ g * ∑ o ∈ O, ∑ d, W o c d * k d (g + o) =
      ∑ d, (∑ o ∈ O, W o c d * χ (-o)) * ∑ g, χ g * k d g := by
    simp only [Finset.mul_sum (s := O), Finset.sum_mul (s := O)]
    rw [Finset.sum_comm, Finset.sum_comm (s := (Finset.univ : Finset κ))]
    refine Finset.sum_congr rfl fun o _ => ?_
    simp only [Finset.mul_sum (s := (Finset.univ : Finset κ))]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun d _ => ?_
    rw [mul_assoc, ← shift, Finset.mul_sum]
    exact Finset.sum_congr rfl fun g _ => by ring
  simp only [inner, Finset.mul_sum (s := (Finset.univ : Finset κ)),
    Finset.sum_mul (s := (Finset.univ : Finset κ))]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun d _ => Finset.sum_congr rfl fun c _ => by ring

/-- The lattice between kernels and transform changes nothing where the kernels go
from samples of it to samples of it, as those of slices taken apart do. -/
theorem lattice_changes_nothing {G : Type*} [Add G] (M : G → Prop) [DecidablePred M]
    (O : Finset G) (h : ∀ g, ∀ o ∈ O, M (g + o) ↔ M g) (W k : G → ℂ)
    (hk : ∀ g, ¬ M g → k g = 0) (g : G) :
    (if M g then 1 else 0) * ∑ o ∈ O, W o * k (g + o) = ∑ o ∈ O, W o * k (g + o) := by
  split_ifs with hg
  · rw [one_mul]
  · rw [zero_mul]
    refine (Finset.sum_eq_zero fun o ho => ?_).symm
    rw [hk _ fun hx => hg ((h g o ho).mp hx), mul_zero]

/-! ## Steps along the readout

`ReadoutConvolution`, `ConvolveFolded` and `OneConvolution`. An image has places along the
readout, `ρ`, and all other axes, `γ`, of which those that nothing here touches are part.
What acts along one of the two is a matrix there beside the identity on the other. -/

section Readout

open Matrix Kronecker

variable {γ γ' ρ : Type*} [Fintype γ] [Fintype γ'] [Fintype ρ]
variable [DecidableEq γ] [DecidableEq γ'] [DecidableEq ρ]

/-- What is alike along the readout, and leaves each place of it where it is. -/
abbrev beside (W : Matrix γ γ' ℂ) : Matrix (γ × ρ) (γ' × ρ) ℂ := W ⊗ₖ (1 : Matrix ρ ρ ℂ)

/-- What acts along the readout alone. -/
abbrev along (R : Matrix ρ ρ ℂ) : Matrix (γ × ρ) (γ × ρ) ℂ := (1 : Matrix γ γ ℂ) ⊗ₖ R

omit [Fintype γ] [Fintype ρ] [DecidableEq γ] [DecidableEq ρ] in
theorem adjoint_of_both (A : Matrix γ γ ℂ) (B : Matrix ρ ρ ℂ) :
    (A ⊗ₖ B)ᴴ = Aᴴ ⊗ₖ Bᴴ := by
  ext ⟨a, b⟩ ⟨c, d⟩
  simp [conjTranspose_apply]

/-- `ReadoutConvolution`: with `F = A ⊗ B`, `Fᴴ V R W F = (Aᴴ V W A) (Bᴴ R B)`, on whichever
side of the step `R` the weights stand. -/
theorem readout_convolution (A V W : Matrix γ γ ℂ) (B R : Matrix ρ ρ ℂ) :
    (A ⊗ₖ B)ᴴ * (beside V * along R * beside W) * (A ⊗ₖ B) =
      (beside A)ᴴ * (beside V * beside W) * beside A * along (Bᴴ * R * B) := by
  simp only [beside, along, adjoint_of_both, ← mul_kronecker_mul,
    conjTranspose_one, Matrix.one_mul, Matrix.mul_one]

/-- `ConvolveFolded`: a fold of other axes, onto fewer of them, changes places with it. -/
theorem fold_and_convolution (L : Matrix γ' γ ℂ) (C : Matrix ρ ρ ℂ) :
    beside L * along C = along C * beside L := by
  simp only [beside, along, ← mul_kronecker_mul, Matrix.one_mul, Matrix.mul_one]

/-- `OneConvolution`: transforms along other axes with weights between them, beside a
convolution, are the transform over all axes with both between. -/
theorem one_convolution (A W : Matrix γ γ ℂ) (B R : Matrix ρ ρ ℂ) :
    (beside A)ᴴ * beside W * beside A * along (Bᴴ * R * B) =
      (A ⊗ₖ B)ᴴ * (beside W * along R) * (A ⊗ₖ B) := by
  simp only [beside, along, adjoint_of_both, ← mul_kronecker_mul,
    conjTranspose_one, Matrix.one_mul, Matrix.mul_one]

/-- Weights that change along the readout may not go past the step: this is why the rules
ask for ones that are alike there. -/
theorem weights_that_change_stay :
    ∃ (w : Fin 2 → ℂ) (R : Matrix (Fin 2) (Fin 2) ℂ),
      diagonal w * R ≠ R * diagonal w := by
  refine ⟨![1, 0], !![0, 1; 0, 0], fun h => ?_⟩
  have := congrFun (congrFun h 0) 1
  simp [Matrix.mul_apply, diagonal] at this

/-- The step there and back to samples `k` off the grid, seen from the image, has one
number for each distance. `B` is the unitary transform of the readout, and what it does to
the step leaves the samples of the image itself. -/
theorem step_is_a_convolution {κ : Type*} [Fintype κ] (he : Turn e)
    (conj_e : ∀ x, conj (e x) = e (-x)) {n : ℕ} (B : Matrix (Fin n) (Fin n) ℂ)
    (unitary : Bᴴ * B = 1) (k : κ → ℚ) :
    let E : Matrix κ (Fin n) ℂ := fun s r => e (k s * (r : ℕ))
    ∀ r r', (Bᴴ * (B * (Eᴴ * E) * Bᴴ) * B) r r' =
      ∑ s, e (k s * (((r' : ℕ) : ℤ) - ((r : ℕ) : ℤ) : ℤ)) := by
  intro E r r'
  have : Bᴴ * (B * (Eᴴ * E) * Bᴴ) * B = Eᴴ * E := by
    calc _ = (Bᴴ * B) * (Eᴴ * E) * (Bᴴ * B) := by simp only [Matrix.mul_assoc]
      _ = _ := by rw [unitary, Matrix.one_mul, Matrix.mul_one]
  rw [this, Matrix.mul_apply]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [conjTranspose_apply, Complex.star_def, conj_e, ← he.add]
  congr 1
  push_cast
  ring

end Readout

end MriVerification.Convolutions

-- The assumptions are part of what is checked: a `sorry` would show here.
/-- info: 'MriVerification.Convolutions.one_exp' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Convolutions.one_exp

/-- info: 'MriVerification.Convolutions.orthogonal' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Convolutions.orthogonal

/-- info: 'MriVerification.Convolutions.convolution_on_grid' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Convolutions.convolution_on_grid

/-- info: 'MriVerification.Convolutions.zero_filled' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Convolutions.zero_filled

/-- info: 'MriVerification.Convolutions.on_the_grid' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Convolutions.on_the_grid

/-- info: 'MriVerification.Convolutions.by_parity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Convolutions.by_parity

/-- info: 'MriVerification.Convolutions.half_a_frequency' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Convolutions.half_a_frequency

/-- info: 'MriVerification.Convolutions.kernels_into_maps' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Convolutions.kernels_into_maps

/-- info: 'MriVerification.Convolutions.lattice_changes_nothing' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Convolutions.lattice_changes_nothing

/-- info: 'MriVerification.Convolutions.readout_convolution' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Convolutions.readout_convolution

/-- info: 'MriVerification.Convolutions.fold_and_convolution' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Convolutions.fold_and_convolution

/-- info: 'MriVerification.Convolutions.one_convolution' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Convolutions.one_convolution

/-- info: 'MriVerification.Convolutions.weights_that_change_stay' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Convolutions.weights_that_change_stay

/-- info: 'MriVerification.Convolutions.step_is_a_convolution' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Convolutions.step_is_a_convolution
