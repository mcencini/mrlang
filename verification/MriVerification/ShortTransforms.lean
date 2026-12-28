import Mathlib.Data.Complex.BigOperators
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Algebra.Star.BigOperators
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination

/-!
# Short transforms under regular undersampling

The rules `ShortTransforms` and `SlicesTogether` of NormalRules.cpp, and the tables
`mri.places` stands for. A transform has the entries `e (k r / n)`, where of
`e x = exp (-2πi x)` only two things are used: a sum goes into a product, and whole
turns are none (`Turn`). Places and samples are integers, so any centring is covered:
it changes the numbers `r`, `start` and `first`, and nothing else.

The scale of the transforms, `1 / sqrt n`, is left out: it is a number in front, and
`sqrt (p m) = sqrt p * sqrt m`. No statement is about rounding.
-/

open scoped BigOperators ComplexConjugate

set_option warningAsError true

namespace MriVerification.ShortTransforms

/-- What the proofs use of `x ↦ exp (-2πi x)`. -/
structure Turn (e : ℚ → ℂ) : Prop where
  add : ∀ x y, e (x + y) = e x * e y
  whole : ∀ n : ℤ, e n = 1

/-- The entries of a transform are such numbers. -/
theorem turn_exp : Turn fun x : ℚ => Complex.exp (-(2 * Real.pi * Complex.I * x)) where
  add x y := by
    rw [← Complex.exp_add]
    push_cast
    ring_nf
  whole n := by
    have := Complex.exp_int_mul_two_pi_mul_I (-n)
    rw [← this]
    push_cast
    ring_nf

variable {e : ℚ → ℂ} {ι : Type*} [Fintype ι]

/-- Every `p`-th line of a transform of `p m` points is a transform of `m` points of
the places that fall on each other: place `r i`, moved by `s i`, falls on `q i`.
Without a shift it is the fold of the lines (`"lines"`), and with the line a sample
starts at as `k₀` that of the other axis (`"other"`). With one it is slices that a
phase moves by whole places (`"both"` of `mri.bands`). -/
theorem fold_places (he : Turn e) {p m : ℕ} (hp : p ≠ 0) (hm : m ≠ 0) (k₀ j : ℤ)
    (r s : ι → ℤ) (q : ι → Fin m) (h : ∀ i, (m : ℤ) ∣ r i + s i - (q i : ℕ))
    (x : ι → ℂ) :
    ∑ i, e ((k₀ + p * j) * r i / (p * m)) * e (j * s i / m) * x i =
      ∑ a : Fin m, e (j * (a : ℕ) / m) *
        ∑ i with q i = a, e (k₀ * r i / (p * m)) * x i := by
  have hp' : (p : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr hp
  have hm' : (m : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr hm
  simp only [Finset.mul_sum, Finset.sum_filter]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_eq_single (q i) (fun b _ hb => by simp [hb.symm]) (by simp)]
  obtain ⟨c, hc⟩ := h i
  have hc' : (r i : ℚ) + s i = (q i : ℕ) + m * c := by
    have : (r i : ℤ) + s i = (q i : ℕ) + m * c := by linarith
    exact_mod_cast this
  have key : ((k₀ : ℚ) + p * j) * r i / (p * m) + j * s i / m =
      (j * (q i : ℕ) / m + k₀ * r i / (p * m)) + ((j * c : ℤ) : ℚ) := by
    have : ((k₀ : ℚ) + p * j) * r i / (p * m) + j * s i / m =
        k₀ * r i / (p * m) + j * (r i + s i) / m := by field_simp; ring
    rw [this, hc']
    push_cast
    field_simp
    ring
  simp only [if_true]
  rw [← he.add, key, he.add, he.whole, he.add]
  ring

/-- Lines shifted against each other by whole places (`"both"` of a lattice): a sample
is `start + step j + d i` along the other axis and `first + p j` along the lines. Both
axes fold at once, and between their two transforms stays the phase
`step j c₁ / (d m₁)`. That is one where `step` is zero; the rule takes this form for
`W F`, and for weights that vary along the other axis, only then. -/
theorem fold_both (he : Turn e) {d m₁ p m₂ : ℕ} (hd : d ≠ 0) (hm₁ : m₁ ≠ 0)
    (hp : p ≠ 0) (hm₂ : m₂ ≠ 0) (start step first i j : ℤ)
    (r₁ r₂ a b : ι → ℤ) (q₁ : ι → Fin m₁) (q₂ : ι → Fin m₂)
    (h₁ : ∀ l, r₁ l = (q₁ l : ℕ) + m₁ * a l) (hb : ∀ l, d * b l = step * a l * m₂)
    (h₂ : ∀ l, (m₂ : ℤ) ∣ r₂ l + b l - (q₂ l : ℕ)) (x : ι → ℂ) :
    ∑ l, e ((start + step * j + d * i) * r₁ l / (d * m₁)) *
        e ((first + p * j) * r₂ l / (p * m₂)) * x l =
      ∑ c₁ : Fin m₁, e (i * (c₁ : ℕ) / m₁) * (e (step * j * (c₁ : ℕ) / (d * m₁)) *
        ∑ c₂ : Fin m₂, e (j * (c₂ : ℕ) / m₂) *
          ∑ l with q₂ l = c₂, if q₁ l = c₁ then
            e (first * r₂ l / (p * m₂)) * (e (start * r₁ l / (d * m₁)) * x l)
            else 0) := by
  have hd' : (d : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr hd
  have hm' : (m₁ : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr hm₁
  have hn' : (m₂ : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr hm₂
  have inner (c₁ : Fin m₁) := fold_places he hp hm₂ first j r₂ b q₂ h₂
    fun l => if q₁ l = c₁ then e (start * r₁ l / (d * m₁)) * x l else 0
  simp only [mul_ite, mul_zero] at inner
  simp only [← inner]
  simp only [Finset.mul_sum, mul_ite, mul_zero]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [Finset.sum_ite_eq Finset.univ (q₁ l)]
  simp only [Finset.mem_univ, if_true]
  have hb' : (d : ℚ) * b l = step * a l * m₂ := by exact_mod_cast hb l
  have hb'' : (b l : ℚ) / m₂ = step * a l / d := by
    rw [div_eq_div_iff hn' hd']; linarith
  have h₁' : (r₁ l : ℚ) = (q₁ l : ℕ) + m₁ * a l := by exact_mod_cast h₁ l
  have key : ((start : ℚ) + step * j + d * i) * r₁ l / (d * m₁) =
      i * (q₁ l : ℕ) / m₁ + step * j * (q₁ l : ℕ) / (d * m₁) + j * b l / m₂ +
        start * r₁ l / (d * m₁) + ((i * a l : ℤ) : ℚ) := by
    rw [mul_div_assoc (j : ℚ), hb'']
    have : ((start : ℚ) + step * j + d * i) * r₁ l / (d * m₁) =
      start * r₁ l / (d * m₁) + (step * j + d * i) * r₁ l / (d * m₁) := by ring
    rw [this, h₁']
    push_cast
    field_simp
    ring
  rw [key, he.add, he.whole, he.add, he.add, he.add]
  ring

/-- In the normal operator that phase goes, with the transform `F` along the other
axis, where the weight of a line is the same for all its samples. -/
theorem phase_between_goes {κ Y : Type*} [AddCommGroup Y] [Module ℂ Y]
    (F : (κ → ℂ) →ₗ[ℂ] Y) (Fh : Y →ₗ[ℂ] κ → ℂ) (h : ∀ v, Fh (F v) = v)
    (d : κ → ℂ) (hd : ∀ c, conj (d c) * d c = 1) (w : ℝ) (v : κ → ℂ) (c : κ) :
    conj (d c) * Fh ((w : ℂ) • F fun a => d a * v a) c = w * v c := by
  rw [map_smul, h, Pi.smul_apply, smul_eq_mul]
  linear_combination (w * v c : ℂ) * hd c

/-- The adjoint of a fold is one read for every place, with the conjugate phase. -/
theorem fold_adjoint {m : ℕ} (q : ι → Fin m) (phase x : ι → ℂ) (y : Fin m → ℂ) :
    ∑ a, conj (y a) * ∑ i with q i = a, phase i * x i =
      ∑ i, conj (conj (phase i) * y (q i)) * x i := by
  simp only [Finset.mul_sum, Finset.sum_filter]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_eq_single (q i) (fun b _ hb => by simp [hb.symm]) (by simp)]
  simp only [if_true, map_mul, Complex.conj_conj]
  ring

/-- Weights that are not below zero go into the phases as their root (`weighted`). -/
theorem rooted {w : ℝ} (h : 0 ≤ w) (z : ℂ) :
    conj (Real.sqrt w : ℂ) * ((Real.sqrt w : ℂ) * z) = w * z := by
  rw [Complex.conj_ofReal, ← mul_assoc, ← Complex.ofReal_mul, Real.mul_self_sqrt h]

/-- Those below zero have no root, not even a complex one: the rule keeps them
beside the transform along the lines (`negative`). -/
theorem no_root_below_zero {w : ℝ} (h : w < 0) (s : ℂ) : conj s * s ≠ w := by
  intro hs
  have : (Complex.normSq s : ℂ) = w := by rw [← hs, Complex.normSq_eq_conj_mul_self]
  have := Complex.ofReal_injective this
  linarith [Complex.normSq_nonneg s]

end MriVerification.ShortTransforms

-- The assumptions are part of what is checked: a `sorry` would show here.
/-- info: 'MriVerification.ShortTransforms.turn_exp' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ShortTransforms.turn_exp

/-- info: 'MriVerification.ShortTransforms.fold_places' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ShortTransforms.fold_places

/-- info: 'MriVerification.ShortTransforms.fold_both' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ShortTransforms.fold_both

/-- info: 'MriVerification.ShortTransforms.phase_between_goes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ShortTransforms.phase_between_goes

/-- info: 'MriVerification.ShortTransforms.fold_adjoint' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ShortTransforms.fold_adjoint

/-- info: 'MriVerification.ShortTransforms.rooted' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ShortTransforms.rooted

/-- info: 'MriVerification.ShortTransforms.no_root_below_zero' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.ShortTransforms.no_root_below_zero
