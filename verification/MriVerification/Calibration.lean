import MriVerification.Sensitivities
import MriVerification.Uncertainty

/-!
A calibration inside the program, issue 230 (M4): coil maps `s z` found in the data `z`,
and a reconstruction `R (s z, z)` that reads both. As in `Uncertainty.lean` all is to first
order at one point, and that the functions have a derivative there is an assumption.
-/

namespace MriVerification.Calibration

open Matrix MriVerification.Uncertainty

set_option linter.unusedSectionVars false

variable {ι κ o p q : Type*} [Fintype ι] [Fintype κ] [Fintype o] [Fintype p] [Fintype q]
variable [DecidableEq ι] [DecidableEq κ] [DecidableEq o] [DecidableEq p]

/-- The matrix of a linear map. -/
noncomputable abbrev mat (f : (ι → ℝ) →L[ℝ] o → ℝ) : Matrix o ι ℝ :=
  LinearMap.toMatrix' (f : (ι → ℝ) →ₗ[ℝ] o → ℝ)

/-- One source that both read is one variable: its derivative is the sum over the ways
from it to the image, through the maps and past them. -/
theorem two_ways (R : (p → ℝ) × (ι → ℝ) → o → ℝ) (s : (ι → ℝ) → p → ℝ) (z : ι → ℝ)
    (Rs : (p → ℝ) →L[ℝ] o → ℝ) (Rz : (ι → ℝ) →L[ℝ] o → ℝ) (S : (ι → ℝ) →L[ℝ] p → ℝ)
    (hR : HasFDerivAt R (Rs.coprod Rz) (s z, z)) (hs : HasFDerivAt s S z) :
    jacobian (fun y => R (s y, y)) z = mat Rs * mat S + mat Rz := by
  have d : HasFDerivAt (fun y => R (s y, y)) (Rs.comp S + Rz) z := by
    have c : HasFDerivAt (fun y => R (s y, y)) ((Rs.coprod Rz).comp
        (S.prod (ContinuousLinearMap.id ℝ (ι → ℝ)))) z :=
      HasFDerivAt.comp z hR (hs.prodMk (hasFDerivAt_id z))
    refine c.congr_fderiv ?_
    ext v i
    simp
  rw [jacobian, d.fderiv]
  simp [mat, LinearMap.toMatrix'_comp]

/-- So its covariance has two terms that belong to both ways, which adding the
covariances of a calibration and of a reconstruction would leave out. -/
theorem same_data (R : (p → ℝ) × (ι → ℝ) → o → ℝ) (s : (ι → ℝ) → p → ℝ) (z : ι → ℝ)
    (Rs : (p → ℝ) →L[ℝ] o → ℝ) (Rz : (ι → ℝ) →L[ℝ] o → ℝ) (S : (ι → ℝ) →L[ℝ] p → ℝ)
    (hR : HasFDerivAt R (Rs.coprod Rz) (s z, z)) (hs : HasFDerivAt s S z)
    (C : Matrix ι ι ℝ) :
    firstOrder (fun y => R (s y, y)) z C =
      (mat Rs * mat S) * C * (mat Rs * mat S)ᵀ + mat Rz * C * (mat Rz)ᵀ +
        ((mat Rs * mat S) * C * (mat Rz)ᵀ + mat Rz * C * (mat Rs * mat S)ᵀ) := by
  rw [firstOrder, two_ways R s z Rs Rz S hR hs, join]

/-- A calibration scan of its own, whose noise has no covariance with the other's: here,
and only here, the two parts add up. -/
theorem own_scan (F : Matrix o p ℝ) (S : Matrix p κ ℝ) (G : Matrix o ι ℝ) (D : Matrix κ κ ℝ)
    (C : Matrix ι ι ℝ) :
    Matrix.fromCols (F * S) G * Matrix.fromBlocks D 0 0 C * (Matrix.fromCols (F * S) G)ᵀ =
      F * (S * D * Sᵀ) * Fᵀ + G * C * Gᵀ := by
  rw [independent_sources]
  simp only [Matrix.transpose_mul, Matrix.mul_assoc]

/-- An output that does not change with the maps, as a decay rate where all echoes have the
same ones, has the covariance that known maps would give. -/
theorem maps_cancel (Q : Matrix q o ℝ) (F : Matrix o p ℝ) (S : Matrix p ι ℝ)
    (G : Matrix o ι ℝ) (C : Matrix ι ι ℝ) (cancel : Q * F = 0) :
    (Q * (F * S + G)) * C * (Q * (F * S + G))ᵀ = (Q * G) * C * (Q * G)ᵀ := by
  rw [Matrix.mul_add, ← Matrix.mul_assoc, cancel, Matrix.zero_mul, zero_add]

/-! ### Outputs that jump -/

/-- An output made of a number `k` that is chosen, as the best atom of a dictionary: where
the choice stays the same nearby its derivative is zero, and to first order no covariance of
the data reaches it. -/
theorem a_choice {A : Type*} (k : (ι → ℝ) → A) (atom : A → o → ℝ) (x : ι → ℝ)
    (C : Matrix ι ι ℝ) (stays : ∀ᶠ y in nhds x, k y = k x) :
    firstOrder (fun y => atom (k y)) x C = 0 := by
  have d : HasFDerivAt (fun y => atom (k y)) (0 : (ι → ℝ) →L[ℝ] o → ℝ) x :=
    (hasFDerivAt_const (atom (k x)) x).congr_of_eventuallyEq
      (stays.mono fun y h => by simp only [h])
  rw [firstOrder, jacobian, d.fderiv]
  simp

/-- That zero is no statement on the noise of the output: this one takes two values with
data as near to each other as one likes, and has a zero derivative at both. So a program is
asked for replicas where its output moves with the noise and its derivative is zero. -/
theorem a_zero_is_not_certainty (e : ℝ) (he : 0 < e) :
    ∃ f : (Fin 1 → ℝ) → Fin 1 → ℝ, ∃ x y : Fin 1 → ℝ, |x 0 - y 0| ≤ e ∧ f x ≠ f y ∧
      ∀ C, firstOrder f x C = 0 ∧ firstOrder f y C = 0 := by
  let k : (Fin 1 → ℝ) → Prop := fun x => 0 < x 0
  let atom : Prop → Fin 1 → ℝ := fun c _ => by classical exact if c then 1 else 0
  have near : Continuous fun x : Fin 1 → ℝ => x 0 := continuous_apply 0
  refine ⟨fun x => atom (k x), fun _ => e / 2, fun _ => -(e / 2), ?_, ?_, fun C => ⟨?_, ?_⟩⟩
  · rw [sub_neg_eq_add, add_halves, abs_of_pos he]
  · intro h
    have := congrFun h 0
    have no : ¬ 0 < -(e / 2) := by linarith
    simp [atom, k, he, no] at this
  · refine a_choice k atom _ C ?_
    have here : (0 : ℝ) < e / 2 := by linarith
    filter_upwards [near.continuousAt.eventually (lt_mem_nhds here)] with y hy
    exact propext ⟨fun _ => here, fun _ => hy⟩
  · refine a_choice k atom _ C ?_
    have here : -(e / 2) < (0 : ℝ) := by linarith
    filter_upwards [near.continuousAt.eventually (gt_mem_nhds here)] with y hy
    exact propext ⟨fun h => absurd h (not_lt.mpr hy.le), fun h => absurd h (not_lt.mpr here.le)⟩

/-! ### Maps found by Gauss-Newton -/

/-- The derivative `V` of a Gauss-Newton step solves with `N`, the exact one `S` of the
converged maps with `N + K`, `K` the curvature times the misfit that remains. The image's
derivative is then off by this, through the maps alone. -/
theorem without_curvature (F : Matrix o p ℝ) (G : Matrix o ι ℝ) (N K W : Matrix p p ℝ)
    (B V S : Matrix p ι ℝ) (step : N * V = B) (exact_ : (N + K) * S = B)
    (inv : W * (N + K) = 1) : (F * V + G) - (F * S + G) = F * (W * (K * V)) := by
  have e : (N + K) * (V - S) = K * V := by
    rw [Matrix.mul_sub, exact_, Matrix.add_mul, step, add_sub_cancel_left]
  have d : V - S = W * (K * V) := by
    rw [← e, ← Matrix.mul_assoc, inv, Matrix.one_mul]
  rw [add_sub_add_right_eq_sub, ← Matrix.mul_sub, d]

/-- Nothing is left out where the maps explain the data, `K = 0`. -/
theorem exact_where_it_fits (F : Matrix o p ℝ) (G : Matrix o ι ℝ) (N W : Matrix p p ℝ)
    (B V S : Matrix p ι ℝ) (step : N * V = B) (exact_ : (N + 0) * S = B)
    (inv : W * (N + 0) = 1) : F * V + G = F * S + G := by
  have h := without_curvature F G N 0 W B V S step exact_ inv
  rw [Matrix.zero_mul, Matrix.mul_zero, Matrix.mul_zero] at h
  exact sub_eq_zero.mp h

end MriVerification.Calibration

-- The assumptions are part of what is checked: a `sorry` would show here.
/-- info: 'MriVerification.Calibration.two_ways' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Calibration.two_ways

/-- info: 'MriVerification.Calibration.same_data' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Calibration.same_data

/-- info: 'MriVerification.Calibration.own_scan' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Calibration.own_scan

/-- info: 'MriVerification.Calibration.maps_cancel' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Calibration.maps_cancel

/-- info: 'MriVerification.Calibration.a_choice' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Calibration.a_choice

/-- info: 'MriVerification.Calibration.a_zero_is_not_certainty' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Calibration.a_zero_is_not_certainty

/-- info: 'MriVerification.Calibration.without_curvature' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Calibration.without_curvature

/-- info: 'MriVerification.Calibration.exact_where_it_fits' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Calibration.exact_where_it_fits
