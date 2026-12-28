import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Data.Real.StarOrdered
import Mathlib.Analysis.Calculus.FDeriv.Prod
import Mathlib.Analysis.Calculus.FDeriv.Comp

/-!
The derivative of a converged solution, issue 230 (M3).  A solver is not in these
statements, only what its result satisfies: that the result is such a solution, that it
has a derivative there and that the equation can be solved are assumptions.
-/

namespace MriVerification.Sensitivities

open Matrix

set_option linter.unusedSectionVars false

variable {ι o p : Type*} [Fintype ι] [Fintype o] [Fintype p]

/-! ### The equations -/

/-- `G (x z, z) = 0` for all inputs near `z`, a normal equation or the gradient of a cost:
the derivative of the solution solves one linear system, `A x' + B = 0`. -/
theorem tangent_equation (G : (o → ℝ) × (ι → ℝ) → p → ℝ) (x : (ι → ℝ) → o → ℝ) (z : ι → ℝ)
    (A : (o → ℝ) →L[ℝ] p → ℝ) (B : (ι → ℝ) →L[ℝ] p → ℝ) (x' : (ι → ℝ) →L[ℝ] o → ℝ)
    (hG : HasFDerivAt G (A.coprod B) (x z, z)) (hx : HasFDerivAt x x' z)
    (zero : ∀ᶠ y in nhds z, G (x y, y) = 0) : A.comp x' + B = 0 := by
  have d : HasFDerivAt (fun y => G (x y, y)) ((A.coprod B).comp
      (x'.prod (ContinuousLinearMap.id ℝ (ι → ℝ)))) z :=
    HasFDerivAt.comp z hG (hx.prodMk (hasFDerivAt_id z))
  have c : HasFDerivAt (fun y => G (x y, y)) (0 : (ι → ℝ) →L[ℝ] p → ℝ) z :=
    (hasFDerivAt_const (0 : p → ℝ) z).congr_of_eventuallyEq zero
  have e := d.unique c
  ext v i
  have := congrFun (congrArg (fun l : (ι → ℝ) →L[ℝ] p → ℝ => l v) e) i
  simpa using this

/-- `x = P (x, z)`, a proximal step that changes nothing any more: `x' = Pₓ x' + P_z`. -/
theorem fixed_point_equation (P : (o → ℝ) × (ι → ℝ) → o → ℝ) (x : (ι → ℝ) → o → ℝ)
    (z : ι → ℝ) (Px : (o → ℝ) →L[ℝ] o → ℝ) (Pz : (ι → ℝ) →L[ℝ] o → ℝ)
    (x' : (ι → ℝ) →L[ℝ] o → ℝ) (hP : HasFDerivAt P (Px.coprod Pz) (x z, z))
    (hx : HasFDerivAt x x' z) (fixed : ∀ᶠ y in nhds z, P (x y, y) = x y) :
    x' = Px.comp x' + Pz := by
  have d : HasFDerivAt (fun y => P (x y, y)) ((Px.coprod Pz).comp
      (x'.prod (ContinuousLinearMap.id ℝ (ι → ℝ)))) z :=
    HasFDerivAt.comp z hP (hx.prodMk (hasFDerivAt_id z))
  have e := (hx.congr_of_eventuallyEq fixed).unique d
  ext v i
  have := congrFun (congrArg (fun l : (ι → ℝ) →L[ℝ] o → ℝ => l v) e) i
  simpa using this

section Solve

variable [DecidableEq o]

/-- Forward: one solve for every direction of the input. -/
theorem tangent_solve (A W : Matrix o o ℝ) (B X : Matrix o ι ℝ) (h : A * X + B = 0)
    (inv : W * A = 1) : X = -(W * B) := by
  have : W * (A * X + B) = 0 := by rw [h, Matrix.mul_zero]
  rw [Matrix.mul_add, ← Matrix.mul_assoc, inv, Matrix.one_mul] at this
  exact eq_neg_of_add_eq_zero_left this

/-- Backward: one solve with the transpose, and then the input's part. -/
theorem adjoint_solve (A : Matrix o o ℝ) (B X : Matrix o ι ℝ) (h : A * X + B = 0)
    (w l : o → ℝ) (hl : Aᵀ.mulVec l = w) : Xᵀ.mulVec w = -(Bᵀ.mulVec l) := by
  have e : A * X = -B := eq_neg_of_add_eq_zero_left h
  rw [← hl, Matrix.mulVec_mulVec, ← Matrix.transpose_mul, e, Matrix.transpose_neg,
    Matrix.neg_mulVec]

end Solve

/-- `Solution` of `_autograd.py`: with a symmetric matrix the backward solve is the forward
one. -/
theorem symmetric_solve (K : Matrix o o ℝ) (sym : Kᵀ = K) (w l : o → ℝ)
    (h : K.mulVec l = w) : Kᵀ.mulVec l = w := by rw [sym, h]

/-! ### Solves that stop -/

/-- How far a solution is off, from its residual, where the matrix is known to be at least
`m`: `m |e| ≤ |A e|`, squared. -/
theorem residual_bound (A : Matrix o o ℝ) (m : ℝ) (hm : 0 < m)
    (least : ∀ v : o → ℝ, m * (v ⬝ᵥ v) ≤ v ⬝ᵥ A.mulVec v) (b v x : o → ℝ)
    (hx : A.mulVec x = b) :
    m ^ 2 * ((v - x) ⬝ᵥ (v - x)) ≤ (A.mulVec v - b) ⬝ᵥ (A.mulVec v - b) := by
  have r : A.mulVec v - b = A.mulVec (v - x) := by rw [Matrix.mulVec_sub, hx]
  rw [r]
  set e := v - x
  have cs : (e ⬝ᵥ A.mulVec e) ^ 2 ≤ (e ⬝ᵥ e) * (A.mulVec e ⬝ᵥ A.mulVec e) := by
    simpa [dotProduct, sq] using
      Finset.sum_mul_sq_le_sq_mul_sq Finset.univ e (A.mulVec e)
  have p : 0 ≤ e ⬝ᵥ e := by
    simpa [dotProduct] using Finset.sum_nonneg fun i _ => mul_self_nonneg (e i)
  have q : 0 ≤ A.mulVec e ⬝ᵥ A.mulVec e := by
    simpa [dotProduct] using Finset.sum_nonneg fun i _ => mul_self_nonneg (A.mulVec e i)
  have l := least e
  rcases p.eq_or_lt with z | z
  · rw [← z, mul_zero]; exact q
  · have s : (m * (e ⬝ᵥ e)) ^ 2 ≤ (e ⬝ᵥ A.mulVec e) ^ 2 :=
      pow_le_pow_left₀ (mul_nonneg hm.le p) l 2
    have t : (e ⬝ᵥ e) * (m ^ 2 * (e ⬝ᵥ e)) ≤
        (e ⬝ᵥ e) * (A.mulVec e ⬝ᵥ A.mulVec e) := by
      calc (e ⬝ᵥ e) * (m ^ 2 * (e ⬝ᵥ e)) = (m * (e ⬝ᵥ e)) ^ 2 := by ring
        _ ≤ _ := s.trans cs
    exact le_of_mul_le_mul_left t z

/-- Gauss-Newton leaves the curvature `R` of the residual out.  Its sensitivity `v` is the
exact one but for a solve with `R v`: nothing where the model fits the data. -/
theorem without_curvature (N R : Matrix o o ℝ) (b v x : o → ℝ) (hv : N.mulVec v = b)
    (hx : (N + R).mulVec x = b) : (N + R).mulVec (v - x) = R.mulVec v := by
  rw [Matrix.mulVec_sub, hx, Matrix.add_mulVec, hv, add_sub_cancel_left]

/-! ### A regularized least squares fit -/

/-- The covariance of `(Aᵀ W A + Q)⁻¹ Aᵀ W y` for data whose inverse covariance is `W`.  It
is not the inverse `H` of the Hessian, but `H - H Q H`: the two are the same without a
regularization, and that is no statement on the bias it brings. -/
theorem regularized_covariance [DecidableEq ι] [DecidableEq o] (A : Matrix ι o ℝ)
    (W C : Matrix ι ι ℝ) (Q H : Matrix o o ℝ) (hC : W * C = 1) (sW : Wᵀ = W) (sH : Hᵀ = H)
    (inv : H * (Aᵀ * W * A + Q) = 1) :
    (H * Aᵀ * W) * C * (H * Aᵀ * W)ᵀ = H - H * Q * H := by
  have e : H * (Aᵀ * W * A) = 1 - H * Q := by
    rw [Matrix.mul_add] at inv
    exact eq_sub_of_add_eq inv
  calc (H * Aᵀ * W) * C * (H * Aᵀ * W)ᵀ = H * Aᵀ * (W * C) * (W * A * H) := by
        simp only [Matrix.transpose_mul, sW, sH, Matrix.transpose_transpose,
          Matrix.mul_assoc]
    _ = H * (Aᵀ * W * A) * H := by
        rw [hC]; simp only [Matrix.mul_one, Matrix.mul_assoc]
    _ = H - H * Q * H := by rw [e, Matrix.sub_mul, Matrix.one_mul]

end MriVerification.Sensitivities

-- The assumptions are part of what is checked: a `sorry` would show here.
/-- info: 'MriVerification.Sensitivities.tangent_equation' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Sensitivities.tangent_equation

/-- info: 'MriVerification.Sensitivities.fixed_point_equation' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Sensitivities.fixed_point_equation

/-- info: 'MriVerification.Sensitivities.tangent_solve' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Sensitivities.tangent_solve

/-- info: 'MriVerification.Sensitivities.adjoint_solve' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Sensitivities.adjoint_solve

/-- info: 'MriVerification.Sensitivities.symmetric_solve' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Sensitivities.symmetric_solve

/-- info: 'MriVerification.Sensitivities.residual_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Sensitivities.residual_bound

/-- info: 'MriVerification.Sensitivities.without_curvature' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Sensitivities.without_curvature

/-- info: 'MriVerification.Sensitivities.regularized_covariance' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Sensitivities.regularized_covariance
