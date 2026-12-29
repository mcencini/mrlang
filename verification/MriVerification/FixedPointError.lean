import Mathlib.Topology.MetricSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Conditional error estimates for the fixed-point equation in `Sensitivities.lean`
(#173, #230, #294). These apply to the primal map or to the linearized tangent
or adjoint iteration if the respective map has the stated contraction bound.
They are exact real inequalities, not a proof of the floating-point step, a
claim that all MRLang steps are contractive, or a new stopping rule.
-/

namespace MriVerification.FixedPointError

variable {E : Type*} [PseudoMetricSpace E]

/-- A residual is an absolute error certificate only with a suitable contraction
bound. No assumption of existence or uniqueness is hidden: the specified fixed
point and the bound on the map are explicit hypotheses. -/
theorem residual_bound (P : E → E) (q : ℝ) (x v : E)
    (fixed : P x = x) (contract : ∀ a b, dist (P a) (P b) ≤ q * dist a b) :
    (1 - q) * dist v x ≤ dist v (P v) := by
  have triangle := dist_triangle v (P v) x
  have shrink := contract v x
  rw [fixed] at shrink
  nlinarith

/-- If the contraction factor is below one, the certificate bounds the error
of the reported state. In particular a small residual alone, without knowing
the factor, need not imply a small state error. -/
theorem residual_error (P : E → E) (q : ℝ) (x v : E) (hq : q < 1)
    (fixed : P x = x) (contract : ∀ a b, dist (P a) (P b) ≤ q * dist a b) :
    dist v x ≤ dist v (P v) / (1 - q) := by
  apply (le_div_iff₀ (sub_pos.mpr hq)).2
  simpa only [mul_comm] using residual_bound P q x v fixed contract

/-- The state after an exact finite iteration has a geometric error bound.
This does not identify its parameter derivative with that of the converged
fixed point. For an adjoint iteration, choose the adjoint step as P. -/
theorem iteration_bound (P : E → E) (q : ℝ) (x : E) (u : ℕ → E)
    (hq : 0 ≤ q) (fixed : P x = x)
    (contract : ∀ a b, dist (P a) (P b) ≤ q * dist a b)
    (step : ∀ n, u (n + 1) = P (u n)) (n : ℕ) :
    dist (u n) x ≤ q ^ n * dist (u 0) x := by
  induction n with
  | zero => simp
  | succ n ih =>
    calc
      dist (u (n + 1)) x = dist (P (u n)) (P x) := by rw [step n, fixed]
      _ ≤ q * dist (u n) x := contract _ _
      _ ≤ q * (q ^ n * dist (u 0) x) := mul_le_mul_of_nonneg_left ih hq
      _ = q ^ (n + 1) * dist (u 0) x := by rw [pow_succ]; ring

/-- Bound the error of the just-produced state from the move of one exact step.
For q close to one the same stopping residual admits much larger error. -/
theorem after_step_error (P : E → E) (q : ℝ) (x v : E) (hq0 : 0 ≤ q)
    (hq1 : q < 1) (fixed : P x = x)
    (contract : ∀ a b, dist (P a) (P b) ≤ q * dist a b) :
    dist (P v) x ≤ q * (dist v (P v) / (1 - q)) := by
  calc
    dist (P v) x = dist (P v) (P x) := by rw [fixed]
    _ ≤ q * dist v x := contract _ _
    _ ≤ q * (dist v (P v) / (1 - q)) :=
      mul_le_mul_of_nonneg_left (residual_error P q x v hq1 fixed contract) hq0

end MriVerification.FixedPointError

/-- info: 'MriVerification.FixedPointError.residual_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.FixedPointError.residual_bound

/-- info: 'MriVerification.FixedPointError.residual_error' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.FixedPointError.residual_error

/-- info: 'MriVerification.FixedPointError.iteration_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.FixedPointError.iteration_bound

/-- info: 'MriVerification.FixedPointError.after_step_error' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.FixedPointError.after_step_error
