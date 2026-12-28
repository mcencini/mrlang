import Mathlib.Data.Complex.BigOperators
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Star.BigOperators
import Mathlib.LinearAlgebra.Matrix.PosDef

/-!
Shared finite indexed/local operator denotation (#287, #288, #173). A finite
type labels contributions, NOT distinct pairs of matrix indices. Therefore
several labels may map to the same pair; no distinctness premise is hidden.
This is exact complex semantics, not an instruction to assemble a matrix,
use a particular sparse representation, or change reduction order.
-/

open scoped BigOperators ComplexConjugate

namespace MriVerification.LocalEdges

open Matrix

variable {E I O : Type*} [Fintype E] [DecidableEq I] [DecidableEq O]

/-- Every label contributes its weight to the indicated row and column. -/
noncomputable def edgeMatrix (src : E → I) (dst : E → O) (w : E → ℂ) : Matrix O I ℂ :=
  fun i j => ∑ e, if dst e = i ∧ src e = j then w e else 0

/-- Transpose the incidence, conjugate the weights, and add every contribution.
In particular duplicate offsets/index pairs are not discarded. -/
theorem adjoint_edges (src : E → I) (dst : E → O) (w : E → ℂ) :
    (edgeMatrix src dst w)ᴴ = edgeMatrix dst src (fun e => conj (w e)) := by
  ext i j
  simp only [Matrix.conjTranspose_apply, edgeMatrix, Complex.star_def, map_sum]
  refine Finset.sum_congr rfl fun e _ => ?_
  by_cases hs : src e = i <;> by_cases ht : dst e = j <;> simp [hs, ht]

/-- Coefficients add under exact representation changes; this is not a
claim that floating-point sequences of additions commute. -/
theorem add_edges (src : E → I) (dst : E → O) (a b : E → ℂ) :
    edgeMatrix src dst (fun e => a e + b e) =
      edgeMatrix src dst a + edgeMatrix src dst b := by
  ext i j
  simp only [edgeMatrix, Matrix.add_apply]
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun e _ => ?_
  by_cases h : dst e = i ∧ src e = j <;> simp [h]

/-- A partition of contribution labels adds back to the full operator.
The two matrices may have overlapping input columns. -/
theorem partition_edges (src : E → I) (dst : E → O) (w : E → ℂ) (keep : E → Bool) :
    edgeMatrix src dst w =
      edgeMatrix src dst (fun e => if keep e then w e else 0) +
      edgeMatrix src dst (fun e => if keep e then 0 else w e) := by
  rw [← add_edges]
  apply congrArg (edgeMatrix src dst)
  funext e
  cases h : keep e <;> simp [h]

/-- For partitioned forward rows/edges, the adjoint adds the two parts
rather than overwriting contributions to their shared columns. -/
theorem partition_adjoint (src : E → I) (dst : E → O) (w : E → ℂ) (keep : E → Bool) :
    (edgeMatrix src dst w)ᴴ =
      (edgeMatrix src dst (fun e => if keep e then w e else 0))ᴴ +
      (edgeMatrix src dst (fun e => if keep e then 0 else w e))ᴴ := by
  rw [← Matrix.conjTranspose_add, ← partition_edges src dst w keep]

end MriVerification.LocalEdges

/-- info: 'MriVerification.LocalEdges.adjoint_edges' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.LocalEdges.adjoint_edges

/-- info: 'MriVerification.LocalEdges.add_edges' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.LocalEdges.add_edges

/-- info: 'MriVerification.LocalEdges.partition_edges' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.LocalEdges.partition_edges

/-- info: 'MriVerification.LocalEdges.partition_adjoint' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.LocalEdges.partition_adjoint
