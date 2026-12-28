import Mathlib.Data.Complex.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Algebra.Star.BigOperators
import Mathlib.Data.Fintype.Basic

/-!
# Exact map contractions at a spatial transform boundary

Logical finite complex tensors, indexed by a voxel or frequency and then a
coefficient or output channel. Dimensions are explicit in the type. The
transform is arbitrary but must act identically and independently on each
channel. Its entries include all centering and normalization conventions.
A map entry is the *logical value* at a coordinate; arbitrary admissible
strided or broadcast views can be supplied by the caller.

These are denotations, not a model of IEEE arithmetic or generated loops.
-/

open scoped BigOperators

set_option warningAsError true

namespace MriVerification

abbrev Tensor (n c : ℕ) := Fin n → Fin c → ℂ

/-- A dense pointwise contraction, logical layout W[voxel, out, in]. -/
abbrev Maps (n o i : ℕ) := Fin n → Fin o → Fin i → ℂ

/-- One spatial transform, identical for all channels, including its scale. -/
abbrev SpatialTransform (n k : ℕ) := Fin k → Fin n → ℂ

variable {n k o i : ℕ}

/-- The logical map value produced into an intermediate channel image. -/
def mapApply (w : Maps n o i) (x : Tensor n i) : Tensor n o :=
  fun v a => ∑ b, w v a b * x v b

/-- Its conjugate-transpose reduction, summing over output channels. -/
def mapAdjoint (w : Maps n o i) (y : Tensor n o) : Tensor n i :=
  fun v b => ∑ a, star (w v a b) * y v a

def transform (t : SpatialTransform n k) (x : Tensor n o) : Tensor k o :=
  fun q a => ∑ v, t q v * x v a

def transformAdjoint (t : SpatialTransform n k) (y : Tensor k o) : Tensor n o :=
  fun v a => ∑ q, star (t q v) * y q a

def forward (w : Maps n o i) (t : SpatialTransform n k) (x : Tensor n i) :=
  transform t (mapApply w x)

def backward (w : Maps n o i) (t : SpatialTransform n k) (y : Tensor k o) :=
  mapAdjoint w (transformAdjoint t y)

/-- One equation for each output. No logical channel image is named. -/
def fusedForward (w : Maps n o i) (t : SpatialTransform n k) (x : Tensor n i) :
    Tensor k o :=
  fun q a => ∑ v, ∑ b, (t q v * w v a b) * x v b

/-- One conjugate-transpose equation for each input coefficient. -/
def fusedBackward (w : Maps n o i) (t : SpatialTransform n k) (y : Tensor k o) :
    Tensor n i :=
  fun v b => ∑ a, ∑ q, (star (w v a b) * star (t q v)) * y q a

theorem forward_fusion (w : Maps n o i) (t : SpatialTransform n k) (x : Tensor n i) :
    forward w t x = fusedForward w t x := by
  funext q a
  simp only [forward, transform, mapApply, fusedForward, Finset.mul_sum, mul_assoc]

theorem backward_fusion (w : Maps n o i) (t : SpatialTransform n k) (y : Tensor k o) :
    backward w t y = fusedBackward w t y := by
  funext v b
  simp only [backward, mapAdjoint, transformAdjoint, fusedBackward, Finset.mul_sum, mul_assoc]

/-- Inner product, conjugate-linear in its first argument. -/
def pair (x y : Tensor n i) : ℂ :=
  ∑ v, ∑ b, star (x v b) * y v b

/-- The transpose in the map reduction must also conjugate the maps. -/
theorem map_adjoint (w : Maps n o i) (x : Tensor n i) (y : Tensor n o) :
    pair (mapApply w x) y = pair x (mapAdjoint w y) := by
  unfold pair mapApply mapAdjoint
  simp only [star_sum, star_mul, Finset.sum_mul, Finset.mul_sum, mul_assoc]
  apply Finset.sum_congr rfl
  intro v _
  exact Finset.sum_comm

/-- The spatial transform's adjoint reverses its indices and conjugates. -/
theorem transform_adjoint (t : SpatialTransform n k) (x : Tensor n o) (y : Tensor k o) :
    pair (transform t x) y = pair x (transformAdjoint t y) := by
  unfold pair transform transformAdjoint
  simp only [star_sum, star_mul, Finset.sum_mul, Finset.mul_sum, mul_assoc]
  calc
    (∑ q : Fin k, ∑ a : Fin o, ∑ v : Fin n,
        star (x v a) * (star (t q v) * y q a))
        = ∑ q : Fin k, ∑ v : Fin n, ∑ a : Fin o,
          star (x v a) * (star (t q v) * y q a) := by
            apply Finset.sum_congr rfl
            intro q _
            exact Finset.sum_comm
    _ = ∑ v : Fin n, ∑ q : Fin k, ∑ a : Fin o,
          star (x v a) * (star (t q v) * y q a) := Finset.sum_comm
    _ = ∑ v : Fin n, ∑ a : Fin o, ∑ q : Fin k,
          star (x v a) * (star (t q v) * y q a) := by
            apply Finset.sum_congr rfl
            intro v _
            exact Finset.sum_comm

/-- The two fused denotations are adjoints, not merely matching two
independently specified expressions. -/
theorem fused_pairing (w : Maps n o i) (t : SpatialTransform n k)
    (x : Tensor n i) (y : Tensor k o) :
    pair (fusedForward w t x) y = pair x (fusedBackward w t y) := by
  rw [← forward_fusion, ← backward_fusion]
  unfold forward backward
  rw [transform_adjoint, map_adjoint]

end MriVerification
