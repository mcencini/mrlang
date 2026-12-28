import MriVerification.MapBoundary

/-!
# Logical map reads from nonnegative element strides

This small layout lemma is over natural numbers. The address bound is a
precondition: caller code must establish it using checked machine arithmetic
and the actual storage capacity. It says nothing about write aliasing, bytes,
pointer provenance, negative strides, device concurrency or lifetimes.
-/

set_option warningAsError true

namespace MriVerification

/-- A nonnegative affine read-only view over a finite allocation. Zero
strides represent a shared (broadcast) dimension. The conservative bound
also applies if a dimension is empty (there are then no logical reads). -/
structure MapLayout (n o i size : ℕ) where
  offset : ℕ
  voxelStride : ℕ
  outStride : ℕ
  inStride : ℕ
  fits : offset + (n - 1) * voxelStride + (o - 1) * outStride +
    (i - 1) * inStride < size

def MapLayout.address {n o i size : ℕ} (l : MapLayout n o i size)
    (v : Fin n) (a : Fin o) (b : Fin i) : Fin size :=
  ⟨l.offset + v.val * l.voxelStride + a.val * l.outStride + b.val * l.inStride, by
    have hv : v.val ≤ n - 1 := by omega
    have ha : a.val ≤ o - 1 := by omega
    have hb : b.val ≤ i - 1 := by omega
    have hvs := Nat.mul_le_mul_right l.voxelStride hv
    have has := Nat.mul_le_mul_right l.outStride ha
    have hbs := Nat.mul_le_mul_right l.inStride hb
    have hfit := l.fits
    omega⟩

/-- The same logical W[voxel, out, in] for any admitted layout; no
replication or contiguous copy is needed in the semantics. -/
def MapLayout.read {n o i size : ℕ} (l : MapLayout n o i size)
    (storage : Fin size → ℂ) : Maps n o i :=
  fun v a b => storage (l.address v a b)

theorem strided_fusion {n k o i size : ℕ} (l : MapLayout n o i size)
    (storage : Fin size → ℂ) (t : SpatialTransform n k)
    (x : Tensor n i) (y : Tensor k o) :
    (forward (l.read storage) t x = fusedForward (l.read storage) t x) ∧
    (backward (l.read storage) t y = fusedBackward (l.read storage) t y) ∧
    (pair (fusedForward (l.read storage) t x) y =
      pair x (fusedBackward (l.read storage) t y)) := by
  exact ⟨forward_fusion _ _ _, backward_fusion _ _ _, fused_pairing _ _ _ _⟩

end MriVerification
