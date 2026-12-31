/-!
Real quadrature addresses and logical source partitions in the CPU
uncertainty estimator. This is a layout result under valid shape, stride,
allocation and source count premises. It makes no claim of independence
for finite pseudorandom numbers.
-/
set_option warningAsError true

namespace MriVerification.SourcePartition

/-- Distinct positional arguments use distinct source ordinals, also
    when both positions contain a reference to the same Noisy object.
    The second family starts at REPLICAS. -/
theorem source {i j : Nat} (hi : i < 2^32) (hj : j < 2^32) :
    i < 2^32 + j ∧ 2^32+j < 2^64 ∧
    (2^32+i = 2^32+j ↔ i = j) := by omega

private theorem slot {a b n m : Nat} (ia : a < n) (ib : b < m) :
    a*m+b < n*m := by
  have := Nat.mul_le_mul_right m ia
  rw [Nat.succ_mul] at this
  omega

/-- The factor pointer in back_place advances by the number of real
    components preceding the requested complex pair. -/
theorem factor {C r c : Nat} (limit : 2*C*C ≤ 2^31) (row : r < C)
    (column : c < C) : 2*(r*C+c)+1 < 2^31 := by
  have := slot row column
  rw [Nat.mul_assoc] at limit
  omega

/-- The order in Draw::at includes the quadrature as the last index. -/
def addr (C inner parts i c j p : Nat) :=
  ((i*C+c)*inner+j)*parts+p

/-- A slice of outer planes keeps the full signal's channel and inner axes.
    Before flattened planes is a whole number of earlier outer planes.
    Coordinates below are decomposed, so i,j are quotient and remainder. -/
theorem planes {outer C inner parts before count i c j p : Nat}
    (cut : before+count ≤ outer) (row : i < count) (channel : c < C)
    (col : j < inner) (part : p < parts) :
    addr C inner parts i c j p < count*C*inner*parts ∧
    addr C inner parts (before+i) c j p =
      before*C*inner*parts + addr C inner parts i c j p ∧
    addr C inner parts (before+i) c j p < outer*C*inner*parts := by
  refine ⟨slot (slot (slot row channel) col) part, ?_,
    slot (slot (slot (show before+i < outer by omega) channel) col) part⟩
  simp only [addr, Nat.add_mul, Nat.add_assoc]

/-- At axis zero, a channel slab starts at its first requested coil.
    A full lower triangular factor may still read *earlier* input coils. -/
theorem channels {C inner parts first count c j p : Nat}
    (cut : first+count ≤ C) (channel : c < count)
    (col : j < inner) (part : p < parts) :
    (c*inner+j)*parts+p < count*inner*parts ∧
    ((first+c)*inner+j)*parts+p =
      first*inner*parts + ((c*inner+j)*parts+p) ∧
    ((first+c)*inner+j)*parts+p < C*inner*parts := by
  refine ⟨slot (slot channel col) part, ?_,
    slot (slot (show first+c < C by omega) col) part⟩
  simp only [Nat.add_mul, Nat.add_assoc]

/-- The absolute place used by Draw::sigma is the full coordinate even
    when the scale array broadcasts along some of its dimensions. -/
theorem scale (before i j c inner a b d : Nat) (col : j < inner) :
    let place := i*inner+j + before*inner
    place/inner*a+c*b+place%inner*d = (before+i)*a+c*b+j*d := by
  have e : i*inner+j + before*inner = j + inner*(before+i) := by
    rw [Nat.mul_add, Nat.mul_comm inner before, Nat.mul_comm inner i]
    omega
  dsimp only
  rw [e, Nat.add_mul_div_left _ _ (show inner > 0 by omega),
     Nat.div_eq_of_lt col, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt col]
  simp

/-- A sample block cannot include a voxel in another block. -/
theorem blocks {i j a b : Nat} (ha : a < 1024) (hb : b < 1024)
    (same : i*1024+a = j*1024+b) : i=j ∧ a=b := by omega

end MriVerification.SourcePartition
