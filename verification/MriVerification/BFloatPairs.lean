import MriVerification.ViewBounds

/-!
BF16 storage in runtime/common/nufft_maps.h and the general line passes.
Words are bit patterns, including signed zeros and nonfinite values. This
models the decode before arithmetic. It says nothing about how a float
was rounded when the weights were stored.
-/
set_option warningAsError true

namespace MriVerification.BFloatPairs

open ViewBounds

def widen (x : BitVec 16) : BitVec 32 := x.zeroExtend 32 <<< 16

/-- A 32-bit load with the real component in the low half. -/
def decode (word : BitVec 32) : BitVec 32 × BitVec 32 :=
  (word <<< 16, word &&& 0xffff0000)

/-- Loading the pair and masking it gives the same bits as two independent
conversions. No assumption on either component's exponent is required. -/
theorem decode_eq (re im : BitVec 16) :
    decode (im ++ re) = (widen re, widen im) := by
  unfold decode widen
  rw [show (0xffff0000 : BitVec 32) = BitVec.allOnes 16 ++ 0#16 by decide]
  apply Prod.ext <;> simp only <;> apply BitVec.eq_of_getLsbD_eq <;> intro i hi
  · have h : i - 16 < 16 := by omega
    simp only [BitVec.getLsbD_shiftLeft, BitVec.getLsbD_append, if_pos h,
      BitVec.zeroExtend, BitVec.getLsbD_setWidth]
    simp [show i - 16 < 32 by omega]
  · simp only [BitVec.getLsbD_and, BitVec.getLsbD_append, BitVec.getLsbD_allOnes,
      BitVec.getLsbD_shiftLeft, BitVec.zeroExtend, BitVec.getLsbD_setWidth]
    by_cases h : i < 16 <;> simp [h, hi, show i - 16 < 16 by omega, show i - 16 < 32 by omega]

theorem fields (x : BitVec 16) :
    (widen x).extractLsb' 31 1 = x.extractLsb' 15 1 ∧
    (widen x).extractLsb' 23 8 = x.extractLsb' 7 8 ∧
    (widen x).extractLsb' 16 7 = x.extractLsb' 0 7 ∧
    (widen x).extractLsb' 0 16 = 0 := by
  unfold widen
  refine ⟨?_, ?_, ?_, ?_⟩ <;> apply BitVec.eq_of_getLsbD_eq <;> intro i hi
  all_goals simp (disch := omega) [BitVec.zeroExtend, Nat.add_sub_assoc, Nat.add_comm _ i]
  omega

/-- The selected coefficient is already included in the byte start.
The native map strides are in complex entries, each two 16-bit lanes. -/
def layout (storage start coils sets voxels cs ss : Nat) : View :=
  ⟨storage, start, 4, [(coils, cs), (sets, ss), (voxels, 1)]⟩

/-- Every byte of each of the two lane loads lies in the same declared
allocation. The partial offsets and doubled element index fit int64_t.
The base is the allocation's absolute address before adding start. -/
theorem map_load {storage start coils sets voxels cs ss capacity base : Nat}
    (ok : (layout storage start coils sets voxels cs ss).fits capacity (2^64 - base))
    {i j v : Nat} (hi : i < coils) (hj : j < sets) (hv : v < voxels)
    (lane byte : Fin 2) :
    let k := i * cs + j * ss + v
    let atByte := start + (2 * k + lane.val) * 2 + byte.val
    i * cs < 2^63 ∧ j * ss < 2^63 ∧ i * cs + j * ss < 2^63 ∧
    k < 2^63 ∧ 2 * k + 1 < 2^63 ∧ atByte < capacity ∧ base + atByte < 2^64 := by
  let view := layout storage start coils sets voxels cs ss
  have pos : At view.axes [i, j, v] (i * cs + j * ss + v) := by
    rw [Nat.add_assoc]
    simpa [layout, view] using
      (At.axis (s := cs) hi (At.axis (s := ss) hj (At.axis (s := 1) hv At.scalar)))
  have read : Access view [i, j, v] 3 (storage, start + (i * cs + j * ss + v) * 4 + 3) :=
    ⟨_, pos, (by decide : 3 < 4), rfl⟩
  have bound := in_bounds ok read
  simp only at bound
  dsimp only
  omega

-- Last addressable pair, then a short allocation and an overflowing address.
example : (layout 0 0 1 1 (2^62) 0 0).fits (2^64) (2^64) := by decide
example : ¬ (layout 0 4 2 2 3 8 3).fits 59 (2^64) := by decide
example : ¬ (layout 0 0 1 1 (2^62 + 1) 0 0).fits (2^65) (2^64) := by decide

end MriVerification.BFloatPairs
