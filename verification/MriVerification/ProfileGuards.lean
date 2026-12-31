import MriVerification.IndirectAccess

/-! Storage contracts of the CPU EPG host guards. The tensor runtime
supplies contiguous spans and valid allocations, the reductions give
true extrema, and the inputs do not change during the call. -/
set_option warningAsError true

namespace MriVerification.ProfileGuards
open IndirectAccess

structure Guard where
  bytes : Nat
  addressBits : Nat
  fields : Nat
  least : Nat
  binBits : Nat
  rotation : Nat

def Guard.accepts (g : Guard) :=
  decide (g.bytes = 4 ∧ g.addressBits = 63 ∧ g.fields = 8 ∧
    g.least = 2 ∧ g.binBits = 28 ∧ g.rotation = 9)

/-- The short-circuiting rejection test in _profile_input for a
contiguous span. The offset is measured in elements, the capacity in bytes. -/
def Guard.rejects (g : Guard) (span offset capacity : Nat) : Prop :=
  g.bytes * span > 2^g.addressBits ∨ g.bytes * (offset + span) > capacity

/-- The tensor guard checks either the actual row in the native loop
or both extrema. The latter implies the former for every pulse. -/
theorem shapeRow {first last id : Int} {shapes : Nat}
    (seen : first ≤ id ∧ id ≤ last)
    (accepted : ¬ (first < 0 ∨ last ≥ (shapes : Int))) :
    0 ≤ id ∧ id.toNat < shapes := by omega

/-- The host tests discharge nativeProfileByte's size and index
premises and extend its relative result to a view in its backing storage.
As in nativeProfileByte, raw is a defined nonnegative conversion. -/
theorem gathered {g : Guard} (host : g.accepts) {p : NativeProfile} (code : p.accepts)
    {positions position shapes bins width offset capacity raw part c b : Nat}
    {first last id : Int}
    (pos : position < positions)
    (seen : first ≤ id ∧ id ≤ last)
    (indices : ¬ (first < 0 ∨ last ≥ (shapes : Int)))
    (dims : ¬ (width ≠ g.fields ∨ ¬ (g.least ≤ bins ∧ bins ≤ 2^g.binBits)))
    (storage : ¬ g.rejects (positions * shapes * (bins * width)) offset capacity)
    (group : part < p.parts) (component : c < p.components) (byte : b < 4) :
    let base := (position * shapes + id.toNat) * (bins * 8)
    let field := min (bins - p.topSub) raw * 2^p.knotShift + part * 2^p.partShift + c
    let addr := (base + field) * 4 + b
    addr < 2^63 ∧ 4 * offset + addr < capacity := by
  obtain ⟨step, bits, fields, least, high, _⟩ := of_decide_eq_true host
  rw [fields, least, high] at dims
  have w : width = 8 := by omega
  unfold Guard.rejects at storage
  rw [step, bits, w] at storage
  obtain ⟨_, row⟩ := shapeRow seen indices
  have bound := nativeProfileByte (raw := raw) code pos row
    (by omega : 2 ≤ bins) (by omega) (by omega) group component byte
  dsimp at bound ⊢
  omega

/-- The alternate branch reads nine numbers per pulse instead of
interpolating. A successful descriptor and period check bounds the
precomputed entry throughout the repeated block. -/
theorem rotation {g : Guard} (host : g.accepts)
    {positions position rows start period repeats i component b offset capacity : Nat}
    (pos : position < positions) (valid : start + period * repeats ≤ rows)
    (pulse : i < start + period * repeats)
    (storage : ¬ g.rejects (positions * rows * g.rotation) offset capacity)
    (field : component < 9) (byte : b < 4) :
    let addr := ((position * rows + i) * 9 + component) * 4 + b
    addr < 2^63 ∧ 4 * offset + addr < capacity := by
  obtain ⟨step, bits, _, _, _, count⟩ := of_decide_eq_true host
  unfold Guard.rejects at storage
  rw [step, bits, count] at storage
  have bound := Nat.mul_le_mul_right rows pos
  rw [Nat.succ_mul] at bound
  dsimp
  omega

end MriVerification.ProfileGuards
