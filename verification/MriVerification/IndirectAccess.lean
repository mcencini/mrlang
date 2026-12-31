/-! Bounds for LLVM masked indirect accesses. All offsets are relative to
the aligned descriptor pointer. Dynamic i32 indices are represented by
their unsigned bit patterns until sign extension at the address use. -/
set_option warningAsError true

namespace MriVerification.IndirectAccess

structure Profile where
  topSub : Nat
  shift : Nat
  fields : List Nat

/-- Each component reads the near value, near slope, far value and far slope.
The extractor checks disjoint OR for fields 1–7 and add for 8–15. -/
def Profile.accepts (p : Profile) :=
  decide (p.topSub = 2 ∧ p.shift = 3 ∧
    p.fields = [0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15])

def Profile.base (p : Profile) (bins raw : Nat) :=
  (min (bins - p.topSub) raw * 2^p.shift) % 2^32

def Profile.index (p : Profile) (bins raw field : Nat) :=
  let base := p.base bins raw
  if field < 8 then base ||| field else (base + field) % 2^32

/-- A nonnegative, defined fptosi result is capped by the signed minimum.
The shift, low-bit OR and i32 additions stay in the positive signed range
even for the far slope in the final bin. -/
theorem profileIndex {p : Profile} (ok : p.accepts)
    {bins raw field : Nat} (lo : 2 ≤ bins) (hi : bins ≤ 2^28)
    (site : field ∈ p.fields) :
    (field < 8 → p.base bins raw &&& field = 0) ∧
    p.index bins raw field = min (bins - 2) raw * 8 + field ∧
    p.index bins raw field < bins * 8 ∧ p.index bins raw field < 2^31 := by
  obtain ⟨top, shift, fields⟩ := of_decide_eq_true ok
  have small : field < 16 := by
    exact (List.all_eq_true.mp (show p.fields.all (· < 16) = true by rw [fields]; decide)
      field site) |> of_decide_eq_true
  let k := min (bins - 2) raw
  have room : k * 8 + field < bins * 8 := by unfold k; omega
  have base : p.base bins raw = 8 * k := by
    unfold Profile.base
    rw [top, shift, Nat.mod_eq_of_lt (by unfold k at *; omega)]
    exact Nat.mul_comm _ _
  have lowBits (h : field < 8) : 8 * k &&& field = 0 := by
    have low := Nat.and_lt_two_pow (8*k) (show field < 2^3 from h)
    rw [← Nat.mod_eq_of_lt low, Nat.and_mod_two_pow]
    change 8 * k % 8 &&& field % 8 = 0
    rw [show 8 * k % 8 = 0 by omega, Nat.zero_and]
  simp only [Profile.index, base]
  refine ⟨lowBits, ?_⟩
  split
  next h =>
    rw [← Nat.two_pow_add_eq_or_of_lt (show field < 2^3 from h) k]
    unfold k at *
    omega
  next =>
    rw [Nat.mod_eq_of_lt (by omega)]
    unfold k at *
    omega

/-- For a contiguous profile [shapes, bins, 8], every gathered float
is confined to the selected shape and to the allocated signed byte range. -/
theorem profileByte {p : Profile} (ok : p.accepts)
    {shapes shape bins raw field b : Nat} (row : shape < shapes)
    (lo : 2 ≤ bins) (hi : bins ≤ 2^28) (cap : shapes * (bins * 8) * 4 ≤ 2^63)
    (site : field ∈ p.fields) (byte : b < 4) :
    let addr := (shape * (bins * 8) + p.index bins raw field) * 4 + b
    shape * (bins * 8) * 4 ≤ addr ∧ addr < (shape+1) * (bins * 8) * 4 ∧
      addr < shapes * (bins * 8) * 4 ∧ addr < 2^63 := by
  have reach := Nat.mul_le_mul_right (bins * 8) row
  have inRow := (profileIndex (raw := raw) ok lo hi site).2.2.1
  dsimp
  rw [Nat.succ_mul] at reach
  rw [Nat.add_mul shape 1, Nat.one_mul]
  omega

/-- Clang's CPU profile address recurrence. The two inner induction
variables count four blocks of four components, including the far slope. -/
structure NativeProfile where
  topSub : Nat
  knotShift : Nat
  partShift : Nat
  parts : Nat
  components : Nat

def NativeProfile.accepts (p : NativeProfile) :=
  decide (p.topSub = 2 ∧ p.knotShift = 3 ∧ p.partShift = 2 ∧
    p.parts = 4 ∧ p.components = 4)

/-- Input sizes and indices have passed the launch checks. The clipped
nonnegative place has a defined signed conversion. Both CPU shortcuts
use the same gather, with one or several contiguous positions. -/
theorem nativeProfileByte {p : NativeProfile} (ok : p.accepts)
    {positions position shapes shape bins raw part c b : Nat}
    (pos : position < positions) (row : shape < shapes)
    (lo : 2 ≤ bins) (hi : bins ≤ 2^28)
    (cap : positions * shapes * (bins * 8) * 4 ≤ 2^63)
    (group : part < p.parts) (component : c < p.components) (byte : b < 4) :
    let base := (position * shapes + shape) * (bins * 8)
    let offset := min (bins - p.topSub) raw * 2^p.knotShift + part * 2^p.partShift + c
    let addr := (base + offset) * 4 + b
    offset < 2^31 ∧ base * 4 ≤ addr ∧ addr < (base + bins * 8) * 4 ∧
      addr < positions * shapes * (bins * 8) * 4 ∧ addr < 2^63 := by
  obtain ⟨top, shift, stride, count, width⟩ := of_decide_eq_true ok
  have within : position * shapes + shape < positions * shapes := by
    have limit := Nat.mul_le_mul_right shapes pos
    rw [Nat.succ_mul] at limit
    omega
  have limit := Nat.mul_le_mul_right (bins * 8) within
  rw [Nat.succ_mul] at limit
  dsimp
  rw [top, shift, stride]
  omega

structure Move where
  limit : Nat
  bases : List Nat

/-- Each lane can scatter to its own eight-element band. -/
def Move.accepts (m : Move) :=
  decide (m.limit = 8 ∧ m.bases = [0, 8, 16, 24])

def Move.dst (m : Move) (lane index : Nat) :=
  (index + m.bases[lane]?.getD 0) % 2^32

/-- The mask is the unsigned comparison of the original index. A wrapped
sum on a disabled lane cannot enable its scatter. -/
theorem moveBounds {m : Move} (ok : m.accepts)
    {lane index b : Nat} (valid : lane < 4) (byte : b < 4) :
    lane * 4 + b < 16 ∧
    (index < m.limit ↔ index < 8) ∧
    (index < m.limit → index * 4 + b < 32 ∧ m.dst lane index = index + lane * 8 ∧
      m.dst lane index < 2^31 ∧ m.dst lane index * 4 + b < 128) := by
  obtain ⟨limit, bases⟩ := of_decide_eq_true ok
  have base : m.bases[lane]?.getD 0 = lane * 8 := by
    rw [bases]
    have : lane = 0 ∨ lane = 1 ∨ lane = 2 ∨ lane = 3 := by omega
    rcases this with rfl | rfl | rfl | rfl <;> decide
  simp only [Move.dst, base, limit]
  refine ⟨by omega, trivial, ?_⟩
  intro active
  rw [Nat.mod_eq_of_lt (by omega)]
  omega

/-- Distinct lanes cannot scatter to the same byte, even when both
gathered the same source element. -/
theorem scatterExclusive {m : Move} (ok : m.accepts)
    {i j x y b c : Nat} (li : i < 4) (lj : j < 4)
    (ax : x < m.limit) (ay : y < m.limit) (bi : b < 4) (bj : c < 4)
    (same : m.dst i x * 4 + b = m.dst j y * 4 + c) :
    i = j ∧ x = y ∧ b = c := by
  obtain ⟨_, hx, _⟩ := (moveBounds ok li bi).2.2 ax
  obtain ⟨_, hy, _⟩ := (moveBounds ok lj bj).2.2 ay
  have limit := (of_decide_eq_true ok).1
  omega

end MriVerification.IndirectAccess
