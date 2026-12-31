import MriVerification.ProfileLaunch

/-! Full and masked complex signal writes in the unprojected CPU EPG
profile workers. The schedule supplies disjoint groups, and the signal
descriptor has unit inner stride, with the view offset in its pointer. -/
set_option warningAsError true

namespace MriVerification.ProfileStore

structure Layout where
  lanes : Nat
  shift : Nat
  startShift : Nat
  threshold : Nat
  tailShift : Nat
  mask : List Nat

def Layout.accepts (s : Layout) := decide (
  (s.lanes = 4 ∨ s.lanes = 8 ∨ s.lanes = 16) ∧ s.lanes = 2^s.shift ∧
  s.startShift = 1 ∧ s.threshold + 1 = s.lanes ∧ s.tailShift = 1 ∧
  s.mask = List.range (2 * s.lanes))

def Layout.upper (s : Layout) (v : Nat) :=
  if v < s.lanes + 1 then 0 else (v-1) >>> s.shift

/-- Empty ranges sent by mrlang_kmpc_for_static_init_8u use
lower = upper + 1. The wrapped subtraction and increment give zero. -/
def trip (lo hi : Nat) := ((hi + 2^64 - lo) % 2^64 + 1) % 2^64

theorem empty (hi : Nat) : trip (hi + 1) hi = 0 := by
  unfold trip
  rw [show hi + 2^64 - (hi + 1) = 2^64 - 1 by omega]

/-- Active static intervals. The group index and starting voxel are exact
despite the unsigned i64 additions, subtraction and final left shift. -/
theorem group {s : Layout} (ok : s.accepts) {v lo hi iv : Nat}
    (width : 2 * v < 2^63) (positive : 0 < v)
    (ordered : lo ≤ hi) (assigned : hi ≤ s.upper v)
    (test : iv < trip lo hi) :
    hi - lo + 1 < 2^64 ∧ (iv + lo) * s.lanes < v ∧
    ((iv + lo) % 2^64 * 2^s.shift) % 2^64 = (iv + lo) * s.lanes := by
  obtain ⟨sizes, stride, _⟩ := of_decide_eq_true ok
  have pos : 0 < s.lanes := by omega
  have upper : s.upper v = (v - 1) / s.lanes := by
    unfold Layout.upper
    split
    · exact (Nat.div_eq_of_lt (by omega)).symm
    · rw [Nat.shiftRight_eq_div_pow, ← stride]
  rw [upper] at assigned
  have bound := Nat.le_trans assigned (Nat.div_le_self _ _)
  unfold trip at test
  rw [show hi + 2^64 - lo = hi - lo + 2^64 by omega, Nat.add_mod_right,
      Nat.mod_eq_of_lt (by omega : hi - lo < 2^64),
      Nat.mod_eq_of_lt (by omega : hi - lo + 1 < 2^64)] at test
  have start := (Nat.le_div_iff_mul_le pos).mp (Nat.le_trans
    (by omega : iv + lo ≤ hi) assigned)
  rw [Nat.mod_eq_of_lt (by omega : iv + lo < 2^64), ← stride,
      Nat.mod_eq_of_lt (by omega : (iv + lo) * s.lanes < 2^64)]
  omega

/-- Signed i32 comparison against the truncated and doubled remainder.
A negative left operand cannot be greater than a nonnegative lane. -/
def Layout.enabled (s : Layout) (left lane : Nat) : Prop :=
  let n := (left % 2^32 * 2^s.tailShift) % 2^32
  s.threshold < left ∨ (n < 2^31 ∧ (s.mask[lane]?.getD (2^31)) < n)

/-- In the short branch the truncation and doubling are exact. Both
branches write precisely the active real and imaginary components. -/
theorem maskExact {s : Layout} (ok : s.accepts) {left lane : Nat}
    (inside : lane < 2 * s.lanes) :
    s.enabled left lane ↔ lane < 2 * left := by
  obtain ⟨sizes, _, _, cutoff, shift, mask⟩ := of_decide_eq_true ok
  unfold Layout.enabled
  simp only [shift, mask, List.getElem?_range, inside, if_true, Option.getD_some]
  by_cases full : s.threshold < left
  · omega
  · rw [Nat.mod_eq_of_lt (by omega : left < 2^32),
        Nat.mod_eq_of_lt (by omega : left * 2^1 < 2^32)]
    omega

structure Write where
  row : Nat
  group : Nat
  lane : Nat
  byte : Nat

def Write.active (w : Write) (s : Layout) (v rows : Nat) :=
  w.row < rows ∧ w.group * s.lanes < v ∧ w.lane < 2 * s.lanes ∧ w.byte < 4 ∧
  s.enabled (v - w.group * s.lanes) w.lane

def Write.addr (w : Write) (s : Layout) (stride : Nat) :=
  4 * (w.row * stride + w.group * s.lanes * 2^s.startShift + w.lane) + w.byte

theorem signalByte {s : Layout} (ok : s.accepts) {w : Write}
    {v rows stride offset capacity : Nat} (live : w.active s v rows)
    (signed : 4 * ((rows - 1) * stride + 2 * v) ≤ 2^63)
    (storage : 4 * (offset + ((rows - 1) * stride + 2 * v)) ≤ capacity) :
    w.addr s stride < 2^63 ∧ 4 * offset + w.addr s stride < capacity := by
  obtain ⟨row, _, lane, byte, active⟩ := live
  have inside := (maskExact ok lane).mp active
  have line := Nat.mul_le_mul_right stride (show w.row ≤ rows - 1 by omega)
  unfold Write.addr
  rw [(of_decide_eq_true ok).2.2.1]
  omega

/-- Compose the host packet and interval with the store. The aligned
pointer and offset are worker operands %80 and %81, and the pitch is
%84. The start voxel precedes the forwarded arguments. -/
theorem launchedByte {s : Layout} (ok : s.accepts)
    {r : ProfileLaunch.Route} (packet : r.accepts) (host : Nat → Nat)
    {v lo hi iv row lane b offset capacity : Nat}
    (width : host 81 = 2 * v) (positive : 0 < v) (base : host 79 = 0)
    (ordered : lo ≤ hi) (assigned : hi ≤ s.upper v) (test : iv < trip lo hi)
    (inside : row < host 80) (word : lane < 2 * s.lanes) (byte : b < 4)
    (enabled : s.enabled (v - (iv + lo) * s.lanes) lane)
    (signed : 4 * ((host 80 - 1) * host 82 + host 81) ≤ 2^63)
    (storage : 4 * (offset + ((host 80 - 1) * host 82 + host 81)) ≤ capacity) :
    let args := r.forward (r.inputs host)
    let w : Write := ⟨row, iv + lo, lane, b⟩
    args[0]? = some (some v) ∧ args[79]? = some (some (host 78)) ∧
    args[80]? = some (some 0) ∧ args[83]? = some (some (host 82)) ∧
    w.addr s (host 82) < 2^63 ∧ 4 * offset + w.addr s (host 82) < capacity := by
  obtain ⟨count, sent⟩ := ProfileLaunch.worker packet host width
  rw [width] at signed storage
  have start := (group ok (by omega : 2 * v < 2^63) positive ordered assigned test).2.1
  have active : Write.active ⟨row, iv + lo, lane, b⟩ s v (host 80) :=
    ⟨inside, start, word, byte, enabled⟩
  exact ⟨count, sent 78 (by decide), base ▸ sent 79 (by decide), sent 82 (by decide),
    signalByte ok active signed storage⟩

/-- For every real or imaginary component of a valid voxel the owner
group and lane are active. This is coverage of the address map, assuming
the runtime executes all groups and selects the corresponding row. -/
theorem coverage {s : Layout} (ok : s.accepts)
    {v rows row voxel component b : Nat} (valid : voxel < v)
    (inside : row < rows) (part : component < 2) (byte : b < 4) (stride : Nat) :
    let w : Write := ⟨row, voxel / s.lanes, 2 * (voxel % s.lanes) + component, b⟩
    w.active s v rows ∧ w.addr s stride = 4 * (row * stride + 2 * voxel + component) + b := by
  obtain ⟨sizes, _, start, _⟩ := of_decide_eq_true ok
  have lane := Nat.mod_lt voxel (show 0 < s.lanes by omega)
  have decomposition := Nat.div_add_mod voxel s.lanes
  rw [Nat.mul_comm s.lanes] at decomposition
  have word : 2 * (voxel % s.lanes) + component < 2 * s.lanes := by omega
  dsimp [Write.active, Write.addr]
  rw [maskExact ok word, start]
  omega

/-- Equality of written bytes implies the same group, even when two
groups use the same sample row. Distinct rows may have padding. -/
theorem exclusive {s : Layout} (ok : s.accepts) {x y : Write}
    {v rows stride : Nat} (a : x.active s v rows) (b : y.active s v rows)
    (pitch : rows = 1 ∨ 2 * v ≤ stride)
    (same : x.addr s stride = y.addr s stride) : x = y := by
  obtain ⟨rx, gx, lx, bx, ax⟩ := a
  obtain ⟨ry, gy, ly, by', ay⟩ := b
  have ex := (maskExact ok lx).mp ax
  have ey := (maskExact ok ly).mp ay
  unfold Write.addr at same
  rw [(of_decide_eq_true ok).2.2.1] at same
  have row : x.row = y.row := by
    rcases Nat.lt_trichotomy x.row y.row with lt | eq | gt
    · have h := Nat.mul_le_mul_right stride lt
      rw [Nat.succ_mul] at h
      omega
    · exact eq
    · have h := Nat.mul_le_mul_right stride gt
      rw [Nat.succ_mul] at h
      omega
  rw [row] at same
  have g : x.group = y.group := by
    rcases Nat.lt_trichotomy x.group y.group with lt | eq | gt
    · have h := Nat.mul_le_mul_right s.lanes lt
      rw [Nat.succ_mul] at h
      omega
    · exact eq
    · have h := Nat.mul_le_mul_right s.lanes gt
      rw [Nat.succ_mul] at h
      omega
  rw [g] at same
  have lane : x.lane = y.lane := by omega
  have byte : x.byte = y.byte := by omega
  cases x; cases y
  simp_all

end MriVerification.ProfileStore
