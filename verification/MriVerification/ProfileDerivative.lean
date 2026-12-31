import MriVerification.ProfileStore

/-! The T1/T2 CPU EPG workers write a complex pair for each of two
derivative columns, using the very same full-vector test as the signal.
Pitches and offsets here count float words, including both components. -/
set_option warningAsError true

namespace MriVerification.ProfileDerivative
open ProfileStore

/-- Each amplitude and chain load clamps the source lane, even when
its output lane will be masked. Column zero covers both amplitude
descriptors and the first chain row. The second chain row uses column
one. Input strides may vanish. -/
theorem input {s : Layout} (ok : s.accepts)
    {v group lane col step pitch b offset capacity : Nat}
    (width : 2*v < 2^63) (start : group*s.lanes < v) (part : lane < s.lanes)
    (column : col < 2) (byte : b < 4)
    (signed : 4*((v-1)*step + pitch + 1) ≤ 2^63)
    (storage : 4*(offset + (v-1)*step + pitch + 1) ≤ capacity) :
    let target := group*s.lanes + lane
    let addr := 4*(min target (v-1)*step + col*pitch) + b
    target < 2^63 ∧ addr < 2^63 ∧ 4*offset+addr < capacity := by
  have sizes := (of_decide_eq_true ok).1
  have clamped := Nat.mul_le_mul_right step
    (Nat.min_le_right (group*s.lanes + lane) (v-1))
  have second := Nat.mul_le_mul_right pitch (show col ≤ 1 by omega)
  rw [Nat.one_mul] at second
  dsimp only
  omega

def addr (s : Layout) (w : Write) (rowStride colStride col : Nat) :=
  w.addr s rowStride + 4*(col*colStride)

/-- A forwarded 110-word host packet. Worker operands %104, %105,
%109 and %110 carry the Jacobian pointer, offset and two pitches.
The descriptor has the same row and voxel extents as the signal. -/
theorem jacobianByte {s : Layout} (ok : s.accepts)
    {r : ProfileLaunch.Route} (packet : r.matchesPacket 111) (host : Nat → Nat)
    {v lo hi iv row col lane b offset capacity : Nat}
    (width : host 81 = 2*v) (positive : 0 < v) (base : host 103 = 0)
    (shape : host 104 = host 80 ∧ host 105 = 2 ∧ host 106 = host 81)
    (ordered : lo ≤ hi) (assigned : hi ≤ s.upper v) (test : iv < trip lo hi)
    (inside : row < host 80) (column : col < 2)
    (word : lane < 2*s.lanes) (byte : b < 4)
    (enabled : s.enabled (v-(iv+lo)*s.lanes) lane)
    (signed : 4*((host 104-1)*host 107 + host 108 + host 106) ≤ 2^63)
    (storage : 4*(offset + (host 104-1)*host 107 + host 108 + host 106) ≤ capacity) :
    let args := r.forward (r.inputs host)
    let w : Write := ⟨row, iv+lo, lane, b⟩
    let atByte := addr s w (host 107) (host 108) col
    args[0]? = some (some v) ∧ args[103]? = some (some (host 102)) ∧
    args[104]? = some (some 0) ∧ args[108]? = some (some (host 107)) ∧
    args[109]? = some (some (host 108)) ∧ col < host 105 ∧
    atByte < 2^63 ∧ 4*offset + atByte < capacity := by
  obtain ⟨count, sent⟩ := ProfileLaunch.sizedWorker (n := 110) packet host width
  obtain ⟨rows, cols, size⟩ := shape
  rw [rows, size, width] at signed storage
  have start := (group ok (by omega : 2*v < 2^63) positive ordered assigned test).2.1
  have active : Write.active ⟨row, iv+lo, lane, b⟩ s v (host 80) :=
    ⟨inside, start, word, byte, enabled⟩
  have bound := Nat.mul_le_mul_right (host 108) (show col ≤ 1 by omega)
  rw [Nat.one_mul] at bound
  have byteBound := signalByte ok active (stride := host 107)
    (offset := 0) (capacity := 4*((host 80-1)*host 107+2*v)) (by omega) (by omega)
  refine ⟨count, sent 102 (by decide), base ▸ sent 103 (by decide),
    sent 107 (by decide), sent 108 (by decide), by omega, ?_⟩
  dsimp only [addr]
  omega

/-- For coefficient index c, the projected worker reads the complex
derivative vectors from slots 6*c+2..6*c+5 in the group's private buffer.
The signal occupies the first two slots. -/
theorem readout {s : Layout} {c cols col component lane b : Nat}
    (coefficient : c < cols) (column : col < 2) (field : component < 2)
    (part : lane < s.lanes) (byte : b < 4)
    (fits : cols*6*s.lanes*4 ≤ 2^63) :
    let slot := c*6 + (2 + 2*col + component)
    let atByte := (slot*s.lanes + lane)*4+b
    slot < cols*6 ∧ atByte < cols*6*s.lanes*4 ∧ atByte < 2^63 := by
  have slot : c*6+(2+2*col+component) < cols*6 := by omega
  have bound := Nat.mul_le_mul_right s.lanes slot
  rw [Nat.succ_mul] at bound
  dsimp only
  omega

/-- With padded row-major Jacobian columns, one byte has a unique
writer. The offset of a sliced view is common to both writes. -/
theorem unique {s : Layout} (ok : s.accepts) {x y : Write}
    {v rows rowStride colStride i j : Nat} (a : x.active s v rows)
    (b : y.active s v rows) (first : i < 2) (second : j < 2)
    (pitch : 2*v ≤ colStride) (space : rows = 1 ∨ colStride+2*v ≤ rowStride)
    (same : addr s x rowStride colStride i = addr s y rowStride colStride j) :
    x = y ∧ i = j := by
  have ax := (maskExact ok a.2.2.1).mp a.2.2.2.2
  have ay := (maskExact ok b.2.2.1).mp b.2.2.2.2
  have eq := same
  unfold addr Write.addr at eq
  rw [(of_decide_eq_true ok).2.2.1] at eq
  have left := Nat.mul_le_mul_right colStride (show i ≤ 1 by omega)
  have right := Nat.mul_le_mul_right colStride (show j ≤ 1 by omega)
  rw [Nat.one_mul] at left right
  have row : x.row = y.row := by
    rcases Nat.lt_trichotomy x.row y.row with lt | e | gt
    · have h := Nat.mul_le_mul_right rowStride lt
      rw [Nat.succ_mul] at h
      unfold Write.active at a b
      omega
    · exact e
    · have h := Nat.mul_le_mul_right rowStride gt
      rw [Nat.succ_mul] at h
      unfold Write.active at a b
      omega
  rw [row] at eq
  have col : i = j := by
    unfold Write.active at a b
    rcases (show i = 0 ∨ i = 1 by omega) with rfl | rfl <;>
      rcases (show j = 0 ∨ j = 1 by omega) with rfl | rfl <;>
      simp only [Nat.zero_mul, Nat.one_mul] at eq <;> omega
  unfold addr at same
  rw [col] at same
  exact ⟨exclusive ok a b (by omega) (Nat.add_right_cancel same), col⟩

end MriVerification.ProfileDerivative
