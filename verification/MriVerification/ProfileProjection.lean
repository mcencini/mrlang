import MriVerification.ProfileShares

/-! Address arithmetic of the projected CPU EPG profile worker.
The temporal basis has shape (samples per part, coefficients).
Each group has private scratch of two vectors per coefficient. -/
set_option warningAsError true

namespace MriVerification.ProfileProjection
open ProfileStore

structure Plan where
  layout : Layout
  allocate : Nat
  accumulate : Nat
  readout : Nat

def Plan.accepts (p : Plan) := decide (
  p.layout.accepts = true ∧ p.allocate = 1 ∧ p.accumulate = 1 ∧ p.readout = 1)

private theorem flat {outer count stride inner : Nat} (i : outer < count)
    (j : inner < stride) : outer * stride + inner < count * stride := by
  have next := Nat.mul_le_mul_right stride i
  rw [Nat.succ_mul] at next
  omega

/-- Both shift sites index the same two vectors. The low bit initially
vanishes, so the disjoint OR on the imaginary slot is defined. -/
theorem scratch {p : Plan} (ok : p.accepts)
    {c cols lane b shift : Nat} (site : shift = p.accumulate ∨ shift = p.readout)
    (col : c < cols) (active : lane < p.layout.lanes) (byte : b < 4)
    (fits : cols * 2 * p.layout.lanes * 4 < 2^63) :
    let slots := cols * 2^p.allocate
    let re := c * 2^shift
    let im := re ||| 1
    slots < 2^63 ∧ re = 2*c ∧ re &&& 1 = 0 ∧ im = 2*c+1 ∧ 2*c+1 < slots ∧
    ∀ k, k < slots → (k * p.layout.lanes + lane) * 4 + b < slots * p.layout.lanes * 4 ∧
      (k * p.layout.lanes + lane) * 4 + b < 2^63 := by
  obtain ⟨layout, alloc, acc, read⟩ := of_decide_eq_true ok
  have sizes := (of_decide_eq_true layout).1
  have lower := Nat.mul_le_mul_left (cols * 2) (show 1 ≤ p.layout.lanes by omega)
  rw [Nat.mul_one] at lower
  dsimp only
  rw [alloc, show shift = 1 by omega, Nat.pow_one, Nat.mul_comm c]
  refine ⟨by omega, rfl, ?_, ?_, by omega, fun k valid => ?_⟩
  · have bit := Nat.and_lt_two_pow (2*c) (show 1 < 2^1 by decide)
    rw [← Nat.mod_eq_of_lt bit, Nat.and_mod_two_pow]
    change 2*c % 2 &&& 1 % 2 = 0
    rw [show 2*c % 2 = 0 by omega, Nat.zero_and]
  · exact (Nat.two_pow_add_eq_or_of_lt (show 1 < 2^1 by decide) c).symm
  · have bound := flat (flat valid active) byte
    exact ⟨bound, Nat.lt_trans bound fits⟩

/-- The worker always loads both pulse boundaries, even when the
first part uses literal zero in place of the previous pulse. -/
theorem boundaries {part parts each stride b : Nat}
    (current : part < parts) (nonempty : 0 < each)
    (column : 2 < stride) (byte : b < 4)
    (fits : each * parts * stride * 4 ≤ 2^63) :
    ∀ index, index = max part 1 - 1 ∨ index = part →
      (index * stride + 2) * 4 + b < each * parts * stride * 4 ∧
      (index * stride + 2) * 4 + b < 2^63 := by
  intro index choice
  have count := Nat.mul_le_mul_right parts nonempty
  rw [Nat.one_mul] at count
  have bound := flat (flat (by omega : index < each * parts) column) byte
  exact ⟨bound, Nat.lt_of_lt_of_le bound fits⟩

/-- The factor buffer is contiguous with trailing real/imaginary axis.
The pulse/sample loop supplies an in-range sample. -/
theorem factor {sample samples c cols component b : Nat}
    (valid : sample < samples) (col : c < cols) (part : component < 2) (byte : b < 4)
    (fits : samples * cols * 2 * 4 ≤ 2^63) :
    let addr := (sample * (cols * 2) + c * 2 + component) * 4 + b
    addr < samples * cols * 2 * 4 ∧ addr < 2^63 := by
  have bound := flat (flat (flat valid col) part) byte
  rw [Nat.add_mul (sample * cols) c, Nat.mul_assoc sample] at bound
  exact ⟨bound, Nat.lt_of_lt_of_le bound fits⟩

/-- Coefficient-major rows cover the output without overlap. -/
theorem rows {cols parts row : Nat} (positive : 0 < parts) (inside : row < cols * parts) :
    row / parts < cols ∧ row % parts < parts ∧
    ∀ c part, part < parts → (c * parts + part = row ↔ c = row / parts ∧ part = row % parts) := by
  have rest := Nat.mod_lt row positive
  have split := Nat.div_add_mod row parts
  rw [Nat.mul_comm parts] at split
  refine ⟨(Nat.div_lt_iff_lt_mul positive).mpr inside, rest, fun c part valid => ?_⟩
  constructor
  · intro eq
    rcases Nat.lt_trichotomy c (row / parts) with lt | same | gt
    · have h := Nat.mul_le_mul_right parts lt
      rw [Nat.succ_mul] at h
      omega
    · subst c
      omega
    · have h := Nat.mul_le_mul_right parts gt
      rw [Nat.succ_mul] at h
      omega
  · rintro ⟨rfl, rfl⟩
    exact split

/-- The forwarded coefficient count (%34) is nonzero. The quotient of
the signal rows (%82) by that count recovers the part loop bound. -/
theorem projectedByte {p : Plan} (ok : p.accepts)
    {r : ProfileLaunch.Route} (packet : r.accepts) (host : Nat → Nat)
    {v lo hi iv c part parts lane b offset capacity : Nat}
    (width : host 81 = 2 * v) (positive : 0 < v) (base : host 79 = 0)
    (ordered : lo ≤ hi) (assigned : hi ≤ p.layout.upper v) (test : iv < trip lo hi)
    (cols : 0 < host 32) (shape : host 80 = host 32 * parts) (count : host 80 < 2^63)
    (col : c < host 32) (current : part < host 80 / host 32)
    (word : lane < 2 * p.layout.lanes) (byte : b < 4)
    (enabled : p.layout.enabled (v - (iv + lo) * p.layout.lanes) lane)
    (signed : 4 * ((host 80 - 1) * host 82 + host 81) ≤ 2^63)
    (storage : 4 * (offset + ((host 80 - 1) * host 82 + host 81)) ≤ capacity) :
    let args := r.forward (r.inputs host)
    let row := c * (host 80 / host 32) + part
    let w : Write := ⟨row, iv + lo, lane, b⟩
    args[33]? = some (some (host 32)) ∧ args[81]? = some (some (host 80)) ∧
    host 80 / host 32 = parts ∧ row < 2^63 ∧
    w.addr p.layout (host 82) < 2^63 ∧ 4 * offset + w.addr p.layout (host 82) < capacity := by
  have quotient : host 80 / host 32 = parts := by rw [shape, Nat.mul_div_cancel_left _ cols]
  have inside : c * (host 80 / host 32) + part < host 80 := by
    have bound := flat col current
    rw [quotient, ← shape] at bound
    rwa [quotient]
  have sent := (ProfileLaunch.worker packet host width).2
  have result := launchedByte (of_decide_eq_true ok).1 packet host width positive base
    ordered assigned test inside word byte enabled signed storage
  exact ⟨sent 32 (by decide), sent 80 (by decide), quotient, Nat.lt_trans inside count,
    result.2.2.2.2⟩

end MriVerification.ProfileProjection
