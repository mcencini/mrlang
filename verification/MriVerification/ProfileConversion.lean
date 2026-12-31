import MriVerification.IndirectAccess

/-! CPU EPG profile clamps. Magnitudes count exact units of 2⁻¹⁴⁹.
The contract assumes a nonnegative nearest binary32 endpoint from
sitofp and defined input lanes, including infinities and NaNs. -/
set_option warningAsError true

namespace MriVerification.ProfileConversion
open IndirectAccess

def unit : Nat := 2^149

/-- Finite binary32 magnitudes, with the exponent field still biased. -/
def representable (x : Nat) : Prop :=
  ∃ e f : Nat, e < 255 ∧ f < 2^23 ∧
    x = if e = 0 then f else (2^23 + f) * 2^(e-1)

def distance (x y : Nat) := (x - y) + (y - x)

def nearest (n last : Nat) : Prop :=
  representable last ∧ ∀ x, representable x →
    distance (n * unit) last ≤ distance (n * unit) x

/-- Even if bins - 1 rounds up, 2²⁸ is itself a binary32 number.
Either tie choice obeys the bound. -/
theorem endpoint {bins last : Nat} (hi : bins ≤ 2^28)
    (rounded : nearest (bins - 1) last) : last ≤ 2^28 * unit := by
  have candidate : representable (2^28 * unit) := ⟨127+28, 0, by decide⟩
  have nearer := rounded.2 _ candidate
  have bound := Nat.mul_le_mul_right unit (show bins - 1 ≤ 2^28 by omega)
  unfold distance at nearer
  omega

inductive Sample where
  | finite (negative : Bool) (magnitude : Nat)
  | infinity (negative : Bool)
  | nan

/-- The selected upper endpoint replaces positive infinity and any
finite place greater than last. Ordered comparisons leave NaN alone. -/
def above (last : Nat) : Sample → Bool
  | .finite neg t => !neg && decide (last < t)
  | .infinity neg => !neg
  | .nan => false

/-- Instcombine emits ordered >= 0 in the vector worker and the native
helper uses ordered > 0. Both comparisons reject NaN. -/
def keep (native : Bool) : Sample → Bool
  | .finite neg t => if t = 0 then !native else !neg
  | .infinity neg => !neg
  | .nan => false

def clip (native : Bool) (last : Nat) (x : Sample) : Sample :=
  let v := if above last x then Sample.finite false last else x
  if keep native v then v else .finite false 0

/-- Restrict fptosi to nonnegative finite operands, including negative
zero. Return none outside this domain or on signed overflow. -/
def index (bits : Nat) : Sample → Option Nat
  | .finite neg t =>
    if (neg = false ∨ t = 0) ∧ t / unit < 2^(bits-1) then some (t / unit) else none
  | _ => none

private theorem clipped (native : Bool) (last : Nat) (x : Sample) :
    ∃ neg t, clip native last x = .finite neg t ∧ (neg = false ∨ t = 0) ∧ t ≤ last := by
  have positive (t : Nat) :
      (if keep native (.finite false t) then Sample.finite false t else .finite false 0) =
        .finite false t := by
    by_cases h : t = 0 <;> simp [keep, h]
  cases x with
  | nan => exact ⟨false, 0, rfl, by simp⟩
  | infinity neg =>
    cases neg
    · exact ⟨false, last, positive last, by simp⟩
    · exact ⟨false, 0, rfl, by simp⟩
  | finite neg t =>
    cases neg
    · by_cases h : last < t
      · exact ⟨false, last, by simpa [clip, above, h] using positive last, by simp⟩
      · exact ⟨false, t, by simpa [clip, above, h] using positive t, Or.inl rfl, by omega⟩
    · by_cases h : t = 0
      · cases native <;> simp [clip, above, keep, h]
      · exact ⟨false, 0, by simp [clip, above, keep, h], by simp⟩

/-- No defined lane produces poison at either signed conversion. -/
theorem conversion {bins last : Nat} (hi : bins ≤ 2^28)
    (rounded : nearest (bins - 1) last) (native : Bool) (x : Sample) :
    ∃ n, n ≤ 2^28 ∧ index 32 (clip native last x) = some n ∧
      index 64 (clip native last x) = some n := by
  obtain ⟨neg, t, eq, sign, le⟩ := clipped native last x
  have lim := Nat.le_trans le (endpoint hi rounded)
  have size : t / unit < 2^28 + 1 := by
    rw [Nat.div_lt_iff_lt_mul (by decide : 0 < unit), Nat.succ_mul]
    exact Nat.lt_of_le_of_lt lim (Nat.lt_add_of_pos_right (by decide))
  refine ⟨t / unit, by omega, ?_, ?_⟩ <;> rw [eq, index, if_pos ⟨sign, by omega⟩]

theorem gather {p : Profile} (ok : p.accepts)
    {bins last field : Nat} (lo : 2 ≤ bins) (hi : bins ≤ 2^28)
    (rounded : nearest (bins - 1) last) (x : Sample) (site : field ∈ p.fields) :
    ∃ n, index 32 (clip false last x) = some n ∧
      p.index bins n field < bins * 8 ∧ p.index bins n field < 2^31 := by
  obtain ⟨n, _, defined, _⟩ := conversion hi rounded false x
  exact ⟨n, defined, (profileIndex ok lo hi site).2.2⟩

end MriVerification.ProfileConversion
