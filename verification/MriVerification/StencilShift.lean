import MriVerification.StencilClamp

/-!
The other two modes of offsetIndex in LowerToLinalg.cpp. Model a single
positive axis. The C++ displacement is reduced before reversal. Negating
the original delta in a specification below is mathematical integer
arithmetic only, including for the most negative signed displacement.
-/

set_option warningAsError true

namespace MriVerification.StencilShift

open StencilClamp (bits)

/-- The zero-exterior displacement, including the empty-term sentinel. -/
def clip (n delta : Int) := min n (max (-n) delta)

/-- The selected coordinate is extracted even if the mask rejects the term. -/
def zeroIndex (m n i delta : Int) : Int × Bool :=
  let u := bits m (i + clip n delta)
  if u < n then (u, true) else (0, false)

theorem clip_reverse (n delta : Int) (hn : 0 < n) :
    -n ≤ clip n delta ∧ clip n delta ≤ n ∧ clip n (-delta) = -clip n delta := by
  unfold clip
  omega

theorem zero_spec (m n i delta : Int) (width : 2 * n < m)
    (hi : 0 ≤ i) (lt : i < n) :
    zeroIndex m n i delta =
      if 0 ≤ i + delta ∧ i + delta < n then (i + delta, true) else (0, false) := by
  dsimp [zeroIndex, bits, clip]
  repeat' first | omega | rfl | split | simp only [Prod.mk.injEq, and_true]

theorem zero_safe (m n i delta : Int) (width : 2 * n < m)
    (hi : 0 ≤ i) (lt : i < n) :
    0 ≤ (zeroIndex m n i delta).1 ∧ (zeroIndex m n i delta).1 < n := by
  rw [zero_spec m n i delta width hi lt]
  split <;> simp only <;> omega

theorem zero_transpose (m n i j delta : Int) (width : 2 * n < m)
    (hi : 0 ≤ i) (li : i < n) (hj : 0 ≤ j) (lj : j < n) :
    zeroIndex m n i delta = (j, true) ↔ zeroIndex m n j (-delta) = (i, true) := by
  rw [zero_spec m n i delta width hi li, zero_spec m n j (-delta) width hj lj]
  split <;> split <;> simp <;> omega

/-- Int.tmod, like C++ remainder, truncates the quotient toward zero. -/
def normalize (n d : Int) := if d < 0 then d + n else d

def periodic (n i delta : Int) :=
  let u := i + normalize n (delta.tmod n)
  if u < n then u else u - n

theorem periodic_reverse (n delta : Int) (hn : 0 < n) :
    -n < delta.tmod n ∧ delta.tmod n < n ∧ (-delta).tmod n = -delta.tmod n := by
  have neg := Int.tmod_lt_of_pos (-delta) hn
  rw [Int.neg_tmod] at neg
  exact ⟨by omega, Int.tmod_lt_of_pos delta hn, Int.neg_tmod delta n⟩

theorem normalize_eq (n delta : Int) (hn : 0 < n) :
    normalize n (delta.tmod n) = delta % n := by
  have lo := Int.emod_nonneg delta (by omega : n ≠ 0)
  have hi := Int.emod_lt_of_pos delta hn
  unfold normalize
  have h := Int.natAbs_of_nonneg (by omega : 0 ≤ n)
  rw [Int.tmod_eq_emod]
  split <;> split <;> omega

theorem periodic_safe (m n i delta : Int) (width : 2 * n < m)
    (hi : 0 ≤ i) (lt : i < n) :
    let u := i + normalize n (delta.tmod n)
    0 ≤ u ∧ u < m ∧ 0 ≤ periodic n i delta ∧ periodic n i delta < n := by
  have lo := Int.emod_nonneg delta (by omega : n ≠ 0)
  have up := Int.emod_lt_of_pos delta (by omega : 0 < n)
  dsimp [periodic]
  rw [normalize_eq n delta (by omega)]
  split <;> omega

theorem periodic_eq (n i delta : Int) (hi : 0 ≤ i) (lt : i < n) :
    periodic n i delta = (i + delta) % n := by
  have lo := Int.emod_nonneg delta (by omega : n ≠ 0)
  have up := Int.emod_lt_of_pos delta (by omega : 0 < n)
  unfold periodic
  rw [normalize_eq n delta (by omega), ← Int.add_emod_emod i delta n]
  dsimp
  split
  · exact (Int.emod_eq_of_lt (by omega) (by omega)).symm
  · suffices (i + delta % n - n) % n = (i + delta % n) % n by
      rw [← this]
      exact (Int.emod_eq_of_lt (by omega) (by omega)).symm
    rw [← Int.add_emod_self (a := i + delta % n - n) (b := n)]
    simp

theorem periodic_inverse (n i delta : Int) (hi : 0 ≤ i) (lt : i < n) :
    periodic n (periodic n i delta) (-delta) = i := by
  have ⟨_, _, lo, up⟩ := periodic_safe (2*n+1) n i delta (by omega) hi lt
  rw [periodic_eq n _ _ lo up, periodic_eq n i delta hi lt, Int.emod_add_emod,
      Int.add_neg_cancel_right, Int.emod_eq_of_lt hi lt]

theorem periodic_transpose (n i j delta : Int) (hi : 0 ≤ i) (li : i < n)
    (hj : 0 ≤ j) (lj : j < n) :
    periodic n i delta = j ↔ periodic n j (-delta) = i := by
  constructor
  · intro h
    rw [← h, periodic_inverse n i delta hi li]
  · intro h
    have rev := periodic_inverse n j (-delta) hj lj
    rw [Int.neg_neg, h] at rev
    exact rev

end MriVerification.StencilShift
