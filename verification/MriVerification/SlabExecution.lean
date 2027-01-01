/-!
Ownership of the committed prefix of a full-width slab in Step::visitParts.
The read window may overlap its successor. This proof assumes independent
places, a valid permutation and successful callbacks. Each stack copy owns
a separate result. Physical aliasing of unrelated buffers is not inferred.
-/
set_option warningAsError true

namespace MriVerification.SlabExecution

/-- At a visit with n places still outstanding, last - start = n - w. -/
def owned (n w : Nat) : Nat := if n = w then w else min w (n - w)

/-- The native start advances without passing last or overflowing int64.
An earlier write cannot change a location in the next seed window. -/
theorem advance {count start w i : Nat} (width : 0 < w)
    (room : start + w < count) (fits : count < 2^63)
    (writes : i < owned (count-start) w) :
    0 < owned (count-start) w ∧ owned (count-start) w ≤ w ∧
    start + owned (count-start) w ≤ count - w ∧
    start + owned (count-start) w < 2^63 ∧
    start + i < start + owned (count-start) w := by
  have earlier : count - start ≠ w := by omega
  simp only [owned, earlier, if_false] at *
  omega

/-- Count writes at relative position i. Fuel bounds the number of visits,
not the number of places returned by a successful callback. -/
def commits : Nat → Nat → Nat → Nat → Nat
  | 0, _, _, _ => 0
  | fuel+1, n, w, i =>
    (if i < owned n w then 1 else 0) +
    if n = w ∨ i < owned n w then 0
    else commits fuel (n - owned n w) w (i - owned n w)

/-- One write inside the requested axis, none outside, including the
overlap immediately before the final visit. -/
theorem coverage {fuel n w : Nat} (i : Nat) (width : 0 < w)
    (room : w ≤ n) (enough : n ≤ fuel) :
    commits fuel n w i = if i < n then 1 else 0 := by
  induction fuel generalizing n i with
  | zero => omega
  | succ fuel ih =>
    rw [commits]
    by_cases last : n = w
    · simp [owned, last]
    have bounds : 0 < owned n w ∧ owned n w ≤ n - w := by
      unfold owned
      split <;> omega
    by_cases here : i < owned n w
    · have inside : i < n := by omega
      simp [here, inside]
    simp only [last, here, or_self, if_false, Nat.zero_add]
    rw [ih _ (by omega) (by omega)]
    split <;> split <;> omega

end MriVerification.SlabExecution
