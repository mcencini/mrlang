import MriVerification.ProfileStore

/-! The quotient/remainder partition and work-stealing tickets in
runtime/cpu/threads.cpp. Atomic fetch-adds on each zero-initialized counter
are numbered from zero in their modification order. -/
set_option warningAsError true

namespace MriVerification.ProfileShares

def start (count n k : Nat) := k * (count / n) + min k (count % n)

def size (count n k : Nat) := count / n + if k < count % n then 1 else 0

def step (s : Nat) := (s + 8 - 1) / 8

def owns (count n k i : Nat) :=
  start count n k ≤ i ∧ i < start count n k + size count n k

theorem adjacent (count n k : Nat) :
    start count n (k+1) = start count n k + size count n k := by
  unfold start size
  rw [Nat.succ_mul]
  split <;> omega

private theorem mono {k j : Nat} (h : k ≤ j) (count n : Nat) :
    start count n k ≤ start count n j := by
  unfold start
  have := Nat.mul_le_mul_right (count / n) h
  omega

private theorem finish (count : Nat) {n : Nat} (pos : 0 < n) :
    start count n n = count := by
  unfold start
  rw [Nat.min_eq_right (Nat.le_of_lt (Nat.mod_lt count pos)), Nat.div_add_mod]

/-- Every in-range item has an owner, including when there are fewer
items than threads. -/
theorem partition {count n i : Nat} (pos : 0 < n) (valid : i < count) :
    ∃ k, k < n ∧ owns count n k i := by
  have find (j : Nat) : i < start count n j → ∃ k, k < j ∧ owns count n k i := by
    induction j with
    | zero => simp [start]
    | succ j ih =>
      intro hi
      by_cases earlier : i < start count n j
      · obtain ⟨k, lt, own⟩ := ih earlier
        exact ⟨k, by omega, own⟩
      · rw [adjacent] at hi
        exact ⟨j, by omega, by omega, hi⟩
  apply find
  rw [finish count pos]
  exact valid

theorem unique {count n i k j : Nat} (a : owns count n k i)
    (b : owns count n j i) : k = j := by
  unfold owns at *
  rw [← adjacent] at a b
  rcases Nat.lt_trichotomy k j with lt | eq | gt
  · have := mono (show k + 1 ≤ j from lt) count n
    omega
  · exact eq
  · have := mono (show j + 1 ≤ k from gt) count n
    omega

/-- The nonempty EPG loop uses at most 2⁶⁰ group indices. -/
theorem countBound {s : ProfileStore.Layout} (ok : s.accepts)
    {v : Nat} (width : 2*v < 2^63) :
    s.upper v + 1 ≤ 2^60 := by
  obtain ⟨sizes, shift, _⟩ := of_decide_eq_true ok
  unfold ProfileStore.Layout.upper
  split
  · decide
  · rw [Nat.shiftRight_eq_div_pow, ← shift]
    exact (Nat.div_lt_iff_lt_mul (by omega : 0 < s.lanes)).mpr (by omega)

/-- At most eight useful tickets and one failed fetch per participant
per share. Under this bound the post-increment counter fits uint64_t
even for the largest EPG launch. -/
theorem noWrap {count n k ticket : Nat} (items : count ≤ 2^60)
    (threads : n ≤ 2^31) (attempts : ticket < n + 8) :
    (ticket + 1) * step (size count n k) < 2^64 := by
  have lim : step (size count n k) ≤ count / n + 1 := by
    have small (m : Nat) : step m ≤ m := by unfold step; omega
    apply Nat.le_trans (small _)
    unfold size
    split <;> omega
  have bound := Nat.mul_le_mul (show ticket + 1 ≤ n + 8 from attempts) lim
  rw [Nat.add_mul n 8, Nat.mul_add n, Nat.mul_one] at bound
  have := Nat.div_add_mod count n
  have := Nat.div_le_self count n
  omega

/-- The pre-increment value returned by a wrapping fetch-add is exact
and adding one step gives the next ticket without wrapping. -/
theorem counter {count n k ticket : Nat} (items : count ≤ 2^60)
    (threads : n ≤ 2^31) (attempts : ticket < n + 8) :
    let d := step (size count n k)
    ticket*d % 2^64 = ticket*d ∧ (ticket*d + d) % 2^64 = (ticket+1)*d := by
  have bound := noWrap (k := k) items threads attempts
  rw [Nat.succ_mul] at bound
  dsimp only
  rw [Nat.succ_mul, Nat.mod_eq_of_lt bound, Nat.mod_eq_of_lt (by omega)]
  exact ⟨rfl, rfl⟩

/-- The first failed ticket can occur earlier for small shares. -/
theorem useful {s ticket : Nat} (success : ticket * step s < s) : ticket < 8 := by
  have rounded : s ≤ 8 * step s := by unfold step; omega
  by_cases done : 8 ≤ ticket
  · have := Nat.mul_le_mul_right (step s) done
    omega
  · omega

/-- A successful atomic ticket has a half-open interval clipped at the
end of its share. -/
def segment (count n k ticket i : Nat) :=
  let s := size count n k
  let atWord := ticket * step s
  atWord < s ∧ start count n k + atWord ≤ i ∧
    i < start count n k + min (atWord + step s) s

theorem covered {count n k i : Nat} (a : owns count n k i) :
    ∃ ticket, ticket < 8 ∧ segment count n k ticket i := by
  let d := step (size count n k)
  unfold owns at a
  have bounds : 0 < d ∧ size count n k ≤ 8*d := by unfold d step; omega
  let relative := i - start count n k
  have div := Nat.div_add_mod relative d
  rw [Nat.mul_comm d] at div
  have rem := Nat.mod_lt relative bounds.1
  have within : relative / d < 8 :=
    (Nat.div_lt_iff_lt_mul bounds.1).mpr (by unfold relative; omega)
  refine ⟨relative / d, within, ?_⟩
  unfold segment
  dsimp only
  unfold d relative at *
  omega

private theorem member {count n k t i : Nat} (a : segment count n k t i) :
    owns count n k i := by
  unfold owns
  unfold segment at a
  dsimp only at a
  omega

theorem inRange {count n k t i : Nat} (valid : k < n)
    (a : segment count n k t i) : i < count := by
  have own := (member a).2
  rw [← adjacent] at own
  have bound := mono (show k + 1 ≤ n from valid) count n
  rw [finish count (by omega : 0 < n)] at bound
  omega

theorem exclusive {count n k j t u i : Nat} (a : segment count n k t i)
    (b : segment count n j u i) : k = j ∧ t = u := by
  have eq := unique (member a) (member b)
  subst j
  refine ⟨rfl, ?_⟩
  unfold segment at a b
  dsimp only at a b
  rcases Nat.lt_trichotomy t u with lt | eq | gt
  · have h := Nat.mul_le_mul_right (step (size count n k)) lt
    rw [Nat.succ_mul] at h
    omega
  · exact eq
  · have h := Nat.mul_le_mul_right (step (size count n k)) gt
    rw [Nat.succ_mul] at h
    omega

/-- Distinct tickets cannot target the same EPG output byte. -/
theorem signal {s : ProfileStore.Layout} (ok : s.accepts)
    {x y : ProfileStore.Write} {v rows stride count n k j t u : Nat}
    (a : x.active s v rows) (b : y.active s v rows)
    (pitch : rows = 1 ∨ 2*v ≤ stride)
    (left : segment count n k t x.group) (right : segment count n j u y.group)
    (same : x.addr s stride = y.addr s stride) : k = j ∧ t = u := by
  have eq := ProfileStore.exclusive ok a b pitch same
  subst y
  exact exclusive left right

end MriVerification.ProfileShares
