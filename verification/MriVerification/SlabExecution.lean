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

namespace MriVerification.SlabExecution.Wavefront

/- Step::Wavefront::walk (runtime/common/list.h), the cyclic branch.
Here wide = 2*w and s is the normalized shift. The guard checks both
strict inequalities *before* visit(3). All done[p] equal the current
iteration there. The visitor is _Sweep._pass (src/mrlang/_across.py).
We assume successful callbacks, separate cloned tensors, and a normal
operator local to the place. We do not assume disjoint shifted blocks
or that a requested padding source is available. -/

structure Cyclic (n w s : Nat) : Prop where
  width : 0 < w
  real : w ≤ n
  fits : n ≤ 2*w
  short : 2*w - n < w
  tail : s < 2*w - n
  head : w - s < 2*w - n

inductive Part where
  | block
  | other
  deriving DecidableEq

open Part

/-- The two push_back expressions, with j in [0,w). -/
def place (w s : Nat) : Part → Nat → Nat
  | block, j => (2*w - s + j) % (2*w)
  | other, j => w - s + j

def locate (w s p : Nat) : Part × Nat :=
  if p < w-s then (block, p+s)
  else if p < 2*w-s then (other, p-(w-s))
  else (block, p-(2*w-s))

variable {n w s : Nat}

private theorem wrap (h : Cyclic n w s) {j : Nat} (lane : j < w) :
    place w s block j = if j < s then 2*w-s+j else j-s := by
  obtain ⟨_, _, _, _, _, _⟩ := h
  simp only [place]
  split
  · exact Nat.mod_eq_of_lt (by omega)
  · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
    omega

/-- An emitted lane has a valid place and recovers its own identity.
Thus no two lanes, including across both callbacks, can write it. -/
theorem lane_identity (h : Cyclic n w s) (b : Part) {j : Nat} (lane : j < w) :
    place w s b j < 2*w ∧ locate w s (place w s b j) = (b, j) := by
  have turn := wrap h lane
  obtain ⟨_, _, _, _, _, _⟩ := h
  cases b
  · rw [turn]
    unfold locate
    split
    · rw [if_neg (by omega), if_neg (by omega)]
      simp
      omega
    · rw [if_pos (by omega)]
      simp
      omega
  · simp only [place, locate]
    rw [if_neg (by omega), if_pos (by omega)]
    simp
    omega

/-- Every place, including every padding destination n+p, occurs. -/
theorem covered (h : Cyclic n w s) {p : Nat} (inside : p < 2*w) :
    (locate w s p).2 < w ∧
    place w s (locate w s p).1 (locate w s p).2 = p := by
  have turn := @wrap n w s h
  obtain ⟨_, _, _, _, _, _⟩ := h
  unfold locate
  split
  · simp only [turn (j := p+s) (by omega)]
    split <;> omega
  split
  · simp only [place]
    omega
  · simp only [turn (j := p-(2*w-s)) (by omega)]
    split <;> omega

/-- For either native branch, p-n identifies one real owner, and no
different padding lane consumes that same owner's periodic copy. -/
theorem periodic_owner {wide p : Nat} (real : w ≤ n) (short : wide - n < w)
    (padding : n ≤ p) (inside : p < wide) :
    p-n < n ∧ p-n < wide-n ∧ n+(p-n) = p ∧
    ∀ q : Nat, n ≤ q → q-n = p-n → q = p := by
  refine ⟨by omega, by omega, by omega, ?_⟩
  intro q qpad same
  omega

/-- Neither block can go first without staging. Real place 0 belongs to
block, but its padding is in other. Real place w-s belongs to other,
but its padding is in block. Both witnesses exist for *every* cyclic guard. -/
theorem mutual_padding (h : Cyclic n w s) :
    0 < w-s ∧ w-s < 2*w-n ∧
    (locate w s 0).1 = block ∧ (locate w s n).1 = other ∧
    (locate w s (w-s)).1 = other ∧ (locate w s (n+(w-s))).1 = block := by
  obtain ⟨_, _, _, _, _, _⟩ := h
  simp only [locate, if_pos (show 0 < w-s by omega),
    if_neg (show ¬ n < w-s by omega), if_pos (show n < 2*w-s by omega),
    if_neg (show ¬ w-s < w-s by omega), if_pos (show w-s < 2*w-s by omega),
    if_neg (show ¬ n+(w-s) < w-s by omega),
    if_neg (show ¬ n+(w-s) < 2*w-s by omega)]
  exact ⟨by omega, by omega, trivial, trivial, trivial, trivial⟩

/-- The extra charge in walk::count is one full stage plus every
prefix copy. The native extent checks bound wide and all earlier
saved copies (at most one prefix per iteration) by INT64_MAX/8.
The peak expression and both lane numerators then fit signed int64. -/
theorem staging_bound (h : Cyclic n w s) {held saved j : Nat}
    (live : held ≤ n) (lane : j < w)
    (extent : 2*w ≤ (2^63-1)/8) (previous : saved ≤ (2^63-1)/8) :
    3*held + (saved + (w + (2*w-n))) + 3*w < 2^63 ∧
    2*w-s+j < 2^63 ∧ w-s+j < 2^63 ∧
    saved + (w + (2*w-n)) - (w + (2*w-n)) = saved := by
  obtain ⟨_, _, _, _, _, _⟩ := h
  omega

variable {α : Type}

/-- Keywise model of kept[i,p]. Values are arbitrary results of the
gradient update, including contributions of the current held[p].
The caller clones these, rather than retaining a view into held. -/
abbrev Kept (α : Type) := Nat → Nat → Option α

def prepare (n w s i : Nat) (part : Part) (source : Nat → α)
    (old : Kept α) : Kept α := fun k p =>
  if k = i ∧ p < 2*w-n ∧ (locate w s p).1 = part then some (source p)
  else old k p

/-- _step copies the prefix once and removes the entry before projection.
The consumer of p is the block containing n+p, not the one containing p. -/
def pop (n w s i : Nat) (part : Part) (old : Kept α) (k p : Nat) :
    Option α × Option α :=
  if k = i ∧ p < 2*w-n ∧ (locate w s (n+p)).1 = part then (old k p, none)
  else (none, old k p)

/-- Kind 3 stages other with no projection. The first kind 1 prepares
block, consumes its padding and projects. The second kind 1 uses the
stage without re-reading held, even when kind 2 has retired block.
Tuple fields are first read, second read and final retained value. -/
def trace (n w s i : Nat) (source : Nat → α) (old : Kept α) (k p : Nat) :
    Option α × Option α × Option α :=
  let stage := prepare n w s i other source old
  let both := prepare n w s i block source stage
  let first := pop n w s i block both
  let second := pop n w s i other (fun a b => (first a b).2)
  ((first k p).1, second k p)

/-- Each request receives its own current-iteration clone exactly once.
No stale value from a previous consumer, another iteration, or the
initial store can replace it. The lane witnesses tie both accesses to
the C++ loop, rather than assuming either callback sees that place. -/
theorem stable_source (h : Cyclic n w s) (i p : Nat) (wanted : p < 2*w-n)
    (source : Nat → α) (old : Kept α) :
    p < n ∧
    (locate w s p).2 < w ∧ place w s (locate w s p).1 (locate w s p).2 = p ∧
    (locate w s (n+p)).2 < w ∧
    place w s (locate w s (n+p)).1 (locate w s (n+p)).2 = n+p ∧
    trace n w s i source old i p =
      if (locate w s (n+p)).1 = block then (some (source p), none, none)
      else (none, some (source p), none) := by
  have real := h.real
  have short := h.short
  obtain ⟨a, b⟩ := covered h (p := p) (by omega)
  obtain ⟨c, d⟩ := covered h (p := n+p) (by omega)
  refine ⟨by omega, a, b, c, d, ?_⟩
  cases owner : (locate w s p).1 <;> cases user : (locate w s (n+p)).1 <;>
    simp [trace, prepare, pop, owner, user, wanted]

theorem untouched (n w s i k p : Nat) (source : Nat → α) (old : Kept α)
    (outside : k ≠ i ∨ 2*w-n ≤ p) :
    trace n w s i source old k p = (none, none, old k p) := by
  rcases outside with different | past
  · simp [trace, prepare, pop, different]
  · simp [trace, prepare, pop, Nat.not_lt_of_ge past]

/-- Concrete nonempty cycle. Without visit(3), the first pop at 7
would miss owner 2. With the stage, both directions succeed even
from an empty store. -/
theorem cycle_example :
    Cyclic 5 4 2 ∧
    pop 5 4 2 0 block (prepare 5 4 2 0 block id (fun _ _ => none)) 0 2 = (none, none) ∧
    trace 5 4 2 0 id (fun _ _ => none) 0 2 = (some 2, none, none) ∧
    trace 5 4 2 0 id (fun _ _ => none) 0 0 = (none, some 0, none) := by
  exact ⟨⟨by decide, by decide, by decide, by decide, by decide, by decide⟩,
    by decide, by decide, by decide⟩

end MriVerification.SlabExecution.Wavefront
