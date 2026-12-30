import Std.Tactic

/-!
One positive axis of mri.stencil. The forward map clamps at the two
endpoints. Its transpose enumerates a half-open interval of sources.
Model the index operations in LowerToLinalg.cpp, including a possible
unsigned wrap of a negative shift. All other arithmetic here is exact.
-/

set_option warningAsError true

namespace MriVerification.StencilClamp

/-- Mathematical specification, before clipping the offset. -/
def clamp (n x : Int) : Int := min (n - 1) (max 0 x)

/-- stencilStep clips before reversing, so even INT64_MIN can be used. -/
def step (n delta : Int) : Int :=
  if n = 1 then 0 else min n (max (-n) delta)

/-- Unsigned representation of a sum known to lie in [-n, 2n). -/
def bits (modulus x : Int) : Int := if x < 0 then x + modulus else x

/-- offsetIndex in clamp mode. -/
def forward (modulus n j delta : Int) : Int :=
  let d := step n delta
  let shifted := bits modulus (j + d)
  if shifted < n then shifted else if d < 0 then 0 else n - 1

/-- clampPreimage with the reversed shift. A zero shift denotes the
unshifted singleton in emitStencil, where the actual loop is elided. -/
def bounds (modulus n i delta : Int) : Int × Int :=
  let d := -(step n delta)
  let shifted := bits modulus (i + d)
  let first := if shifted < n then shifted else if d > 0 then n else 0
  let stop := if shifted < n then shifted + 1 else first
  if d > 0 then (if i = 0 then 0 else first, stop)
  else (first, if i = n - 1 then n else stop)

theorem step_safe (n delta : Int) (hn : 0 < n) :
    -n ≤ step n delta ∧ step n delta ≤ n := by
  unfold step
  split <;> omega

/-- A signed input index and bounded displacement fit in an unsigned
word after at most one wrap. The increment fits whenever selected. -/
theorem index_safe (m n i d : Int) (width : 2 * n < m)
    (hi : 0 ≤ i) (lt : i < n) (lo : -n ≤ d) (up : d ≤ n) :
    0 ≤ bits m (i + d) ∧ bits m (i + d) < m ∧
    (bits m (i + d) < n ↔ 0 ≤ i + d ∧ i + d < n) ∧
    (bits m (i + d) < n → bits m (i + d) + 1 < m) := by
  unfold bits
  split <;> omega

theorem bits_eq_mod (m n i d : Int) (width : 2 * n < m)
    (hi : 0 ≤ i) (lt : i < n) (lo : -n ≤ d) (up : d ≤ n) :
    bits m (i + d) = (i + d) % m := by
  unfold bits
  split
  · rw [← Int.add_emod_self (a := i + d) (b := m)]
    exact (Int.emod_eq_of_lt (by omega) (by omega)).symm
  · exact (Int.emod_eq_of_lt (by omega) (by omega)).symm

theorem forward_eq (m n j delta : Int) (width : 2 * n < m)
    (hj : 0 ≤ j) (lt : j < n) :
    forward m n j delta = clamp n (j + delta) := by
  dsimp [forward, bits, step, clamp]
  repeat' first | omega | split

theorem bounds_safe (m n i delta : Int) (width : 2 * n < m)
    (hi : 0 ≤ i) (lt : i < n) :
    let b := bounds m n i delta
    0 ≤ b.1 ∧ b.1 ≤ b.2 ∧ b.2 ≤ n := by
  have limits := step_safe n delta (by omega)
  dsimp [bounds, bits]
  repeat' first | omega | split <;> try simp only

/-- The inverse image includes each aliased point, and no other point.
No in-bounds hypothesis on the loop variable j is needed. -/
theorem preimage (m n i j delta : Int) (width : 2 * n < m)
    (hi : 0 ≤ i) (lt : i < n) :
    let b := bounds m n i delta
    b.1 ≤ j ∧ j < b.2 ↔ 0 ≤ j ∧ j < n ∧ clamp n (j + delta) = i := by
  dsimp [bounds, bits, step, clamp]
  repeat' first | omega | split <;> try simp only

theorem forward_safe (m n j delta : Int) (width : 2 * n < m)
    (hj : 0 ≤ j) (lt : j < n) :
    0 ≤ forward m n j delta ∧ forward m n j delta < n := by
  rw [forward_eq m n j delta width hj lt]
  unfold clamp
  omega

theorem transpose (m n i j delta : Int) (width : 2 * n < m)
    (hi : 0 ≤ i) (lt : i < n) (hj : 0 ≤ j) (lj : j < n) :
    let b := bounds m n i delta
    b.1 ≤ j ∧ j < b.2 ↔ forward m n j delta = i := by
  have inv := preimage m n i j delta width hi lt
  rw [forward_eq m n j delta width hj lj]
  simpa only [hj, lj, true_and] using inv

end MriVerification.StencilClamp
