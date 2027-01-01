import Std.Tactic

/-!
The joint-covariance panels of mrlang::budget::propagation (#230).
There are n outputs and s slots for source gradients, including the
current column. Each pullback is assumed to denote the same deterministic
function of its seed on the recorded primal. No claim about allocator
overhead, autograd's graph or workspace inside a pullback.
-/

set_option warningAsError true

namespace MriVerification.Propagation

def stop (n s a : Nat) : Nat := if n - a ≤ s then n else a + s - 1

/-- All rows of the last panel fit. Earlier panels reserve one slot
for a column beyond their last row. -/
theorem live (n s a : Nat) (room : 2 ≤ s) (active : a < n) :
    a < stop n s a ∧ stop n s a ≤ n ∧
    stop n s a - a + (if stop n s a < n then 1 else 0) ≤ s := by
  unfold stop
  split <;> split <;> omega

/-- The panel [a,b) visits column j from a to n-1, multiplying it
by the gradients of rows it holds so far. -/
def visit (n a b i j : Nat) : Nat :=
  if a ≤ j ∧ j < n ∧ a ≤ i ∧ i < b ∧ i ≤ j then 1 else 0

def visits (n s i j : Nat) : Nat → Nat → Nat
  | 0, _ => 0
  | fuel + 1, a =>
    if a < n then
      visit n a (stop n s a) i j + visits n s i j fuel (stop n s a)
    else 0

/-- Each upper-triangular covariance is produced exactly once. No
diagonal can contribute twice, including to a diagnostic direction. -/
theorem cover (n s i j fuel a : Nat) (room : 2 ≤ s) (enough : n - a ≤ fuel) :
    visits n s i j fuel a = if a ≤ i ∧ i ≤ j ∧ j < n then 1 else 0 := by
  induction fuel generalizing a with
  | zero =>
    simp only [visits]
    split <;> omega
  | succ k ih =>
    rw [visits]
    split
    · rename_i h
      have b := live n s a room h
      rw [ih _ (by omega)]
      unfold visit
      split <;> split <;> split <;> omega
    · split <;> omega

/-- Full lane groups in the order submitted to the native moment update. -/
def groups (w : Nat) : Nat → List Nat
  | 0 => []
  | k + 1 => groups w k ++ List.range' (w * k) w

theorem groups_eq (w k : Nat) : groups w k = List.range' 0 (w * k) := by
  induction k with
  | zero => simp [groups]
  | succ k ih =>
    rw [groups, ih, Nat.mul_succ]
    simpa using List.range'_append_1 (s := 0) (m := w * k) (n := w)

/-- Assuming independent pullbacks give the same lane values, grouping
preserves the *ordered* updates of any moment accumulator. The scalar
remainder follows the last full group. Diagnostic draw n is excluded. -/
theorem probes {α : Type} (step : α → Nat → α) (init : α) (w n : Nat) :
    (List.range' (w * (n / w)) (n % w)).foldl step ((groups w (n / w)).foldl step init) =
    (List.range' 0 n).foldl step init := by
  rw [← List.foldl_append, groups_eq]
  have h := List.range'_append_1 (s := 0) (m := w * (n / w)) (n := n % w)
  rw [Nat.zero_add, Nat.div_add_mod] at h
  rw [h]

end MriVerification.Propagation
