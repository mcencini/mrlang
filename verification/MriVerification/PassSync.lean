import MriVerification.StreamLifetime

/-!
Shared room of mrlang_lines::Last::total. A snapshot has one sequential
timeline per lane. Position 0 is prior tile use, 1 publishes one double
per lane and each following position combines two partial sums. All lanes
participate in each barrier, including lanes with no arithmetic left.
-/
set_option warningAsError true

namespace MriVerification.PassSync

open StreamLifetime

def width (threads : Nat) : Nat → Nat
  | 0 => threads
  | k + 1 => (width threads k + 1) / 2

/-- Rounds observed by the host probe include the barrier before publish. -/
def complete (threads : Nat) : Nat → Bool
  | 0 => false
  | k + 1 => decide (width threads k = 1 ∧ (k = 0 ∨ width threads (k - 1) > 1))

theorem shrinks {n k} (h : 1 < width n k) :
    0 < width n (k + 1) ∧ width n (k + 1) < width n k := by
  rw [width]
  omega

/-- Phase 0 publishes at position 1. In phase k+1, each performing
lane reads its own slot and an upper slot, and only writes its own.
For an odd width the untouched middle slot carries to the next phase. -/
def Uses (n : Nat) : Nat → Nat → Nat → Prop
  | 0, lane, slot => slot = lane
  | k + 1, lane, slot =>
    lane < width n k / 2 ∧ (slot = lane ∨ slot = lane + width n (k + 1))

theorem bounded {n phase lane slot} (hl : lane < n) (h : Uses n phase lane slot) :
    slot < n := by
  have le : ∀ k, width n k ≤ n := by
    intro k
    induction k with
    | zero => exact Nat.le_refl _
    | succ k ih => rw [width]; omega
  cases phase with
  | zero => rw [Uses] at h; omega
  | succ k =>
    rw [Uses, width] at h
    have := le k
    omega

/-- There is no last barrier before lane zero reads room[0] again.
At completion no other lane can still use the room in the final phase. -/
theorem terminal {n k lane slot} (hl : lane < n) (done : complete n (k + 1))
    (h : Uses n k lane slot) : lane = 0 := by
  simp only [complete, decide_eq_true_eq] at done
  cases k with
  | zero => rw [width] at done; omega
  | succ k =>
    rw [Uses] at h
    rw [width] at done
    omega

/-- The gate must be supplied by a uniform block barrier with visibility
of prior shared-memory operations. The two lanes can be distinct. -/
def Joined (s : Snapshot) (n : Nat) : Prop :=
  ∀ (k a b : Nat), a < n → b < n → Begun s (b, k + 1) → Done s (a, k)

def Active (s : Snapshot) (lane pos : Nat) := Begun s (lane, pos) ∧ ¬ Done s (lane, pos)

/-- Before any lane can overwrite a tile with its sum, every previous
user has completed its tile accesses. -/
theorem reuse {s n a b} (join : Joined s n) (ha : a < n) (hb : b < n)
    (start : Begun s (b, 1)) : Done s (a, 0) :=
  join 0 a b ha hb start

private theorem ordered {s n a b p q} (join : Joined s n) (ha : a < n) (hb : b < n)
    (left : Active s a (p + 1)) (right : Active s b (q + 1)) : q ≤ p := by
  have fin := join q a b ha hb right.1
  change q < s.finished a at fin
  have openLeft : ¬ p + 1 < s.finished a := left.2
  omega

/-- At every snapshot respecting the barriers, active uses of the same
double must be by the same lane in the same phase. -/
theorem exclusive {s n a b p q slot} (join : Joined s n) (ha : a < n) (hb : b < n)
    (left : Active s a (p + 1)) (right : Active s b (q + 1))
    (x : Uses n p a slot) (y : Uses n q b slot) : p = q ∧ a = b := by
  have eq := Nat.le_antisymm (ordered join hb ha right left) (ordered join ha hb left right)
  subst q
  refine ⟨rfl, ?_⟩
  cases p with
  | zero => rw [Uses] at x y; omega
  | succ k =>
    rw [Uses, width] at x y
    omega

-- Without the second barrier, lane zero can read slot one while lane
-- one is still publishing it. Both individual timelines are legal.
private def early : Snapshot where
  started a := if a = 0 then 3 else 2
  finished a := if a = 0 then 2 else 1
  submitted := by intro a; split <;> decide
  serial := by intro a; split <;> decide

example : Active early 0 2 ∧ Active early 1 1 ∧ Uses 2 1 0 1 ∧ Uses 2 0 1 1 ∧
    ¬ Joined early 2 := by
  refine ⟨?_, ?_, ?_, ?_, fun h => ?_⟩
  · simp [Active, Begun, Done, early]
  · simp [Active, Begun, Done, early]
  · simp [Uses, width]
  · rfl
  · have := h 1 1 0 (by decide) (by decide) (by simp [Begun, early])
    simp [Done, early] at this

end MriVerification.PassSync
