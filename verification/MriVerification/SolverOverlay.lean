import Std.Tactic

/-!
The temporal guard of Compiled::below in runtime/common/list.h.
A solver may lend one or two of its work cells to another cell.
All spans are closed intervals of step numbers. A singleton at the
solve is deliberately invisible to the native two-sided mask. Prove
why this is safe only when the borrower has no such singleton.
-/

set_option warningAsError true

namespace MriVerification.SolverOverlay

structure Span where
  start : Int
  stop : Int

def Live (s : Span) (t : Int) := s.start ≤ t ∧ t ≤ s.stop

/-- Bits 0 and 1 designate uses strictly before and after the solve.
Bit 2 blocks sharing. A singleton at the solve contributes no bits. -/
def side (solve : Int) (s : Span) : Nat :=
  if s.stop < solve then 1 else if s.start > solve then 2
  else if s.start = s.stop then 0 else 4

def sides (solve : Int) : List Span → Nat
  | [] => 0
  | s :: rest => side solve s ||| sides solve rest

/-- OR-ing two work-cell masks checks the union of their lifetimes. -/
theorem combine (solve : Int) (p q : List Span) :
    sides solve (p ++ q) = sides solve p ||| sides solve q := by
  induction p with
  | nil => simp [sides]
  | cons a rest ih => simp only [List.cons_append, sides, ih, Nat.or_assoc]

/-- The arithmetic and bitwise tests in lies. Fixed and size checks
only narrow the set that passes this test. -/
def Fits (own there : Nat) : Prop :=
  own ≠ 0 ∧ own + there ≤ 3 ∧ own &&& there = 0

/-- Each set bit of each interval survives the whole-cell scan. -/
theorem included (solve : Int) (s : Span) (spans : List Span) (k : Nat)
    (member : s ∈ spans) (bit : (side solve s).testBit k = true) :
    (sides solve spans).testBit k = true := by
  induction spans with
  | nil => simp at member
  | cons a rest ih =>
    rw [sides, Nat.testBit_or, Bool.or_eq_true]
    rcases List.mem_cons.mp member with h | h
    · exact Or.inl (h ▸ bit)
    · exact Or.inr (ih h)

/-- The native sum guard rejects any lender including a blocked
or already lent cell. Additional cells cannot clear the blocker. -/
theorem blocked (own more : Nat) : ¬ Fits own (more ||| 4) := by
  have h : 4 ≤ more ||| 4 := Nat.right_le_or
  unfold Fits
  omega

theorem live_side (solve t : Int) (s : Span) (spans : List Span)
    (member : s ∈ spans) (live : Live s t) (small : sides solve spans ≤ 3) :
    (t < solve ∧ (sides solve spans).testBit 0 = true) ∨
    (t > solve ∧ (sides solve spans).testBit 1 = true) ∨
    (s.start = solve ∧ s.stop = solve ∧ t = solve) := by
  unfold Live at live
  by_cases before : s.stop < solve
  · exact Or.inl ⟨by omega, included solve s spans 0 member (by
      rw [side, if_pos before]
      decide)⟩
  by_cases after : s.start > solve
  · right
    left
    exact ⟨by omega, included solve s spans 1 member (by
      rw [side, if_neg before, if_pos after]
      decide)⟩
  by_cases single : s.start = s.stop
  · omega
  have bit := included solve s spans 2 member (by
    rw [side, if_neg before, if_neg after, if_neg single]
    decide)
  rw [Nat.testBit_lt_two_pow (by omega : sides solve spans < 2 ^ 2)] at bit
  contradiction

/-- A candidate born at the solve would have to be written there
and thus marked fixed. State this input obligation explicitly. The
lender may have a singleton at the solve, as do the CG work vectors. -/
theorem disjoint (solve t : Int) (a b : Span) (own there : List Span)
    (fits : Fits (sides solve own) (sides solve there))
    (borrower : a ∈ own) (lender : b ∈ there)
    (unfixed : a.start = solve → a.stop ≠ solve)
    (live : Live a t) : ¬ Live b t := by
  intro other
  rcases fits with ⟨_, size, clear⟩
  have conflict (i : Nat) (x : (sides solve own).testBit i = true)
      (y : (sides solve there).testBit i = true) : False := by
    have both := Nat.testBit_and (sides solve own) (sides solve there) i
    simp [clear, x, y] at both
  rcases live_side solve t a own borrower live (by omega) with x | x | x
  · rcases live_side solve t b there lender other (by omega) with y | y | y
    · exact conflict 0 x.2 y.2
    · omega
    · omega
  · rcases live_side solve t b there lender other (by omega) with y | y | y
    · omega
    · exact conflict 1 x.2 y.2
    · omega
  · exact unfixed x.1 x.2.1

/-- Dropping the fixed-cell check would admit a borrower with one
ordinary use before the solve and a second use at the solve itself. -/
example :
    Fits (sides 1 [⟨0, 0⟩, ⟨1, 1⟩]) (sides 1 [⟨1, 1⟩]) ∧ Live ⟨1, 1⟩ 1 := by
  unfold Fits Live
  decide

end MriVerification.SolverOverlay

/-- info: 'MriVerification.SolverOverlay.combine' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SolverOverlay.combine

/-- info: 'MriVerification.SolverOverlay.included' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SolverOverlay.included

/-- info: 'MriVerification.SolverOverlay.blocked' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SolverOverlay.blocked

/-- info: 'MriVerification.SolverOverlay.live_side' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SolverOverlay.live_side

/-- info: 'MriVerification.SolverOverlay.disjoint' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SolverOverlay.disjoint
