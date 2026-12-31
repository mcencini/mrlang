import Std.Tactic

/-!
Byte counts for the CPU least-squares planner, in natural numbers.
These statements concern the declared arrays, assuming the sizes supplied
to the planner include all arrays one wants to charge.
-/
set_option warningAsError true

namespace MriVerification.SolverPanels

/-- A plan pays a fixed cost plus a constant cost per independent block. -/
def tile (sites base panel cap : Nat) : Nat :=
  min (min 1024 sites) ((cap - base) / panel)

/-- A positive candidate fits exactly when it is below the planner's
selected width. Positive width matters when subtraction saturates. -/
theorem admissible {sites base panel cap k : Nat} (hp : 0 < panel) (hk : 0 < k) :
    k ≤ tile sites base panel cap ↔
      k ≤ 1024 ∧ k ≤ sites ∧ base + k * panel ≤ cap := by
  unfold tile
  rw [Nat.le_min, Nat.le_min, Nat.le_div_iff_mul_le hp]
  have pos := Nat.mul_pos hk hp
  omega

/-- The selected width is nonzero and its modeled peak fits whenever
the one-block admission test passed. -/
theorem selected {sites base panel cap : Nat} (hs : 0 < sites)
    (hp : 0 < panel) (room : base + panel ≤ cap) :
    0 < tile sites base panel cap ∧ base + tile sites base panel cap * panel ≤ cap := by
  have one : 1 ≤ tile sites base panel cap :=
    (admissible hp (by decide : 0 < 1)).mpr ⟨by decide, hs, by simpa using room⟩
  exact ⟨one, ((admissible hp one).mp (Nat.le_refl _)).2.2⟩

/-- Width is maximal even if the remaining bytes are not a multiple of
one panel. A constant-width memory-priority plan is separate. -/
theorem next_rejected {sites base panel cap : Nat} (hp : 0 < panel)
    (more : tile sites base panel cap < min 1024 sites) :
    cap < base + (tile sites base panel cap + 1) * panel := by
  have limits := Nat.le_min.mp more
  have h := admissible (sites := sites) (base := base) (cap := cap) hp
    (Nat.succ_pos (tile sites base panel cap))
  apply Nat.lt_of_not_ge
  intro fit
  exact Nat.not_succ_le_self _ (h.mpr ⟨limits.1, limits.2, fit⟩)

/-- Paired CG with both recurrences on the smaller side. The final
wide-system residual check and the recurrence are sequential. -/
def compact (s l : Nat) : Nat := max (4*s + l) (3*l + s)

theorem compact_fits (s l cap : Nat) :
    compact s l ≤ cap ↔ 4*s + l ≤ cap ∧ 3*l + s ≤ cap := by
  exact Nat.max_le

/-- For distinct positive vector lengths, the reduction in the worst
orientation is the smaller of the two slacks. -/
theorem savings {s l : Nat} (ordered : s ≤ l) :
    compact s l + min (3 * (l - s)) l = 4*l + s := by
  unfold compact
  omega

end MriVerification.SolverPanels

/-- info: 'MriVerification.SolverPanels.admissible' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SolverPanels.admissible

/-- info: 'MriVerification.SolverPanels.selected' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SolverPanels.selected

/-- info: 'MriVerification.SolverPanels.next_rejected' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SolverPanels.next_rejected

/-- info: 'MriVerification.SolverPanels.compact_fits' depends on axioms: [propext] -/
#guard_msgs in
#print axioms MriVerification.SolverPanels.compact_fits

/-- info: 'MriVerification.SolverPanels.savings' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.SolverPanels.savings
