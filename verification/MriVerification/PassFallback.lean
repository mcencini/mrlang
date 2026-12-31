import MriVerification.PassOrdering

/-!
Fallback in cg (runtime/solvers.h). A line launch that declines fusion
writes only q. An older fused launch can publish PQ without differences.
In that case a second clear separates it from the replacement stencil.
Both k_near and a non-adding k_pass replace parts[blockIdx.x] via keep,
so each active slot must have a unique writer, even with no atomic add.
-/
set_option warningAsError true

namespace MriVerification.PassFallback

open StreamLifetime PassOrdering

structure Retry where
  initial : Ticket
  line : Ticket
  active : Round

/-- The active round publishes via curvature. If the line launch
published a provisional sum, its clear must be followed by a fresh
clear after the line launch. Otherwise the first clear suffices. -/
def validRetry (edges : List Wait) (provisional : Bool) (g : Retry) : Bool :=
  link edges g.initial g.line && valid edges g.active &&
    (if provisional then link edges g.line g.active.clear
     else decide (g.initial = g.active.clear) && link edges g.line g.active.publish)

variable {edges : List Wait} {g : Retry} {p : Snapshot} {provisional : Bool}

theorem reset (ok : validRetry edges true g) (sync : Respects p edges)
    (start : Begun p g.active.clear) : Done p g.initial ∧ Done p g.line := by
  simp only [validRetry, Bool.and_eq_true, if_true] at ok
  have line := ordered sync (before_of_link ok.2) start
  exact ⟨ordered sync (before_of_link ok.1.1) (begun_of_done line), line⟩

/-- The stencil can read q safely in both branches. -/
theorem ready (ok : validRetry edges provisional g) (sync : Respects p edges)
    (start : Begun p g.active.publish) :
    Done p g.initial ∧ Done p g.line ∧ Done p g.active.clear := by
  have checks := ok
  simp only [validRetry, Bool.and_eq_true] at checks
  have clear := initialized checks.1.2 sync start
  cases provisional with
  | true =>
    have prev := reset ok sync (begun_of_done clear)
    exact ⟨prev.1, prev.2, clear⟩
  | false =>
    simp only [Bool.false_eq_true, if_false, Bool.and_eq_true, decide_eq_true_eq] at checks
    exact ⟨checks.2.1.symm ▸ clear, ordered sync (before_of_link checks.2.2) start, clear⟩

/-- Arbitrary order of block stores. Each block replaces its own slot. -/
def keep {α : Type} (part : Nat → α) (old : Nat → α) (writes : List Nat) : Nat → α :=
  writes.foldl (fun bank b i => if i = b then part b else bank i) old

theorem kept {α : Type} (part old : Nat → α) (writes : List Nat) (i : Nat) :
    keep part old writes i = if i ∈ writes then part i else old i := by
  induction writes generalizing old with
  | nil => simp [keep]
  | cons b tail ih =>
    change keep part (fun j => if j = b then part b else old j) tail i = _
    rw [ih]
    by_cases h : i = b <;> simp [h]

def covers (capacity blocks reduceWidth turnWidth : Nat) (writes : List Nat) :=
  decide (0 < blocks ∧ blocks ≤ capacity ∧ reduceWidth = blocks ∧ turnWidth = blocks ∧
    writes.Perm (List.range blocks))

/-- All block-private stores are in bounds, including those outside
any one reader's particular access. No two hit the same location. -/
theorem private_slots {capacity blocks rwid twid writes}
    (ok : covers capacity blocks rwid twid writes) :
    writes.Nodup ∧ ∀ b ∈ writes, b < capacity := by
  simp only [covers, decide_eq_true_eq] at ok
  obtain ⟨_, bound, _, _, perm⟩ := ok
  exact ⟨perm.nodup_iff.mpr List.nodup_range,
    fun _ hb => Nat.lt_of_lt_of_le (List.mem_range.mp (perm.mem_iff.mp hb)) bound⟩

/-- The completed log is a contract on the replacement launch. Neither
consumer can read an unwritten suffix or a provisional contribution. -/
theorem replaced {capacity blocks rwid twid writes} {α : Type} (part old : Nat → α)
    (ok : validRetry edges provisional g) (sync : Respects p edges)
    (complete : Done p g.active.publish → covers capacity blocks rwid twid writes)
    {i : Nat} (read : (Begun p g.active.reduce ∧ i < rwid) ∨ (Begun p g.active.turn ∧ i < twid)) :
    i < capacity ∧ keep part old writes i = part i := by
  simp only [validRetry, Bool.and_eq_true] at ok
  have done := published ok.1.2 sync (read.imp And.left And.left)
  have cert := complete done
  simp only [covers, decide_eq_true_eq] at cert
  obtain ⟨_, bound, rfl, rfl, perm⟩ := cert
  have hi := read.elim And.right And.right
  have mem := perm.mem_iff.mpr (List.mem_range.mpr hi)
  exact ⟨Nat.lt_of_lt_of_le hi bound,
    by rw [kept, if_pos mem]⟩

theorem drained {next : Ticket} (ok : validRetry edges provisional g)
    (sync : Respects p edges) (release : link edges g.active.turn next) (start : Begun p next) :
    Done p g.initial ∧ Done p g.line ∧ Done p g.active.clear ∧ Done p g.active.publish ∧
      Done p g.active.reduce ∧ Done p g.active.turn := by
  have checks := ok
  simp only [validRetry, Bool.and_eq_true] at checks
  have retired := reuse checks.1.2 sync release start
  have prefixDone := ready ok sync (begun_of_done retired.2.1)
  exact ⟨prefixDone.1, prefixDone.2.1, retired⟩

-- Missing second clear, insufficient cross-stream wait, partial or
-- duplicate replacement, reader wider than the new sum.
example : ¬ validRetry [] true ⟨(0,0), (0,1), ⟨(0,0), (0,2), (0,3), (0,4)⟩⟩ := by decide
example : ¬ validRetry [((0,0),(1,0))] true
    ⟨(0,0), (0,1), ⟨(1,0), (1,1), (1,2), (1,3)⟩⟩ := by decide
example : validRetry [((0,1),(1,0))] true
    ⟨(0,0), (0,1), ⟨(1,0), (1,1), (1,2), (1,3)⟩⟩ := by decide
example : ¬ covers 1 2 2 2 [1,0] := by decide
example : ¬ covers 4 2 2 2 [0] := by decide
example : ¬ covers 4 2 2 2 [0,0] := by decide
example : ¬ covers 4 2 2 3 [1,0] := by decide

end MriVerification.PassFallback
