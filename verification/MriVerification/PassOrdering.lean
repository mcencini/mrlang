import MriVerification.PassAtomic
import MriVerification.StreamLifetime

/-!
The plain fused CG path uses one PQ bank. A ticket denotes an enqueued
command, including every block of its launch. The turn pass still reads
PQ after reduce. A successful turn must retire before the next clear.
Assume exclusive use between generations, visibility on completion, and
the indicated waits on the actual event generations.
-/
set_option warningAsError true

namespace MriVerification.PassOrdering

open StreamLifetime

structure Round where
  clear : Ticket
  publish : Ticket
  reduce : Ticket
  turn : Ticket

/-- Either FIFO or a wait covering the two tickets. -/
def link (edges : List Wait) (a b : Ticket) : Bool :=
  decide (a.1 = b.1 ∧ a.2 < b.2) || edges.any fun e =>
    decide (a.1 = e.1.1 ∧ a.2 ≤ e.1.2 ∧ b.1 = e.2.1 ∧ e.2.2 ≤ b.2)

def valid (edges : List Wait) (g : Round) : Bool :=
  link edges g.clear g.publish && link edges g.publish g.reduce && link edges g.reduce g.turn

variable {p : Snapshot} {edges : List Wait} {g : Round}

theorem before_of_link {a b : Ticket} (ok : link edges a b) : Before edges a b := by
  obtain ⟨s, i⟩ := a
  obtain ⟨t, j⟩ := b
  simp only [link, Bool.or_eq_true, List.any_eq_true, decide_eq_true_eq] at ok
  rcases ok with ⟨rfl, lt⟩ | ⟨⟨⟨u, k⟩, ⟨v, l⟩⟩, edge, hs, left, ht, right⟩
  · exact .fifo lt
  · dsimp at hs ht
    subst s t
    exact .wait edge left right

theorem initialized (ok : valid edges g) (sync : Respects p edges)
    (start : Begun p g.publish) : Done p g.clear := by
  simp only [valid, Bool.and_eq_true] at ok
  exact ordered sync (before_of_link ok.1.1) start

/-- Either consumer sees the completed launch. In particular no block
is still publishing at the first access to PQ by either reader. -/
theorem published (ok : valid edges g) (sync : Respects p edges)
    (read : Begun p g.reduce ∨ Begun p g.turn) : Done p g.publish := by
  simp only [valid, Bool.and_eq_true] at ok
  apply ordered sync (before_of_link ok.1.2)
  exact read.elim id fun turn => begun_of_done (ordered sync (before_of_link ok.2) turn)

/-- The launch contract describes its log only upon completion. Ordering
makes that contract applicable from the start of either reader. -/
theorem exact_at_read {capacity count blocks xs} (ok : valid edges g)
    (sync : Respects p edges) (read : Begun p g.reduce ∨ Begun p g.turn)
    (complete : Done p g.publish → PassAtomic.checks capacity count blocks xs)
    {i : Nat} (hi : i < count) :
    (PassAtomic.finalValue [] (PassAtomic.orderAt i xs)).Perm
      ((List.range blocks).filter (fun b => b % count == i)) :=
  PassAtomic.exact_slot (complete (published ok sync read)) hi

/-- The caller checks this link for each pair of successive uses of the
same bank, including when a later clear moves to another stream. -/
theorem reuse {next : Ticket} (ok : valid edges g) (sync : Respects p edges)
    (release : link edges g.turn next) (overwrite : Begun p next) :
    Done p g.clear ∧ Done p g.publish ∧ Done p g.reduce ∧ Done p g.turn := by
  have turn := ordered sync (before_of_link release) overwrite
  have pub := published ok sync (.inr (begun_of_done turn))
  have clear := initialized ok sync (begun_of_done pub)
  simp only [valid, Bool.and_eq_true] at ok
  exact ⟨clear, pub, ordered sync (before_of_link ok.2) (begun_of_done turn), turn⟩

/-- Pairwise handoffs suffice for every earlier user of this physical
bank, even across an arbitrary number of changes of stream. -/
theorem retired (rounds : Nat → Round) {m n : Nat} (lt : m < n)
    (chain : ∀ i, i < n → valid edges (rounds i) ∧
        link edges (rounds i).turn (rounds (i+1)).clear)
    (sync : Respects p edges) (start : Begun p (rounds n).clear) :
    Done p (rounds m).clear ∧ Done p (rounds m).publish ∧
      Done p (rounds m).reduce ∧ Done p (rounds m).turn := by
  induction n with
  | zero => omega
  | succ k ih =>
    obtain ⟨ok, handoff⟩ := chain k (Nat.lt_succ_self _)
    have last := reuse ok sync handoff start
    by_cases h : m = k
    · subst m; exact last
    · exact ih (by omega) (fun i hi => chain i (by omega)) (begun_of_done last.1)

private def split : Round := ⟨(0,0), (1,1), (0,1), (0,2)⟩
example : valid [((0,0),(1,0)), ((1,1),(0,1))] split := by decide
-- Missing ready, stale publication, and releasing after reduce alone.
example : ¬ valid [((1,1),(0,1))] split := by decide
example : ¬ valid [((0,0),(1,0)), ((1,0),(0,1))] split := by decide
example : ¬ link [((0,1),(2,0))] split.turn (2,0) := by decide
example : link [((0,2),(2,0))] split.turn (2,0) := by decide

end MriVerification.PassOrdering
