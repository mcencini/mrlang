import MriVerification.ViewBounds
import MriVerification.StreamLifetime

/-!
Access contract for two distinct operations. A command may touch its
declared bytes from start through completion. The scheduler must provide
an ordering edge or prove that unordered accesses are compatible.
-/
set_option warningAsError true

namespace MriVerification.ConcurrentAccess

open ViewBounds StreamLifetime

structure Use where
  ticket : Ticket
  view : View
  writes : Bool

def Active (s : Snapshot) (u : Use) : Prop :=
  Begun s u.ticket ∧ ¬Done s u.ticket

def Permitted (edges : List Wait) (a b : Use) : Prop :=
  Before edges a.ticket b.ticket ∨ Before edges b.ticket a.ticket ∨
    compatible a.view b.view a.writes b.writes = true

/-- Two active commands with a common byte must both be readers.
Disjoint slices of one allocation are allowed even for writers. -/
theorem readers {s : Snapshot} {edges a b i j x y r}
    (order : Respects s edges) (admit : Permitted edges a b)
    (left : Active s a) (right : Active s b)
    (l : Access a.view i x r) (h : Access b.view j y r) :
    a.writes = false ∧ b.writes = false := by
  rcases admit with ab | ba | sep
  · exact False.elim (left.2 (ordered order ab right.1))
  · exact False.elim (right.2 (ordered order ba left.1))
  · exact shared_read sep l h

/-- A write after a read is legal when the read has completed. For
simultaneously active uses even a partial byte overlap is excluded. -/
theorem exclusive {s : Snapshot} {edges a b i j x y r t}
    (order : Respects s edges) (admit : Permitted edges a b)
    (left : Active s a) (right : Active s b)
    (write : a.writes = true ∨ b.writes = true)
    (l : Access a.view i x r) (h : Access b.view j y t) : r ≠ t := by
  rintro rfl
  obtain ⟨hl, hr⟩ := readers order admit left right l h
  simp [hl, hr] at write

end MriVerification.ConcurrentAccess
