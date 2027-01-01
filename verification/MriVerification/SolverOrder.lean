import MriVerification.StreamLifetime

/-!
Default-stream handoff (#173). check_solver_order.py feeds traces from
solver_order.cuh compiled against a tracing CUDA interface, and from
_call._borrow with instrumented streams. K includes partial launch, error
and throw. Other letters are upper case on success, lower case on failure.
C creates one event, P records the caller prefix, W waits on it, D records
the driver prefix, F waits on that, S and G drain the stream or device,
X destroys the event. Direct W/F use PyTorch's wait_stream snapshots,
R records borrowed storage on the driver stream and X restores the caller.
We assume successful waits bind the recorded generation at enqueue, valid
CUDA FIFO, completed drains and complete storage-use accounting. A failed
destroy or unconfirmed drain is not evidence of retirement.
-/
set_option warningAsError true

namespace MriVerification.SolverOrder

open StreamLifetime

inductive Exit where
  | skipped | queued | drained | unproved
  deriving DecidableEq, Repr

def native (trace : String) : Exit :=
  match trace with
  | "c" | "CpX" | "CPwX" => .skipped
  | "CPWKDFX" => .queued
  | "CPWKdSX" | "CPWKDfSX" | "CPWKdsGX" | "CPWKDfsGX" => .drained
  | _ => .unproved

def direct (trace : String) : Exit :=
  match trace with
  | "w" | "WrX" => .skipped
  | "WRKFX" => .queued
  | "WRKfSX" | "WRKfsGX" => .drained
  | _ => .unproved

/-- Last producer command, first through last driver command (possibly
only the submitted prefix), and the first subsequent use by the caller. -/
structure Span where
  caller : Nat
  driver : Nat
  producer : Nat
  first : Nat
  last : Nat
  next : Nat
  nonempty : first ≤ last
  later : producer < next
  different : caller ≠ driver

def Span.input (b : Span) : Ticket := (b.caller, b.producer)
def Span.work (b : Span) (i : Nat) : Ticket := (b.driver, i)
def Span.reuse (b : Span) : Ticket := (b.caller, b.next)

/-- Each wait names a distinct generation even when the handle is reused.
A synchronous drain does not submit a second wait. -/
def edges (b : Span) : Exit → List Wait
  | .queued => [(b.input, b.work b.first), (b.work b.last, b.reuse)]
  | .drained => [(b.input, b.work b.first)]
  | _ => []

variable {p : Snapshot} {b : Span} {r : Exit}

/-- A driver command cannot read an uninitialized input. -/
theorem initialized (ok : r = .queued ∨ r = .drained)
    (sync : Respects p (edges b r)) {i : Nat} (start : b.first ≤ i)
    (h : Begun p (b.work i)) : Done p b.input := by
  have wait : (b.input, b.work b.first) ∈ edges b r := by
    rcases ok with rfl | rfl <;> simp [edges]
  exact sync _ wait (Nat.lt_of_le_of_lt start h)

/-- The consumer can see no still-running driver work, even after a
partially submitted launch whose return wait failed but drain succeeded. -/
theorem retired (ok : r = .queued ∨ r = .drained)
    (sync : Respects p (edges b r))
    (drain : r = .drained → Done p (b.work b.last))
    (reuse : Begun p b.reuse) :
    Done p b.input ∧ ∀ i, b.first ≤ i → i ≤ b.last → Done p (b.work i) := by
  have last : Done p (b.work b.last) := by
    rcases ok with rfl | h
    · exact sync (b.work b.last, b.reuse) (by simp [edges]) reuse
    · exact drain h
  exact ⟨initialized ok sync b.nonempty (begun_of_done last),
         fun _ _ hi => Nat.lt_of_le_of_lt hi last⟩

open MriVerification.PlanOwnership

/-- Direct launches register a lease on the actual driver stream. The
solver may instead pin operands on its caller stream after the return
wait. In either case freeing an aliased weight implies the entire prefix
is done. A lease at the *outgoing producer* alone does not suffice. -/
theorem allocation (ok : r = .queued ∨ r = .drained)
    (sync : Respects p (edges b r))
    (drain : r = .drained → Done p (b.work b.last))
    {roots : List Packet} (host : Reachable roots)
    {packet : Packet} (hp : packet ∈ roots)
    {leases : List Lease} {mark : Ticket} (queued : (mark, packet) ∈ leases)
    (covers : (mark.1 = b.driver ∧ b.last ≤ mark.2) ∨
      (mark.1 = b.caller ∧ b.next ≤ mark.2))
    {read : Loc} (hr : read ∈ packet.reads)
    (free : reclaimable (pending p leases) read.1 = true) :
    Done p b.input ∧ ∀ i, b.first ≤ i → i ≤ b.last → Done p (b.work i) := by
  have done : Done p mark :=
    (reclaim_iff leases read.1).mp free _ queued (retained host packet hp read hr)
  unfold Done at done
  rcases covers with ⟨dev, atEnd⟩ | ⟨dev, atEnd⟩
  · rw [dev] at done
    have last : Done p (b.work b.last) := Nat.lt_of_le_of_lt atEnd done
    exact ⟨initialized ok sync b.nonempty (begun_of_done last),
           fun _ _ hi => Nat.lt_of_le_of_lt hi last⟩
  · rw [dev] at done
    exact retired ok sync drain (begun_of_done (Nat.lt_of_le_of_lt atEnd done))

/-- An event being destroyed is insufficient by itself. A caller may
start its overwrite while the final driver command is still running. -/
theorem missing_return :
    ∃ (s : Span) (q : Snapshot), Respects q (edges s .drained) ∧
      Begun q s.reuse ∧ ¬ Done q (s.work s.last) := by
  let s : Span := ⟨0, 1, 0, 0, 0, 1, by decide, by decide, by decide⟩
  let q : Snapshot := ⟨fun i => if i = 0 then 2 else 1,
    fun i => if i = 0 then 1 else 0,
    by intro i; by_cases h : i = 0 <;> simp [h], by intro i; by_cases h : i = 0 <;> simp [h]⟩
  refine ⟨s, q, ?_, by simp [Begun, Span.reuse, s, q], by simp [Done, Span.work, s, q]⟩
  simp [Respects, edges, Done, Span.input, s, q]

#guard native "CPDKWFX" = .unproved
#guard native "CPWKDX" = .unproved
#guard native "CPWKDfsgX" = .unproved
#guard direct "WKFX" = .unproved
#guard direct "WRKfsgX" = .unproved

end MriVerification.SolverOrder
