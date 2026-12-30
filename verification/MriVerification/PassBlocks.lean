import MriVerification.PassSync

/-!
Between blocks in Last::total, multiple block leaders can target one
double. Track block IDs, not floating-point values, at the linearization
points of those updates. One successful fused launch is a generation.
A clear and a consume are completion and first read respectively, not
host submission events. The trace must include every such access.
-/
set_option warningAsError true

namespace MriVerification.PassBlocks

inductive Event where
  | clear
  | add (block : Nat)
  | consume
  deriving DecidableEq, Repr

def leaders (events : List Event) : List Nat :=
  events.filterMap fun e => match e with
    | .add b => some b
    | _ => none

/-- The expected number of blocks comes from the launch, independently
of observed writes. An early read, missing clear or double add fails. -/
def accepts (capacity count blocks : Nat) (events : List Event) : Bool :=
  let ids := leaders events
  decide (0 < count ∧ count ≤ capacity ∧
    events = .clear :: (ids.map Event.add ++ [.consume]) ∧ ids.Perm (List.range blocks))

abbrev Bank := Nat → List Nat

/-- Newest update first. Atomicity is a hypothesis on the implementation:
a contribution must extend the current slot, never a stale copy. -/
def step (count : Nat) (old : Bank) : Event → Bank
  | .clear => fun _ => []
  | .add b => fun i => if b % count = i then b :: old i else old i
  | .consume => old

def run (count : Nat) (old : Bank) (events : List Event) : Bank :=
  events.foldl (step count) old

private theorem updates (count : Nat) (old : Bank) (ids : List Nat) (i : Nat) :
    run count old (ids.map Event.add) i =
      (ids.filter (fun b => b % count == i)).reverse ++ old i := by
  induction ids generalizing old with
  | nil => rfl
  | cons b tail ih =>
    change run count (step count old (.add b)) (tail.map Event.add) i = _
    rw [ih]
    by_cases h : b % count = i <;> simp [step, h]

theorem in_range {capacity count blocks events}
    (ok : accepts capacity count blocks events) (b : Nat) :
    b % count < count ∧ b % count < capacity := by
  simp only [accepts, decide_eq_true_eq] at ok
  have h := Nat.mod_lt b ok.1
  exact ⟨h, Nat.lt_of_lt_of_le h ok.2.1⟩

/-- A consumed slot contains just this generation's publications in
reverse linearization order. Its initial contents do not matter. -/
theorem fresh {capacity count blocks events} (ok : accepts capacity count blocks events)
    (old : Bank) (i : Nat) : run count old events i =
      ((leaders events).filter (fun b => b % count == i)).reverse := by
  simp only [accepts, decide_eq_true_eq] at ok
  conv => lhs; rw [ok.2.2.1]
  simp only [run, List.foldl_cons, List.foldl_append, List.foldl_nil, step]
  exact (updates count (fun _ => []) (leaders events) i).trans (List.append_nil _)

/-- Within each slot, every eligible block occurs exactly once even when
the atomic order changes. No floating-point reordering law is assumed. -/
theorem exact_slot {capacity count blocks events} (ok : accepts capacity count blocks events)
    (old : Bank) (i : Nat) : (run count old events i).Perm
      ((List.range blocks).filter (fun b => b % count == i)) := by
  rw [fresh ok]
  simp only [accepts, decide_eq_true_eq] at ok
  exact (List.reverse_perm _).trans (ok.2.2.2.filter _)

theorem membership {capacity count blocks events} (ok : accepts capacity count blocks events)
    (old : Bank) (i b : Nat) : b ∈ run count old events i ↔ b < blocks ∧ b % count = i := by
  rw [(exact_slot ok old i).mem_iff]
  simp

-- Missing initialization, early consumption, duplicate block, and a slot
-- count exceeding the allocated prefix. No invalid native call is made.
example : ¬ accepts 1 1 1 [.add 0, .consume] := by decide
example : ¬ accepts 1 1 2 [.clear, .add 1, .consume, .add 0] := by decide
example : ¬ accepts 1 1 2 [.clear, .add 0, .add 0, .consume] := by decide
example : ¬ accepts 1 2 1 [.clear, .add 0, .consume] := by decide
example : ¬ accepts 1 0 1 [.clear, .add 0, .consume] := by decide

end MriVerification.PassBlocks
