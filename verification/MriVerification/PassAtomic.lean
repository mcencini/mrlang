import MriVerification.PassBlocks

/-!
Device-scope relaxed atomic adds by concurrent leaders in Last::total.
The memory model supplies a modification order per address. An atomic RMW
reads its immediate predecessor in that order. We record block IDs as ghost
payloads, newest first, independently of numerical rounding. A list here
is any interleaving of those orders, including concatenation by address.
It imposes no cross-address visibility or synchronization.
-/
set_option warningAsError true

namespace MriVerification.PassAtomic

open PassBlocks

structure Update where
  block : Nat
  slot : Nat
  observed : List Nat
  atomic : Bool

def orderAt (i : Nat) (xs : List Update) := xs.filter fun u => u.slot == i

/-- A write uses the value it actually read, even if stale. -/
def written (u : Update) := u.block :: u.observed

def finalValue (prev : List Nat) : List Update → List Nat
  | [] => prev
  | u :: us => finalValue (written u) us

def coherent (prev : List Nat) : List Update → Bool
  | [] => true
  | u :: us => u.atomic && u.observed == prev && coherent (written u) us

/-- One complete generation bounded by clear and consume as in PassBlocks. -/
def events (xs : List Update) : List Event :=
  .clear :: ((xs.map Update.block).map Event.add ++ [.consume])

def checks (capacity count blocks : Nat) (xs : List Update) : Bool :=
  decide (0 < count ∧ count ≤ capacity ∧ (xs.map Update.block).Perm (List.range blocks)) &&
    xs.all (fun u => u.slot == u.block % count) &&
    (List.range count).all (fun i => coherent [] (orderAt i xs))

theorem predecessor {prev xs} (ok : coherent prev xs) :
    finalValue prev xs = (xs.map Update.block).reverse ++ prev := by
  induction xs generalizing prev with
  | nil => rfl
  | cons u us ih =>
    simp only [coherent, Bool.and_eq_true, beq_iff_eq] at ok
    rw [finalValue, ih ok.2]
    simp [written, ok.1.2]

private theorem slots {count : Nat} {xs : List Update}
    (h : ∀ u ∈ xs, u.slot = u.block % count) (i : Nat) :
    (orderAt i xs).map Update.block =
      (xs.map Update.block).filter (fun b => b % count == i) := by
  induction xs with
  | nil => rfl
  | cons u us ih =>
    simp only [List.forall_mem_cons] at h
    specialize ih h.2
    by_cases eq : u.block % count = i <;> simp [orderAt, h.1, eq] at ih ⊢ <;> exact ih

private theorem ids (xs : List Update) : leaders (events xs) = xs.map Update.block := by
  simp [leaders, events, List.filterMap_map, Function.comp_def]

/-- Derive the abstract trace certificate from the launch width and
the multiset of leaders, without assuming a serialized execution. -/
theorem generation {capacity count blocks xs} (ok : checks capacity count blocks xs) :
    accepts capacity count blocks (events xs) := by
  simp only [checks, Bool.and_eq_true, decide_eq_true_eq] at ok
  simp only [accepts, decide_eq_true_eq, ids]
  exact ⟨ok.1.1.1, ok.1.1.2.1, rfl, ok.1.1.2.2⟩

/-- Every interleaving respecting the individual slot orders yields a
PassBlocks execution. Its starting bank can contain earlier generations. -/
theorem linearizes {capacity count blocks xs} (ok : checks capacity count blocks xs)
    (old : Bank) {i : Nat} (hi : i < count) :
    finalValue [] (orderAt i xs) = run count old (events xs) i := by
  have cert := generation ok
  simp only [checks, Bool.and_eq_true, List.all_eq_true, beq_iff_eq] at ok
  rw [predecessor (ok.2 i (List.mem_range.mpr hi)), List.append_nil, slots ok.1.2,
    fresh cert, ids]

theorem exact_slot {capacity count blocks xs} (ok : checks capacity count blocks xs)
    {i : Nat} (hi : i < count) : (finalValue [] (orderAt i xs)).Perm
      ((List.range blocks).filter (fun b => b % count == i)) := by
  rw [linearizes ok (fun _ => []) hi]
  exact PassBlocks.exact_slot (generation ok) _ _

-- Two separate reads of the cleared slot followed by two plain writes
-- lose block 0. Reject even a lucky serial run of plain +=, and reject
-- stale observations even if both instructions are marked atomic.
example : finalValue [] [⟨0,0,[],false⟩, ⟨1,0,[],false⟩] = [1] := by decide
example : ¬ checks 1 1 2 [⟨0,0,[],false⟩, ⟨1,0,[0],false⟩] := by decide
example : ¬ checks 1 1 2 [⟨0,0,[],true⟩, ⟨1,0,[],true⟩] := by decide
example : ¬ checks 2 2 2 [⟨0,1,[],true⟩, ⟨1,0,[],true⟩] := by decide

end MriVerification.PassAtomic
