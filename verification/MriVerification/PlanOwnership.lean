import Std.Tactic

/-!
Weight ownership at the compiled launch boundary (#173, #814).
An allocation ID identifies one lifetime, including all its views. A
location is an allocation ID and a byte offset. Scalar words and the
per-call input and output are outside the stored weight addresses.
-/
set_option warningAsError true

namespace MriVerification.PlanOwnership

abbrev Loc := Nat × Nat

structure Packet where
  reads : List Loc
  owns : List Nat
  temporary : List Nat
  deriving DecidableEq, Repr

/-- None is a scalar. The two paths correspond to Step.made and held. -/
def pack (args : List (Option Loc)) (fleeting : Bool) : Packet :=
  let locs := args.filterMap id
  let pins := args.filterMap (fun x => x.map Prod.fst)
  if fleeting then ⟨locs, [], pins⟩ else ⟨locs, pins, []⟩

def join (a b : Packet) : Packet :=
  ⟨a.reads ++ b.reads, a.owns ++ b.owns, a.temporary ++ b.temporary⟩

def Covered (p : Packet) : Prop :=
  ∀ r ∈ p.reads, r.1 ∈ p.owns ∨ r.1 ∈ p.temporary

theorem packed (args : List (Option Loc)) (f : Bool) : Covered (pack args f) := by
  intro r hr
  have h : r ∈ args.filterMap id := by cases f <;> simpa [pack] using hr
  obtain ⟨x, hx, he⟩ := List.mem_filterMap.mp h
  have hx' : some r ∈ args := by simpa [← show x = some r from he] using hx
  have hp : r.1 ∈ args.filterMap (fun x => x.map Prod.fst) :=
    List.mem_filterMap.mpr ⟨some r, hx', rfl⟩
  cases f <;> simp [pack, hp]

theorem joined {a b : Packet} (ha : Covered a) (hb : Covered b) :
    Covered (join a b) := by
  intro r hr
  simp only [join, List.mem_append] at hr ⊢
  rcases hr with h | h
  · rcases ha r h with w | w
    · exact .inl (.inl w)
    · exact .inr (.inl w)
  · rcases hb r h with w | w
    · exact .inl (.inr w)
    · exact .inr (.inr w)

abbrev Step := List (Option Loc) × Bool

def plan : List Step → Packet
  | [] => ⟨[], [], []⟩
  | (args, f) :: rest => join (pack args f) (plan rest)

theorem planned (steps : List Step) : Covered (plan steps) := by
  induction steps with
  | nil => simp [Covered, plan]
  | cons s rest ih => exact joined (packed s.1 s.2) ih

/-- A handle can escape only if it has no call-local dependencies. -/
def persist (p : Packet) : Option Packet :=
  if p.temporary.isEmpty then some p else none

def Owns (p : Packet) : Prop := ∀ r ∈ p.reads, r.1 ∈ p.owns

theorem sealed {steps : List Step} {p : Packet} (h : persist (plan steps) = some p) :
    Owns p := by
  unfold persist at h
  split at h
  · rename_i hempty
    cases h
    intro r hr
    exact (planned steps r hr).resolve_right (by simp [List.isEmpty_iff.mp hempty])
  · contradiction

/-- Cache entries, copies held by callers and slab launches are all roots.
Eviction can omit arbitrary roots. A copy retains the complete packet. -/
inductive Reachable : List Packet → Prop where
  | empty : Reachable []
  | publish {ps p} (steps : List Step) : Reachable ps →
      persist (plan steps) = some p → Reachable (p :: ps)
  | copy {ps p} : Reachable ps → p ∈ ps → Reachable (p :: ps)
  | evict {ps qs} : Reachable ps → (∀ p ∈ qs, p ∈ ps) → Reachable qs

theorem retained {ps : List Packet} (h : Reachable ps) : ∀ p ∈ ps, Owns p := by
  induction h with
  | empty => simp
  | publish steps _ ok ih =>
    intro p hp
    rcases List.mem_cons.mp hp with rfl | m
    · exact sealed ok
    · exact ih p m
  | copy _ old ih =>
    intro p hp
    rcases List.mem_cons.mp hp with rfl | m
    · exact ih p old
    · exact ih p m
  | evict _ subset ih => exact fun p m => ih p (subset p m)

/-- The allocator may change any locations outside the remaining owners.
Even a cached handle missed by cleanup reads the same ordered values. -/
theorem replay {α : Type} {ps : List Packet} (h : Reachable ps)
    (before after : Loc → α)
    (stable : ∀ p ∈ ps, ∀ r : Loc, r.1 ∈ p.owns → before r = after r)
    (p : Packet) (hp : p ∈ ps) :
    p.reads.map before = p.reads.map after := by
  exact List.map_congr_left (fun r hr => stable p hp r (retained h p hp r hr))

/-- The extra pass of _leave removes a whole entry on any storage overlap.
Views of the same allocation can have different offsets. -/
def sweep (dropped : List Nat) (ps : List Packet) :=
  ps.filter (fun p => !(p.owns.any (fun n => dropped.contains n)))

theorem swept {ps : List Packet} (h : Reachable ps) (d : List Nat) :
    Reachable (sweep d ps) ∧ ∀ p ∈ sweep d ps, ∀ r ∈ p.reads, r.1 ∉ d := by
  have kept : Reachable (sweep d ps) :=
    .evict h (fun _ m => (List.mem_filter.mp m).1)
  refine ⟨kept, ?_⟩
  intro p hp r hr hd
  have accept := (List.mem_filter.mp hp).2
  simp at accept
  exact accept r.1 (retained kept p hp r hr) hd

/-- A candidate table entry is removed only as a unit. Retain the whole
group if any of its allocations is required by the winner. -/
def discard (used : List Nat) (groups : List (List Nat)) : List Nat :=
  (groups.filter fun g => !(g.any fun n => used.contains n)).flatten

theorem protected_group {used : List Nat} {groups : List (List Nat)}
    {n : Nat} (hn : n ∈ used) : n ∉ discard used groups := by
  intro hd
  obtain ⟨g, hg, hm⟩ := List.mem_flatten.mp hd
  have ok := (List.mem_filter.mp hg).2
  simp at ok
  exact ok n hm hn

theorem winner {ps : List Packet} {p : Packet} (hp : p ∈ ps)
    (used : List Nat) (covers : ∀ n ∈ p.owns, n ∈ used) (groups : List (List Nat)) :
    p ∈ sweep (discard used groups) ps := by
  apply List.mem_filter.mpr
  refine ⟨hp, ?_⟩
  simp
  exact fun n hn => protected_group (covers n hn)

/-- Roots include the handles missed by traversal. The memory manager
can reclaim any subset of the other allocations. No base allocation of
a retained read is eligible, regardless of the offset of another view. -/
def reclaimable (ps : List Packet) (n : Nat) : Bool :=
  !(ps.any fun p => p.owns.contains n)

theorem pinned {ps : List Packet} (h : Reachable ps) (p : Packet)
    (hp : p ∈ ps) (r : Loc) (hr : r ∈ p.reads) :
    reclaimable ps r.1 = false := by
  simp [reclaimable]
  exact ⟨p, hp, retained h p hp r hr⟩

/-- Abstract memory with one optional value per weight address. Clearing
unowned storage cannot turn a live read into a missing one. -/
theorem collect {α : Type} {ps : List Packet} (h : Reachable ps)
    (mem : Loc → Option α) (p : Packet) (hp : p ∈ ps) :
    p.reads.map (fun r => if reclaimable ps r.1 then none else mem r)
      = p.reads.map mem := by
  apply List.map_congr_left
  intro r hr
  simp [pinned h p hp r hr]

end MriVerification.PlanOwnership
