import Std.Tactic

/-!
Reference-counted operator caches after pending releases finish.
An incoming edge is a strong reference. Duplicate entries count twice.
Weak links and a bare handle's absent cache link create no such edge.
The model is synchronous and assumes accurate counts and no resurrection.
-/

set_option warningAsError true

namespace MriVerification.CacheRelease

variable {V : Type}

/-- External references include retained handles, live calls and any
outstanding launches. An allocator's unused capacity is not an object. -/
structure Graph (V : Type) where
  external : V → Nat
  incoming : V → List V

def Balanced (g : Graph V) (count : V → Nat) : Prop :=
  ∀ v, count v = g.external v +
    ((g.incoming v).filter fun u => 0 < count u).length

inductive Reachable (g : Graph V) : V → Prop where
  | root {v} : 0 < g.external v → Reachable g v
  | next {u v} : Reachable g u → u ∈ g.incoming v → Reachable g v

/-- A rank is a certificate that following owners backwards must end. -/
def Ranked (g : Graph V) (rank : V → Nat) : Prop :=
  ∀ v, ∀ u ∈ g.incoming v, rank u < rank v

theorem positive {g : Graph V} {count} (h : Balanced g count) (v : V) :
    0 < count v ↔ 0 < g.external v ∨ ∃ u ∈ g.incoming v, 0 < count u := by
  have eq := h v
  have nonempty : 0 < ((g.incoming v).filter fun u => 0 < count u).length ↔
      ∃ u ∈ g.incoming v, 0 < count u := by
    rw [List.length_pos_iff_exists_mem]
    simp
  rw [← nonempty]
  omega

/-- Shared dependencies stay live while any external root reaches them. -/
theorem kept {g : Graph V} {count} {v} (h : Balanced g count)
    (r : Reachable g v) : 0 < count v := by
  induction r with
  | root he => exact (positive h _).mpr (.inl he)
  | next _ edge ih => exact (positive h _).mpr (.inr ⟨_, edge, ih⟩)

/-- With a rank certificate, positive counts coincide with reachability.
The proof needs no cycle-collection step. -/
theorem exact_live {g : Graph V} {count rank} (h : Balanced g count)
    (order : Ranked g rank) (v : V) : 0 < count v ↔ Reachable g v := by
  refine ⟨?_, kept h⟩
  suffices ∀ n w, rank w < n → 0 < count w → Reachable g w from
    this (rank v + 1) v (Nat.lt_succ_self _)
  intro n
  induction n with
  | zero =>
    intro w hw
    omega
  | succ n ih =>
    intro w hw live
    rcases (positive h w).mp live with ext | ⟨u, edge, hu⟩
    · exact .root ext
    · have lt := order w u edge
      exact .next (ih u (by omega) hu) edge

theorem released {g : Graph V} {count rank} (h : Balanced g count)
    (order : Ranked g rank) (empty : ∀ v, g.external v = 0) (v : V) :
    count v = 0 := by
  apply Decidable.byContradiction
  intro hn
  have r := (exact_live h order v).mp (Nat.pos_of_ne_zero hn)
  clear hn
  induction r with
  | root he => simp [empty] at he
  | next _ _ ih => exact ih

/-- A cache and its parent holding each other can both have count one
after the last external reference disappears. -/
def cycle : Graph Bool := ⟨fun _ => 0, fun v => [!v]⟩

example : Balanced cycle (fun _ => 1) ∧ (∀ v, cycle.external v = 0) ∧
    ¬ ∃ rank, Ranked cycle rank := by
  refine ⟨fun _ => rfl, fun _ => rfl, ?_⟩
  rintro ⟨rank, order⟩
  have a := order true false (by decide)
  have b := order false true (by decide)
  omega

end MriVerification.CacheRelease
