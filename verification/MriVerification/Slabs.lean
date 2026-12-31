import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Data.Fintype.Basic

/-!
A product that goes slab by slab along a leading axis (`slabs::find` and `slabs::admitted` of
runtime/common/slabs.h, `IntoSlabs` of NormalRules.cpp).

`slab i` is the slab that entry `i` of the axis (a coil, a segment, a set) goes into.  Slabs may
be of any size and need not be neighbours.  A factor comes with what it is on each slab, and the
law of its restriction says that both agree:

* `Keeps`: it has the axis on both sides, present -> 1;
* `Makes`: in its output only, absent -> 1;
* `Drops`: in its input only and adds the entries up, present -> 0.

These laws are premises here: they are what a factor declares (`_restrict` of _stream.py).  Equal
lengths do not give them, `mixes_is_not_restricted`.  No factor has to be linear.
-/

open scoped BigOperators

namespace MriVerification.Slabs

variable {I S : Type*} (slab : I → S)

/-- The entries of a slab. -/
abbrev Part (s : S) := { i : I // slab i = s }

/-- What a slab reads of an array with the axis. -/
def take {V : Type*} (s : S) (x : I → V) : Part slab s → V := fun i => x i.1

/-- Slabs written side by side. -/
def join {V : Type*} (y : ∀ s, Part slab s → V) : I → V := fun i => y (slab i) ⟨i, rfl⟩

theorem join_take {V : Type*} (x : I → V) : join slab (fun s => take slab s x) = x := rfl

theorem take_join {V : Type*} (y : ∀ s, Part slab s → V) (s : S) : take slab s (join slab y) = y s := by
  funext ⟨i, h⟩
  subst h
  rfl

section
variable {U V W X : Type*}

def Keeps (A : (I → V) → I → W) (R : ∀ s, (Part slab s → V) → Part slab s → W) : Prop :=
  ∀ s x, take slab s (A x) = R s (take slab s x)

def Makes (A : V → I → W) (R : ∀ s, V → Part slab s → W) : Prop :=
  ∀ s x, take slab s (A x) = R s x

def Drops [Fintype S] [AddCommMonoid W] (A : (I → V) → W) (R : ∀ s, (Part slab s → V) → W) : Prop :=
  ∀ x, A x = ∑ s, R s (take slab s x)

variable {slab}

/-! Factors after one another: the transitions that `admitted` asks for, one by one. -/

theorem Keeps.comp {A : (I → V) → I → W} {B : (I → W) → I → X} {R T}
    (b : Keeps slab B T) (a : Keeps slab A R) : Keeps slab (B ∘ A) (fun s => T s ∘ R s) := by
  intro s x
  simp only [Function.comp_apply, b s, a s]

theorem Keeps.after {A : V → I → W} {B : (I → W) → I → X} {R T}
    (b : Keeps slab B T) (a : Makes slab A R) : Makes slab (B ∘ A) (fun s => T s ∘ R s) := by
  intro s x
  simp only [Function.comp_apply, b s, a s]

/-- A factor ahead of the first that is restricted runs whole in every slab (`begin` < `first`). -/
theorem Makes.whole {A : V → I → W} {R} (a : Makes slab A R) (P : U → V) :
    Makes slab (A ∘ P) (fun s => R s ∘ P) := fun s x => a s (P x)

theorem Drops.after_keeps [Fintype S] [AddCommMonoid X] {A : (I → V) → I → W} {B : (I → W) → X} {R T}
    (b : Drops slab B T) (a : Keeps slab A R) : Drops slab (B ∘ A) (fun s => T s ∘ R s) := by
  intro x
  simp only [Function.comp_apply, b (A x), a _ x]

/-- A linear factor behind the last that is restricted may stay in the loop, on each partial sum
(`last` < `end` of a loop that adds up). -/
theorem Drops.linear [Fintype S] [AddCommMonoid W] [AddCommMonoid X] {A : (I → V) → W} {R}
    (a : Drops slab A R) (Q : W →+ X) : Drops slab (Q ∘ A) (fun s => Q ∘ R s) := by
  intro x
  simp only [Function.comp_apply, a x, map_sum]

/-! The four loops, by whether the input is sliced or repeated and the results are joined or
added up. -/

theorem sliced_joined {A : (I → V) → I → W} {R} (a : Keeps slab A R) (x : I → V) :
    A x = join slab (fun s => R s (take slab s x)) := by
  rw [← join_take slab (A x)]
  exact congrArg _ (funext fun s => a s x)

theorem repeated_joined {A : V → I → W} {R} (a : Makes slab A R) (x : V) :
    A x = join slab (fun s => R s x) := by
  rw [← join_take slab (A x)]
  exact congrArg _ (funext fun s => a s x)

theorem sliced_summed [Fintype S] [AddCommMonoid W] {A : (I → V) → W} {R} (a : Drops slab A R)
    (x : I → V) : A x = ∑ s, R s (take slab s x) := a x

theorem repeated_summed [Fintype S] [AddCommMonoid X] {A : V → I → W} {B : (I → W) → X} {R T}
    (b : Drops slab B T) (a : Makes slab A R) (x : V) : B (A x) = ∑ s, T s (R s x) := by
  simp only [b (A x), a _ x]

/-- The rule itself: what is ahead of the loop and behind it runs once. -/
theorem into_slabs [Fintype S] [AddCommMonoid X] {A : V → I → W} {B : (I → W) → X} {R T}
    (pre : U → V) (post : X → X) (b : Drops slab B T) (a : Makes slab A R) (x : U) :
    post (B (A (pre x))) = post (∑ s, T s (R s (pre x))) := by
  rw [repeated_summed b a]

/-- The order of the slabs does not matter, nor which one a stream takes. -/
theorem any_order [Fintype S] [AddCommMonoid X] (part : S → X) (turn : Equiv.Perm S) :
    ∑ s, part (turn s) = ∑ s, part s := Equiv.sum_comp turn part

/-! Factors that have the laws. -/

/-- Each entry by itself: a transform of a coil's image, its weights. -/
theorem keeps_each (f : I → V → W) :
    Keeps slab (fun x i => f i (x i)) (fun _ x i => f i.1 (x i)) := fun _ _ => rfl

/-- Coil maps. -/
theorem makes_each (f : I → V → W) : Makes slab (fun x i => f i x) (fun _ x i => f i.1 x) :=
  fun _ _ => rfl

/-- Their adjoint: the entries of all slabs together are those of the axis, each once. -/
theorem drops_each [Fintype I] [Fintype S] [DecidableEq S] [AddCommMonoid W] (f : I → V → W) :
    Drops slab (fun x => ∑ i, f i (x i)) (fun _ x => ∑ i, f i.1 (x i)) := by
  intro x
  exact (Fintype.sum_fiberwise slab fun i => f i (x i)).symm

end

/-- A factor that mixes the entries of the axis, such as a transform along it, has no restriction
to slabs of one, though its input and output are as long as each other. -/
theorem mixes_is_not_restricted :
    ¬ ∃ R, Keeps (fun i : Fin 2 => i) (fun (x : Fin 2 → ℤ) _ => x 0 + x 1) R := by
  rintro ⟨R, h⟩
  have a := congrFun (h 0 fun _ => 0) ⟨0, rfl⟩
  have b := congrFun (h 0 fun i => if i = 0 then 0 else 1) ⟨0, rfl⟩
  have same : take (fun i : Fin 2 => i) 0 (fun i => if i = 0 then (0 : ℤ) else 1) =
      take (fun i : Fin 2 => i) 0 (fun _ => 0) := by
    funext ⟨i, hi⟩
    simp only [take, hi, if_true]
  rw [same, ← a] at b
  simp [take] at b

end MriVerification.Slabs
