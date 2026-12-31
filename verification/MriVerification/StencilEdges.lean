import MriVerification.StencilShift

/-!
Formal real coordinates of a finite complex routed stencil. The certificate
retains each signed bilinear term separately, including repeats. Permutations
are valid for exact commutative addition only.
-/

set_option warningAsError true

namespace MriVerification.StencilEdges

inductive Boundary where
  | zero | periodic | clamp

/-- Destination channel, source channel, weight slot, displacement. -/
abbrev Route := Nat × Nat × Nat × Int

/-- A signed contribution to a real output component from one real field
component and one real weight component. -/
structure Atom where
  dst : Nat
  src : Nat
  weight : Nat
  negative : Bool
  deriving DecidableEq

def readAt (b : Boundary) (n i : Nat) (d : Int) : Option Nat :=
  match b with
  | .zero =>
    let (j, ok) := StencilShift.zeroIndex (2^64) n i d
    if ok then some j.toNat else none
  | .periodic => some (StencilShift.periodic n i d).toNat
  | .clamp => some (StencilClamp.forward (2^64) n i d).toNat

/-- (a + ib) (u + iv) = au - bv + i(av + bu). -/
def multiply (y x w : Nat) : List Atom :=
  [⟨2*y, 2*x, 2*w, false⟩, ⟨2*y, 2*x+1, 2*w+1, true⟩,
   ⟨2*y+1, 2*x+1, 2*w, false⟩, ⟨2*y+1, 2*x, 2*w+1, false⟩]

def spec (b : Boundary) (n : Nat) (varying : Bool) (routes : List Route) :=
  (List.range n).flatMap fun i => routes.flatMap fun (dst, src, slot, d) =>
    match readAt b n i d with
    | none => []
    | some j =>
      multiply (dst*n+i) (src*n+j) (if varying then slot*n+i else slot)

def flip (e : Atom) : Atom := ⟨e.src, e.dst, e.weight, e.negative⟩

/-- Real transpose of a complex multiply uses the conjugate coefficient. -/
theorem conjugate (y x w : Nat) :
    ((multiply y x w).map flip).Perm
      [⟨2*x, 2*y, 2*w, false⟩, ⟨2*x, 2*y+1, 2*w+1, false⟩,
       ⟨2*x+1, 2*y+1, 2*w, false⟩, ⟨2*x+1, 2*y, 2*w+1, true⟩] := by
  apply List.Perm.cons
  exact (List.Perm.swap _ _ _).trans
    ((List.Perm.cons _ (List.Perm.swap _ _ _)).trans (List.Perm.swap _ _ _))

def accepts (expected f a : List Atom) : Prop :=
  f.Perm expected ∧ a.Perm (expected.map flip)

instance (expected f a : List Atom) : Decidable (accepts expected f a) := by
  unfold accepts
  infer_instance

/-- In particular, reusing a slot or visiting the same clamped endpoint
multiple times must preserve every contribution. -/
theorem multiplicity {s f a : List Atom} (ok : accepts s f a) (e : Atom) :
    a.count e = (f.map flip).count e :=
  (ok.2.trans (ok.1.map flip).symm).count_eq e

theorem exactSum {R : Type} (term : Atom → R) (add : R → R → R)
    (commute : ∀ a b c, add a (add b c) = add b (add a c)) (z : R)
    {s f a : List Atom} (ok : accepts s f a) :
    a.foldr (fun e v => add (term e) v) z =
    (f.map flip).foldr (fun e v => add (term e) v) z := by
  have perm := ok.2.trans (ok.1.map flip).symm
  generalize f.map flip = g at perm ⊢
  clear ok
  induction perm with
  | nil => rfl
  | cons _ _ ih => simp only [List.foldr_cons, ih]
  | swap => exact commute _ _ _
  | trans _ _ h₁ h₂ => exact h₁.trans h₂

end MriVerification.StencilEdges
