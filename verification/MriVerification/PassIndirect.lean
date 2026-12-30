/-!
External tables of image pointers for Any::sides. Addresses and allocation
sizes count bytes. Offsets and image sizes count complex64 entries. Every
exposed image is pinned for the whole call, including intermediate images.
-/
set_option warningAsError true

namespace MriVerification.PassIndirect

structure Image where
  address : Nat
  entries : Nat
  writes : Bool
  deriving DecidableEq, Repr

structure Owner where
  base : Nat
  bytes : Nat
  first : Nat
  retire : Nat
  deriving Repr

def Image.stop (x : Image) := x.address + x.entries * 8

def Image.contains (x : Image) (p : Nat) : Prop :=
  x.address ≤ p ∧ p < x.stop

def covered (start finish : Nat) (x : Image) (o : Owner) : Bool :=
  decide (o.first ≤ start ∧ finish < o.retire ∧ o.base ≤ x.address ∧
          x.stop ≤ o.base + o.bytes ∧ x.stop ≤ 2^64)

def compatible (x y : Image) : Bool :=
  decide (x.address = 0 ∨ y.address = 0 ∨ x.stop ≤ y.address ∨ y.stop ≤ x.address ∨
          (x.writes = false ∧ y.writes = false))

/-- Null entries denote absent images. Owners come from a separate live
allocation list. Repeated read-only views are allowed. -/
def valid (start finish : Nat) (owners : List Owner) (xs : List Image) : Bool :=
  xs.all (fun x => x.address == 0 ||
    (x.address % 8 == 0 && owners.any (covered start finish x))) &&
  decide (xs.Pairwise fun x y => compatible x y = true)

theorem pinned {start finish owners xs x p pass}
    (ok : valid start finish owners xs) (mem : x ∈ xs) (live : x.address ≠ 0)
    (byte : x.contains p) (lo : start ≤ pass) (hi : pass ≤ finish) :
    ∃ o ∈ owners, o.first ≤ pass ∧ pass < o.retire ∧
      o.base ≤ p ∧ p < o.base + o.bytes ∧ p < 2^64 := by
  have check := List.all_eq_true.mp (Bool.and_eq_true_iff.mp ok).1 x mem
  simp only [Bool.or_eq_true, beq_iff_eq, live, false_or, Bool.and_eq_true,
    List.any_eq_true, covered, decide_eq_true_eq] at check
  obtain ⟨_, o, owner, h⟩ := check
  refine ⟨o, owner, ?_⟩
  unfold Image.contains at byte
  omega

theorem read_only {start finish owners xs i j p}
    (ok : valid start finish owners xs) (hi : i < xs.length) (hj : j < xs.length)
    (order : i < j) (left : xs[i].address ≠ 0) (right : xs[j].address ≠ 0)
    (a : xs[i].contains p) (b : xs[j].contains p) :
    xs[i].writes = false ∧ xs[j].writes = false := by
  have pairs := List.pairwise_iff_getElem.mp (of_decide_eq_true (Bool.and_eq_true_iff.mp ok).2)
  have cond := pairs i j hi hj order
  simp only [compatible, decide_eq_true_eq, left, right, false_or] at cond
  unfold Image.contains at a b
  rcases cond with h | h | h
  · omega
  · omega
  · exact h

/-- A missing table index is distinct from a null image. The primary
pointer wins, with fallback to the second if the first is absent. -/
def select (xs : List Image) (i j offset : Nat) : Option (Nat × Nat) := do
  let a ← xs[i]?
  let b ← xs[j]?
  let x := if a.address = 0 then b else a
  let lacks := if a.address = 0 then 1 else if b.address = 0 then 2 else 0
  if x.address = 0 then return (0, lacks)
  else if offset ≥ x.entries then none else return (x.address + offset * 8, lacks)

theorem selected {xs i j offset p flag}
    (ok : select xs i j offset = some (p, flag)) (present : p ≠ 0) :
    i < xs.length ∧ j < xs.length ∧ ∃ x ∈ xs, x.address ≠ 0 ∧
      ∀ k < 8, x.contains (p + k) := by
  unfold select at ok
  cases h : xs[i]? with
  | none => simp [h] at ok
  | some a =>
    cases g : xs[j]? with
    | none => simp [h, g] at ok
    | some b =>
      obtain ⟨hi, ha⟩ := List.getElem?_eq_some_iff.mp h
      obtain ⟨hj, hb⟩ := List.getElem?_eq_some_iff.mp g
      let x := if a.address = 0 then b else a
      have mem : x ∈ xs := by
        unfold x
        split
        · exact List.mem_of_getElem? g
        · exact List.mem_of_getElem? h
      refine ⟨hi, hj, x, mem, ?_⟩
      rw [h] at ok
      simp only [g, bind, Option.bind, pure] at ok
      let code := if a.address = 0 then 1 else if b.address = 0 then 2 else 0
      change (if x.address = 0 then some (0, code)
        else if offset ≥ x.entries then none else some (x.address + offset * 8, code)) =
        some (p, flag) at ok
      split at ok
      · simp only [Option.some.injEq, Prod.mk.injEq] at ok
        exact False.elim (present ok.1.symm)
      split at ok
      · contradiction
      simp only [Option.some.injEq, Prod.mk.injEq] at ok
      refine ⟨by assumption, ?_⟩
      intro k hk
      unfold Image.contains Image.stop
      omega

/-- All bytes of the selected complex entry lie in an owner that is
still live at the accessing pass. -/
theorem access_safe {start finish owners xs i j offset p flag pass}
    (ok : valid start finish owners xs) (choice : select xs i j offset = some (p, flag))
    (present : p ≠ 0) (lo : start ≤ pass) (hi : pass ≤ finish) (k : Fin 8) :
    ∃ o ∈ owners, o.first ≤ pass ∧ pass < o.retire ∧
      o.base ≤ p + k.val ∧ p + k.val < o.base + o.bytes ∧ p + k.val < 2^64 := by
  obtain ⟨_, _, _, mem, live, byte⟩ := selected choice present
  exact pinned ok mem live (byte k.val k.isLt) lo hi

-- Broadcast reads are legal. One overlapping writer, a byte short, or
-- retirement at the final pass must fail even with a valid first pointer.
example : valid 0 2 [⟨64, 32, 0, 3⟩] [⟨64, 2, false⟩, ⟨64, 2, false⟩,
    ⟨80, 2, true⟩] := by decide
example : ¬ valid 0 2 [⟨64, 32, 0, 3⟩] [⟨64, 2, false⟩, ⟨72, 2, true⟩] := by decide
example : ¬ valid 0 2 [⟨64, 32, 0, 3⟩] [⟨64, 2, true⟩, ⟨72, 2, true⟩] := by decide
example : ¬ valid 0 2 [⟨64, 31, 0, 3⟩] [⟨80, 2, true⟩] := by decide
example : ¬ valid 0 2 [⟨64, 32, 0, 2⟩] [⟨80, 2, true⟩] := by decide
example : select [⟨64, 1, false⟩] 0 1 0 = none := by decide
example : select [⟨0, 0, false⟩, ⟨64, 1, false⟩] 0 1 1 = none := by decide

end MriVerification.PassIndirect
