import MriVerification.ParallelAccess

/-! Address correspondence for static identity memrefs after conversion
to LLVM dialect. A GEP argument is a sum of i64 products. The extractor
checks that the only operations forming it are unflagged add and mul.
It records the operands in order, retaining broadcast terms. -/

set_option warningAsError true

namespace MriVerification.LoweredAccess

open ViewBounds ParallelAccess

structure Pointer where
  storage : Nat
  width : Nat
  terms : List (Index × Nat)
  deriving DecidableEq

def expected (s : Site) : Pointer :=
  ⟨s.view.storage, s.view.width, s.indices.zip (s.view.axes.map Prod.snd)⟩

def agrees (l : Loop) (dims : List Nat) (loads : List Pointer) (store : Pointer) :=
  accepts l && decide (dims = l.dims ∧ loads = l.loads.map expected ∧
    store = expected l.store) &&
  (l.store :: l.loads).all fun s => s.view.start == 0

def sum (it : Iter) : List (Index × Nat) → Nat
  | [] => 0
  | (x, k) :: rest => x.eval it * k + sum it rest

/-- Left-associated wrapping i64 products and additions, starting at zero. -/
def accumulate (it : Iter) (acc : Nat) : List (Index × Nat) → Nat
  | [] => acc % 2^64
  | (x, k) :: rest =>
    accumulate it ((acc + (x.eval it * k) % 2^64) % 2^64) rest

private theorem modular (it : Iter) (terms : List (Index × Nat)) (a : Nat) :
    accumulate it a terms = (a + sum it terms) % 2^64 := by
  induction terms generalizing a with
  | nil => simp [sum, accumulate]
  | cons p tail ih =>
    obtain ⟨x, k⟩ := p
    rw [accumulate, ih, sum, Nat.add_mod_mod, Nat.mod_add_mod, Nat.add_assoc]

private theorem offset {axes indices d it}
    (h : At axes (List.map (Index.eval it) indices) d) :
    sum it (indices.zip (axes.map Prod.snd)) = d := by
  induction indices generalizing axes d with
  | nil =>
    cases h
    rfl
  | cons x tail ih =>
    cases h with
    | axis _ rest => simp [sum, ih rest]

def Pointer.byte (p : Pointer) (it : Iter) (b : Nat) : PlanOwnership.Loc :=
  (p.storage, ((accumulate it 0 p.terms) * p.width + b) % 2^64)

/-- The computed relative byte equals the original certified address.
No arithmetic wrap may move this byte to the signed high half. -/
theorem address {l : Loop} {s : Site} {p : Pointer} {it : Iter} {b : Nat}
    (ok : accepts l) (site : s = l.store ∨ s ∈ l.loads)
    (base : s.view.start = 0) (same : p = expected s)
    (inside : Inside l.dims it) (lane : b < s.view.width) :
    Access s.view (s.atIter it) b (p.byte it b) ∧
    (p.byte it b).2 < s.capacity ∧ (p.byte it b).2 < 2^63 := by
  obtain ⟨r, access, bound⟩ := in_range ok site inside lane
  suffices p.byte it b = r by rw [this]; exact ⟨access, bound⟩
  obtain ⟨d, hd, _, rfl⟩ := access
  have total : d * s.view.width + b < 2^63 := by simpa [base] using bound.2
  have small := Nat.le_mul_of_pos_right d (show 0 < s.view.width by omega)
  simp only [same, Pointer.byte, expected, modular, offset hd, Nat.zero_add,
    Nat.mod_eq_of_lt (show d < 2^64 by omega),
    Nat.mod_eq_of_lt (show d * s.view.width + b < 2^64 by omega), base]

theorem certified {l : Loop} {dims loads store} {p : Pointer} {it : Iter} {b : Nat}
    (ok : agrees l dims loads store) (site : p ∈ store :: loads)
    (inside : Inside dims it) (lane : b < p.width) :
    ∃ s ∈ l.store :: l.loads, p = expected s ∧
      Access s.view (s.atIter it) b (p.byte it b) ∧
      (p.byte it b).2 < s.capacity ∧ (p.byte it b).2 < 2^63 := by
  simp only [agrees, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
    beq_iff_eq] at ok
  obtain ⟨⟨safe, rfl, rfl, rfl⟩, zero⟩ := ok
  change p ∈ (l.store :: l.loads).map expected at site
  obtain ⟨s, hs, rfl⟩ := List.mem_map.mp site
  exact ⟨s, hs, rfl, address safe (List.mem_cons.mp hs) (zero s hs) rfl inside lane⟩

/-- LLVM translation folds the constant multiply in a broadcast axis.
The GEP still includes a zero addend. Check its actual coefficient one. -/
def folded (p : Pointer) : Pointer :=
  { p with terms := p.terms.map fun t => if t.1 = .lit 0 then (.lit 0, 1) else t }

private theorem folded_byte (p : Pointer) (it : Iter) (b : Nat) :
    (folded p).byte it b = p.byte it b := by
  suffices h : sum it (folded p).terms = sum it p.terms by
    simp only [Pointer.byte, modular, h]
    rfl
  unfold folded
  induction p.terms with
  | nil => rfl
  | cons t ts ih =>
    obtain ⟨x, k⟩ := t
    by_cases h : x = .lit 0
    · simp [sum, h, Index.eval, ih]
    · simp [sum, h, ih]

def agreesIR (l : Loop) (dims : List Nat) (loads : List Pointer) (store : Pointer) :=
  accepts l && decide (dims = l.dims ∧ loads = l.loads.map (folded ∘ expected) ∧
    store = folded (expected l.store)) &&
  (l.store :: l.loads).all fun s => s.view.start == 0

/-- All translated scalar accesses, including folded broadcasts, still
address the same relative bytes as the certified parallel program. -/
theorem translated {l : Loop} {dims loads store} {p : Pointer} {it : Iter} {b : Nat}
    (ok : agreesIR l dims loads store) (site : p ∈ store :: loads)
    (inside : Inside dims it) (lane : b < p.width) :
    ∃ s ∈ l.store :: l.loads, Access s.view (s.atIter it) b (p.byte it b) ∧
      (p.byte it b).2 < s.capacity ∧ (p.byte it b).2 < 2^63 := by
  simp only [agreesIR, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
    beq_iff_eq] at ok
  obtain ⟨⟨safe, rfl, rfl, rfl⟩, zero⟩ := ok
  change p ∈ (l.store :: l.loads).map (folded ∘ expected) at site
  obtain ⟨s, hs, rfl⟩ := List.mem_map.mp site
  simp only [Function.comp_apply, folded_byte]
  exact ⟨s, hs, address safe (List.mem_cons.mp hs) (zero s hs) rfl inside lane⟩

/-- Early common subexpression elimination deletes zero addends,
including both broadcast indices and the first lane of a packed pair. -/
def reduced (p : Pointer) : Pointer :=
  { p with terms := p.terms.filter fun t => t.1 != .lit 0 }

private theorem reduced_byte (p : Pointer) (it : Iter) (b : Nat) :
    (reduced p).byte it b = p.byte it b := by
  suffices h : sum it (reduced p).terms = sum it p.terms by
    simp only [Pointer.byte, modular, h]
    rfl
  unfold reduced
  induction p.terms with
  | nil => rfl
  | cons t ts ih =>
    obtain ⟨x, k⟩ := t
    by_cases h : x = .lit 0
    · simp [sum, h, Index.eval, ih]
    · simp [sum, h, ih]

def agreesOpt (l : Loop) (dims : List Nat) (loads : List Pointer) (store : Pointer) :=
  accepts l && decide (dims = l.dims ∧ loads = l.loads.map (reduced ∘ expected) ∧
    store = reduced (expected l.store)) &&
  (l.store :: l.loads).all fun s => s.view.start == 0

/-- After shared address computations are expanded at each access, the
remaining nonzero terms still select the certified relative bytes. -/
theorem optimized {l : Loop} {dims loads store} {p : Pointer} {it : Iter} {b : Nat}
    (ok : agreesOpt l dims loads store) (site : p ∈ store :: loads)
    (inside : Inside dims it) (lane : b < p.width) :
    ∃ s ∈ l.store :: l.loads, Access s.view (s.atIter it) b (p.byte it b) ∧
      (p.byte it b).2 < s.capacity ∧ (p.byte it b).2 < 2^63 := by
  simp only [agreesOpt, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
    beq_iff_eq] at ok
  obtain ⟨⟨safe, rfl, rfl, rfl⟩, zero⟩ := ok
  change p ∈ (l.store :: l.loads).map (reduced ∘ expected) at site
  obtain ⟨s, hs, rfl⟩ := List.mem_map.mp site
  simp only [Function.comp_apply, reduced_byte]
  exact ⟨s, hs, address safe (List.mem_cons.mp hs) (zero s hs) rfl inside lane⟩

end MriVerification.LoweredAccess
