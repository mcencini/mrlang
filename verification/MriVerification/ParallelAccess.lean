import MriVerification.ViewBounds

/-!
Static, zero-based unit-step scf.parallel loops with a single store.
The compiler test extracts all memref accesses. An index is either an
induction variable or a constant (broadcast index or component lane).
Allocation identities and byte capacities are binding assumptions.
-/
set_option warningAsError true

namespace MriVerification.ParallelAccess

open ViewBounds

inductive Index where
  | iv (axis : Nat)
  | lit (value : Nat)
  deriving DecidableEq

abbrev Iter := Nat → Nat

def Inside (dims : List Nat) (it : Iter) :=
  ∀ k (h : k < dims.length), it k < dims[k]

def Index.eval (it : Iter) : Index → Nat
  | .iv k => it k
  | .lit n => n

def Index.fits (dims : List Nat) (size : Nat) : Index → Bool
  | .iv k => if h : k < dims.length then decide (dims[k] ≤ size) else false
  | .lit n => decide (n < size)

def bounded (dims : List Nat) : List Axis → List Index → Bool
  | [], [] => true
  | (n, _) :: rest, i :: tail => i.fits dims n && bounded dims rest tail
  | _, _ => false

structure Site where
  view : View
  capacity : Nat
  indices : List Index

structure Loop where
  dims : List Nat
  loads : List Site
  store : Site

def Site.atIter (s : Site) (it : Iter) := s.indices.map (Index.eval it)

def Site.safe (dims : List Nat) (s : Site) :=
  s.view.fits s.capacity (2^63) && bounded dims s.view.axes s.indices

def accepts (l : Loop) :=
  (l.store.safe l.dims && l.store.view.writable &&
    decide (l.store.indices = (List.range l.dims.length).map Index.iv ∧
            l.store.view.axes.map Prod.fst = l.dims)) &&
  l.loads.all fun s => s.safe l.dims && separate s.view l.store.view

variable {dims : List Nat} {it : Iter} {l : Loop} {s : Site}

theorem projected {axes indices} (ok : bounded dims axes indices)
    (inside : Inside dims it) : ∃ d, At axes (indices.map (Index.eval it)) d := by
  induction axes generalizing indices with
  | nil =>
    cases indices with
    | nil => exact ⟨0, .scalar⟩
    | cons => simp [bounded] at ok
  | cons a rest ih =>
    obtain ⟨n, stride⟩ := a
    cases indices with
    | nil => simp [bounded] at ok
    | cons i tail =>
      simp only [bounded, Bool.and_eq_true] at ok
      obtain ⟨d, hd⟩ := ih ok.2
      refine ⟨_, .axis ?_ hd⟩
      cases i with
      | lit => simpa [Index.fits, Index.eval] using ok.1
      | iv k =>
        have h := ok.1
        simp only [Index.fits] at h
        split at h
        · exact Nat.lt_of_lt_of_le (inside k ‹_›) (of_decide_eq_true h)
        · contradiction

/-- Existence of an actual byte for every lane. The access cannot be
vacuous because of an out-of-range loop projection. -/
theorem in_range (ok : accepts l) (site : s = l.store ∨ s ∈ l.loads)
    (inside : Inside l.dims it) {b : Nat} (lane : b < s.view.width) :
    ∃ r, Access s.view (s.atIter it) b r ∧ r.2 < s.capacity ∧ r.2 < 2^63 := by
  simp only [accepts, Bool.and_eq_true, List.all_eq_true] at ok
  have safe : s.safe l.dims := by
    rcases site with rfl | load
    · exact ok.1.1.1
    · exact (ok.2 _ load).1
  simp only [Site.safe, Bool.and_eq_true] at safe
  obtain ⟨d, hd⟩ := projected safe.2 inside
  have h : Access s.view (s.atIter it) b (s.view.storage, s.view.start + d * s.view.width + b) :=
    ⟨d, hd, lane, rfl⟩
  exact ⟨_, h, in_bounds safe.1 h⟩

private theorem coordinates {axes idx d} (atIndex : At axes idx d) :
    idx.length = (axes.map Prod.fst).length ∧
    Inside (axes.map Prod.fst) (fun k => idx[k]?.getD 0) := by
  induction atIndex with
  | scalar => simp [Inside]
  | axis lt _ ih =>
    refine ⟨by simp_all, ?_⟩
    intro k hk
    cases k with
    | zero => simpa using lt
    | succ k =>
      have short := ih.2 k (by simpa using hk)
      simpa using short

/-- Every logical output byte has a producer if all iterations execute.
Bounds and exclusion alone would allow an unwritten suffix. -/
theorem coverage (ok : accepts l) {idx b r} (a : Access l.store.view idx b r) :
    ∃ it, Inside l.dims it ∧ Access l.store.view (l.store.atIter it) b r := by
  simp only [accepts, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨d, hd, lane, addr⟩ := a
  obtain ⟨size, inside⟩ := coordinates hd
  rw [ok.1.2.2] at size inside
  refine ⟨_, inside, d, ?_, lane, addr⟩
  have same : l.store.atIter (fun k => idx[k]?.getD 0) = idx := by
    simp only [Site.atIter, ok.1.2.1, List.map_map]
    apply List.ext_getElem
    · simp [size]
    · intro k _ h
      simp [Index.eval, List.getElem?_eq_getElem h]
  rw [same]
  exact hd

/-- Two stores to the same byte must have come from the same iteration
and the same lane. No assumption on execution order is required. -/
theorem exclusive (ok : accepts l) {other : Iter} {b c r}
    (a : Access l.store.view (l.store.atIter it) b r)
    (z : Access l.store.view (l.store.atIter other) c r) :
    b = c ∧ ∀ k < l.dims.length, it k = other k := by
  simp only [accepts, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨same, rfl⟩ := unique_byte ok.1.1.2 a z
  refine ⟨rfl, fun k hk => ?_⟩
  simp only [Site.atIter, ok.1.2.1, List.map_map] at same
  have h := congrArg (fun xs => xs[k]?) same
  simpa [List.getElem?_range hk, Index.eval] using h

theorem read_separate (ok : accepts l) (load : s ∈ l.loads) {other : Iter} {b c r t}
    (a : Access s.view (s.atIter it) b r)
    (z : Access l.store.view (l.store.atIter other) c t) : r ≠ t := by
  simp only [accepts, Bool.and_eq_true, List.all_eq_true] at ok
  exact disjoint (ok.2 _ load).2 a z

end MriVerification.ParallelAccess
