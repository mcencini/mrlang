import MriVerification.PlanOwnership

/-!
Byte-level access rules for nonempty tensor views. The allocation identity
denotes one storage lifetime. Sizes and strides are in elements, the start,
width and exclusive end are in bytes. Arithmetic is over natural numbers.
-/

set_option warningAsError true

namespace MriVerification.ViewBounds

abbrev Axis := Nat × Nat

structure View where
  storage : Nat
  start : Nat
  width : Nat
  axes : List Axis
  deriving DecidableEq, Repr

def lastOffset : List Axis → Nat
  | [] => 0
  | (n, s) :: rest => (n - 1) * s + lastOffset rest

def View.stop (v : View) := v.start + (lastOffset v.axes + 1) * v.width

/-- Both limits are exclusive, relative to the same storage base.
A rank-zero tensor has one element. Empty axes require a separate rule. -/
def View.fits (v : View) (capacity limit : Nat) : Bool :=
  v.axes.all (fun a => a.1 > 0) &&
  decide (0 < v.width ∧ v.start % v.width = 0 ∧ v.stop ≤ capacity ∧ v.stop ≤ limit)

def separate (v w : View) : Bool :=
  decide (v.storage ≠ w.storage ∨ v.stop ≤ w.start ∨ w.stop ≤ v.start)

/-- Traversal of an arbitrary-rank memref, including zero strides. -/
inductive At : List Axis → List Nat → Nat → Prop where
  | scalar : At [] [] 0
  | axis {n s i axes idx d} : i < n → At axes idx d →
      At ((n, s) :: axes) (i :: idx) (i * s + d)

theorem bounded {axes idx d} (h : At axes idx d) : d ≤ lastOffset axes := by
  induction h with
  | scalar => exact Nat.le_refl _
  | @axis n s i axes idx d hi _ ih =>
    exact Nat.add_le_add (Nat.mul_le_mul_right s (by omega : i ≤ n - 1)) ih

/-- A byte of a logical element. -/
def Access (v : View) (idx : List Nat) (b : Nat) (r : PlanOwnership.Loc) : Prop :=
  ∃ d, At v.axes idx d ∧ b < v.width ∧ r = (v.storage, v.start + d * v.width + b)

theorem interval {v i b r} (h : Access v i b r) :
    r.1 = v.storage ∧ v.start ≤ r.2 ∧ r.2 < v.stop := by
  obtain ⟨d, hd, hb, rfl⟩ := h
  have bound := Nat.mul_le_mul_right v.width (bounded hd)
  refine ⟨rfl, ?_, ?_⟩
  · exact Nat.le_trans (Nat.le_add_right _ _) (Nat.le_add_right _ _)
  simp only [View.stop, Nat.add_mul, Nat.one_mul]
  omega

theorem in_bounds {v : View} {i b r capacity limit} (ok : v.fits capacity limit)
    (h : Access v i b r) : r.2 < capacity ∧ r.2 < limit := by
  simp only [View.fits, Bool.and_eq_true, decide_eq_true_eq] at ok
  have hi := (interval h).2.2
  omega

theorem disjoint {v w i j b c r t} (sep : separate v w)
    (a : Access v i b r) (z : Access w j c t) : r ≠ t := by
  intro eq
  subst t
  have hv := interval a
  have hw := interval z
  simp only [separate, decide_eq_true_eq] at sep
  omega

/-- A sufficient check for distinct element offsets. Each nontrivial
axis steps past the entire inner block. Axis order is significant. -/
def spaced : List Axis → Bool
  | [] => true
  | (n, s) :: rest => decide (n ≤ 1 ∨ lastOffset rest < s) && spaced rest

def View.writable (v : View) := spaced v.axes

private theorem next_block {i j s x y : Nat} (h : i < j) (gap : x < s) :
    i * s + x < j * s + y := by
  have hstep := Nat.mul_le_mul_right s (show i + 1 ≤ j from h)
  rw [Nat.succ_mul] at hstep
  omega

theorem unique_index {axes i j a b} (ok : spaced axes)
    (hi : At axes i a) (hj : At axes j b) (eq : a = b) : i = j := by
  induction hi generalizing j b with
  | scalar =>
    cases hj
    rfl
  | @axis n s i axes idx d bound h ih =>
    cases hj with
    | @axis _ _ j _ jdx e bound' h' =>
      simp only [spaced, Bool.and_eq_true, decide_eq_true_eq] at ok
      have same : i = j := by
        have hd := bounded h
        have he := bounded h'
        rcases Nat.lt_trichotomy i j with lt | same | gt
        · exact False.elim (Nat.ne_of_lt (next_block (y := e) lt (by omega : d < s)) eq)
        · exact same
        · exact False.elim (Nat.ne_of_lt (next_block (y := d) gt (by omega : e < s)) eq.symm)
      subst j
      exact congrArg (List.cons i) (ih ok.2 h' (Nat.add_left_cancel eq))

theorem unique_byte {v : View} {i j b c r} (ok : v.writable)
    (a : Access v i b r) (z : Access v j c r) : i = j ∧ b = c := by
  obtain ⟨d, hd, hb, rfl⟩ := a
  obtain ⟨e, he, hc, eq⟩ := z
  have same := congrArg Prod.snd eq
  change v.start + d * v.width + b = v.start + e * v.width + c at same
  have de : d = e := by
    rcases Nat.lt_trichotomy d e with lt | de | gt
    · have := next_block (y := c) lt hb
      omega
    · exact de
    · have := next_block (y := b) gt hc
      omega
  subst e
  exact ⟨unique_index ok hd he rfl, Nat.add_left_cancel same⟩

/-- Two concurrent views may overlap only for shared reads. A false
result can require a different layout or serialization. -/
def compatible (v w : View) (writeV writeW : Bool) : Bool :=
  (!writeV && !writeW) || separate v w

theorem shared_read {v w i j b c r writeV writeW}
    (ok : compatible v w writeV writeW)
    (a : Access v i b r) (z : Access w j c r) :
    writeV = false ∧ writeW = false := by
  simp only [compatible, Bool.or_eq_true, Bool.and_eq_true, Bool.not_eq_true'] at ok
  exact ok.resolve_right (fun sep => disjoint sep a z rfl)

/-- Relate a weight's memref base in a retained packet to every byte
read through that view, including noncontiguous aliases. -/
theorem retained_byte {ps p} {v : View} {i b r capacity limit}
    (roots : PlanOwnership.Reachable ps) (hp : p ∈ ps)
    (arg : (v.storage, v.start) ∈ p.reads)
    (ok : v.fits capacity limit) (a : Access v i b r) :
    PlanOwnership.reclaimable ps r.1 = false ∧ r.2 < capacity ∧ r.2 < limit := by
  refine ⟨?_, in_bounds ok a⟩
  rw [(interval a).1]
  exact PlanOwnership.pinned roots p hp _ arg

/-- For nonempty axes the upper endpoint is attained. -/
theorem corner (axes : List Axis) (h : axes.all (fun a => a.1 > 0)) :
    ∃ i, At axes i (lastOffset axes) := by
  induction axes with
  | nil => exact ⟨[], .scalar⟩
  | cons a rest ih =>
    obtain ⟨n, s⟩ := a
    simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨idx, hi⟩ := ih h.2
    exact ⟨_, .axis (by omega : n - 1 < n) hi⟩

theorem tight {v : View} {capacity limit} (ok : v.fits capacity limit) :
    ∃ i b, Access v i b (v.storage, v.stop - 1) := by
  simp only [View.fits, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨idx, hi⟩ := corner v.axes ok.1
  refine ⟨idx, v.width - 1, _, hi, by omega, ?_⟩
  simp only [View.stop, Nat.add_mul, Nat.one_mul, Prod.mk.injEq, true_and, eq_self]
  omega

/-- Bounding the exclusive end relative to the allocation base also
bounds the last byte's absolute address in a finite address space. -/
theorem address_fits {v : View} {capacity base bits i b r}
    (ok : v.fits capacity (2^bits - base)) (a : Access v i b r) :
    base + r.2 < 2^bits := by
  have hi := (in_bounds ok a).2
  omega

end MriVerification.ViewBounds
