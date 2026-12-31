import MriVerification.LoweredAccess

/-! Four consecutive complex numbers in a pair product. The output and
image are interleaved floats. The two 16-bit components of each weight
come from one interleaved load. The scalar fallback and the
scalar remainder are one-lane packets. -/

set_option warningAsError true

namespace MriVerification.VectorAccess

open ViewBounds ParallelAccess LoweredAccess

structure Layout where
  rows : Nat
  image : Nat
  weights : Nat
  output : Nat
  imageStride : Nat
  weightStride : Nat
  cols : Nat
  vectorEnd : Nat
  tailStart : Option Nat
  deriving DecidableEq

inductive Part
  | image | realWeight | imagWeight | output
  deriving DecidableEq

def Part.width : Part → Nat
  | .image | .output => 8
  | .realWeight | .imagWeight => 2

def Part.scalar (a : Layout) : Part → Pointer
  | .image => ⟨a.image, 8, [(.iv 0, a.imageStride), (.iv 1, 1)]⟩
  | .output => ⟨a.output, 8, [(.iv 0, a.imageStride), (.iv 1, 1)]⟩
  | .realWeight => ⟨a.weights, 2, [(.iv 0, a.weightStride), (.iv 1, 2), (.lit 0, 1)]⟩
  | .imagWeight => ⟨a.weights, 2, [(.iv 0, a.weightStride), (.iv 1, 2), (.lit 1, 1)]⟩

def Layout.agreesLoop (a : Layout) (l : Loop) :=
  decide (a.rows ≤ 2^50 ∧ 4 ≤ a.cols ∧ a.cols ≤ 2^10 ∧
    a.imageStride = a.cols ∧ a.weightStride = a.cols * 2) &&
  agrees l [a.rows, a.cols]
    [Part.scalar a .image, Part.scalar a .realWeight, Part.scalar a .imagWeight]
    (Part.scalar a .output)

def Layout.matchesLoop (a : Layout) (l : Loop) :=
  a.agreesLoop l && decide (a.vectorEnd = a.cols / 4 * 4 ∧
    a.tailStart = (if a.vectorEnd = a.cols then none else some a.vectorEnd))

/-- Range checks for the flagged row and column address operations.
The low bit of the first component is clear for the scalar disjoint OR. -/
theorem indices {l : Loop} {a : Layout} (ok : a.agreesLoop l)
    {row col : Nat} (r : row < a.rows) (c : col < a.cols) :
    row * a.imageStride + col < 2^63 ∧ col * 2 < 2^63 ∧
    row * a.weightStride + col * 2 + 1 < 2^63 ∧
    (row * a.weightStride + col * 2) % 2 = 0 := by
  simp only [Layout.agreesLoop, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨hr, _, hc, hi, hw⟩,_⟩ := ok
  have bound := Nat.mul_le_mul_left row hc
  rw [hi, hw, ← Nat.mul_assoc]
  omega

/-- A vector memory operation starts at the first complex number. For
weight loads the even and odd halfwords correspond to different scalar sites. -/
def Part.byte (a : Layout) (row start lane b : Nat) : Part → PlanOwnership.Loc
  | .image => (a.image, ((row * a.imageStride + start) * 8 + lane * 8 + b) % 2^64)
  | .output => (a.output, ((row * a.imageStride + start) * 8 + lane * 8 + b) % 2^64)
  | .realWeight => (a.weights, ((row * a.weightStride + start * 2) * 2 +
                     (2 * lane) * 2 + b) % 2^64)
  | .imagWeight => (a.weights, ((row * a.weightStride + start * 2) * 2 +
                     (2 * lane + 1) * 2 + b) % 2^64)

def point (row col : Nat) : Iter := fun k => if k = 0 then row else col

private theorem mulAdd (x k b m : Nat) :
    (x % m * k + b) % m = (x * k + b) % m := by
  rw [← Nat.mod_add_mod (x % m * k) m b, Nat.mod_mul_mod, Nat.mod_add_mod]

private theorem same (a : Layout) (p : Part) (row start lane b : Nat) :
    p.byte a row start lane b = (p.scalar a).byte (point row (start + lane)) b := by
  cases p <;> simp only [Part.byte, Part.scalar, Pointer.byte, accumulate, Index.eval,
    point, if_true, Nat.zero_add, Nat.mul_one, Nat.zero_mul, Nat.mod_mod,
    Nat.add_mod_mod, Nat.mod_add_mod, Nat.mod_mul_mod, Nat.add_zero]
  all_goals simp [mulAdd] <;> congr 1 <;> omega

/-- The no-conflict path executes full four-lane packets and optionally
continues at the scalar preheader's phi value. The fallback starts at zero. -/
def Packet (a : Layout) (vector : Bool) (start lanes : Nat) : Prop :=
  (vector = true ∧ start % 4 = 0 ∧ start < a.vectorEnd ∧ lanes = 4) ∨
  ((if vector then a.tailStart.getD a.cols else 0) ≤ start ∧ start < a.cols ∧ lanes = 1)

/-- The vector trip count is positive and reachable in steps of four.
An emitted scalar remainder executes at least once, starting exactly at
the first column left over by the vector loop. -/
theorem transition {l : Loop} {a : Layout} (ok : a.matchesLoop l) :
    0 < a.vectorEnd ∧ a.vectorEnd % 4 = 0 ∧ a.vectorEnd ≤ a.cols ∧
    a.tailStart.getD a.cols = a.vectorEnd ∧
    ∀ x, a.tailStart = some x → x < a.cols ∧ a.cols - x < 4 := by
  simp only [Layout.matchesLoop, Layout.agreesLoop, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨⟨_, lo, _⟩, _⟩, endAt, tail⟩ := ok
  rw [tail]
  split <;> simp <;> omega

/-- Each column is visited by exactly one packet and lane, for either path. -/
theorem coverage {l : Loop} {a : Layout} (ok : a.matchesLoop l)
    (vector : Bool) {col : Nat} (valid : col < a.cols) :
    ∃ start lanes i, Packet a vector start lanes ∧ i < lanes ∧ start + i = col ∧
      ∀ s n j, Packet a vector s n → j < n → s + j = col →
        s = start ∧ n = lanes ∧ j = i := by
  obtain ⟨_, aligned, bound, resumeAt, _⟩ := transition ok
  cases vector with
  | false =>
    refine ⟨col, 1, 0, ?_⟩
    simp [Packet, valid]
    intros
    omega
  | true =>
    by_cases v : col < a.vectorEnd
    · refine ⟨col / 4 * 4, 4, col % 4, ?_⟩
      simp only [Packet, if_true, resumeAt]
      refine ⟨Or.inl ⟨trivial, by omega, by omega, trivial⟩, by omega, by omega, ?_⟩
      intros
      omega
    · refine ⟨col, 1, 0, ?_⟩
      simp only [Packet, if_true, resumeAt]
      refine ⟨Or.inr ⟨by omega, valid, trivial⟩, by omega, rfl, ?_⟩
      intros
      omega

private theorem span {l : Loop} {a : Layout} (ok : a.matchesLoop l)
    {vector : Bool} {start lanes : Nat} (packet : Packet a vector start lanes) :
    start + lanes ≤ a.cols := by
  obtain ⟨_, aligned, bound, _⟩ := transition ok
  unfold Packet at packet
  omega

private theorem certifiedWithin {l : Loop} {a : Layout} (ok : a.agreesLoop l) (p : Part)
    {row start lanes lane b : Nat} (fits : start + lanes ≤ a.cols)
    (r : row < a.rows) (i : lane < lanes) (k : b < p.width) :
    ∃ s ∈ l.store :: l.loads, p.scalar a = expected s ∧
      Access s.view (s.atIter (point row (start + lane))) b
        (p.byte a row start lane b) ∧
      (p.byte a row start lane b).2 < s.capacity ∧
      (p.byte a row start lane b).2 < 2^63 := by
  rw [same]
  simp only [Layout.agreesLoop, Bool.and_eq_true] at ok
  apply LoweredAccess.certified ok.2
  · cases p <;> simp
  · intro j h
    have hj : j = 0 ∨ j = 1 := by simp at h; omega
    rcases hj with rfl | rfl
    · exact r
    · change start + lane < a.cols
      omega
  · cases p <;> exact k

theorem certified {l : Loop} {a : Layout} (ok : a.matchesLoop l) (p : Part)
    {vector : Bool} {row start lanes lane b : Nat} (packet : Packet a vector start lanes)
    (r : row < a.rows) (i : lane < lanes) (k : b < p.width) :
    ∃ s ∈ l.store :: l.loads, p.scalar a = expected s ∧
      Access s.view (s.atIter (point row (start + lane))) b
        (p.byte a row start lane b) ∧
      (p.byte a row start lane b).2 < s.capacity ∧
      (p.byte a row start lane b).2 < 2^63 := by
  exact certifiedWithin (Bool.and_eq_true_iff.mp ok).1 p (span ok packet) r i k

inductive Buffer
  | image | weights | output

def Buffer.width : Buffer → Nat
  | .image | .output => 8
  | .weights => 4

/-- Contiguous byte offset from the GEP at the start of the packet. -/
def Buffer.byte (a : Layout) (row start offset : Nat) : Buffer → PlanOwnership.Loc
  | .image => (a.image, ((row * a.imageStride + start) * 8 + offset) % 2^64)
  | .output => (a.output, ((row * a.imageStride + start) * 8 + offset) % 2^64)
  | .weights => (a.weights, ((row * a.weightStride + start * 2) * 2 + offset) % 2^64)

private theorem splitByte (a : Layout) (u : Buffer) (row start : Nat)
    {lanes offset : Nat} (fits : offset < lanes * u.width) :
    ∃ (p : Part) (i b : Nat), i < lanes ∧ b < p.width ∧
        u.byte a row start offset = p.byte a row start i b := by
  cases u
  case' image => refine ⟨.image, offset / 8, offset % 8, ?_⟩
  case' output => refine ⟨.output, offset / 8, offset % 8, ?_⟩
  case' weights =>
    by_cases first : offset % 4 < 2
    case' pos => refine ⟨.realWeight, offset / 4, offset % 2, ?_⟩
    case' neg => refine ⟨.imagWeight, offset / 4, offset % 2, ?_⟩
  all_goals
    simp only [Buffer.width, Part.width, Buffer.byte, Part.byte, Prod.mk.injEq,
      true_and] at *
    refine ⟨by omega, by omega, ?_⟩
    congr 1
    omega

theorem wholeWithin {l : Loop} {a : Layout} (ok : a.agreesLoop l) (u : Buffer)
    {row start lanes offset : Nat} (bound : start + lanes ≤ a.cols)
    (r : row < a.rows) (fits : offset < lanes * u.width) :
    ∃ s ∈ l.store :: l.loads, ∃ i < lanes, ∃ b,
      Access s.view (s.atIter (point row (start + i))) b
        (u.byte a row start offset) ∧
      (u.byte a row start offset).2 < s.capacity ∧
      (u.byte a row start offset).2 < 2^63 := by
  obtain ⟨p, i, b, hi, hb, eq⟩ := splitByte a u row start fits
  obtain ⟨s, hs, _, rest⟩ := certifiedWithin ok p bound r hi hb
  rw [eq]
  exact ⟨s, hs, i, hi, b, rest⟩

/-- Every byte of the physical load or store belongs to a valid scalar
site, including the final byte of a vector that ends at a row boundary. -/
theorem whole {l : Loop} {a : Layout} (ok : a.matchesLoop l) (u : Buffer)
    {vector : Bool} {row start lanes offset : Nat} (packet : Packet a vector start lanes)
    (r : row < a.rows) (fits : offset < lanes * u.width) :
    ∃ s ∈ l.store :: l.loads, ∃ i < lanes, ∃ b,
      Access s.view (s.atIter (point row (start + i))) b
        (u.byte a row start offset) ∧
      (u.byte a row start offset).2 < s.capacity ∧
      (u.byte a row start offset).2 < 2^63 := by
  exact wholeWithin (Bool.and_eq_true_iff.mp ok).1 u (span ok packet) r fits

end MriVerification.VectorAccess
