import MriVerification.LoweredAccess

/-! Four consecutive complex numbers in a pair product. The output and
image are interleaved floats. The two 16-bit components of each weight
come from one interleaved load. The scalar fallback is a one-lane packet. -/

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

def Layout.matchesLoop (a : Layout) (l : Loop) :=
  decide (a.rows ≤ 2^50 ∧ a.imageStride = 32 ∧ a.weightStride = 64) &&
  agrees l [a.rows, 32]
    [Part.scalar a .image, Part.scalar a .realWeight, Part.scalar a .imagWeight]
    (Part.scalar a .output)

/-- Range checks for the flagged row and column address operations.
The low bit of the first component is clear for the scalar disjoint OR. -/
theorem indices {l : Loop} {a : Layout} (ok : a.matchesLoop l)
    {row col : Nat} (r : row < a.rows) (c : col < 32) :
    row * a.imageStride + col < 2^63 ∧ col * 2 < 2^63 ∧
    row * a.weightStride + col * 2 + 1 < 2^63 ∧
    (row * a.weightStride + col * 2) % 2 = 0 := by
  simp only [Layout.matchesLoop, Bool.and_eq_true, decide_eq_true_eq] at ok
  obtain ⟨⟨hr, hi, hw⟩,_⟩ := ok
  rw [hi, hw]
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

/-- Each column is visited by exactly one group and lane, for either branch. -/
theorem coverage {lanes col : Nat} (mode : lanes = 1 ∨ lanes = 4) (valid : col < 32) :
    ∃ g i, g * lanes < 32 ∧ i < lanes ∧ g * lanes + i = col ∧
      ∀ h j, j < lanes → h * lanes + j = col → h = g ∧ j = i := by
  refine ⟨col / lanes, col % lanes, ?_⟩
  rcases mode with rfl | rfl <;> refine ⟨?_, ?_, ?_, ?_⟩ <;> intros <;> omega

theorem certified {l : Loop} {a : Layout} (ok : a.matchesLoop l) (p : Part)
    {row lanes group lane b : Nat} (mode : lanes = 1 ∨ lanes = 4)
    (r : row < a.rows) (g : group * lanes < 32) (i : lane < lanes) (k : b < p.width) :
    ∃ s ∈ l.store :: l.loads, p.scalar a = expected s ∧
      Access s.view (s.atIter (point row (group * lanes + lane))) b
        (p.byte a row (group * lanes) lane b) ∧
      (p.byte a row (group * lanes) lane b).2 < s.capacity ∧
      (p.byte a row (group * lanes) lane b).2 < 2^63 := by
  rw [same]
  simp only [Layout.matchesLoop, Bool.and_eq_true] at ok
  apply LoweredAccess.certified ok.2
  · cases p <;> simp
  · intro j h
    have hj : j = 0 ∨ j = 1 := by simp at h; omega
    rcases hj with rfl | rfl
    · exact r
    · change group * lanes + lane < 32
      rcases mode with rfl | rfl <;> omega
  · cases p <;> exact k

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

/-- Every byte of the physical load or store belongs to a valid scalar
site, including the final byte of a vector that ends at a row boundary. -/
theorem whole {l : Loop} {a : Layout} (ok : a.matchesLoop l) (u : Buffer)
    {row lanes group offset : Nat} (mode : lanes = 1 ∨ lanes = 4)
    (r : row < a.rows) (g : group * lanes < 32) (fits : offset < lanes * u.width) :
    ∃ s ∈ l.store :: l.loads, ∃ i < lanes, ∃ b,
      Access s.view (s.atIter (point row (group * lanes + i))) b
        (u.byte a row (group * lanes) offset) ∧
      (u.byte a row (group * lanes) offset).2 < s.capacity ∧
      (u.byte a row (group * lanes) offset).2 < 2^63 := by
  obtain ⟨p, i, b, hi, hb, eq⟩ := splitByte a u row (group * lanes) fits
  obtain ⟨s, hs, _, rest⟩ := certified ok p mode r g hi hb
  rw [eq]
  exact ⟨s, hs, i, hi, b, rest⟩

end MriVerification.VectorAccess
