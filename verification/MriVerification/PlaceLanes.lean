import Mathlib.Data.Fintype.Basic

/-!
# Layout obligations for SharePlaces.cpp

A worker owns at most `piece` logical grid places. It runs whole vectors
from the beginning of that piece, then scalar lanes for the remainder.
Raw LLVM vector loads/stores are contiguous, so their final (flattened)
grid stride must be one for width > 1. Leading strides are folded into
the base and are arbitrary. All theorems below use natural arithmetic:
compiler-side checked arithmetic, actual storage capacity, collapse-shape
preconditions, signed strides, aliasing and allocation/lifetime guarantees
are distinct obligations.
-/

set_option warningAsError true

namespace MriVerification.PlaceLanes

/-- `left` in Places::run: the logical extent of one worker's piece. -/
def pieceLength (count start piece : ℕ) : ℕ := min (count - start) piece

/-- `whole` in Places::run: the largest multiple of the register width not
exceeding the piece's logical extent. -/
def vectorExtent (left lanes : ℕ) : ℕ := left - left % lanes

theorem piece_cover (count piece i : ℕ) (hp : 0 < piece) (hi : i < count) :
    let start := piece * (i / piece)
    let within := i % piece
    start + within = i ∧ within < pieceLength count start piece := by
  dsimp [pieceLength]
  have heq := Nat.div_add_mod i piece
  have hlt := Nat.mod_lt i hp
  omega

/-- A quotient/remainder separation: two different pieces or two distinct
locations inside a piece cannot name the same logical place. This also
applies to a vector's lanes with `piece = lanes`. -/
theorem split_unique (piece p q x y : ℕ) (hp : 0 < piece)
    (hx : x < piece) (hy : y < piece)
    (h : piece * p + x = piece * q + y) : p = q ∧ x = y := by
  have hdiv := congrArg (· / piece) h
  have hmod := congrArg (· % piece) h
  simp only [Nat.mul_add_div hp, Nat.div_eq_of_lt hx, Nat.div_eq_of_lt hy,
    Nat.add_zero] at hdiv
  simp only [Nat.mul_add_mod, Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy] at hmod
  exact ⟨hdiv, hmod⟩

theorem vector_extent_eq (left lanes : ℕ) :
    vectorExtent left lanes = lanes * (left / lanes) := by
  unfold vectorExtent
  have h := Nat.div_add_mod left lanes
  omega

/-- Every local place is either a valid lane of a full vector or a scalar
in its disjoint tail. The quotient/remainder pair is its vector index and
lane number; `split_unique` establishes uniqueness. -/
theorem lane_cover (left lanes i : ℕ) (hl : 0 < lanes) (hi : i < left) :
    (i < vectorExtent left lanes ∧ i / lanes < left / lanes ∧ i % lanes < lanes ∧
      lanes * (i / lanes) + i % lanes = i) ∨
    (vectorExtent left lanes ≤ i ∧ i < left) := by
  by_cases hw : i < vectorExtent left lanes
  · left
    refine ⟨hw, ?_, Nat.mod_lt i hl, Nat.div_add_mod i lanes⟩
    rw [Nat.div_lt_iff_lt_mul hl, Nat.mul_comm]
    simpa only [vector_extent_eq] using hw
  · right
    exact ⟨by omega, hi⟩

/-- Every emitted lane of a full vector lies within the piece (so the
scalar tail and later pieces cannot include it). -/
theorem vector_lane_bound (left lanes q j : ℕ) (hq : q < left / lanes)
    (hj : j < lanes) : lanes * q + j < vectorExtent left lanes ∧
      lanes * q + j < left := by
  rw [vector_extent_eq]
  have hq' : q + 1 ≤ left / lanes := by omega
  have hm := Nat.mul_le_mul_left lanes hq'
  rw [Nat.mul_add, Nat.mul_one] at hm
  have hd := Nat.div_add_mod left lanes
  omega

/-- An LLVM vector's lane advances by one element, while the memref's
logical lane advances by its last-axis stride. A vector of at least two
lanes agrees for every lane exactly when that stride is one. -/
theorem vector_stride_iff (base i stride lanes : ℕ) (hl : 1 < lanes) :
    (∀ j : ℕ, j < lanes → base + (i + j) * stride = base + i * stride + j) ↔
      stride = 1 := by
  constructor
  · intro h
    have h1 := h 1 hl
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega
  · intro h j hj
    subst stride
    simp [Nat.add_assoc]

/-- Complex LLVM loads/stores use interleaved scalar components, at
`2*k + component`. Unit element stride makes those lanes contiguous too. -/
theorem complex_lane_address (base i j component : ℕ) :
    2 * (base + (i + j)) + component = 2 * (base + i) + 2 * j + component := by
  omega

/-- Given an actual allocation bound in *complex elements*, every scalar
component of a valid element lies in the corresponding 2*size scalar
allocation. This is not a proof of checked machine multiplication by 2. -/
theorem complex_lane_bound (base count stride size i j component : ℕ)
    (hfit : base + (count - 1) * stride < size)
    (hij : i + j < count) (hc : component < 2) :
    2 * (base + (i + j) * stride) + component < 2 * size := by
  have h : i + j ≤ count - 1 := by omega
  have hm := Nat.mul_le_mul_right stride h
  omega

end MriVerification.PlaceLanes

/-- info: 'MriVerification.PlaceLanes.piece_cover' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PlaceLanes.piece_cover

/-- info: 'MriVerification.PlaceLanes.split_unique' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PlaceLanes.split_unique

/-- info: 'MriVerification.PlaceLanes.vector_extent_eq' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PlaceLanes.vector_extent_eq

/-- info: 'MriVerification.PlaceLanes.lane_cover' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PlaceLanes.lane_cover

/-- info: 'MriVerification.PlaceLanes.vector_lane_bound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PlaceLanes.vector_lane_bound

/-- info: 'MriVerification.PlaceLanes.vector_stride_iff' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PlaceLanes.vector_stride_iff

/-- info: 'MriVerification.PlaceLanes.complex_lane_address' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PlaceLanes.complex_lane_address

/-- info: 'MriVerification.PlaceLanes.complex_lane_bound' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.PlaceLanes.complex_lane_bound

#print axioms MriVerification.PlaceLanes.piece_cover
#print axioms MriVerification.PlaceLanes.split_unique
#print axioms MriVerification.PlaceLanes.vector_extent_eq
#print axioms MriVerification.PlaceLanes.lane_cover
#print axioms MriVerification.PlaceLanes.vector_lane_bound
#print axioms MriVerification.PlaceLanes.vector_stride_iff
#print axioms MriVerification.PlaceLanes.complex_lane_address
#print axioms MriVerification.PlaceLanes.complex_lane_bound
