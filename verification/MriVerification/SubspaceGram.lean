import MriVerification.MapBoundary

/-!
# Exact weighted basis normal, and its packed Hermitian representation

Corresponds to the denotation of MRI's SubspaceGram rule, independently at
each k-space sample: a rank-two basis B is shared across sample positions;
the mask acts diagonally on frames and samples, not on earlier axes. The
complex mask must be paired with its adjoint, or the single weight must be
real (possibly negative). This is exact algebra, not a floating-point or
machine-offset proof.
-/

open scoped BigOperators

set_option warningAsError true

namespace MriVerification

variable {samples frames coefficients : ℕ}

abbrev Basis (frames coefficients : ℕ) :=
  Fin frames → Fin coefficients → ℂ

/-- Each sample sees the same basis, but its frame weights may differ. -/
def basisMaps (b : Basis frames coefficients) : Maps samples frames coefficients :=
  fun _ t j => b t j

/-- The diagonal operator between a basis and its adjoint. -/
def frameWeight (w : Tensor samples frames) (x : Tensor samples frames) :
    Tensor samples frames :=
  fun p t => w p t * x p t

def weightedNormal (b : Basis frames coefficients) (w : Tensor samples frames)
    (x : Tensor samples coefficients) : Tensor samples coefficients :=
  mapAdjoint (basisMaps b) (frameWeight w (mapApply (basisMaps b) x))

/-- The uncompressed Gram matrix entry is the sum over frames. -/
def gram (b : Basis frames coefficients) (w : Tensor samples frames) :
    Maps samples coefficients coefficients :=
  fun p i j => ∑ t, (star (b t i) * w p t) * b t j

/-- Distribute the source normal operation and exchange the finite sums. -/
theorem weighted_normal (b : Basis frames coefficients)
    (w : Tensor samples frames) (x : Tensor samples coefficients) :
    weightedNormal b w x = mapApply (gram b w) x := by
  funext p i
  simp only [weightedNormal, frameWeight, basisMaps, mapAdjoint, mapApply,
    gram, Finset.mul_sum, Finset.sum_mul, mul_assoc]
  exact Finset.sum_comm

/-- A real logical weight gives a Hermitian matrix at every sample. -/
theorem gram_hermitian (b : Basis frames coefficients) (w : Tensor samples frames)
    (hw : ∀ p t, star (w p t) = w p t) (p : Fin samples)
    (i j : Fin coefficients) :
    star (gram b w p j i) = gram b w p i j := by
  simp only [gram, star_sum, star_mul, star_star, hw]
  apply Finset.sum_congr rfl
  intro t _
  ac_rfl

/-- The logical packed upper triangle. The storage layout is deliberately
    separate from its mathematical meaning. -/
abbrev UpperPair (coefficients : ℕ) :=
  {ij : Fin coefficients × Fin coefficients // ij.1 ≤ ij.2}

def packedUpper (g : Maps samples coefficients coefficients) :
    Fin samples → UpperPair coefficients → ℂ :=
  fun p ij => g p ij.val.1 ij.val.2

def readUpper (u : Fin samples → UpperPair coefficients → ℂ) :
    Maps samples coefficients coefficients :=
  fun p i j =>
    if h : i ≤ j then u p ⟨(i, j), h⟩
    else star (u p ⟨(j, i), le_of_lt (lt_of_not_ge h)⟩)

/-- Reading a Hermitian matrix from its upper triangle recovers every entry. -/
theorem unpack_gram (b : Basis frames coefficients) (w : Tensor samples frames)
    (hw : ∀ p t, star (w p t) = w p t) :
    readUpper (packedUpper (gram b w)) = gram b w := by
  funext p i j
  unfold readUpper
  split
  · rfl
  · exact gram_hermitian b w hw p i j

/-- The source operation with a complex diagonal mask and its adjoint. -/
def maskedNormal (b : Basis frames coefficients) (m : Tensor samples frames)
    (x : Tensor samples coefficients) : Tensor samples coefficients :=
  mapAdjoint (basisMaps b)
    (frameWeight (fun p t => star (m p t))
      (frameWeight m (mapApply (basisMaps b) x)))

def maskEnergy (m : Tensor samples frames) : Tensor samples frames :=
  fun p t => star (m p t) * m p t

/-- The paired-mask rewrite, with no restriction on the complex mask or basis. -/
theorem gram_paired_rewrite (b : Basis frames coefficients)
    (m : Tensor samples frames) (x : Tensor samples coefficients) :
    maskedNormal b m x =
      mapApply (readUpper (packedUpper (gram b (maskEnergy m)))) x := by
  have hw : ∀ p t, star (maskEnergy m p t) = maskEnergy m p t := by
    intro p t
    simp [maskEnergy, mul_comm]
  rw [unpack_gram b (maskEnergy m) hw, ← weighted_normal]
  unfold maskedNormal weightedNormal
  apply congrArg (mapAdjoint (basisMaps b))
  funext p t
  simp only [frameWeight, maskEnergy, mul_assoc]

/-- The once-weight rewrite. A real weight is not squared: it is used as is. -/
theorem gram_once_rewrite (b : Basis frames coefficients)
    (w : Fin samples → Fin frames → ℝ) (x : Tensor samples coefficients) :
    weightedNormal b (fun p t => (w p t : ℂ)) x =
      mapApply (readUpper (packedUpper (gram b (fun p t => (w p t : ℂ))))) x := by
  have hw : ∀ p t, star ((w p t : ℝ) : ℂ) = (w p t : ℂ) := by
    intro p t
    simp
  rw [unpack_gram b (fun p t => (w p t : ℂ)) hw, weighted_normal]

/-- Number of entries in the first n columns of the upper triangle. -/
def triangle : ℕ → ℕ
  | 0 => 0
  | n + 1 => triangle n + (n + 1)

theorem triangle_twice (n : ℕ) : triangle n * 2 = n * (n + 1) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [triangle, Nat.add_mul, ih, Nat.succ_eq_add_one, Nat.mul_add,
      Nat.mul_one, Nat.one_mul]
    omega

/-- BART/MRI's triangle size, over unbounded natural numbers. -/
theorem triangle_formula (n : ℕ) : triangle n = n * (n + 1) / 2 := by
  have h := triangle_twice n
  omega

theorem triangle_mono {a b : ℕ} (h : a ≤ b) : triangle a ≤ triangle b := by
  induction h with
  | refl => exact le_rfl
  | step h ih => exact le_trans ih (Nat.le_add_right _ _)

/-- Different columns occupy non-overlapping intervals. -/
theorem upper_columns_distinct {i j u v : ℕ} (hi : i ≤ j) (h : j < v) :
    triangle j + i < triangle v + u := by
  have hm : triangle (j + 1) ≤ triangle v := triangle_mono (Nat.succ_le_of_lt h)
  have he : triangle (j + 1) = triangle j + (j + 1) := rfl
  omega

/-- BART order i + j(j+1)/2 stays within n(n+1)/2 entries for i ≤ j < n. -/
theorem upper_offset_bound {i j n : ℕ} (hi : i ≤ j) (hj : j < n) :
    i + j * (j + 1) / 2 < n * (n + 1) / 2 := by
  rw [← triangle_formula j, ← triangle_formula n]
  have hm : triangle (j + 1) ≤ triangle n := triangle_mono (Nat.succ_le_of_lt hj)
  have he : triangle (j + 1) = triangle j + (j + 1) := rfl
  omega

/-- The packed order does not alias two different upper-triangular entries. -/
theorem upper_offset_injective {i j u v : ℕ} (hi : i ≤ j) (hu : u ≤ v)
    (h : i + j * (j + 1) / 2 = u + v * (v + 1) / 2) :
    i = u ∧ j = v := by
  rw [← triangle_formula j, ← triangle_formula v] at h
  rcases lt_trichotomy j v with hl | he | hg
  · have hd := upper_columns_distinct (u := u) hi hl
    omega
  · subst v
    exact ⟨by omega, rfl⟩
  · have hd := upper_columns_distinct (u := i) hu hg
    omega

end MriVerification
