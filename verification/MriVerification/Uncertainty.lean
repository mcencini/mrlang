import Mathlib.Probability.Variance
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Data.Real.StarOrdered
import Mathlib.Data.Matrix.ColumnRowPartitioned
import Mathlib.Analysis.Calculus.FDeriv.Prod
import Mathlib.Analysis.Calculus.FDeriv.Comp

/-!
Uncertainty of a reconstruction, issue 230.  Everything is in real coordinates, a
complex number is its real part and its imaginary part.  A source of noise has one
identity: what reads it twice reads the same draw.

What is proved holds for the covariance that is given, and for the derivative of the
program at one point.  It says nothing of whether a scanner's noise has that covariance,
of rounding, or of how far a few probes are from their mean.
-/

namespace MriVerification.Uncertainty

open MeasureTheory Matrix

set_option linter.unusedSectionVars false

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
variable {ι κ o p : Type*} [Fintype ι] [Fintype κ] [Fintype o] [Fintype p]

/-! ### The covariance of what a linear program makes of noise -/

/-- The covariance of two numbers. -/
noncomputable def cov (μ : Measure Ω) (X Y : Ω → ℝ) : ℝ :=
  ∫ ω, (X ω - ∫ η, X η ∂μ) * (Y ω - ∫ η, Y η ∂μ) ∂μ

/-- The joint covariance of all numbers of `X`. -/
noncomputable def covariance (μ : Measure Ω) (X : ι → Ω → ℝ) : Matrix ι ι ℝ :=
  fun i j => cov μ (X i) (X j)

/-- Second moments of what a matrix makes of numbers. -/
theorem second_moments (X : ι → Ω → ℝ) (hX : ∀ i, MemLp (X i) 2 μ) (J : Matrix o ι ℝ)
    (a b : o) :
    ∫ ω, (∑ i, J a i * X i ω) * (∑ j, J b j * X j ω) ∂μ =
      (J * (Matrix.of fun i j => ∫ ω, X i ω * X j ω ∂μ) * Jᵀ) a b := by
  have h : ∀ i j, Integrable (fun ω => X i ω * X j ω) μ := fun i j =>
    (hX i).integrable_mul (hX j)
  have e : ∀ ω, (∑ i, J a i * X i ω) * (∑ j, J b j * X j ω) =
      ∑ j, ∑ i, (J a i * J b j) * (X i ω * X j ω) := by
    intro ω
    rw [Finset.sum_mul_sum, Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  simp_rw [e]
  rw [integral_finset_sum _ fun j _ => integrable_finset_sum _ fun i _ =>
    (h i j).const_mul _]
  simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply, Finset.sum_mul]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [integral_finset_sum _ fun i _ => (h i j).const_mul _]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [integral_const_mul]
  ring

/-- The covariance behind an affine program: `J C Jᵀ`, exactly, for any distribution
with that covariance. -/
theorem covariance_pushforward [IsProbabilityMeasure μ] (X : ι → Ω → ℝ)
    (hX : ∀ i, MemLp (X i) 2 μ) (J : Matrix o ι ℝ) (c : o → ℝ) :
    covariance μ (fun a ω => ∑ i, J a i * X i ω + c a) = J * covariance μ X * Jᵀ := by
  ext a b
  have int : ∀ i, Integrable (X i) μ := fun i => (hX i).integrable one_le_two
  have mean : ∀ a, ∫ ω, (∑ i, J a i * X i ω + c a) ∂μ =
      ∑ i, J a i * (∫ ω, X i ω ∂μ) + c a := by
    intro a
    rw [integral_add (integrable_finset_sum _ fun i _ => (int i).const_mul _)
      (integrable_const _), integral_finset_sum _ fun i _ => (int i).const_mul _]
    simp [integral_const_mul]
  have centred : ∀ a ω, (∑ i, J a i * X i ω + c a) -
      ∫ η, (∑ i, J a i * X i η + c a) ∂μ =
      ∑ i, J a i * (X i ω - ∫ η, X i η ∂μ) := by
    intro a ω
    rw [mean, add_sub_add_right_eq_sub, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun _ _ => by ring
  have := second_moments (μ := μ) (fun i ω => X i ω - ∫ η, X i η ∂μ)
    (fun i => (hX i).sub (memLp_const _)) J a b
  simpa only [covariance, cov, centred] using this

theorem covariance_symmetric (X : ι → Ω → ℝ) : (covariance μ X)ᵀ = covariance μ X := by
  ext i j
  simp only [covariance, cov, Matrix.transpose_apply, mul_comm]

/-- No combination of the outputs has a variance below zero. -/
theorem covariance_positive [IsProbabilityMeasure μ] (X : ι → Ω → ℝ)
    (hX : ∀ i, MemLp (X i) 2 μ) : (covariance μ X).PosSemidef := by
  refine ⟨by simpa [Matrix.IsHermitian] using covariance_symmetric X, fun x => ?_⟩
  have h := congrFun (congrFun (covariance_pushforward X hX
    (Matrix.of fun (_ : Unit) i => x i) (fun _ => 0)) ()) ()
  have pos : 0 ≤ covariance μ
      (fun (_ : Unit) ω => ∑ i, (Matrix.of fun (_ : Unit) i => x i) () i * X i ω + 0)
      () () := integral_nonneg fun ω => mul_self_nonneg _
  rw [h] at pos
  convert pos using 1
  simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply, dotProduct,
    Matrix.mulVec, Finset.sum_mul, Finset.mul_sum, Pi.star_apply, star_trivial]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

/-- A covariance that is given as `L Lᵀ` never has to be formed. -/
theorem factor_pushforward (J : Matrix o ι ℝ) (L : Matrix ι κ ℝ) :
    J * (L * Lᵀ) * Jᵀ = (J * L) * (J * L)ᵀ := by
  simp only [Matrix.transpose_mul, Matrix.mul_assoc]

/-! ### Sources that several branches read -/

/-- Two outputs of one source, side by side: the blocks off the diagonal are what
belongs to both. -/
theorem fork (F : Matrix o ι ℝ) (G : Matrix p ι ℝ) (C : Matrix ι ι ℝ) :
    Matrix.fromRows F G * C * (Matrix.fromRows F G)ᵀ =
      Matrix.fromBlocks (F * C * Fᵀ) (F * C * Gᵀ) (G * C * Fᵀ) (G * C * Gᵀ) := by
  rw [Matrix.transpose_fromRows, Matrix.fromRows_mul, Matrix.fromRows_mul_fromCols]

/-- Branches that are joined again: two cross terms beside the covariance of each. -/
theorem join (F G : Matrix o ι ℝ) (C : Matrix ι ι ℝ) :
    (F + G) * C * (F + G)ᵀ =
      F * C * Fᵀ + G * C * Gᵀ + (F * C * Gᵀ + G * C * Fᵀ) := by
  simp only [Matrix.transpose_add, Matrix.add_mul, Matrix.mul_add]
  abel

/-- Only for sources without a covariance between them may the parts be added. -/
theorem independent_sources (F : Matrix o ι ℝ) (G : Matrix o κ ℝ) (C : Matrix ι ι ℝ)
    (D : Matrix κ κ ℝ) :
    Matrix.fromCols F G * Matrix.fromBlocks C 0 0 D * (Matrix.fromCols F G)ᵀ =
      F * C * Fᵀ + G * D * Gᵀ := by
  rw [Matrix.transpose_fromCols, Matrix.fromCols_mul_fromBlocks,
    Matrix.fromCols_mul_fromRows]
  simp

/-- A draw taken off itself has no variance; a new draw for the second branch, or the
variances of the branches added up, give two. -/
theorem a_shared_source_is_not_two :
    let one : Matrix (Fin 1) (Fin 1) ℝ := 1
    (one + -one) * one * (one + -one)ᵀ = 0 ∧
      one * one * oneᵀ + (-one) * one * (-one)ᵀ = 2 := by
  constructor
  · simp
  · simp only [Matrix.transpose_neg, Matrix.transpose_one, mul_one, one_mul, neg_mul,
      mul_neg, neg_neg]
    exact one_add_one_eq_two

/-! ### Complex numbers -/

/-- A complex matrix on (real parts, imaginary parts). -/
def realForm (A : Matrix o ι ℂ) : Matrix (o ⊕ o) (ι ⊕ ι) ℝ :=
  Matrix.fromBlocks (A.map Complex.re) (-A.map Complex.im) (A.map Complex.im)
    (A.map Complex.re)

theorem realForm_mul (A : Matrix o ι ℂ) (B : Matrix ι p ℂ) :
    realForm (A * B) = realForm A * realForm B := by
  rw [realForm, realForm, realForm, Matrix.fromBlocks_multiply]
  refine Matrix.fromBlocks_inj.2 ⟨?_, ?_, ?_, ?_⟩ <;> ext i j <;>
    simp [Matrix.mul_apply, Complex.mul_re, Complex.mul_im, Finset.sum_add_distrib,
      Finset.sum_sub_distrib, sub_eq_add_neg, add_comm]

theorem realForm_adjoint (A : Matrix o ι ℂ) : realForm Aᴴ = (realForm A)ᵀ := by
  rw [realForm, realForm, Matrix.fromBlocks_transpose]
  refine Matrix.fromBlocks_inj.2 ⟨?_, ?_, ?_, ?_⟩ <;> ext i j <;>
    simp [Matrix.conjTranspose_apply]

theorem realForm_one [DecidableEq ι] : realForm (1 : Matrix ι ι ℂ) = 1 := by
  rw [realForm, ← Matrix.fromBlocks_one]
  refine Matrix.fromBlocks_inj.2 ⟨?_, ?_, ?_, ?_⟩ <;> ext i j <;>
    by_cases h : i = j <;> simp [Matrix.one_apply, h]

/-- Coil noise with the complex covariance `Ψ`, `Ψ` also being the covariance of each
quadrature: a complex linear program makes `A Ψ Aᴴ` of it in the same convention. -/
theorem circular_noise (A : Matrix o ι ℂ) (P : Matrix ι ι ℂ) :
    realForm A * realForm P * (realForm A)ᵀ = realForm (A * P * Aᴴ) := by
  rw [realForm_mul, realForm_mul, realForm_adjoint]

/-- `s` a quadrature gives `s ∑ |a|²` a quadrature. -/
theorem quadrature_variance [DecidableEq ι] (A : Matrix o ι ℂ) (s : ℝ) (a : o) :
    (realForm A * (s • (1 : Matrix (ι ⊕ ι) (ι ⊕ ι) ℝ)) * (realForm A)ᵀ) (Sum.inl a) (Sum.inl a) =
        s * ∑ i, Complex.normSq (A a i) ∧
      (realForm A * (s • (1 : Matrix (ι ⊕ ι) (ι ⊕ ι) ℝ)) * (realForm A)ᵀ) (Sum.inr a) (Sum.inr a) =
        s * ∑ i, Complex.normSq (A a i) := by
  constructor <;>
    simp [realForm, Matrix.mul_apply, Complex.normSq_apply, Finset.mul_sum,
      Finset.sum_add_distrib, mul_add, mul_left_comm, mul_comm, add_comm]

/-- Whitening with the inverse of a factor of the coil covariance. -/
theorem whitening [DecidableEq ι] (L W : Matrix ι ι ℂ) (h : W * L = 1) :
    realForm W * realForm (L * Lᴴ) * (realForm W)ᵀ = 1 := by
  rw [circular_noise, ← realForm_one]
  refine congrArg realForm ?_
  calc W * (L * Lᴴ) * Wᴴ = (W * L) * (W * L)ᴴ := by
        simp only [Matrix.conjTranspose_mul, Matrix.mul_assoc]
    _ = 1 := by simp [h]

/-- `L Lᴴ = Ψ` applied to real and imaginary unit draws alike. -/
theorem coil_factor (L : Matrix ι κ ℂ) :
    realForm L * (realForm L)ᵀ = realForm (L * Lᴴ) := by
  rw [realForm_mul, realForm_adjoint]

/-- With `Ψ` the covariance of each quadrature, `E[n nᴴ]` is `2 Ψ`: the blocks of the
joint covariance of real and imaginary parts, put together. -/
theorem complex_second_moment (P : Matrix ι ι ℂ) (i j : ι) :
    (((realForm P (.inl i) (.inl j) + realForm P (.inr i) (.inr j) : ℝ) : ℂ) +
      ((realForm P (.inr i) (.inl j) - realForm P (.inl i) (.inr j) : ℝ) : ℂ) *
        Complex.I) = 2 * P i j := by
  apply Complex.ext <;> simp [realForm] <;> ring

/-! ### Nonlinear programs, to first order at one point -/

variable [DecidableEq ι] [DecidableEq o]

/-- The matrix of the derivative at a point. -/
noncomputable def jacobian (f : (ι → ℝ) → o → ℝ) (x : ι → ℝ) : Matrix o ι ℝ :=
  LinearMap.toMatrix' (fderiv ℝ f x : (ι → ℝ) →ₗ[ℝ] o → ℝ)

/-- The covariance to first order. -/
noncomputable def firstOrder (f : (ι → ℝ) → o → ℝ) (x : ι → ℝ) (C : Matrix ι ι ℝ) :
    Matrix o o ℝ :=
  jacobian f x * C * (jacobian f x)ᵀ

theorem jacobian_affine (J : Matrix o ι ℝ) (c : o → ℝ) (x : ι → ℝ) :
    jacobian (fun z => J.mulVec z + c) x = J := by
  have h : HasFDerivAt (fun z => J.mulVec z + c)
      (LinearMap.toContinuousLinearMap (Matrix.toLin' J)) x :=
    (LinearMap.toContinuousLinearMap (Matrix.toLin' J)).hasFDerivAt.add_const c
  rw [jacobian, h.fderiv]
  exact LinearMap.toMatrix'_toLin' J

/-- For an affine program first order is all there is. -/
theorem first_order_is_exact [IsProbabilityMeasure μ] (X : ι → Ω → ℝ)
    (hX : ∀ i, MemLp (X i) 2 μ) (J : Matrix o ι ℝ) (c : o → ℝ) (x : ι → ℝ) :
    covariance μ (fun a ω => (J.mulVec (fun i => X i ω) + c) a) =
      firstOrder (fun z => J.mulVec z + c) x (covariance μ X) := by
  rw [firstOrder, jacobian_affine]
  exact covariance_pushforward X hX J c

/-- Stages one after the other: the whole covariance of one is the source of the
next, not its diagonal. -/
theorem stages (g : (o → ℝ) → p → ℝ) (f : (ι → ℝ) → o → ℝ) (x : ι → ℝ)
    (C : Matrix ι ι ℝ) (hg : DifferentiableAt ℝ g (f x)) (hf : DifferentiableAt ℝ f x) :
    firstOrder (g ∘ f) x C = firstOrder g (f x) (firstOrder f x C) := by
  have h : jacobian (g ∘ f) x = jacobian g (f x) * jacobian f x := by
    rw [jacobian, fderiv_comp x hg hf]
    exact LinearMap.toMatrix'_comp _ _
  rw [firstOrder, h]
  simp only [firstOrder, Matrix.transpose_mul, Matrix.mul_assoc]

/-- A program whose two branches read the same input: their joint covariance has the
blocks between them. -/
theorem branches [DecidableEq p] (f : (ι → ℝ) → o → ℝ) (g : (ι → ℝ) → p → ℝ) (x : ι → ℝ)
    (C : Matrix ι ι ℝ) (hf : DifferentiableAt ℝ f x) (hg : DifferentiableAt ℝ g x) :
    firstOrder (fun z => Sum.elim (f z) (g z)) x C =
      Matrix.fromBlocks (firstOrder f x C) (jacobian f x * C * (jacobian g x)ᵀ)
        (jacobian g x * C * (jacobian f x)ᵀ) (firstOrder g x C) := by
  have h : jacobian (fun z => Sum.elim (f z) (g z)) x =
      Matrix.fromRows (jacobian f x) (jacobian g x) := by
    have d : HasFDerivAt (fun z => Sum.elim (f z) (g z))
        (ContinuousLinearMap.pi fun i : o ⊕ p => Sum.casesOn i
          (fun a => (ContinuousLinearMap.proj a).comp (fderiv ℝ f x))
          (fun a => (ContinuousLinearMap.proj a).comp (fderiv ℝ g x))) x := by
      rw [hasFDerivAt_pi']
      rintro (a | a)
      · exact hasFDerivAt_pi'.1 hf.hasFDerivAt a
      · exact hasFDerivAt_pi'.1 hg.hasFDerivAt a
    ext (a | a) i <;> simp [jacobian, d.fderiv, LinearMap.toMatrix'_apply]
  rw [firstOrder, h, fork]
  rfl

/-! ### One number of the output, through one gradient -/

omit [DecidableEq ι] [DecidableEq o] in
/-- A product with the derivative and one with its transpose are the same numbers. -/
theorem forward_is_backward (J : Matrix o ι ℝ) (w : o → ℝ) (v : ι → ℝ) :
    w ⬝ᵥ J.mulVec v = Jᵀ.mulVec w ⬝ᵥ v := by
  rw [Matrix.dotProduct_mulVec, Matrix.mulVec_transpose]

omit [DecidableEq ι] [DecidableEq o] in
/-- The variance of the mean over a region, or of any weighting `w` of the outputs:
one product with `Jᵀ`, and the covariance between voxels is in it. -/
theorem task_variance (J : Matrix o ι ℝ) (C : Matrix ι ι ℝ) (w : o → ℝ) :
    w ⬝ᵥ (J * C * Jᵀ).mulVec w = Jᵀ.mulVec w ⬝ᵥ C.mulVec (Jᵀ.mulVec w) := by
  rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, forward_is_backward]

omit [DecidableEq ι] [DecidableEq o] in
/-- With a factor of the covariance it is a sum of squares. -/
theorem task_variance_of_a_factor (J : Matrix o ι ℝ) (L : Matrix ι κ ℝ) (w : o → ℝ) :
    w ⬝ᵥ (J * (L * Lᵀ) * Jᵀ).mulVec w = ∑ k, (Lᵀ.mulVec (Jᵀ.mulVec w) k) ^ 2 := by
  rw [task_variance, ← Matrix.mulVec_mulVec, forward_is_backward]
  simp [dotProduct, sq]

omit [DecidableEq ι] in
/-- The transpose of a transpose: `w ↦ ⟨Jᵀ w, v⟩` is linear, and its gradient is `J v`
at every `w`.  So one record of the backward pass gives the forward one, again and again. -/
theorem transpose_of_a_transpose (J : Matrix o ι ℝ) (v : ι → ℝ) (w u : o → ℝ) :
    fderiv ℝ (fun w => Jᵀ.mulVec w ⬝ᵥ v) w u = J.mulVec v ⬝ᵥ u := by
  let l : (o → ℝ) →ₗ[ℝ] ℝ :=
    { toFun := fun w => J.mulVec v ⬝ᵥ w
      map_add' := dotProduct_add _
      map_smul' := fun r w => by simp }
  have e : (fun w : o → ℝ => Jᵀ.mulVec w ⬝ᵥ v) = LinearMap.toContinuousLinearMap l := by
    funext w
    rw [← forward_is_backward, dotProduct_comm]
    rfl
  rw [e, ContinuousLinearMap.fderiv]
  rfl

omit [DecidableEq ι] [DecidableEq o] in
/-- Of a chain the last stage's transpose comes first. -/
theorem chain_backward (G : Matrix p o ℝ) (F : Matrix o ι ℝ) (w : p → ℝ) :
    (G * F)ᵀ.mulVec w = Fᵀ.mulVec (Gᵀ.mulVec w) := by
  rw [Matrix.transpose_mul, Matrix.mulVec_mulVec]

/-! ### Some of the entries -/

omit [DecidableEq ι] [DecidableEq o] in
/-- The covariance of chosen outputs is that part of the whole one: the others need not
be there. -/
theorem chosen_outputs (e : p → o) (J : Matrix o ι ℝ) (C : Matrix ι ι ℝ) :
    J.submatrix e id * C * (J.submatrix e id)ᵀ = (J * C * Jᵀ).submatrix e e := by
  ext a b
  simp [Matrix.mul_apply]

omit [DecidableEq ι] [DecidableEq o] in
/-- A block of it, that of one voxel, is a covariance too. -/
theorem chosen_block_positive (e : p → o) (S : Matrix o o ℝ) (h : S.PosSemidef) :
    (S.submatrix e e).PosSemidef := h.submatrix e

omit [Fintype ι] [DecidableEq ι] [DecidableEq o] [Fintype o] in
/-- Products added up for chosen pairs alone are those entries of the whole sum. -/
theorem chosen_pairs (s : Finset ι) (v : ι → o → ℝ) (at_ : p → o × o) (q : p) :
    ∑ k ∈ s, v k (at_ q).1 * v k (at_ q).2 =
      (∑ k ∈ s, Matrix.vecMulVec (v k) (v k)) (at_ q).1 (at_ q).2 := by
  simp [Matrix.sum_apply, Matrix.vecMulVec_apply]

/-! ### Probes -/

/-- Probes with second moments of one: products of what they become are right on
average.  Their distribution does not matter, nor do other probes. -/
theorem probe (x : ι → Ω → ℝ) (hx : ∀ i, MemLp (x i) 2 μ)
    (white : ∀ i j, ∫ ω, x i ω * x j ω ∂μ = if i = j then 1 else 0)
    (M : Matrix o ι ℝ) (a b : o) :
    ∫ ω, M.mulVec (fun i => x i ω) a * M.mulVec (fun i => x i ω) b ∂μ =
      (M * Mᵀ) a b := by
  have one : (Matrix.of fun i j => ∫ ω, x i ω * x j ω ∂μ) = (1 : Matrix ι ι ℝ) := by
    ext i j
    rw [Matrix.of_apply, white, Matrix.one_apply]
  have := second_moments x hx M a b
  rwa [one, Matrix.mul_one] at this

/-- The mean over `K` of them, not centred: the covariance to first order, `M` being
the derivative times the factor of the source, without bias. -/
theorem probes_unbiased {K : ℕ} (hK : 0 < K) (x : Fin K → ι → Ω → ℝ)
    (hx : ∀ k i, MemLp (x k i) 2 μ)
    (white : ∀ k i j, ∫ ω, x k i ω * x k j ω ∂μ = if i = j then 1 else 0)
    (J : Matrix o κ ℝ) (L : Matrix κ ι ℝ) (a b : o) :
    ∫ ω, (∑ k, (J * L).mulVec (fun i => x k i ω) a *
        (J * L).mulVec (fun i => x k i ω) b) / K ∂μ =
      (J * (L * Lᵀ) * Jᵀ) a b := by
  have m : ∀ k c, MemLp (fun ω => (J * L).mulVec (fun i => x k i ω) c) 2 μ := fun k c =>
    memLp_finset_sum _ fun i _ => (hx k i).const_mul _
  have each : ∀ k, Integrable (fun ω => (J * L).mulVec (fun i => x k i ω) a *
      (J * L).mulVec (fun i => x k i ω) b) μ := fun k => (m k a).integrable_mul (m k b)
  rw [integral_div, integral_finset_sum _ fun k _ => each k]
  simp_rw [probe (x _) (hx _) (white _)]
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    factor_pushforward]
  field_simp

/-- Whatever the probes were, the estimate of a block is a covariance: symmetric, and no
combination of its outputs has a variance below zero. -/
theorem estimate_positive (s : Finset ι) (v : ι → o → ℝ) :
    (∑ k ∈ s, Matrix.vecMulVec (v k) (v k)).PosSemidef := by
  classical
  refine Finset.sum_induction _ Matrix.PosSemidef (fun _ _ => .add) .zero fun k _ => ?_
  have h : Matrix.vecMulVec (v k) (v k) =
      (Matrix.of fun (_ : Unit) a => v k a)ᴴ * Matrix.of fun (_ : Unit) a => v k a := by
    ext a b
    simp [Matrix.mul_apply, Matrix.vecMulVec_apply]
  rw [h]
  exact Matrix.posSemidef_conjTranspose_mul_self _

/-! ### Repeats, and moments in parts -/

section Moments

variable {N : Type*} [DecidableEq N]

noncomputable def mean (s : Finset N) (x : N → ℝ) : ℝ := (∑ k ∈ s, x k) / s.card

/-- The sum of centred products. -/
noncomputable def comoment (s : Finset N) (x y : N → ℝ) : ℝ :=
  ∑ k ∈ s, (x k - mean s x) * (y k - mean s y)

theorem comoment_eq (s : Finset N) (h : s.Nonempty) (x y : N → ℝ) :
    comoment s x y = ∑ k ∈ s, x k * y k - (∑ k ∈ s, x k) * (∑ k ∈ s, y k) / s.card := by
  have n : (s.card : ℝ) ≠ 0 := by exact_mod_cast h.card_pos.ne'
  have e : ∀ k, (x k - mean s x) * (y k - mean s y) =
      x k * y k - mean s y * x k - mean s x * y k + mean s x * mean s y := fun k => by ring
  simp only [comoment, e, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    ← Finset.mul_sum, Finset.sum_const, nsmul_eq_mul]
  simp only [mean]
  field_simp
  ring

/-- Products that are not centred, over any parts. -/
theorem parts_add {P : Type*} [DecidableEq P] [Fintype P] (s : Finset N) (part : N → P)
    (x y : N → ℝ) :
    ∑ q, ∑ k ∈ s.filter (part · = q), x k * y k = ∑ k ∈ s, x k * y k :=
  Finset.sum_fiberwise s part _

/-- Means of two parts. -/
theorem merge_means (s t : Finset N) (d : Disjoint s t) (hs : s.Nonempty)
    (ht : t.Nonempty) (x : N → ℝ) :
    mean (s ∪ t) x = mean s x + (mean t x - mean s x) * t.card / (s.card + t.card) := by
  have a : (0 : ℝ) < s.card := by exact_mod_cast hs.card_pos
  have b : (0 : ℝ) < t.card := by exact_mod_cast ht.card_pos
  have c : (s.card : ℝ) + t.card ≠ 0 := by positivity
  simp only [mean, Finset.sum_union d, Finset.card_union_of_disjoint d, Nat.cast_add]
  field_simp
  ring

/-- Centred products of two parts (Chan, Golub, LeVeque). -/
theorem merge_comoments (s t : Finset N) (d : Disjoint s t) (hs : s.Nonempty)
    (ht : t.Nonempty) (x y : N → ℝ) :
    comoment (s ∪ t) x y = comoment s x y + comoment t x y +
      (mean t x - mean s x) * (mean t y - mean s y) * (s.card * t.card) /
        (s.card + t.card) := by
  have a : (0 : ℝ) < s.card := by exact_mod_cast hs.card_pos
  have b : (0 : ℝ) < t.card := by exact_mod_cast ht.card_pos
  have c : (s.card : ℝ) + t.card ≠ 0 := by positivity
  rw [comoment_eq _ (hs.mono Finset.subset_union_left), comoment_eq _ hs,
    comoment_eq _ ht]
  simp only [mean, Finset.sum_union d, Finset.card_union_of_disjoint d, Nat.cast_add]
  field_simp
  ring

/-- One more repeat (Welford): the old mean on one side, the new one on the other. -/
theorem one_more (s : Finset N) (k : N) (h : k ∉ s) (hs : s.Nonempty) (x y : N → ℝ) :
    mean (insert k s) x = mean s x + (x k - mean s x) / (s.card + 1) ∧
      comoment (insert k s) x y =
        comoment s x y + (x k - mean s x) * (y k - mean (insert k s) y) := by
  have a : (0 : ℝ) < s.card := by exact_mod_cast hs.card_pos
  have c : (s.card : ℝ) + 1 ≠ 0 := by positivity
  constructor
  · simp only [mean, Finset.sum_insert h, Finset.card_insert_of_not_mem h, Nat.cast_add,
      Nat.cast_one]
    field_simp
    ring
  · rw [comoment_eq _ (Finset.insert_nonempty k s), comoment_eq _ hs]
    simp only [mean, Finset.sum_insert h, Finset.card_insert_of_not_mem h, Nat.cast_add,
      Nat.cast_one]
    field_simp
    ring

end Moments

/-- Repeats of the whole program with draws that are uncorrelated from one to the next:
centred products over `K - 1` are the covariance of the output on average.  No derivative
is in it, so it holds for a nonlinear program as well. -/
theorem repeats_unbiased [IsProbabilityMeasure μ] {K : ℕ} (hK : 1 < K)
    (X Y : Fin K → Ω → ℝ) (hX : ∀ k, MemLp (X k) 2 μ) (hY : ∀ k, MemLp (Y k) 2 μ)
    (mx my c : ℝ) (ex : ∀ k, ∫ ω, X k ω ∂μ = mx) (ey : ∀ k, ∫ ω, Y k ω ∂μ = my)
    (alike : ∀ k l, cov μ (X k) (Y l) = if k = l then c else 0) :
    ∫ ω, comoment Finset.univ (X · ω) (Y · ω) / (K - 1) ∂μ = c := by
  have k0 : (0 : ℝ) < K := by exact_mod_cast (by omega : 0 < K)
  have k1 : (K : ℝ) - 1 ≠ 0 := by
    have : (1 : ℝ) < K := by exact_mod_cast hK
    linarith
  have ne : (Finset.univ : Finset (Fin K)).Nonempty := ⟨⟨0, by omega⟩, Finset.mem_univ _⟩
  -- Centring by the sample's mean does not see the true one.
  have shift : ∀ ω, comoment Finset.univ (X · ω) (Y · ω) =
      ∑ k, (X k ω - mx) * (Y k ω - my) -
        (∑ k, ∑ l, (X k ω - mx) * (Y l ω - my)) / K := by
    intro ω
    have e : comoment Finset.univ (X · ω) (Y · ω) =
        comoment Finset.univ (fun k => X k ω - mx) (fun k => Y k ω - my) := by
      have m : ∀ (z : Fin K → ℝ) (r : ℝ),
          mean Finset.univ (fun k => z k - r) = mean Finset.univ z - r := by
        intro z r
        simp only [mean, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
          Fintype.card_fin, nsmul_eq_mul]
        field_simp
      simp only [comoment, m, sub_sub_sub_cancel_right]
    rw [e, comoment_eq _ ne, Finset.sum_mul_sum, Finset.card_univ, Fintype.card_fin]
  have int : ∀ k l, Integrable (fun ω => (X k ω - mx) * (Y l ω - my)) μ := fun k l =>
    ((hX k).sub (memLp_const _)).integrable_mul ((hY l).sub (memLp_const _))
  have val : ∀ k l, ∫ ω, (X k ω - mx) * (Y l ω - my) ∂μ = if k = l then c else 0 := by
    intro k l
    rw [← alike k l, cov, ex, ey]
  simp_rw [shift]
  rw [integral_div, integral_sub (integrable_finset_sum _ fun k _ => int k k)
    ((integrable_finset_sum _ fun k _ => integrable_finset_sum _ fun l _ =>
      int k l).div_const _), integral_div, integral_finset_sum _ fun k _ => int k k,
    integral_finset_sum _ fun k _ => integrable_finset_sum _ fun l _ => int k l]
  simp_rw [integral_finset_sum _ fun l _ => int _ l, val]
  simp only [Finset.sum_ite_eq, Finset.mem_univ, if_true, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp
  ring

end MriVerification.Uncertainty

-- The assumptions are part of what is checked: a `sorry` would show here.
/-- info: 'MriVerification.Uncertainty.second_moments' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.second_moments

/-- info: 'MriVerification.Uncertainty.covariance_pushforward' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.covariance_pushforward

/-- info: 'MriVerification.Uncertainty.covariance_symmetric' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.covariance_symmetric

/-- info: 'MriVerification.Uncertainty.covariance_positive' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.covariance_positive

/-- info: 'MriVerification.Uncertainty.factor_pushforward' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.factor_pushforward

/-- info: 'MriVerification.Uncertainty.fork' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.fork

/-- info: 'MriVerification.Uncertainty.join' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.join

/-- info: 'MriVerification.Uncertainty.independent_sources' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.independent_sources

/-- info: 'MriVerification.Uncertainty.a_shared_source_is_not_two' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.a_shared_source_is_not_two

/-- info: 'MriVerification.Uncertainty.realForm_mul' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.realForm_mul

/-- info: 'MriVerification.Uncertainty.realForm_adjoint' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.realForm_adjoint

/-- info: 'MriVerification.Uncertainty.realForm_one' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.realForm_one

/-- info: 'MriVerification.Uncertainty.circular_noise' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.circular_noise

/-- info: 'MriVerification.Uncertainty.quadrature_variance' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.quadrature_variance

/-- info: 'MriVerification.Uncertainty.whitening' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.whitening

/-- info: 'MriVerification.Uncertainty.coil_factor' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.coil_factor

/-- info: 'MriVerification.Uncertainty.complex_second_moment' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.complex_second_moment

/-- info: 'MriVerification.Uncertainty.jacobian_affine' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.jacobian_affine

/-- info: 'MriVerification.Uncertainty.first_order_is_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.first_order_is_exact

/-- info: 'MriVerification.Uncertainty.stages' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.stages

/-- info: 'MriVerification.Uncertainty.branches' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.branches

/-- info: 'MriVerification.Uncertainty.forward_is_backward' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.forward_is_backward

/-- info: 'MriVerification.Uncertainty.task_variance' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.task_variance

/-- info: 'MriVerification.Uncertainty.task_variance_of_a_factor' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.task_variance_of_a_factor

/-- info: 'MriVerification.Uncertainty.transpose_of_a_transpose' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.transpose_of_a_transpose

/-- info: 'MriVerification.Uncertainty.chain_backward' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.chain_backward

/-- info: 'MriVerification.Uncertainty.chosen_outputs' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.chosen_outputs

/-- info: 'MriVerification.Uncertainty.chosen_block_positive' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.chosen_block_positive

/-- info: 'MriVerification.Uncertainty.chosen_pairs' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.chosen_pairs

/-- info: 'MriVerification.Uncertainty.probe' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.probe

/-- info: 'MriVerification.Uncertainty.probes_unbiased' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.probes_unbiased

/-- info: 'MriVerification.Uncertainty.estimate_positive' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.estimate_positive

/-- info: 'MriVerification.Uncertainty.comoment_eq' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.comoment_eq

/-- info: 'MriVerification.Uncertainty.parts_add' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.parts_add

/-- info: 'MriVerification.Uncertainty.merge_means' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.merge_means

/-- info: 'MriVerification.Uncertainty.merge_comoments' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.merge_comoments

/-- info: 'MriVerification.Uncertainty.one_more' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.one_more

/-- info: 'MriVerification.Uncertainty.repeats_unbiased' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.Uncertainty.repeats_unbiased
