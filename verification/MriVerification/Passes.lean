import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Matrix.Block
import MriVerification.ShortTransforms

/-!
# A product put together from passes

What `runtime/common/compose.h` relies on when it plans the passes of a product that has
no kernel. The images between two passes are a finite type; those of coils,
coefficients and segments are not told apart, as there. No statement is about rounding,
about what a pass computes inside, or about addresses in machine arithmetic.
-/

open scoped BigOperators

set_option warningAsError true

namespace MriVerification.Passes

open MriVerification.ShortTransforms

/-! ## Arrays kept where they matter -/

/-- `windows`: what comes before is zero outside of `S`, what comes after reads `N` only.
Then an array kept on both is enough, whatever the two are. -/
theorem only_the_window {X n Y : Type*} (before : X → n → ℂ) (after : (n → ℂ) → Y)
    (S N : n → Prop) [DecidablePred S] [DecidablePred N]
    (zero : ∀ x i, ¬ S i → before x i = 0)
    (reads : ∀ u v : n → ℂ, (∀ i, N i → u i = v i) → after u = after v) (x : X) :
    after (fun i => if S i ∧ N i then before x i else 0) = after (before x) := by
  apply reads
  intro i hi
  by_cases h : S i
  · simp [h, hi]
  · simp [h, zero x i h]

/-- Weights behind a zero-fill or a crop that moves every place by `s` are those from
`s` on in front of it: a fill is no pass. -/
theorem weights_through_a_shift (d x : ℤ → ℂ) (s r : ℤ) :
    d r * x (r - s) = (fun j => d (j + s) * x j) (r - s) := by simp

/-- `sampled`: a transform along one axis and samples picked along another change
places. Both are any matrices here, so it holds for the adjoints too. -/
theorem axes_apart {a a' b b' : Type*} [Fintype a] [Fintype b] (T : a' → a → ℂ)
    (G : b' → b → ℂ) (x : a → b → ℂ) (k : a') (l : b') :
    ∑ i, T k i * ∑ j, G l j * x i j = ∑ j, G l j * ∑ i, T k i * x i j := by
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring

/-! ## Parts that take turns -/

/-- `parts`: where no pass leads from an image of one part to one of another, the parts
done one after the other, each with its own images alone, add up to the product. The
output and the input may be shared by all. -/
theorem parts_in_turn {o κ ι P : Type*} [Fintype κ] [Fintype ι] [Fintype P] [DecidableEq P]
    (part : κ → P) (last : o → κ → ℂ) (middle : κ → κ → ℂ) (first : κ → ι → ℂ)
    (apart : ∀ k l, part k ≠ part l → middle k l = 0) (x : ι → ℂ) (y : o) :
    ∑ k, last y k * ∑ l, middle k l * ∑ i, first l i * x i =
      ∑ p, ∑ k with part k = p, last y k *
        ∑ l with part l = p, middle k l * ∑ i, first l i * x i := by
  rw [← Finset.sum_fiberwise (s := Finset.univ) (g := part)]
  refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun k hk => ?_
  have hk : part k = p := by simpa using hk
  congr 1
  rw [Finset.sum_filter]
  refine Finset.sum_congr rfl fun l _ => ?_
  split
  · rfl
  · next h => rw [apart k l (by rw [hk]; exact fun e => h e.symm), zero_mul]

/-- `terms`: products of the same factors with weights of their own, added up, are one
product over the images of all of them. -/
theorem terms_are_images {t o k l i : Type*} [Fintype t] [DecidableEq t] [Fintype k]
    [Fintype l] (A : t → Matrix o k ℂ) (M : t → Matrix k l ℂ) (B : t → Matrix l i ℂ) :
    (Matrix.of fun y (q : k × t) => A q.2 y q.1) * Matrix.blockDiagonal M *
      (Matrix.of fun (q : l × t) x => B q.2 q.1 x) = ∑ s, A s * M s * B s := by
  ext y x
  simp only [Matrix.mul_apply, Matrix.of_apply, Matrix.blockDiagonal_apply, Matrix.sum_apply,
    Fintype.sum_prod_type_right, mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, if_true]
  refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun q _ => ?_
  congr 1
  rw [Finset.sum_comm]
  simp

/-! ## Working memory -/

/-- Whether `size` entries from `at_` on meet an array `(offset, size)`. -/
def meets (at_ size : ℕ) (b : ℕ × ℕ) : Prop := at_ < b.1 + b.2 ∧ b.1 < at_ + size

instance (at_ size : ℕ) (b : ℕ × ℕ) : Decidable (meets at_ size b) := by
  unfold meets; infer_instance

/-- One look at an array that lives at the same time: behind it, if they meet. -/
def step (size at_ : ℕ) (b : ℕ × ℕ) : ℕ := if meets at_ size b then b.1 + b.2 else at_

theorem step_le (size at_ : ℕ) (b : ℕ × ℕ) : at_ ≤ step size at_ b := by
  unfold step meets; split <;> omega

theorem scan_le (size : ℕ) (others : List (ℕ × ℕ)) :
    ∀ at_, at_ ≤ others.foldl (step size) at_ := by
  induction others with
  | nil => intro _; exact le_rfl
  | cons b rest ih => intro at_; exact (step_le size at_ b).trans (ih _)

/-- The loop that places an array ends when a look at all others moves nothing. Then it
meets none of them. -/
theorem placed_apart (size : ℕ) (others : List (ℕ × ℕ)) :
    ∀ at_, others.foldl (step size) at_ = at_ → ∀ b ∈ others, ¬ meets at_ size b := by
  induction others with
  | nil => simp
  | cons b rest ih =>
    intro at_ still
    have low := scan_le size rest (step size at_ b)
    have here : step size at_ b = at_ :=
      le_antisymm (by rw [List.foldl_cons] at still; omega) (step_le size at_ b)
    have free : ¬ meets at_ size b := by
      intro h
      simp only [step, h, if_true] at here
      unfold meets at h
      omega
    rw [List.foldl_cons, here] at still
    intro c hc
    rcases List.mem_cons.mp hc with rfl | hc
    · exact free
    · exact ih at_ still c hc

/-- What is written into an array leaves one that it does not meet as it was. -/
theorem others_stay (memory new : ℕ → ℂ) (at_ size : ℕ) (b : ℕ × ℕ)
    (apart : ¬ meets at_ size b) (i : ℕ) (hi : i < b.2) :
    (if at_ ≤ b.1 + i ∧ b.1 + i < at_ + size then new (b.1 + i) else memory (b.1 + i)) =
      memory (b.1 + i) := by
  unfold meets at apart
  rw [if_neg]
  omega

/-- `stays`: passes that each read one image and write it where it was, no image read or
written by two of them, give what they would from one array to another, in any order. -/
theorem in_place {κ V : Type*} [DecidableEq κ] (f : κ → V → V) (order : List κ)
    (once : order.Nodup) (memory : κ → V) (k : κ) :
    order.foldl (fun m j => Function.update m j (f j (m j))) memory k =
      if k ∈ order then f k (memory k) else memory k := by
  induction order generalizing memory with
  | nil => simp
  | cons j rest ih =>
    obtain ⟨new, once⟩ := List.nodup_cons.mp once
    rw [List.foldl_cons, ih once]
    by_cases h : k = j
    · subst h; simp [new]
    · simp [h, Function.update_of_ne h]

/-! ## Samples picked one by one, rolls and centres -/

variable {E G : Type*} [Fintype E] [Fintype G] [DecidableEq G]

/-- A sample from the place a table names, zero where it names none. -/
def pick (place : E → Option G) (x : G → ℂ) (e : E) : ℂ := (place e).elim 0 x

/-- The way back: every place adds up its own samples. -/
noncomputable def collect (place : E → Option G) (y : E → ℂ) (g : G) : ℂ := ∑ e with place e = some g, y e

/-- The two are adjoints. As a place is written by itself alone, no two threads meet. -/
theorem collect_is_the_adjoint (place : E → Option G) (x : G → ℂ) (y : E → ℂ) :
    ∑ e, star (y e) * pick place x e = ∑ g, star (collect place y g) * x g := by
  simp only [collect, star_sum, Finset.sum_mul, Finset.sum_filter, ite_mul, zero_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun e _ => ?_
  cases h : place e with
  | none => simp [pick, h]
  | some g =>
    rw [Finset.sum_eq_single g (fun c _ hc => by simp [Ne.symm hc]) (by simp)]
    simp [pick, h]

/-- A roll by `s` along an axis of `n` places is two copies: its first `s` places come
from the last ones, the others from `s` before them. Along three axes, eight. -/
theorem roll_is_two_boxes (n s j : ℤ) (h0 : 0 ≤ s) (hs : s < n) (h1 : 0 ≤ j) (hj : j < n) :
    (j - s) % n = if j < s then n - s + j else j - s := by
  split
  · rw [← Int.add_emod_right, Int.emod_eq_of_lt] <;> omega
  · rw [Int.emod_eq_of_lt] <;> omega

variable {e : ℚ → ℂ}

/-- Half a turn, `j` times. -/
theorem half_turns (he : Turn e) (half : e (1 / 2) = -1) (j : ℕ) : e (j / 2) = (-1) ^ j := by
  induction j with
  | zero => simpa using he.whole 0
  | succ j ih =>
    rw [pow_succ, ← ih, ← half, ← he.add]
    congr 1
    push_cast
    ring

/-- The entries of a transform are so. -/
theorem half_exp : Complex.exp (-(2 * Real.pi * Complex.I * ((1 / 2 : ℚ) : ℂ))) = -1 := by
  have h : -(2 * Real.pi * Complex.I * ((1 / 2 : ℚ) : ℂ)) = -(Real.pi * Complex.I) := by
    push_cast
    ring
  rw [h, Complex.exp_neg, Complex.exp_pi_mul_I]
  norm_num

/-- A centred transform of even length `2 m` is the plain one with the sign of every other
place changed on both sides, and one sign, `(-1)^m`, for all. -/
theorem centred (he : Turn e) (half : e (1 / 2) = -1) (m : ℕ) (hm : m ≠ 0) (k r : ℕ) :
    e (((k : ℚ) - m) * (r - m) / (2 * m)) =
      (-1) ^ m * ((-1) ^ k * ((-1) ^ r * e (k * r / (2 * m)))) := by
  have hm : (m : ℚ) ≠ 0 := by exact_mod_cast hm
  have parts : ((k : ℚ) - m) * (r - m) / (2 * m) =
      m / 2 + (k / 2 + (r / 2 + (k * r / (2 * m) + ((-(k + r) : ℤ) : ℚ)))) := by
    field_simp
    ring
  rw [parts]
  simp only [he.add, he.whole, half_turns he half, mul_one]

end MriVerification.Passes
