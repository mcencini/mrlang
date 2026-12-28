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

/-! ## Parts of a product, pass by pass

`groups` lets a card do a pass of several parts in one launch, and then the next pass. A part
reads the input and working memory of its own, and writes there and to images of the output,
which nobody reads. -/

section Launches

variable {I K W V : Type*}

/-- One order comes from another by swapping neighbours that belong to different parts. -/
inductive Swaps : List (I × K) → List (I × K) → Prop
  | refl (l) : Swaps l l
  | swap (a : List (I × K)) (s t : I × K) (b : List (I × K)) (h : s.1 ≠ t.1) :
      Swaps (a ++ s :: t :: b) (a ++ t :: s :: b)
  | trans {l m n} : Swaps l m → Swaps m n → Swaps l n

namespace Swaps

theorem before (c : List (I × K)) {l m : List (I × K)} (h : Swaps l m) :
    Swaps (c ++ l) (c ++ m) := by
  induction h with
  | refl l => exact refl _
  | swap a s t b h => simpa using swap (c ++ a) s t b h
  | trans _ _ one two => exact one.trans two

/-- One pass goes past those of other parts. -/
theorem past (s : I × K) (l r : List (I × K)) (h : ∀ t ∈ l, t.1 ≠ s.1) :
    Swaps (l ++ s :: r) (s :: l ++ r) := by
  induction l with
  | nil => exact refl _
  | cons t l ih =>
    have one := (ih fun u hu => h u (List.mem_cons_of_mem _ hu)).before [t]
    exact one.trans (swap [] t s (l ++ r) (h t List.mem_cons_self))

theorem blocks (l c r : List (I × K)) (h : ∀ t ∈ l, ∀ s ∈ c, t.1 ≠ s.1) :
    Swaps (l ++ (c ++ r)) (c ++ (l ++ r)) := by
  induction c with
  | nil => exact refl _
  | cons s c ih =>
    have one := past s l (c ++ r) fun t ht => h t ht s List.mem_cons_self
    exact one.trans ((ih fun t ht u hu => h t ht u (List.mem_cons_of_mem _ hu)).before [s])

end Swaps

/-- Part after part, each from its first pass to its last. -/
def apart (parts : List I) (passes : List K) : List (I × K) :=
  parts.flatMap fun i => passes.map (Prod.mk i)

/-- Pass after pass, each of all parts. -/
def together (parts : List I) (passes : List K) : List (I × K) :=
  passes.flatMap fun k => parts.map (·, k)

theorem first_pass (parts : List I) (once : parts.Nodup) (k : K) (passes : List K) :
    Swaps (parts.map (·, k) ++ apart parts passes) (apart parts (k :: passes)) := by
  induction parts with
  | nil => exact .refl _
  | cons i rest ih =>
    obtain ⟨new, once⟩ := List.nodup_cons.mp once
    have move := Swaps.blocks (rest.map (·, k)) (passes.map (Prod.mk i)) (apart rest passes) (by
      simp only [List.mem_map, forall_exists_index, and_imp]
      rintro _ j hj rfl _ q _ rfl same
      exact new ((show j = i from same) ▸ hj))
    have all := (move.trans ((ih once).before _)).before [(i, k)]
    simpa [apart] using all

/-- Pass by pass is an order that swaps give. -/
theorem swapped (parts : List I) (once : parts.Nodup) (passes : List K) :
    Swaps (together parts passes) (apart parts passes) := by
  induction passes with
  | nil =>
    have none : apart parts ([] : List K) = [] := by simp [apart]
    rw [none]
    exact .refl _
  | cons k rest ih =>
    have one := ih.before (parts.map (·, k))
    simpa [together] using one.trans (first_pass parts once k rest)

variable [DecidableEq I]

/-- The working memory of all parts behind some passes: each changes that of its part. -/
def memory (go : I × K → W → W) (l : List (I × K)) (m : I → W) : I → W :=
  l.foldl (fun m s => Function.update m s.1 (go s (m s.1))) m

/-- What is written to one image of the output, in this order: whether it is added, and the
value. It depends on the working memory of the part alone. -/
def written (go : I × K → W → W) (out : I × K → W → List (Bool × V)) :
    List (I × K) → (I → W) → List (Bool × V)
  | [], _ => []
  | s :: l, m => out s (m s.1) ++ written go out l (Function.update m s.1 (go s (m s.1)))

theorem written_append (go : I × K → W → W) (out : I × K → W → List (Bool × V))
    (a b : List (I × K)) (m : I → W) :
    written go out (a ++ b) m = written go out a m ++ written go out b (memory go a m) := by
  induction a generalizing m with
  | nil => rfl
  | cons s a ih => simp [written, memory, ih]

/-- Swaps change neither the memory nor what is written, only the order of the latter. -/
theorem same_writes (go : I × K → W → W) (out : I × K → W → List (Bool × V))
    {l r : List (I × K)} (h : Swaps l r) (m : I → W) :
    memory go l m = memory go r m ∧ (written go out l m).Perm (written go out r m) := by
  induction h with
  | refl l => exact ⟨rfl, .refl _⟩
  | trans _ _ one two => exact ⟨one.1.trans two.1, one.2.trans two.2⟩
  | swap a s t b h =>
    constructor
    · simp only [memory, List.foldl_append, List.foldl_cons]
      rw [Function.update_of_ne h.symm, Function.update_of_ne h, Function.update_comm h]
    · rw [written_append, written_append]
      refine List.Perm.append_left _ ?_
      simp only [written]
      rw [Function.update_of_ne h.symm, Function.update_of_ne h, Function.update_comm h,
        ← List.append_assoc, ← List.append_assoc]
      exact List.Perm.append_right _ List.perm_append_comm

/-- An image of the output behind such writes. -/
def put [Add V] (l : List (Bool × V)) (o : V) : V :=
  l.foldl (fun o w => if w.1 then o + w.2 else w.2) o

/-- Only the first write to an image may do away with what it held. -/
def FirstSets (l : List (Bool × V)) : Prop := ∀ w ∈ l.tail, w.1 = true

theorem put_adds [AddCommMonoid V] (l : List (Bool × V)) (h : ∀ w ∈ l, w.1 = true) (o : V) :
    put l o = o + (l.map Prod.snd).sum := by
  induction l generalizing o with
  | nil => simp [put]
  | cons w l ih =>
    have rest := ih (fun u hu => h u (List.mem_cons_of_mem _ hu)) (o + w.2)
    simp only [put, List.foldl_cons, h w List.mem_cons_self, if_true] at rest ⊢
    rw [rest, List.map_cons, List.sum_cons, add_assoc]

theorem put_any_order [AddCommMonoid V] {l r : List (Bool × V)} (h : l.Perm r)
    (hl : FirstSets l) (hr : FirstSets r) (o : V) : put l o = put r o := by
  by_cases all : ∀ w ∈ l, w.1 = true
  · rw [put_adds l all, put_adds r fun w hw => all w (h.mem_iff.mpr hw), (h.map _).sum_eq]
  · push_neg at all
    obtain ⟨w, hw, sets⟩ := all
    have head : ∀ {q : List (Bool × V)}, w ∈ q → FirstSets q → ∃ t, q = w :: t := by
      intro q hq first
      cases q with
      | nil => simp at hq
      | cons a t =>
        rcases List.mem_cons.mp hq with same | later
        · exact ⟨t, by rw [same]⟩
        · exact absurd (first w later) sets
    obtain ⟨a, rfl⟩ := head hw hl
    obtain ⟨b, rfl⟩ := head (h.mem_iff.mp hw) hr
    have rest := h.cons_inv
    simp only [put, List.foldl_cons, sets, if_false]
    exact (put_adds a hl w.2).trans (by
      rw [(rest.map _).sum_eq]; exact (put_adds b hr w.2).symm)

/-- `groups`: where in both orders only the first write to an image may replace what it held,
all parts pass by pass leave there what they do one after the other. The planner has it so
part by part, and `side_by_side` asks for it pass by pass. -/
theorem one_launch [AddCommMonoid V] (go : I × K → W → W) (out : I × K → W → List (Bool × V))
    (parts : List I) (once : parts.Nodup) (passes : List K) (m : I → W) (o : V)
    (planned : FirstSets (written go out (apart parts passes) m))
    (asked : FirstSets (written go out (together parts passes) m)) :
    put (written go out (together parts passes) m) o =
      put (written go out (apart parts passes) m) o :=
  put_any_order (same_writes go out (swapped parts once passes) m).2 asked planned o

end Launches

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
