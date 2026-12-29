import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Data.Real.Basic

/-!
Candidate proof of the #254/#173 dictionary rerank guard. The reference score
is a finite value of an explicitly chosen full-precision scorer, and each
interval is certified for that score. Abstract order theory does not prove a
machine floating-point error bound or prescribe a dictionary representation.
The original atom identifier, rather than a grouped/padded storage position,
breaks ties. Duplicate storage positions may share an original identifier.
-/

set_option warningAsError true

namespace MriVerification.DictionaryRerank

section Order

variable {I S J : Type*} [PartialOrder S] [PartialOrder J]

/-- Every score has a certified two-sided bound in the chosen score domain. -/
def Certified (score lower upper : I → S) : Prop :=
  ∀ i, lower i ≤ score i ∧ score i ≤ upper i

/-- An item is retained when its upper bound reaches every lower bound.
Equality is intentionally retained. -/
def Keep (lower upper : I → S) (i : I) : Prop :=
  ∀ j, lower j ≤ upper i

/-- A deterministic maximizer on an allowed set: on equal scores the lowest
original index wins. -/
def Winner (allowed : I → Prop) (score : I → S) (index : I → J) (w : I) : Prop :=
  allowed w ∧ ∀ i, allowed i → score i ≤ score w ∧ (score i = score w → index w ≤ index i)

/-- A witnessed maximum lower bound permits the equivalent scalar guard. -/
theorem threshold_guard (lower upper : I → S) (b i : I)
    (bestLower : ∀ j, lower j ≤ lower b) :
    Keep lower upper i ↔ lower b ≤ upper i :=
  ⟨fun h => h b, fun h j => le_trans (bestLower j) h⟩

/-- In particular, an upper bound exactly equal to the threshold is retained. -/
theorem threshold_equality_kept (lower upper : I → S) (b i : I)
    (bestLower : ∀ j, lower j ≤ lower b) (same : upper i = lower b) :
    Keep lower upper i :=
  (threshold_guard lower upper b i bestLower).2 (le_of_eq same.symm)

/-- Every exhaustive maximizer, including every tied maximizer, survives. -/
theorem winner_retained (score lower upper : I → S) (index : I → J) (w : I)
    (bounds : Certified score lower upper)
    (full : Winner (fun _ => True) score index w) :
    Keep lower upper w := by
  intro j
  exact le_trans (bounds j).1
    (le_trans (full.2 j True.intro).1 (bounds w).2)

/-- A strict interval separation is a valid exclusion witness. -/
theorem strict_excluded (score lower upper : I → S) (index : I → J) (i j : I)
    (bounds : Certified score lower upper) (separated : upper i < lower j) :
    ¬ Winner (fun _ => True) score index i := by
  intro full
  have loses : score i < score j :=
    lt_of_lt_of_le (lt_of_le_of_lt (bounds i).2 separated) (bounds j).1
  exact (not_le_of_gt loses) (full.2 j True.intro).1

/-- Exact reference rescoring of the retained set preserves both winning
score and the first original atom identifier. Physical slots need not be
equal because padding can repeat a logical atom. -/
theorem rerank_preserves_winner (score lower upper : I → S) (index : I → J) (w q : I)
    (bounds : Certified score lower upper)
    (full : Winner (fun _ => True) score index w)
    (rescored : Winner (Keep lower upper) score index q) :
    score q = score w ∧ index q = index w := by
  have kept := winner_retained score lower upper index w bounds full
  have fq := full.2 q True.intro
  have rwin := rescored.2 w kept
  have equalScore : score q = score w := le_antisymm fq.1 rwin.1
  exact ⟨equalScore, le_antisymm (rwin.2 equalScore.symm) (fq.2 equalScore)⟩

end Order

/-- Exact score interval for a complex correlation whose two magnitudes have
certified, nonnegative box bounds. The scorer itself is not certified by this
statement; that requires separate control of quantization, normalization,
input scaling, accumulation, saturation, and rounding. -/
theorem complex_score_box (re im loRe hiRe loIm hiIm : ℝ)
    (loRe0 : 0 ≤ loRe) (loIm0 : 0 ≤ loIm)
    (reBand : loRe ≤ |re| ∧ |re| ≤ hiRe)
    (imBand : loIm ≤ |im| ∧ |im| ≤ hiIm) :
    loRe ^ 2 + loIm ^ 2 ≤ re ^ 2 + im ^ 2 ∧
      re ^ 2 + im ^ 2 ≤ hiRe ^ 2 + hiIm ^ 2 := by
  have lr := (sq_le_sq₀ loRe0 (abs_nonneg re)).2 reBand.1
  have li := (sq_le_sq₀ loIm0 (abs_nonneg im)).2 imBand.1
  have ur := (sq_le_sq₀ (abs_nonneg re) (le_trans (abs_nonneg re) reBand.2)).2 reBand.2
  have ui := (sq_le_sq₀ (abs_nonneg im) (le_trans (abs_nonneg im) imBand.2)).2 imBand.2
  simp only [sq_abs] at lr li ur ui
  exact ⟨add_le_add lr li, add_le_add ur ui⟩

end MriVerification.DictionaryRerank

-- The abstract order proofs use only provided order laws, with no numerical
-- real-implementation axioms attached. Exact messages await Lean CI.
/-- info: 'MriVerification.DictionaryRerank.threshold_guard' does not depend on any axioms -/
#guard_msgs in
#print axioms MriVerification.DictionaryRerank.threshold_guard

/-- info: 'MriVerification.DictionaryRerank.threshold_equality_kept' does not depend on any axioms -/
#guard_msgs in
#print axioms MriVerification.DictionaryRerank.threshold_equality_kept

/-- info: 'MriVerification.DictionaryRerank.winner_retained' does not depend on any axioms -/
#guard_msgs in
#print axioms MriVerification.DictionaryRerank.winner_retained

/-- info: 'MriVerification.DictionaryRerank.strict_excluded' does not depend on any axioms -/
#guard_msgs in
#print axioms MriVerification.DictionaryRerank.strict_excluded

/-- info: 'MriVerification.DictionaryRerank.rerank_preserves_winner' does not depend on any axioms -/
#guard_msgs in
#print axioms MriVerification.DictionaryRerank.rerank_preserves_winner

/-- info: 'MriVerification.DictionaryRerank.complex_score_box' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms MriVerification.DictionaryRerank.complex_score_box
