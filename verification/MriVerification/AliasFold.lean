import Std.Tactic

/-!
The even/odd line projection in _sense_storage._projector.
The axis is represented as two equally sized chunks. All other axes
are independent. The spectral argument assumes a left inverse, the
DFT half-period shift law, and preservation of signed averages.
-/
set_option warningAsError true
namespace MriVerification.AliasFold

/-- Axis coordinate of the lower or upper member of an alias pair. -/
def site {n : Nat} (upper : Bool) (i : Fin n) : Fin (n + n) :=
  ⟨if upper then n + i.val else i.val, by split <;> omega⟩

/-- Every logical index is visited. -/
theorem covers {n : Nat} (j : Fin (n+n)) :
    ∃ (upper : Bool) (i : Fin n), site upper i = j := by
  by_cases h : j.val < n
  · exact ⟨false, ⟨j.val, h⟩, rfl⟩
  · refine ⟨true, ⟨j.val - n, by omega⟩, ?_⟩
    apply Fin.ext
    change n + (j.val - n) = j.val
    omega

/-- Two distinct writes cannot alias on an injectively stored axis. -/
theorem unique {n : Nat} (a b : Bool) (i j : Fin n)
    (h : site a i = site b j) : a = b ∧ i = j := by
  have v := congrArg Fin.val h
  cases a <;> cases b <;> simp [site] at v ⊢ <;> omega

/-- Include the last byte accessed by a strided store. The supplied
capacity can be a machine bound or a smaller allocation limit. -/
theorem bounded {n base stride width cap : Nat} (a : Bool) (i : Fin n)
    (hw : width ≤ stride) (room : base + (n+n)*stride ≤ cap) :
    base + (site a i).val * stride + width ≤ cap := by
  have h := Nat.mul_le_mul_right stride (show (site a i).val + 1 ≤ n+n from (site a i).isLt)
  rw [Nat.add_mul, Nat.one_mul] at h
  omega

variable {V K : Type}

/-- Keep the signed average and copy it to the second site with the
sign for odd lines. 'mean true x y' denotes (x - y)/2. -/
def fold (mean : Bool → V → V → V) (neg : V → V) (odd : Bool) (x : V × V) : V × V :=
  let first := mean odd x.1 x.2
  (first, if odd then neg first else first)

/-- Exact parity selection after transforming a half-period swap.
K may index an entire frequency grid, including batch coordinates.
No hypothesis about an implementation of the inverse on arbitrary
spectra is needed. -/
theorem projection (mean : Bool → V → V → V) (neg : V → V) (zero : V)
    (parity : K → Bool) (F : V × V → K → V) (G : (K → V) → V × V)
    (undo : ∀ x, G (F x) = x)
    (shift : ∀ x y k, F (y,x) k = if parity k then neg (F (x,y) k) else F (x,y) k)
    (linear : ∀ s x y k,
      F (mean s x.1 y.1, mean s x.2 y.2) k = mean s (F x k) (F y k))
    (swap : ∀ s x y, mean s y x = if s then neg (mean s x y) else mean s x y)
    (plus : ∀ v, mean false v v = v)
    (minus : ∀ v, mean true v v = zero)
    (cancel : ∀ v, mean false v (neg v) = zero)
    (reinforce : ∀ v, mean true v (neg v) = v)
    (odd : Bool) (x y : V) :
    G (fun k => if parity k = odd then F (x,y) k else zero) =
      fold mean neg odd (x,y) := by
  have spec : F (fold mean neg odd (x,y)) =
      (fun k => if parity k = odd then F (x,y) k else zero) := by
    funext k
    unfold fold
    dsimp
    rw [← swap odd x y, linear odd (x,y) (y,x) k, shift x y k]
    cases odd <;> cases h : parity k <;> simp [plus, minus, cancel, reinforce]
  rw [← spec, undo]

end MriVerification.AliasFold
