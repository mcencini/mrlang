/-!
Real quadrature addresses and logical source partitions in the CPU and CUDA
uncertainty estimator. This is a layout result under valid shape, stride,
allocation and source count premises. It makes no claim of independence
for finite pseudorandom numbers.
-/
set_option warningAsError true

namespace MriVerification.SourcePartition

/-- Distinct positional arguments use distinct source ordinals, also
    when both positions contain a reference to the same Noisy object.
    The second family starts at REPLICAS. -/
theorem source {i j : Nat} (hi : i < 2^32) (hj : j < 2^32) :
    i < 2^32 + j ∧ 2^32+j < 2^64 ∧
    (2^32+i = 2^32+j ↔ i = j) := by omega

private theorem slot {a b n m : Nat} (ia : a < n) (ib : b < m) :
    a*m+b < n*m := by
  have := Nat.mul_le_mul_right m ia
  rw [Nat.succ_mul] at this
  omega

/-- The factor pointer in back_place advances by the number of real
    components preceding the requested complex pair. -/
theorem factor {C r c : Nat} (limit : 2*C*C ≤ 2^31) (row : r < C)
    (column : c < C) : 2*(r*C+c)+1 < 2^31 := by
  have := slot row column
  rw [Nat.mul_assoc] at limit
  omega

/-- The order in Draw::at includes the quadrature as the last index. -/
def addr (C inner parts i c j p : Nat) :=
  ((i*C+c)*inner+j)*parts+p

/-- A slice of outer planes keeps the full signal's channel and inner axes.
    Before flattened planes is a whole number of earlier outer planes.
    Coordinates below are decomposed, so i,j are quotient and remainder. -/
theorem planes {outer C inner parts before count i c j p : Nat}
    (cut : before+count ≤ outer) (row : i < count) (channel : c < C)
    (col : j < inner) (part : p < parts) :
    addr C inner parts i c j p < count*C*inner*parts ∧
    addr C inner parts (before+i) c j p =
      before*C*inner*parts + addr C inner parts i c j p ∧
    addr C inner parts (before+i) c j p < outer*C*inner*parts := by
  refine ⟨slot (slot (slot row channel) col) part, ?_,
    slot (slot (slot (show before+i < outer by omega) channel) col) part⟩
  simp only [addr, Nat.add_mul, Nat.add_assoc]

/-- At axis zero, a channel slab starts at its first requested coil.
    A full lower triangular factor may still read *earlier* input coils. -/
theorem channels {C inner parts first count c j p : Nat}
    (cut : first+count ≤ C) (channel : c < count)
    (col : j < inner) (part : p < parts) :
    (c*inner+j)*parts+p < count*inner*parts ∧
    ((first+c)*inner+j)*parts+p =
      first*inner*parts + ((c*inner+j)*parts+p) ∧
    ((first+c)*inner+j)*parts+p < C*inner*parts := by
  refine ⟨slot (slot channel col) part, ?_,
    slot (slot (show first+c < C by omega) col) part⟩
  simp only [Nat.add_mul, Nat.add_assoc]

/-- The absolute place used by Draw::sigma is the full coordinate even
    when the scale array broadcasts along some of its dimensions. -/
theorem scale (before i j c inner a b d : Nat) (col : j < inner) :
    let place := i*inner+j + before*inner
    place/inner*a+c*b+place%inner*d = (before+i)*a+c*b+j*d := by
  have e : i*inner+j + before*inner = j + inner*(before+i) := by
    rw [Nat.mul_add, Nat.mul_comm inner before, Nat.mul_comm inner i]
    omega
  dsimp only
  rw [e, Nat.add_mul_div_left _ _ (show inner > 0 by omega),
     Nat.div_eq_of_lt col, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt col]
  simp

/-- A sample block cannot include a voxel in another block. -/
theorem blocks {i j a b : Nat} (ha : a < 1024) (hb : b < 1024)
    (same : i*1024+a = j*1024+b) : i=j ∧ a=b := by omega

/-- The word and the lane used by draw_place. This is the counter address
    before applying the generator. No injectivity of its output is assumed. -/
def counter (number k : Nat) : Nat × Nat :=
  ((number <<< 20) ||| (k / 2), k % 2)

theorem unpack {n k : Nat} (number : n < 2^44) (channel : k < 2^21) :
    (counter n k).1 < 2^64 ∧ (counter n k).1 / 2^20 = n ∧
    (counter n k).1 % 2^20 * 2 + (counter n k).2 = k := by
  have low : k / 2 < 2^20 := by omega
  simp only [counter, Nat.shiftLeft_eq]
  refine ⟨Nat.or_lt_two_pow (by omega) (by omega), ?_, ?_⟩
  · rw [Nat.or_div_two_pow, Nat.div_eq_of_lt low, Nat.or_zero]
    omega
  · rw [Nat.or_mod_two_pow, Nat.mod_eq_of_lt low,
        Nat.mul_mod_left, Nat.zero_or]
    omega

theorem counter_injective {n m k j : Nat} (hn : n < 2^44) (hm : m < 2^44)
    (hk : k < 2^21) (hj : j < 2^21) (same : counter n k = counter m j) :
    n = m ∧ k = j := by
  have a := unpack hn hk
  have b := unpack hm hj
  rw [same] at a
  exact ⟨a.2.1.symm.trans b.2.1, a.2.2.symm.trans b.2.2⟩

/-- Mirror the division-first tests in runtime/moments.h. All arguments
    here are after rejection of negative dimensions and strides. -/
def fits (room index step : Nat) : Bool :=
  decide (index = 0 ∨ step ≤ room / index)

theorem fits_iff {room i a : Nat} : fits room i a ↔ i * a ≤ room := by
  simp only [fits, decide_eq_true_eq]
  by_cases h : i = 0
  · simp [h]
  · rw [Nat.mul_comm, ← Nat.le_div_iff_mul_le (show 0 < i by omega)]
    simp [h]

def room : Nat := (2^63-1)/4-1

def allowsScale (i c j a b d : Nat) : Bool :=
  fits room i a && fits (room - i*a) c b && fits (room - i*a - c*b) j d

/-- Every byte of every admitted float including the last one fits the
    signed offset domain. Allocation and object lifetime remain premises. -/
theorem scale_bounded {i c j a b d row chan col : Nat}
    (ok : allowsScale i c j a b d) (r : row ≤ i) (k : chan ≤ c) (l : col ≤ j) :
    (row*a + chan*b + col*d)*4 + 3 < 2^63 := by
  simp only [allowsScale, Bool.and_eq_true, fits_iff, room] at ok
  have := Nat.mul_le_mul_right a r
  have := Nat.mul_le_mul_right b k
  have := Nat.mul_le_mul_right d l
  omega

/-- The CUDA launch admits no empty grid or wraparound. Empty draws
    return on the host. Exactly the live prefix passes the kernel guard. -/
theorem grid {n : Nat} (pos : 0 < n) (cap : n ≤ (2^31-1)*256) :
    let blocks := (n+255)/256
    0 < blocks ∧ blocks < 2^31 ∧ (blocks-1)*256 < n ∧ n ≤ blocks*256 := by
  dsimp only
  omega

/-- A shared input X gives both branches the same X². The numerator is
    the exact centred sum for the pair (a X², b X²) when mean(X²) = 1. -/
def cross (xs : List Int) (a b : Int) : Int :=
  (xs.map (fun x => a*(x*x-1) * (b*(x*x-1)))).sum

theorem shared (xs : List Int) (a b : Int) :
    cross xs a b = a*b * cross xs 1 1 := by
  induction xs with
  | nil => simp [cross]
  | cons x xs ih =>
    simp only [cross, List.map_cons, List.sum_cons, Int.mul_add, Int.one_mul] at ih ⊢
    rw [ih]
    simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]

/-- Both tables have zero mean and variance one. The covariance of
    (X², 2 X²) on their uniform laws has cross entry 0 versus 48/8. -/
theorem nonlinear_laws :
    let a : List Int := [-1,1,-1,1,-1,1,-1,1]
    let b : List Int := [-2,2,0,0,0,0,0,0]
    a.sum = 0 ∧ b.sum = 0 ∧ (a.map (fun x => x*x)).sum = 8 ∧
      (b.map (fun x => x*x)).sum = 8 ∧ cross a 1 2 = 0 ∧ cross b 1 2 = 48 := by
  decide

/-- Guard over nonnegative Draw dimensions, after null pointer and mode
    validation. Native code uses division before multiplying. -/
def accepts (outer inner channels first count parts off n a b d : Nat)
    (mixed backward scaled : Bool) : Bool :=
  decide (0 < channels ∧ channels ≤ (if mixed then 32768 else 2^21) ∧
    0 < count ∧ first+count ≤ channels ∧ (backward = true → count = channels) ∧
    (parts = 1 ∨ parts = 2) ∧ n < 2^44) &&
  (outer == 0 || inner == 0 ||
    (decide (outer*count*inner*parts ≤ (2^63-1)/4 ∧ off+outer*inner < 2^63) &&
      (!scaled || allowsScale ((off+outer*inner-1)/inner) (first+count-1) (inner-1) a b d)))

theorem extent {outer inner count parts : Nat} (hi : 0 < inner)
    (hc : 0 < count) (hp : 0 < parts) :
    outer ≤ (2^63-1)/4/inner/count/parts ↔ outer*count*inner*parts ≤ (2^63-1)/4 := by
  rw [Nat.le_div_iff_mul_le hp, Nat.le_div_iff_mul_le hc, Nat.le_div_iff_mul_le hi]
  simp only [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]

/-- Every Draw::at quadrature access fits the host's declared float extent,
    including an adjoint over the complete set of channels. -/
theorem at_bounded {outer inner C first count parts off n a b d i c j p : Nat}
    {mixed back scaled : Bool}
    (ok : accepts outer inner C first count parts off n a b d mixed back scaled)
    (row : i < outer) (ch : first ≤ c) (last : c < first+count) (col : j < inner)
    (part : p < parts) :
    ((i*count+c-first)*inner+j)*parts+p < (2^63-1)/4 := by
  have large := Nat.ne_of_gt (show outer > 0 by omega)
  have wide := Nat.ne_of_gt (show inner > 0 by omega)
  simp [accepts, large, wide] at ok
  have loc := slot (slot (slot row (show c-first < count by omega)) col) part
  rw [Nat.add_sub_assoc ch]
  omega

/-- Each real output view may have a different stride. This includes
    stride two for one quadrature of a complex tensor. -/
theorem view_bounded {n x stride : Nat} (active : x < n)
    (ok : fits room (n-1) stride) : x*stride*4+3 < 2^63 := by
  have upper := Nat.mul_le_mul_right stride (show x ≤ n-1 by omega)
  rw [fits_iff] at ok
  unfold room at ok
  omega

theorem sigma_bounded {outer inner C first count parts off n a b d place c : Nat}
    {mixed back : Bool}
    (ok : accepts outer inner C first count parts off n a b d mixed back true)
    (live : place < outer*inner) (last : c < first+count) :
    off+place < 2^63 ∧ ((off+place)/inner*a+c*b+(off+place)%inner*d)*4+3 < 2^63 := by
  have large : outer ≠ 0 := by intro h; simp [h] at live
  have wide : inner ≠ 0 := by intro h; simp [h] at live
  simp [accepts, large, wide] at ok
  have quotient : (off+place)/inner ≤ (off+outer*inner-1)/inner :=
    (Nat.le_div_iff_mul_le (by omega)).2
      (Nat.le_trans (Nat.div_mul_le_self (off+place) inner) (by omega))
  have tail := Nat.mod_lt (off+place) (show 0 < inner by omega)
  exact ⟨by omega, scale_bounded ok.2.2 quotient (by omega) (by omega)⟩

end MriVerification.SourcePartition
