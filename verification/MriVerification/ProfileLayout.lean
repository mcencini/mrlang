/-! Parameterized CPU profile worker memory, in logical elements.
All shapes, products and pitches are mathematical naturals. -/
set_option warningAsError true
namespace MriVerification.ProfileLayout

/-- Add one dimension as in the host descriptor loop. A singleton
dimension permits an arbitrary pitch. -/
theorem grow {span pitch length i atInner : Nat}
    (inside : atInner < span) (valid : i < length) :
    i * pitch + atInner < span + (length - 1) * pitch := by
  have := Nat.mul_le_mul_right pitch (show i ≤ length - 1 by omega)
  omega

theorem separate {span pitch length i j a b : Nat}
    (left : i < length) (right : j < length)
    (wide : 1 < length → span ≤ pitch)
    (ha : a < span) (hb : b < span)
    (same : i * pitch + a = j * pitch + b) : i = j ∧ a = b := by
  rcases Nat.lt_trichotomy i j with h | h | h
  · have := Nat.mul_le_mul_right pitch h
    rw [Nat.succ_mul] at this
    have := wide (by omega)
    omega
  · subst j
    omega
  · have := Nat.mul_le_mul_right pitch h
    rw [Nat.succ_mul] at this
    have := wide (by omega)
    omega

/-- Either sorted order of rows and derivative columns is allowed.
No two different workers or columns can own the same complex number.
Adjacent real/imaginary words and distinct bytes remain disjoint. -/
theorem owner {v n m p q i j k l x y a b : Nat}
    (first : 1 < n → v ≤ p) (second : 1 < m → v + (n-1)*p ≤ q)
    (hi : i < n) (hj : j < n) (hk : k < m) (hl : l < m)
    (hx : x < v) (hy : y < v) (ha : a < 8) (hb : b < 8)
    (same : 8*(k*q + (i*p + x)) + a = 8*(l*q + (j*p + y)) + b) :
    k = l ∧ i = j ∧ x = y ∧ a = b := by
  obtain ⟨outer, inner⟩ := separate hk hl second (grow hx hi) (grow hy hj) (by omega)
  obtain ⟨ij, xy⟩ := separate hi hj first hx hy inner
  exact ⟨outer, ij, xy, by omega⟩

private theorem slot {a b n m : Nat} (i : a < n) (j : b < m) :
    a*m + b < n*m := by
  have := Nat.mul_le_mul_right m i
  rw [Nat.succ_mul] at this
  omega

/-- Emitter::record, dynamic per-worker memref. parts includes the
signal. Lane and byte below the vector boundary cover the storage of
the full vector, even in a tail group. -/
theorem accumulation {rows parts lanes r t c lane byte : Nat}
    (row : r < rows) (component : t < parts) (field : c < 2)
    (inside : lane < lanes) (small : byte < 4)
    (fits : rows*(2*parts)*lanes*4 ≤ 2^63) :
    let idx := r*(2*parts) + (2*t+c)
    idx < rows*(2*parts) ∧ (idx*lanes + lane)*4 + byte < 2^63 := by
  have v := slot row (show 2*t+c < 2*parts by omega)
  exact ⟨v, Nat.lt_of_lt_of_le (slot (slot v inside) small) fits⟩

/-- The order relaxation loop slices one block per mobile pool.
Dipolar material uses two such blocks for its coupled states. -/
theorem physics {pools sets parts pool s t : Nat}
    (which : pool < pools) (side : s < sets) (component : t < parts) :
    pool*(sets*parts) + (s*parts + t) < pools*(sets*parts) ∧
    s*parts + t < sets*parts ∧
    (sets+s)*parts + t < 2*(sets*parts) := by
  have inner := slot side component
  rw [Nat.add_mul, Nat.two_mul]
  exact ⟨slot which inner, inner, by omega⟩

end MriVerification.ProfileLayout
