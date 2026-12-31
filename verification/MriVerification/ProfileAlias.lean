import MriVerification.ProfileDerivative

/-! Disjoint CPU EPG derivative buffers. Addresses include view offsets,
    bounds are half-open in bytes, and pitches are in bytes per row. -/
set_option warningAsError true

namespace MriVerification.ProfileAlias

/-- Separate output/input envelopes, including read-only broadcast inputs. -/
theorem envelopes {a b stopA stopB x y : Nat}
    (separate : stopA ≤ b ∨ stopB ≤ a)
    (ax : a ≤ x) (xa : x < stopA) (by' : b ≤ y) (yb : y < stopB) :
    x ≠ y := by omega

/-- Two views of the same pitched rows. The host subtracts the last
    row's displacement from each exclusive end. The first view fits
    before the second, and the second fits before the next first view.
    This excludes cross-worker collisions even in different rows. -/
theorem pitched {a b stopA stopB x y rows p i j : Nat}
    (ab : stopA - (rows - 1) * p ≤ b)
    (ba : stopB - (rows - 1) * p ≤ a + p)
    (ax : a ≤ x) (xa : x < stopA - (rows - 1) * p)
    (by' : b ≤ y) (yb : y < stopB - (rows - 1) * p) :
    x + i * p ≠ y + j * p := by
  by_cases h : i ≤ j
  · have := Nat.mul_le_mul_right p h
    omega
  · have next := Nat.mul_le_mul_right p (show j + 1 ≤ i by omega)
    rw [Nat.succ_mul] at next
    omega

open ProfileStore

/-- Apply the host's shared-allocation exception in either column order
    to two actual active worker writes, including the masked tail.
    The input pitches p and q count float words, bases count bytes. -/
theorem workers {s : Layout} (ok : s.accepts) {x y : Write}
    {v rows a b p q c : Nat} (signal : x.active s v rows)
    (jac : y.active s v rows) (column : c < 2)
    (order : (a + 8*v ≤ b ∧ b + 4*(q + 2*v) ≤ a + 4*p) ∨
             (b + 4*(q + 2*v) ≤ a ∧ a + 8*v ≤ b + 4*p)) :
    a + x.addr s p ≠ b + ProfileDerivative.addr s y p q c := by
  have ax := (maskExact ok signal.2.2.1).mp signal.2.2.2.2
  have ay := (maskExact ok jac.2.2.1).mp jac.2.2.2.2
  have bound := Nat.mul_le_mul_right q (show c ≤ 1 by omega)
  rw [Nat.one_mul] at bound
  let u := a + x.addr s 0
  let w := b + ProfileDerivative.addr s y 0 q c
  have inside : a ≤ u ∧ u < a + 8*v ∧ b ≤ w ∧ w < b + 4*(q + 2*v) := by
    unfold Write.active at signal jac
    simp only [u, w, ProfileDerivative.addr, Write.addr, (of_decide_eq_true ok).2.2.1,
      Nat.mul_zero]
    omega
  have eqX : a + x.addr s p = u + x.row * (4*p) := by
    simp only [u, Write.addr, Nat.mul_zero, Nat.mul_left_comm x.row 4 p]
    omega
  have eqY : b + ProfileDerivative.addr s y p q c = w + y.row * (4*p) := by
    simp only [w, ProfileDerivative.addr, Write.addr, Nat.mul_zero, Nat.mul_left_comm y.row 4 p]
    omega
  rw [eqX, eqY]
  let tail := (rows-1)*(4*p)
  rcases order with left | right
  · apply pitched (rows := rows) (a := a) (b := b)
      (stopA := a + 8*v + tail) (stopB := b + 4*(q + 2*v) + tail) <;> (try simp only [tail, Nat.add_sub_cancel]) <;> omega
  · apply Ne.symm
    apply pitched (rows := rows) (a := b) (b := a)
      (stopA := b + 4*(q + 2*v) + tail) (stopB := a + 8*v + tail) <;> (try simp only [tail, Nat.add_sub_cancel]) <;> omega

end MriVerification.ProfileAlias
