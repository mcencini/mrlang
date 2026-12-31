/-! Bounds at the CPU repeat and adjoint sample accesses. Coordinates are
    natural numbers after the host rejects negative table entries. -/
set_option warningAsError true

namespace MriVerification.ProfileSamples

/-- The j + k used by Voxel::run for a replay of a complete period. -/
theorem replay {first samples repeats sampled stop n k : Nat}
    (span : first + sampled * repeats = stop) (endRow : stop ≤ samples)
    (period : n < repeats) (slot : k < sampled) :
    first + n * sampled + k < samples := by
  have bound := Nat.mul_le_mul_right sampled period
  rw [Nat.succ_mul, Nat.mul_comm repeats] at bound
  omega

private theorem index {i j rows cols : Nat} (row : i < rows) (col : j < cols) :
    i * cols + j < rows * cols := by
  have bound := Nat.mul_le_mul_right cols row
  rw [Nat.succ_mul] at bound
  omega

/-- The native three-word sample descriptor and two float factor components.
    For a projected worker the destination is c. Otherwise the checked third
    word is the destination. -/
theorem factor {j c samples columns : Nat} (row : j < samples)
    (col : c < columns) (fits : 8 * (samples * columns) ≤ 2^63) :
    3 * j + 2 < 3 * samples ∧
    2 * (j * columns + c) + 1 < 2 * (samples * columns) ∧
    8 * (j * columns + c) + 7 < 2^63 := by
  have := index row col
  omega

/-- runtime/cpu/repeats.cpp reserves one extra vector to align the private
    mean. A displacement of less than one vector leaves room for both the
    real and imaginary component of every derivative in every output. -/
theorem mean {outputs derivatives o d part lanes lane shift : Nat}
    (dest : o < outputs) (component : d ≤ derivatives) (field : part < 2)
    (inside : lane < lanes) (aligned : shift < lanes) :
    let sums := outputs * (1 + derivatives) * 2
    let vector := (o * (1 + derivatives) + d) * 2 + part
    shift + vector * lanes + lane < (sums + 1) * lanes := by
  have bound := index (index dest (show d < 1 + derivatives by omega)) field
  have slot := index bound inside
  dsimp only
  rw [Nat.succ_mul]
  omega

/-- Cpu::readPair reads two floats only for i below count. The same
    contiguous shape is required of the optional change in cotangent. -/
theorem readPair {outputs voxels row voxel count i : Nat}
    (dest : row < outputs) (batch : voxel + count ≤ voxels)
    (active : i < count) (fits : 8 * (outputs * voxels) ≤ 2^63) :
    let start := 2 * (row * voxels + voxel)
    start + 2 * i + 1 < 2 * (outputs * voxels) ∧
    4 * (start + 2 * i + 1) + 3 < 2^63 := by
  have := index dest (show voxel + i < voxels by omega)
  dsimp only
  omega

end MriVerification.ProfileSamples
