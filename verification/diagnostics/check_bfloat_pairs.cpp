// CPU correspondence check for MriVerification.BFloatPairs. Compare bits,
// including signed zero and NaN payloads, without floating-point arithmetic.
#include "common/nufft_maps.h"
#include "cuda/lines/lines.cuh"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

struct Pair {
  float x, y;
};

static uint32_t bits(float value) {
  static_assert(sizeof(value) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559);
  uint32_t word;
  std::memcpy(&word, &value, sizeof word);
  return word;
}

int main() {
  // 16 sets by 16 coils by 256 voxels. Skip a prefix, leave a hole
  // after each row, and store the sets outside the coils.
  constexpr int prefix = 3, pitch = 257;
  constexpr MrlangMapLayout layout{pitch, 16 * pitch, 0, 16, 1};
  constexpr MrlangMapLayout broadcast{pitch, 0, 0, 16, 1};
  std::vector<uint16_t> maps(2 * (prefix + 256 * pitch - 1));
  std::vector<__nv_bfloat16> lines(maps.size());
  for (int n = 0; n < 65536; ++n) {
    const int k = prefix + n + n / 256;
    lines[2 * k].bits = maps[2 * k] = uint16_t(n);
    lines[2 * k + 1].bits = maps[2 * k + 1] = uint16_t(~n);
  }
  for (int n = 0; n < 65536; ++n) {
    const int coil = (n / 256) % 16, set = n / 4096, voxel = n % 256;
    const auto *base = maps.data() + 2 * prefix;
    const auto map = mrlang_nufft_maps::at<Pair>(base, layout, coil, set, voxel);
    const auto shared = mrlang_nufft_maps::at<Pair>(base, broadcast, coil, set, voxel);
    const auto line = mrlang_lines::pair_of(lines.data() + 2 * prefix, n + n / 256);
    const auto matches = [](auto value, uint32_t index) {
      return bits(value.x) == (index << 16) && bits(value.y) == (~index << 16);
    };
    if (!matches(map, n) || !matches(line, n) || !matches(shared, n % 4096)) {
      std::fprintf(stderr, "BF16 mismatch at coil %d set %d voxel %d\n", coil, set, voxel);
      return 1;
    }
  }
  std::puts("BF16 maps and lines passed all 65536 patterns per lane");
}
