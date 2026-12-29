#pragma once
#include <cstdint>
#include <cstring>
#include "cones.h"

namespace {
template <bool BF>
void decode(const uint16_t *packed, const double *norm, float *rows, int components) {
  for (int j = 0; j < components; ++j)
    for (int k = 0; k < mrlang_formula::GROUP; ++k) {
      const int i = j * mrlang_formula::GROUP + k;
      float value;
      if constexpr (BF) {
        const uint32_t bits = uint32_t(packed[i]) << 16;
        std::memcpy(&value, &bits, sizeof(value));
      } else {
        _Float16 half;
        std::memcpy(&half, packed + i, sizeof(half));
        value = float(half);
      }
      rows[i] = float(double(value) / norm[k]);
    }
}
} // namespace
