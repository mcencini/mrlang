#pragma once
#include <cstdint>
#include <cstring>
#include "cones.h"

namespace {
template <bool BF>
float component(const uint16_t *packed) {
  if constexpr (BF) {
    const uint32_t bits = uint32_t(*packed) << 16;
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  } else {
    _Float16 half;
    std::memcpy(&half, packed, sizeof(half));
    return float(half);
  }
}

template <bool BF>
void decode(const uint16_t *packed, const double *norm, float *rows, int components) {
  for (int j = 0; j < components; ++j)
    for (int k = 0; k < mrlang_formula::GROUP; ++k) {
      const int i = j * mrlang_formula::GROUP + k;
      const float value = component<BF>(packed + i);
      rows[i] = float(double(value) / norm[k]);
    }
}
} // namespace
