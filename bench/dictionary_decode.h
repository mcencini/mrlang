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
// Three retained bytes of a rounded FP32 component, most significant first.
inline float unpack24(const void *packed, int index) {
  const auto *p = static_cast<const uint8_t *>(packed) + 3LL * index;
  const uint32_t bits = uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8;
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

inline void decode24(const void *packed, const double *norm, float *rows, int components) {
  for (int j = 0; j < components; ++j)
    for (int k = 0; k < mrlang_formula::GROUP; ++k) {
      const int i = j * mrlang_formula::GROUP + k;
      rows[i] = float(double(unpack24(packed, i)) / norm[k]);
    }
}
} // namespace
