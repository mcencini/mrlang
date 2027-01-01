// Covariances of what a program makes, from draws of the noise in what it reads.
//
//   unit_draws    e = s L z: z independent normal numbers of variance one, L a triangle that
//                 mixes the channels of a place (coils), s a standard deviation by place.
//                 The variance is that of ONE real number: of the real part, and of the
//                 imaginary part, so that E|e|^2 is twice that.
//   factor_back   z = L^H (s g), the transpose of the map from z to e
//   add_products  S += v v^T, the chosen entries of it, for every voxel
//   add_centred   the same around the mean of all v so far (Welford 1962)
//   merge         two sets of centred sums as one (Chan, Golub, LeVeque 1983)
//
// A number depends on the seed, the source, the draw and its place in the array, and on
// nothing else: not on threads, parts of the array, or the device.  It comes from
// Philox 4x32-10 (Salmon et al. 2011) as in BART's src/num/philox.inc, whose rejection
// (src/num/rand.c, gaussian_rand_state) is left out: Box and Muller's other form takes the
// same count of numbers everywhere.

#pragma once

#include "common/lanes.h"

#include <cmath>
#include <cstdint>

namespace mrlang_moments {

using namespace mrlang;

constexpr int OUTPUTS = 32; // of a voxel, in one call

/// Mirrored by _Draw in src/mrlang/uncertainty.py.  The array is (outer, C, inner), real
/// numbers or pairs of them.  `out` may be a part of it: the `channels` from `first` on, or
/// the places from `from` on.
struct Draw {
  float *out;
  const float *scale;  // s, stepped as below; null: `by` alone
  const float *factor; // L, (C, C) pairs, the row first, zeros above the diagonal; or null
  int64_t outer, inner;
  int64_t step[3]; // of `scale` along outer, C and inner; 0 where it is the same
  int64_t from;
  uint64_t seed, source, number;
  float by;
  int32_t C, parts, first, channels;

  /// Of `out`; `outer` counts those too.
  MRLANG_HD int64_t places() const { return outer * inner; }
  MRLANG_HD float *at(int64_t place, int c) const {
    return out + ((place / inner * channels + c - first) * inner + place % inner) * parts;
  }
  MRLANG_HD float sigma(int64_t place, int c) const {
    place += from;
    return scale ? by * scale[place / inner * step[0] + c * step[1] + place % inner * step[2]] : by;
  }
};

/// Mirrored by _Sums in src/mrlang/uncertainty.py.
struct Sums {
  const float *v[OUTPUTS]; // real numbers of all voxels, `step` apart; for `merge`, the
                           // other means, with step 1
  int64_t step[OUTPUTS];
  float *mean;          // (outputs, voxels), or null
  float *sum;           // (pairs, voxels)
  const float *other;   // the other sums, for `merge`
  const int32_t *pairs; // (pairs, 2) outputs
  int64_t voxels;
  double before, more; // draws in the sums, and in what is added
  int32_t outputs, count;
};

/// A group of directions through one recorded derivative. The first
/// lane has the ordinary Sums layout. Subsequent lanes can have different
/// strides for every output, in real elements like Sums::step. Keep this
/// separate so the existing Draw and Sums ABIs do not change.
struct Group {
  Sums sums;
  int64_t stride[OUTPUTS];
};

struct Four {
  uint32_t x[4];
};

MRLANG_HD Four philox(uint64_t key, uint64_t low, uint64_t high) {
  uint32_t k0 = uint32_t(key), k1 = uint32_t(key >> 32);
  Four c{{uint32_t(low), uint32_t(low >> 32), uint32_t(high), uint32_t(high >> 32)}};
  for (int r = 0; r < 10; ++r) {
    const uint64_t a = uint64_t(0xD2511F53u) * c.x[0], b = uint64_t(0xCD9E8D57u) * c.x[2];
    c = Four{{uint32_t(b >> 32) ^ c.x[1] ^ k0, uint32_t(b), uint32_t(a >> 32) ^ c.x[3] ^ k1,
              uint32_t(a)}};
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  return c;
}

/// Two independent normal numbers from 64 random bits.
MRLANG_HD Complex<float> normal(uint32_t a, uint32_t b) {
  const float u = (float(a >> 8) + 1.f) * 0x1p-24f; // above 0, up to 1
  const float turn = 6.283185307179586f * (float(b >> 8) * 0x1p-24f);
  // The bits that u has no room for reach further out: down to 2^-32.
  const float tail = u > 0x1p-8f ? u : (float(a) + 1.f) * 0x1p-32f;
  const float r = std::sqrt(-2.f * std::log(tail < 1.f ? tail : 1.f));
  return {r * std::cos(turn), r * std::sin(turn)};
}

/// The key of a source: what Philox makes of its number under the seed.
MRLANG_HD uint64_t key_of(const Draw &d) {
  const Four k = philox(d.seed, d.source, 0x5df75c80f3a19dd3u);
  return uint64_t(k.x[0]) << 32 | k.x[1];
}

/// One counter word for each pair of channels. valid(Draw) checks both fields.
MRLANG_HD uint64_t counter_word(uint64_t number, int k) {
  return number << 20 | uint64_t(k / 2);
}

/// The channels of a place that are asked for, each a sum over those before it.
MRLANG_HD void draw_place(const Draw &d, uint64_t key, int64_t place) {
  const int last = d.first + d.channels;
  for (int c = d.first; c < last; ++c)
    for (int part = 0; part < d.parts; ++part)
      d.at(place, c)[part] = 0.f;
  Four bits{};
  for (int k = d.factor ? 0 : d.first; k < last; ++k) {
    // Two channels share the bits of one call.
    if (k % 2 == 0 || (k == d.first && !d.factor))
      bits = philox(key, uint64_t(place + d.from), counter_word(d.number, k));
    const Complex<float> z = normal(bits.x[k % 2 * 2], bits.x[k % 2 * 2 + 1]);
    const float y = d.parts == 2 ? z.y : 0.f;
    for (int c = d.factor && k < d.first ? d.first : k; c < (d.factor ? last : k + 1); ++c) {
      const float one[2] = {1.f, 0.f};
      const float *const l = d.factor ? d.factor + 2 * (c * d.C + k) : one;
      float *const to = d.at(place, c);
      to[0] += l[0] * z.x - l[1] * y;
      if (d.parts == 2)
        to[1] += l[0] * y + l[1] * z.x;
    }
  }
  for (int c = d.first; c < last; ++c) {
    const float s = d.sigma(place, c);
    for (int part = 0; part < d.parts; ++part)
      d.at(place, c)[part] *= s;
  }
}

/// `out` holds g and becomes L^H (s g), the first row first.
MRLANG_HD void back_place(const Draw &d, int64_t place) {
  for (int c = 0; c < d.C; ++c) {
    float *const to = d.at(place, c);
    float a = 0.f, b = 0.f;
    for (int k = c; k < (d.factor ? d.C : c + 1); ++k) {
      const float one[2] = {1.f, 0.f}, *const g = d.at(place, k);
      const float *const l = d.factor ? d.factor + 2 * (k * d.C + c) : one;
      const float s = d.sigma(place, k), x = s * g[0], y = d.parts == 2 ? s * g[1] : 0.f;
      a += l[0] * x + l[1] * y;
      b += l[0] * y - l[1] * x;
    }
    to[0] = a;
    if (d.parts == 2)
      to[1] = b;
  }
}

enum Way : int32_t { PRODUCTS, CENTRED, MERGE };

// Host checks shared by the CPU and CUDA ABIs. The caller owns storage
// covering the declared shapes. No byte offset may overflow signed int64.
constexpr int64_t MAX_FLOATS = INT64_MAX / sizeof(float);

inline bool take(int64_t index, int64_t step, int64_t &room) {
  if (step < 0 || (index && step > room / index))
    return false;
  room -= index * step;
  return true;
}

inline bool valid(const Draw &d, int32_t back) {
  if ((back != 0 && back != 1) || d.outer < 0 || d.inner < 0 || d.from < 0 ||
      d.C <= 0 || d.C > (d.factor ? 32768 : 1 << 21) || d.channels <= 0 ||
      d.first < 0 || d.first > d.C - d.channels || (back && d.channels != d.C) ||
      (d.parts != 1 && d.parts != 2) || d.number >= (uint64_t(1) << 44))
    return false;
  if (!d.outer || !d.inner)
    return true;
  if (!d.out || d.outer > MAX_FLOATS / d.inner / d.channels / d.parts ||
      d.from > INT64_MAX - d.places())
    return false;
  if (!d.scale)
    return true;
  int64_t room = MAX_FLOATS - 1;
  return take((d.from + d.places() - 1) / d.inner, d.step[0], room) &&
         take(d.first + d.channels - 1, d.step[1], room) &&
         take(d.inner - 1, d.step[2], room);
}

inline bool valid(const Sums &s, int32_t way) {
  if (way < PRODUCTS || way > MERGE || s.outputs < 1 || s.outputs > OUTPUTS ||
      s.count < 1 || s.count > OUTPUTS * (OUTPUTS + 1) / 2 || s.voxels <= 0 ||
      s.voxels > MAX_FLOATS / s.count || s.voxels > MAX_FLOATS / s.outputs ||
      !s.sum || !s.pairs || (way != PRODUCTS && !s.mean) || (way == MERGE && !s.other) ||
      !(s.before >= 0 && s.more > 0 && s.before + s.more <= double(uint64_t(1) << 44)))
    return false;
  for (int i = 0; i < s.outputs; ++i) {
    int64_t room = MAX_FLOATS - 1;
    if (!s.v[i] || !take(s.voxels - 1, s.step[i], room))
      return false;
  }
  return true;
}

inline bool valid(const Group &g, int32_t lanes) {
  const auto &s = g.sums;
  if (lanes < 2 || lanes > 8 || s.more != lanes || s.mean || s.other || !valid(s, PRODUCTS))
    return false;
  for (int i = 0; i < s.outputs; ++i) {
    int64_t room = MAX_FLOATS - 1;
    if (!take(s.voxels - 1, s.step[i], room) || !take(lanes - 1, g.stride[i], room))
      return false;
  }
  return true;
}

MRLANG_HD void add_voxel(const Sums &s, int32_t way, int64_t x,
                         const int64_t *stride = nullptr, int32_t lane = 0) {
  float d[OUTPUTS];
  for (int i = 0; i < s.outputs; ++i) {
    d[i] = s.v[i][x * s.step[i] + (stride ? lane * stride[i] : 0)];
    if (way != PRODUCTS) {
      float &mean = s.mean[i * s.voxels + x];
      d[i] -= mean;
      mean += d[i] * float(s.more / (s.before + s.more));
    }
  }
  const float by = way == PRODUCTS ? 1.f : float(s.before * s.more / (s.before + s.more));
  for (int p = 0; p < s.count; ++p) {
    float &sum = s.sum[p * s.voxels + x];
    sum += by * d[s.pairs[2 * p]] * d[s.pairs[2 * p + 1]];
    if (way == MERGE)
      sum += s.other[p * s.voxels + x];
  }
}

} // namespace mrlang_moments
