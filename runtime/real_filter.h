// Filters of real images in k-space: the inverse transform, a function and the transform,
// one filter after another with weights of the image between them,
//
//   y = v_m  F^-1 h_m F  v_(m-1) ... F^-1 h_1 F  v_0 x,
//
// over the last one, two or three axes, with x and y real and in the same place if one
// likes.  Such are the dipole kernel of a susceptibility map and its normal operator with
// weights, Laplacians, and convolutions with real kernels.
//
// The half of the spectrum that a real image needs is kept in the memory of the image
// itself.  A row of n numbers is n / 2 complex ones, x_2j + i x_(2j+1), whose transform
// gives the frequencies 1 .. n / 2 - 1 (Numerical Recipes, section 12.3).  Those at 0 and
// n / 2 are real for every row and share the first place as c_0 + i c_(n/2).  The transforms
// along the other axes take that column as any other; the function is the only one that has
// to tell its two parts again, from the frequencies k and -k of the other axes.
//
// A filter keeps an image real where h(-k) = conj h(k).  One filter alone may have any h:
// between two projections on real images only (h(k) + conj h(-k)) / 2 is left of it.
//
// Three axes take a pass over planes, one across them, and a pass over planes for the first
// filter, and two more for each further one: the end of a filter, the weights and the start
// of the next are one pass.

#pragma once

#include "common/real_filter.h"
#include <cstddef>
#include <limits>
#include <cstdint>

namespace mrlang_real_filter {

#ifdef __CUDACC__
#define MRLANG_FILTER_BOTH __host__ __device__ inline
#else
#define MRLANG_FILTER_BOTH inline
#endif

constexpr int MAX_FILTERS = 4;

/// What stands between two filters: weights of the image, or their square.
struct Weight {
  const float *data; // null: none
  int64_t strides[4]; // of images, z, y and x, in numbers
  int64_t squared;
};

/// The function of a filter.
struct Function {
  const float *data; // complex entries are two
  int64_t strides[4]; // in entries
  int64_t centred[3]; // of z, y and x: frequency 0 lies at n / 2
  int64_t complex;
  int64_t conjugate;
  int64_t squared; // |h|^2 in its place
  int64_t even;    // h(-k) = conj h(k) already
};

struct Problem {
  int64_t images, axes; // how many of z, y, x are transformed, the last ones
  int64_t n[3];         // z, y, x; x is even
  int64_t filters;
  Weight weights[MAX_FILTERS + 1];
  Function functions[MAX_FILTERS];
};

inline const char *refusal(const Problem &p) {
  if (p.axes < 1 || p.axes > 3 || p.filters < 1 || p.filters > MAX_FILTERS)
    return "one to three axes and one to four filters";
  if (p.n[2] % 2 || p.n[0] < 1 || p.n[1] < 1 || p.n[2] < 2 || p.images < 1)
    return "the last axis has an even length";
  int64_t entries = p.images;
  for (auto length : p.n) {
    if (entries > (std::numeric_limits<int64_t>::max() / 4) / length)
      return "packed image byte count overflows";
    entries *= length;
  }
  for (int i = 0; i < p.filters; ++i)
    if (p.filters > 1 && !p.functions[i].even)
      return "filters after one another that do not keep an image real";
  return nullptr;
}

struct Number {
  float x, y;
};

/// Where the frequency k, or -k, of an axis of n lies in the function.
MRLANG_FILTER_BOTH int64_t place(int64_t k, int64_t n, bool centred, bool negative) {
  if (negative && k)
    k = n - k;
  if (centred) {
    k += n / 2;
    if (k >= n)
      k -= n;
  }
  return k;
}

MRLANG_FILTER_BOTH Number entry(const Function &f, int64_t at) {
  Number v{};
  if (f.complex) {
    v.x = f.data[2 * at];
    v.y = f.data[2 * at + 1];
    if (f.conjugate)
      v.y = -v.y;
  } else {
    v.x = f.data[at];
  }
  if (f.squared) {
    v.x = v.x * v.x + v.y * v.y;
    v.y = 0.f;
  }
  return v;
}

/// Where the frequency (z, y, x) lies in the function, or its negative; x goes up to n / 2.
MRLANG_FILTER_BOTH int64_t frequency(const Problem &p, const Function &f, int64_t image, int64_t z,
                                     int64_t y, int64_t x, bool negative) {
  return image * f.strides[0] +
         place(z, p.n[0], f.centred[0] != 0, negative && p.axes > 2) * f.strides[1] +
         place(y, p.n[1], f.centred[1] != 0, negative && p.axes > 1) * f.strides[2] +
         place(x, p.n[2], f.centred[2] != 0, negative) * f.strides[3];
}

/// What acts there on a real image.
MRLANG_FILTER_BOTH Number acting(const Problem &p, const Function &f, int64_t image, int64_t z,
                                    int64_t y, int64_t x) {
  Number v = entry(f, frequency(p, f, image, z, y, x, false));
  if (!f.even) {
    const Number w = entry(f, frequency(p, f, image, z, y, x, true));
    v.x = 0.5f * (v.x + w.x);
    v.y = 0.5f * (v.y - w.y);
  }
  return v;
}

/// The first column at a frequency of the other axes and at its negative: two spectra of
/// real images, a + i b, each times its own function.  `one`: both are the same place.
MRLANG_FILTER_BOTH void first_column(Number &p, Number &q, bool one, Number at_zero,
                                     Number at_half, float scale) {
  // 2 a = p + conj q, 2 i b = p - conj q
  const float s = 0.5f * scale;
  const Number a{s * (p.x + q.x), s * (p.y - q.y)}, b{s * (p.x - q.x), s * (p.y + q.y)};
  const Number u{a.x * at_zero.x - a.y * at_zero.y, a.x * at_zero.y + a.y * at_zero.x};
  const Number v{b.x * at_half.x - b.y * at_half.y, b.x * at_half.y + b.y * at_half.x};
  p = {u.x + v.x, u.y + v.y};
  if (!one)
    q = {u.x - v.x, v.y - u.y};
}

/// Two entries of a row that belong together, k and n / 2 - k: from the transform of the
/// pairs to twice the spectrum of the row (`back`: from that to four times the transform
/// of the pairs).  c, s: the cosine and sine of 2 pi k / n.
MRLANG_FILTER_BOTH void untangle(float &ax, float &ay, float &bx, float &by, float c, float s, bool back) {
  const float sx = ax + bx, sy = ay - by, dx = ax - bx, dy = ay + by, e = back ? c : -c;
  const float tx = -s * dx - e * dy, ty = e * dx - s * dy;
  ax = sx + tx;
  ay = sy + ty;
  bx = sx - tx;
  by = ty - sy;
}

} // namespace mrlang_real_filter
