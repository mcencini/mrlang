// The derivative of a signal model seen by coils whose maps are unknowns too,
// some images of a series at a time: the bodies shared by the host and the card.
//
//   images:  u[c, t] = S[c] sum_m w[t, m] z[m] + s[t] z[maps + c]
//   gather:  z[m] += sum_t conj(w[t, m]) sum_c conj(S[c]) u[c, t]
//            z[maps + c] += sum_t conj(s[t]) u[c, t]
//
// What BART's moba and nlinv apply around the encoding of every image (src/noir/
// model.c, src/moba/moba.c, by a chain of generic operators), in one pass over
// the voxels.  w is real in half precision, as the solvers keep it where a
// signal is real, or complex.
//
// Where every image has few samples (a spoke of its own), the encodings are here
// too.  The usual ways take a transform of a doubled grid there and one back for
// each image, or read a function of that size.  Instead: a gridded transform
// along the columns only, and along the rows the plain sum over the samples,
//
//   d[t, c, j] = sum_x exp(-2 pi i across[t, j] x) sum_q taps[t, j, q]
//                Y[t, c, first[t, j] + q, x],   Y: roll[y] u[c, t, y, x] along y
//
// which costs (columns x samples) and not (columns x rows), but holds nothing
// between the way there and the way back other than the samples.  The kernel's
// values and the correction for them (FINUFFT's kernel) are tables of the caller.
// Without maps and `s`, the unknowns are the images themselves, one after the
// other in z, seen by known coils.

#pragma once

#include <cstdint>
#include <cstring>

#include "common/complex.h"

namespace mrlang_series {

using mrlang::Complex;
using mrlang::conj;
using mrlang::cx;

struct Problem {
  const cx *S;   // (coils, voxels)
  const cx *s;   // (frames, voxels)
  const void *w; // (frames, maps, voxels)
  double factor; // of what is gathered
  int64_t maps, coils, frames, voxels;
  int32_t real, gather; // whether w is bfloat16, and the direction
};

struct Samples {
  Problem p;           // `factor`, `gather` are not read
  const float *taps;   // (frames, samples, width)
  const int32_t *first; // (frames, samples), of the width's places on the fine grid
  const float *across; // (frames, samples), turns from a column to the next
  const float *energy; // (frames, samples): of the samples before the way back, or null
  const float *roll;   // (rows)
  const cx *turns;     // (grid): exp(-2 pi i k / grid)
  int64_t samples, width, rows, columns, grid;
  int32_t there, back; // which halves; the samples are (frames, coils, samples)
  int32_t tile, threads; // of a card's block: at most how many columns, and threads; 0 is by itself
};

/// Where `real` is PRODUCT, `w` points to this and `s` is not read: echo trains at
/// several times after an inversion (mrlang/_echoes.py), whose derivative is large
/// and is made of little,
///   w[t, m] = L[e] (a[t, m] + b[t, m] D[i, slot[m]])   for m from `signals` on
///   s[t]    = sum_m w[t, m] x[m]                       for m from `linear` on
///   w[t, m] = a[t, m] s[t]                             for m below `signals`
/// with e and i, the echo and the time after the inversion, from `at`.
struct Product {
  const cx *L;         // (echoes, voxels)
  const float *D;      // (times, slots, voxels)
  const cx *x;         // (maps, voxels)
  const cx *a, *b;     // (frames, maps)
  const int32_t *at;   // (frames, 2)
  const int32_t *slot; // (maps)
  int64_t slots, signals, linear;
};
enum : int32_t { PRODUCT = 2 };

/// A voxel at a time; the host also has one that reads several.
struct One {
  using Many = cx;
  MRLANG_HD cx operator()(const cx *from) const { return *from; }
  MRLANG_HD float operator()(const float *from) const { return *from; }
  MRLANG_HD cx all(cx a) const { return a; }
};

/// One image of a Product.
struct Factors {
  const Product &f;
  int64_t maps, voxels;
  const cx *L, *a, *b;
  const float *D;

  MRLANG_HD Factors(const Product &f, const Problem &p, int64_t t)
      : f(f), maps(p.maps), voxels(p.voxels), L(f.L + f.at[2 * t] * p.voxels), a(f.a + t * p.maps),
        b(f.b + t * p.maps), D(f.D + f.at[2 * t + 1] * f.slots * p.voxels) {}

  template <class Load> MRLANG_HD typename Load::Many weight(int64_t m, int64_t v, Load load) const {
    return load.all(a[m]) + load(D + f.slot[m] * voxels + v) * load.all(b[m]);
  }
  template <class Load> MRLANG_HD typename Load::Many signal(int64_t v, Load load) const {
    typename Load::Many sum{};
    for (int64_t m = f.linear; m < maps; ++m)
      sum = sum + weight(m, v, load) * load(f.x + m * voxels + v);
    return load(L + v) * sum;
  }
  /// The signal, and the image of the maps.
  template <class Load>
  MRLANG_HD void both(const cx *z, int64_t v, Load load, typename Load::Many &s, typename Load::Many &image) const {
    typename Load::Many still{}, sum{}, turn{};
    for (int64_t m = f.signals; m < maps; ++m) {
      const typename Load::Many w = weight(m, v, load);
      sum = sum + w * load(z + m * voxels + v);
      if (m >= f.linear)
        still = still + w * load(f.x + m * voxels + v);
    }
    for (int64_t m = 0; m < f.signals; ++m)
      turn = turn + load.all(a[m]) * load(z + m * voxels + v);
    const typename Load::Many echo = load(L + v);
    s = echo * still;
    image = echo * sum + s * turn;
  }
  /// add(map, value) for what each map receives of an image.
  template <class Load, class Add>
  MRLANG_HD void gather(typename Load::Many u, typename Load::Many s, int64_t v, Load load, Add add) const {
    const typename Load::Many by = conj(s) * u, rest = conj(load(L + v)) * u;
    for (int64_t m = 0; m < f.signals; ++m)
      add(m, conj(load.all(a[m])) * by);
    for (int64_t m = f.signals; m < maps; ++m)
      add(m, conj(weight(m, v, load)) * rest);
  }
};

struct Half { // bfloat16
  uint16_t bits;
};

MRLANG_HD float value(Half h) {
  const uint32_t bits = uint32_t(h.bits) << 16;
  float f;
#ifdef __CUDACC__
  memcpy(&f, &bits, 4);
#else
  std::memcpy(&f, &bits, 4);
#endif
  return f;
}
MRLANG_HD cx value(cx a) { return a; }
MRLANG_HD float conj(float a) { return a; }

MRLANG_HD void add(cx &a, cx b) {
  a.x += b.x;
  a.y += b.y;
}

/// N voxels from v on of one image of every coil (n of them where fewer are
/// left).  A card's thread takes one; the host as many as stay in its cache.
template <int N, class W>
MRLANG_HD void images(const Problem &p, const cx *z, cx *u, int64_t t, int64_t v, int n) {
  const W *w = static_cast<const W *>(p.w) + t * p.maps * p.voxels + v;
  const cx *s = p.s + t * p.voxels + v;
  cx image[N] = {};
  for (int64_t m = 0; m < p.maps; ++m, w += p.voxels)
    for (int i = 0; i < n; ++i)
      add(image[i], value(w[i]) * z[m * p.voxels + v + i]);
  for (int64_t c = 0; c < p.coils; ++c) {
    const cx *S = p.S + c * p.voxels + v, *k = z + (p.maps + c) * p.voxels + v;
    cx *to = u + (c * p.frames + t) * p.voxels + v;
    for (int i = 0; i < n; ++i)
      to[i] = S[i] * image[i] + s[i] * k[i];
  }
}

template <int N, class W>
MRLANG_HD void gather(const Problem &p, const cx *u, cx *z, int64_t t, int64_t v, int n) {
  const W *w = static_cast<const W *>(p.w) + t * p.maps * p.voxels + v;
  const cx *s = p.s + t * p.voxels + v;
  const float factor = float(p.factor);
  cx image[N] = {};
  for (int64_t c = 0; c < p.coils; ++c) {
    const cx *S = p.S + c * p.voxels + v, *from = u + (c * p.frames + t) * p.voxels + v;
    cx *k = z + (p.maps + c) * p.voxels + v;
    for (int i = 0; i < n; ++i) {
      const cx r = factor * from[i];
      add(image[i], conj(S[i]) * r);
      add(k[i], conj(s[i]) * r);
    }
  }
  for (int64_t m = 0; m < p.maps; ++m, w += p.voxels)
    for (int i = 0; i < n; ++i)
      add(z[m * p.voxels + v + i], conj(value(w[i])) * image[i]);
}

/// The same two for a Product, at the voxels from v on that `load` reads at once;
/// store(to, value) sets them and add(to, value) adds.
template <class Load, class Store>
MRLANG_HD void images(const Product &f, const Problem &p, const cx *z, cx *u, int64_t t, int64_t v, Load load, Store store) {
  typename Load::Many image, s;
  Factors(f, p, t).both(z, v, load, s, image);
  for (int64_t c = 0; c < p.coils; ++c)
    store(u + (c * p.frames + t) * p.voxels + v,
          load(p.S + c * p.voxels + v) * image + s * load(z + (p.maps + c) * p.voxels + v));
}

template <class Load, class Add>
MRLANG_HD void gather(const Product &f, const Problem &p, const cx *u, cx *z, int64_t t, int64_t v, Load load, Add add) {
  const Factors w(f, p, t);
  const float factor = float(p.factor);
  const typename Load::Many s = w.signal(v, load);
  typename Load::Many image{};
  for (int64_t c = 0; c < p.coils; ++c) {
    const typename Load::Many r = load.all({factor, 0.f}) * load(u + (c * p.frames + t) * p.voxels + v);
    image = image + conj(load(p.S + c * p.voxels + v)) * r;
    add(z + (p.maps + c) * p.voxels + v, conj(s) * r);
  }
  w.gather(image, s, v, load, [&](int64_t m, typename Load::Many a) { add(z + m * p.voxels + v, a); });
}

} // namespace mrlang_series
