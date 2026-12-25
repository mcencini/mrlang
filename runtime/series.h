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

#include <cmath>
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
  int32_t real, gather; // whether w is bfloat16, and GATHER | APART | AMPLITUDE

  /// Where coil c of image t begins in u.
  MRLANG_HD int64_t at(int64_t c, int64_t t) const {
    return (gather & 2 ? t * coils + c : c * frames + t) * voxels;
  }
};
/// The direction; whether the coils of an image lie together, for encodings that
/// take an image each; and whether `s` is one image, the amplitude, and the signal
/// that times the last map of w.
enum : int32_t { GATHER = 1, APART = 2, AMPLITUDE = 4 };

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
/// with e and i, the echo and the time after the inversion, from `at`.  Without L
/// there is one echo, and L is one.  Without D it is not held either:
///   D[i, k] = exp(-after[i] rates[k])
struct Product {
  const cx *L;         // (echoes, voxels), or null
  const float *D;      // (times, slots, voxels), or null
  const cx *x;         // (maps, voxels)
  const cx *a, *b;     // (frames, maps)
  const int32_t *at;   // (frames, 2)
  const int32_t *slot; // (maps)
  const float *rates;  // (slots, voxels)
  const float *after;  // (times)
  int64_t slots, signals, linear;
};
constexpr int SLOTS = 4; // at most
enum : int32_t { PRODUCT = 2 };

/// A voxel at a time; the host also has one that reads several.
struct One {
  using Many = cx;
  MRLANG_HD cx operator()(const cx *from) const { return *from; }
  MRLANG_HD float operator()(const float *from) const { return *from; }
  MRLANG_HD cx all(cx a) const { return a; }
  MRLANG_HD float decay(float a) const { return std::exp(-a); }
};

/// One image of a Product.
struct Factors {
  const Product &f;
  int64_t maps, voxels;
  const cx *L, *a, *b;
  const float *D;
  float after;

  MRLANG_HD Factors(const Product &f, const Problem &p, int64_t t)
      : f(f), maps(p.maps), voxels(p.voxels), L(f.L ? f.L + f.at[2 * t] * p.voxels : nullptr), a(f.a + t * p.maps),
        b(f.b + t * p.maps), D(f.D ? f.D + f.at[2 * t + 1] * f.slots * p.voxels : nullptr),
        after(f.D ? 0.f : f.after[f.at[2 * t + 1]]) {}

  /// What the decays are at some voxels.
  template <class Load> struct Decays {
    decltype(Load()(static_cast<const float *>(nullptr))) of[SLOTS];
  };
  template <class Load> MRLANG_HD Decays<Load> decays(int64_t v, Load load) const {
    Decays<Load> d;
    for (int64_t k = 0; k < f.slots; ++k)
      d.of[k] = D ? load(D + k * voxels + v) : load.decay(after * load(f.rates + k * voxels + v));
    return d;
  }
  template <class Load> MRLANG_HD typename Load::Many echo(int64_t v, Load load) const {
    return L ? load(L + v) : load.all({1.f, 0.f});
  }
  template <class Load> MRLANG_HD typename Load::Many weight(int64_t m, const Decays<Load> &d, Load load) const {
    return load.all(a[m]) + d.of[f.slot[m]] * load.all(b[m]);
  }
  template <class Load> MRLANG_HD typename Load::Many signal(int64_t v, Load load) const {
    return signal(v, decays(v, load), load);
  }
  template <class Load>
  MRLANG_HD typename Load::Many signal(int64_t v, const Decays<Load> &d, Load load) const {
    typename Load::Many sum{};
    for (int64_t m = f.linear; m < maps; ++m)
      sum = sum + weight(m, d, load) * load(f.x + m * voxels + v);
    return echo(v, load) * sum;
  }
  /// The signal, and the image of the maps.
  template <class Load>
  MRLANG_HD void both(const cx *z, int64_t v, Load load, typename Load::Many &s, typename Load::Many &image) const {
    typename Load::Many still{}, sum{}, turn{};
    const Decays<Load> d = decays(v, load);
    for (int64_t m = f.signals; m < maps; ++m) {
      const typename Load::Many w = weight(m, d, load);
      sum = sum + w * load(z + m * voxels + v);
      if (m >= f.linear)
        still = still + w * load(f.x + m * voxels + v);
    }
    for (int64_t m = 0; m < f.signals; ++m)
      turn = turn + load.all(a[m]) * load(z + m * voxels + v);
    const typename Load::Many by = echo(v, load);
    s = by * still;
    image = by * sum + s * turn;
  }
  /// add(map, value) for what each map receives of an image.
  template <class Load, class Add>
  MRLANG_HD void gather(typename Load::Many u, typename Load::Many s, int64_t v, Load load, Add add) const {
    gather(u, s, v, decays(v, load), load, add);
  }
  template <class Load, class Add>
  MRLANG_HD void gather(typename Load::Many u, typename Load::Many s, int64_t v, const Decays<Load> &d, Load load,
                        Add add) const {
    const typename Load::Many by = conj(s) * u, rest = conj(echo(v, load)) * u;
    for (int64_t m = 0; m < f.signals; ++m)
      add(m, conj(load.all(a[m])) * by);
    for (int64_t m = f.signals; m < maps; ++m)
      add(m, conj(weight(m, d, load)) * rest);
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

/// The signal of image t at some voxels, whose matrix is `w`.
template <class W> struct Signal {
  const cx *s;
  const W *last;

  MRLANG_HD Signal(const Problem &p, const W *w, int64_t t, int64_t v)
      : s(p.s + (p.gather & AMPLITUDE ? 0 : t * p.voxels) + v),
        last(p.gather & AMPLITUDE ? w + (p.maps - 1) * p.voxels : nullptr) {}
  MRLANG_HD cx operator[](int64_t i) const { return last ? value(last[i]) * s[i] : s[i]; }
};

/// N voxels from v on of one image of every coil (n of them where fewer are
/// left).  A card's thread takes one; the host as many as stay in its cache.
template <int N, class W>
MRLANG_HD void images(const Problem &p, const cx *z, cx *u, int64_t t, int64_t v, int n) {
  const W *w = static_cast<const W *>(p.w) + t * p.maps * p.voxels + v;
  const Signal<W> s(p, w, t, v);
  cx image[N] = {};
  for (int64_t m = 0; m < p.maps; ++m, w += p.voxels)
    for (int i = 0; i < n; ++i)
      add(image[i], value(w[i]) * z[m * p.voxels + v + i]);
  for (int64_t c = 0; c < p.coils; ++c) {
    const cx *S = p.S + c * p.voxels + v, *k = z + (p.maps + c) * p.voxels + v;
    cx *to = u + p.at(c, t) + v;
    for (int i = 0; i < n; ++i)
      to[i] = S[i] * image[i] + s[i] * k[i];
  }
}

template <int N, class W>
MRLANG_HD void gather(const Problem &p, const cx *u, cx *z, int64_t t, int64_t v, int n) {
  const W *w = static_cast<const W *>(p.w) + t * p.maps * p.voxels + v;
  const Signal<W> s(p, w, t, v);
  const float factor = float(p.factor);
  cx image[N] = {};
  for (int64_t c = 0; c < p.coils; ++c) {
    const cx *S = p.S + c * p.voxels + v, *from = u + p.at(c, t) + v;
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
    store(u + p.at(c, t) + v,
          load(p.S + c * p.voxels + v) * image + s * load(z + (p.maps + c) * p.voxels + v));
}

template <class Load, class Add>
MRLANG_HD void gather(const Product &f, const Problem &p, const cx *u, cx *z, int64_t t, int64_t v, Load load, Add add) {
  const Factors w(f, p, t);
  const float factor = float(p.factor);
  const auto d = w.decays(v, load);
  const typename Load::Many s = w.signal(v, d, load);
  typename Load::Many image{};
  for (int64_t c = 0; c < p.coils; ++c) {
    const typename Load::Many r = load.all({factor, 0.f}) * load(u + p.at(c, t) + v);
    image = image + conj(load(p.S + c * p.voxels + v)) * r;
    add(z + (p.maps + c) * p.voxels + v, conj(s) * r);
  }
  w.gather(image, s, v, d, load, [&](int64_t m, typename Load::Many a) { add(z + m * p.voxels + v, a); });
}

/// What several images of one coil share in a voxel, read once for all of them: on a
/// card the passes are as quick as its memory, and most of what they read is that.
/// For M maps, known to the compiler, which then keeps it all in registers.
template <class W, int M> struct Voxel {
  const Problem &p;
  int64_t v;
  cx amplitude;

  MRLANG_HD Voxel(const Product &, const Problem &p, int64_t v)
      : p(p), v(v), amplitude(p.gather & AMPLITUDE ? p.s[v] : cx{}) {}
  /// The matrix of image t, and its signal.
  template <class V> MRLANG_HD cx at(int64_t t, V (&w)[M]) const {
    const W *from = static_cast<const W *>(p.w) + t * M * p.voxels + v;
#ifdef __CUDACC__
#pragma unroll
#endif
    for (int m = 0; m < M; ++m)
      w[m] = value(from[m * p.voxels]);
    return p.gather & AMPLITUDE ? w[M - 1] * amplitude : p.s[t * p.voxels + v];
  }
  using Value = decltype(value(W{}));
};

/// Of a Product that is one echo with one decay, made here, and no `signals`.
template <int M> struct Voxel<Product, M> {
  const Product &f;
  cx x[M];
  float rate;
  using Value = cx;

  MRLANG_HD static bool serves(const Product &f) { return !f.L && !f.D && f.slots == 1 && f.signals == 0; }
  MRLANG_HD Voxel(const Product &f, const Problem &p, int64_t v) : f(f), rate(f.rates[v]) {
#ifdef __CUDACC__
#pragma unroll
#endif
    for (int m = 0; m < M; ++m)
      x[m] = f.x[m * p.voxels + v];
  }
  MRLANG_HD cx at(int64_t t, cx (&w)[M]) const {
    const float d = std::exp(-f.after[f.at[2 * t + 1]] * rate);
    cx s = {};
#ifdef __CUDACC__
#pragma unroll
#endif
    for (int m = 0; m < M; ++m) {
      w[m] = f.a[t * M + m] + d * f.b[t * M + m];
      if (m >= f.linear)
        add(s, w[m] * x[m]);
    }
    return s;
  }
};

/// The two passes at voxel v for all images of one coil.
template <class W, int M> MRLANG_HD void images_together(const Product &f, const Problem &p, const cx *z, cx *u, int64_t v) {
  const Voxel<W, M> voxel(f, p, v);
  const cx S = p.S[v], k = z[M * p.voxels + v];
  cx maps[M];
#ifdef __CUDACC__
#pragma unroll
#endif
  for (int m = 0; m < M; ++m)
    maps[m] = z[m * p.voxels + v];
  for (int64_t t = 0; t < p.frames; ++t) {
    typename Voxel<W, M>::Value w[M];
    const cx s = voxel.at(t, w);
    cx image = {};
#ifdef __CUDACC__
#pragma unroll
#endif
    for (int m = 0; m < M; ++m)
      add(image, w[m] * maps[m]);
    u[t * p.voxels + v] = S * image + s * k;
  }
}

template <class W, int M> MRLANG_HD void gather_together(const Product &f, const Problem &p, const cx *u, cx *z, int64_t v) {
  const Voxel<W, M> voxel(f, p, v);
  const cx S = conj(p.S[v]);
  const float factor = float(p.factor);
  cx maps[M] = {}, k = {};
  for (int64_t t = 0; t < p.frames; ++t) {
    typename Voxel<W, M>::Value w[M];
    const cx s = voxel.at(t, w), r = factor * u[t * p.voxels + v], image = S * r;
    add(k, conj(s) * r);
#ifdef __CUDACC__
#pragma unroll
#endif
    for (int m = 0; m < M; ++m)
      add(maps[m], conj(w[m]) * image);
  }
#ifdef __CUDACC__
#pragma unroll
#endif
  for (int m = 0; m < M; ++m)
    add(z[m * p.voxels + v], maps[m]);
  add(z[M * p.voxels + v], k);
}

} // namespace mrlang_series
