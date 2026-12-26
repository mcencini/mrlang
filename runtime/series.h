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
// signal is real, or complex.  The compiler writes these passes (mrlang/_between.py).
//
// Here are those for images of few samples (a spoke of its own each), with the
// encodings in them.  The usual ways take a transform of a doubled grid there and one back for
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
#include <type_traits>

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
  int32_t real, gather; // whether w is bfloat16, and 0 or AMPLITUDE
};
/// `gather`: `s` is one image, the amplitude, and the signal that times the last map
/// of w.
enum : int32_t { AMPLITUDE = 4 };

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

/// What a Gauss-Newton system couples within a voxel (mr.Voxelwise): the real, symmetric
/// matrix of P unknowns there, as the volumes of its lower triangle, row by row.
struct Within {
  const Half *factor;   // what `factor` made, for `within`
  const float *rss;     // (voxels): of the coil maps, or null for one
  const cx *scale;      // (voxels): the amplitude, whose phase the complex maps are seen from
  int64_t voxels, pages; // pages: the maps and what is behind them
  float shift;          // added to the diagonal
  float other;          // what the pages behind the maps are divided by
  int32_t count, reals; // P, and how many of them, the last, are real and times |scale|
  int32_t maps, order[8]; // the map of each unknown
  int32_t at[24]; // of the matrix's lower triangle, for `factor`: which volume it is
  float apart[8]; // what a map that is not in `order` is divided by, or zero
  // Something stands between M and M^T, mr.Voxelwise(density=True): then the real
  // unknowns are first and M is told apart for the imaginary parts, behind the other.
  // For `within` which half: M is THERE and M^T is BACK.  For `factor` either.
  int32_t part;
};
enum Part { WHOLE, THERE, BACK };
constexpr int MOST = 6; // unknowns that these are compiled for

MRLANG_HD constexpr int lower(int i, int j) { return i * (i + 1) / 2 + j; }

MRLANG_HD Half half(float f) { // to the nearest, ties to even
  uint32_t bits;
#ifdef __CUDACC__
  memcpy(&bits, &f, 4);
#else
  std::memcpy(&bits, &f, 4);
#endif
  return {uint16_t((bits + 0x7fff + (bits >> 16 & 1)) >> 16)};
}

#ifdef __CUDACC__
#define MRLANG_UNROLL _Pragma("unroll")
#else
#define MRLANG_UNROLL
#endif

/// A symmetric matrix by its lower triangle becomes M = L^-1, with L L^T that matrix.
template <int P> MRLANG_HD void inverted(float (&b)[P * (P + 1) / 2]) {
  MRLANG_UNROLL for (int j = 0; j < P; ++j) { // Cholesky, in place
    float d = b[lower(j, j)];
    MRLANG_UNROLL for (int k = 0; k < j; ++k) d -= b[lower(j, k)] * b[lower(j, k)];
    d = 1.f / std::sqrt(d > 1e-12f ? d : 1e-12f);
    b[lower(j, j)] = d; // the inverse of the factor's
    MRLANG_UNROLL for (int i = j + 1; i < P; ++i) {
      float a = b[lower(i, j)];
      MRLANG_UNROLL for (int k = 0; k < j; ++k) a -= b[lower(i, k)] * b[lower(j, k)];
      b[lower(i, j)] = a * d;
    }
  }
  MRLANG_UNROLL for (int j = 0; j < P; ++j) // and its inverse
    MRLANG_UNROLL for (int i = j + 1; i < P; ++i) {
      float a = b[lower(i, j)] * b[lower(j, j)];
      MRLANG_UNROLL for (int k = j + 1; k < i; ++k) a += b[lower(i, k)] * b[lower(k, j)];
      b[lower(i, j)] = -a * b[lower(i, i)];
    }
}

/// M for that matrix, scaled.  M^T M stays positive whatever bfloat16 rounds.
template <int P> MRLANG_HD void factor(const Within &q, const float *in, Half *out, int64_t v) {
  float b[P * (P + 1) / 2];
  const float rss = q.rss ? q.rss[v] : 1.f, size = std::hypot(q.scale[v].x, q.scale[v].y);
  const int C = P - q.reals;
  const auto unit = [&](int i) { return (q.part ? i < q.reals : i >= C) ? size : 1.f; };
  const auto matrix = [&](int first) { // from that unknown on; one in front
    MRLANG_UNROLL for (int i = 0; i < P; ++i)
      MRLANG_UNROLL for (int j = 0; j <= i; ++j)
        b[lower(i, j)] = j < first ? float(i == j)
                                   : in[q.at[lower(i, j)] * q.voxels + v] * rss * unit(i) * unit(j) +
                                         (i == j ? q.shift : 0.f);
  };
  matrix(0);
  inverted<P>(b);
  MRLANG_UNROLL for (int i = 0; i < P * (P + 1) / 2; ++i) out[i * q.voxels + v] = half(b[i]);
  if (!q.part)
    return;
  matrix(q.reals);
  inverted<P>(b);
  int to = P * (P + 1) / 2;
  MRLANG_UNROLL for (int i = 0; i < P; ++i)
    MRLANG_UNROLL for (int j = 0; j <= i; ++j)
      if (j >= q.reals) out[to++ * q.voxels + v] = half(b[lower(i, j)]);
}

/// M^T M r in the first n unknowns.
template <int P> MRLANG_HD void solved(const float (&m)[P * (P + 1) / 2], float (&r)[P], int n) {
  MRLANG_UNROLL for (int i = P - 1; i >= 0; --i) { // from below in its own memory
    float a = 0;
    MRLANG_UNROLL for (int k = 0; k <= i; ++k) a += m[lower(i, k)] * r[k];
    r[i] = i < n ? a : 0.f;
  }
  MRLANG_UNROLL for (int i = 0; i < P; ++i) {
    float a = 0;
    MRLANG_UNROLL for (int k = i; k < P; ++k) a += m[lower(k, i)] * r[k];
    r[i] = i < n ? a : 0.f;
  }
}

/// The maps of voxel v divided by the matrix.  Real unknowns have no imaginary parts, so
/// those of the complex ones, which are first, take the factor's first block alone.
template <int P> MRLANG_HD void within(const Within &q, const cx *in, cx *out, int64_t v) {
  float m[P * (P + 1) / 2], x[P], y[P];
  const cx scale = q.scale[v];
  const float size = std::hypot(scale.x, scale.y);
  const cx turn = size > 0 ? cx{scale.x / size, scale.y / size} : cx{1.f, 0.f};
  const int C = P - q.reals;
  MRLANG_UNROLL for (int i = 0; i < P * (P + 1) / 2; ++i) m[i] = value(q.factor[i * q.voxels + v]);
  MRLANG_UNROLL for (int i = 0; i < P; ++i) {
    const cx a = in[q.order[i] * q.voxels + v], b = i < C ? a * conj(turn) : cx{a.x, 0.f};
    x[i] = b.x, y[i] = b.y;
  }
  solved<P>(m, x, P);
  solved<P>(m, y, C);
  MRLANG_UNROLL for (int i = 0; i < P; ++i) {
    const cx a{x[i], y[i]};
    out[q.order[i] * q.voxels + v] = i < C ? a * turn : a;
  }
  for (int i = 0; i < q.maps; ++i)
    if (q.apart[i] != 0) {
      const cx a = in[i * q.voxels + v];
      out[i * q.voxels + v] = {a.x / q.apart[i], a.y / q.apart[i]};
    }
}

/// One half of that, M or M^T, where something stands between them.
template <int P> MRLANG_HD void halfway(const Within &q, const cx *in, cx *out, int64_t v) {
  float x[P], y[P];
  const cx scale = q.scale[v];
  const float size = std::hypot(scale.x, scale.y);
  const cx turn = size > 0 ? cx{scale.x / size, scale.y / size} : cx{1.f, 0.f};
  const bool there = q.part == THERE;
  MRLANG_UNROLL for (int i = 0; i < P; ++i) {
    const cx a = in[q.order[i] * q.voxels + v], b = there && i >= q.reals ? a * conj(turn) : a;
    x[i] = b.x, y[i] = there && i < q.reals ? 0.f : b.y;
  }
  float u[P] = {}, w[P] = {};
  int from = P * (P + 1) / 2;
  MRLANG_UNROLL for (int i = 0; i < P; ++i)
    MRLANG_UNROLL for (int k = 0; k <= i; ++k) {
      const float m = value(q.factor[lower(i, k) * q.voxels + v]);
      there ? u[i] += m * x[k] : u[k] += m * x[i];
      if (k < q.reals)
        continue;
      const float n = value(q.factor[from++ * q.voxels + v]);
      there ? w[i] += n * y[k] : w[k] += n * y[i];
    }
  MRLANG_UNROLL for (int i = 0; i < P; ++i) {
    const cx a{u[i], w[i]};
    out[q.order[i] * q.voxels + v] = !there && i >= q.reals ? a * turn : a;
  }
}

/// Entry i of what is behind the maps.
MRLANG_HD void behind(const Within &q, const cx *in, cx *out, int64_t i) {
  out[i] = {in[i].x / q.other, in[i].y / q.other};
}

/// act(P as a constant), or false where it is not compiled.
template <int P = 1, class Act> bool known(int count, Act act) {
  if constexpr (P > MOST)
    return false;
  else if (count == P)
    return act(std::integral_constant<int, P>{}), true;
  else
    return known<P + 1>(count, act);
}

} // namespace mrlang_series
