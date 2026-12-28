// What fits of image series do beside the compiler's kernels: the encoding of images of
// few samples, and the systems within a voxel (`Within`, for mr.Voxelwise).
//
// Images of few samples (a spoke of its own each).  The usual ways take a transform of a
// doubled grid there and one back for each image, or read a function of that size.
// Instead: a gridded transform along each row, and from row to row the plain sum over the
// samples,
//
//   d[t, c, j] = sum_y exp(-2 pi i across[t, j] y) sum_q taps[t, j, q]
//                X[t, c, y, first[t, j] + q],   X: roll[x] u[c, t, y, x] along x
//
// which costs (rows x samples) and not (rows x columns).  The kernel's values and the
// correction for them (FINUFFT's kernel) are tables of the caller.  The images are seen by
// known coils, or a model's kernels make those of each coil (mrlang/_between.py); on a card
// the model is inside the encoding (cuda/lines/spokes.cuh).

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

/// A generated kernel of the passes between maps and images, called for some voxels and
/// images at a time: its arguments, to some of which a number of the call is added, times
/// `step`.  Mirrors _between.py, `Between.in_parts`.
enum Told : int32_t { FIRST, PLACES, IMAGE, IMAGES, HERE, MAPS, ROOM, PARTS };
struct Change {
  int32_t word, told;
  int64_t step;
};
struct Kernel {
  void *fn;
  const int64_t *words;
  const Change *changes;
  int32_t count, changed;
};

struct Samples {
  const cx *S;         // (coils, rows * columns): the images are (frames, ..), seen by these;
                       // or null: they are (coils, frames, ..)
  const Kernel *made, *gathered; // on the host: null, or the images are never there as a
                       // whole; these make them from the maps, and gather them, some rows
                       // and `together` images at a time.  For a card's kernel with a model
                       // inside (cuda/lines/spokes.cuh): `made` holds what it is told
  const float *taps;   // (frames, samples, width)
  const int32_t *first; // (frames, samples), of the width's places on the fine grid
  const float *across; // (frames, samples), turns from a row to the next
  const float *energy; // (frames, samples): of the samples before the way back, or null
  const float *roll;   // (columns)
  const cx *turns;     // (grid): exp(-2 pi i k / grid)
  int64_t coils, frames, samples, width, rows, columns, grid;
  int32_t there, back; // which halves; the samples are (frames, coils, samples)
  int32_t tile, threads; // of a card's block: at most how many rows, and threads; 0 is by itself
  int32_t kernels, together; // how many there are of `made`, and of `gathered`

  /// Where an image is, in voxels.
  MRLANG_HD int64_t image(int64_t c, int64_t t) const { return (S ? t : c * frames + t) * rows * columns; }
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

MRLANG_HD void add(cx &a, cx b) {
  a.x += b.x;
  a.y += b.y;
}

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
