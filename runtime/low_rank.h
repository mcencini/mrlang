// Singular-value shrinkage of image blocks, in place: the proximal operator
// of the locally-low-rank prior, one block at a time.
//
// A block is a k x l matrix M whose entries are scattered over the image
// (k: the shorter side).  With N = M M^H = V diag(e) V^H, the shrunk block is
//
//   V diag(max(1 - t / sqrt(e), 0)) V^H M
//
// so what is needed beside the image is two k x k matrices.  No
// singular vectors of M along its longer side are ever formed.
//
// From BART: what is computed (batch_svthresh in src/lowrank/batchsvd.c, called
// by src/lowrank/lrthresh.c), and the bound on the largest eigenvalue that
// skips blocks which shrink to nothing (BART takes it from M M^T, which is no
// bound for complex data; here it is from M M^H).  BART decomposes each block with
// LAPACK on the CPU, and copies them there from a card.  Its one eigen-solver
// for the card, orthogonal iteration for coil maps (src/calib/calibcu.cu),
// suits the few leading vectors those need: for the whole spectrum of blocks
// of noise it was off by 3e-3 after BART's 30 iterations and 5e-6 to 5e-5
// after 300.  The eigen-solver here follows LAPACK (`by_tridiagonal`); one thread
// block per matrix with everything in shared memory is as in calibcu.cu.  Matrix
// iterations for the shrunk block itself (Cai and Osher 2010, the polar factor and a
// projection by Newton's method) were slower at every size tried, 4 to 48: 2 to 30
// times slower than rotations with Newton-Schulz steps, at equal accuracy.
//
// The same source runs on both kinds of device.  It is a template over
//
//   T     what a number is.  float on a card.  On the CPU a vector register
//         with a number of each of 4 to 16 blocks, which are worked on side
//         by side: every operation is then a full vector operation, whatever
//         the size of the matrices.
//   Team  the threads that work on one block together (common/team.h).

#pragma once

#include "common/lanes.h"
#include "common/team.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace mrlang_low_rank {

using namespace mrlang;

constexpr int MAX_AXES = 8; // of each group
constexpr int MAX_K = 48;   // two matrices fit in 48 KiB of shared memory

// A group of axes, last one fastest: sizes and strides (in elements).
struct Axes {
  int count;
  int64_t size[MAX_AXES], stride[MAX_AXES];
};

struct Problem {
  cx *data;
  cx *along;  // for the derivative: an array like the data, which it replaces
  cx *sum;    // null: the result replaces the data; else it is added here,
  float part; // times this
  int64_t blocks, voxels, joint;
  int side[MAX_AXES];   // entries of a block along each blocked axis
  int window[MAX_AXES]; // those in its middle that the result is taken for:
                        // the steps of the grid; 0: a mean over every grid
  bool whole;           // the windows are the blocks
  int k;                // min(joint, voxels)
  bool by_joint;        // k runs over the joint axes, l over the voxels
  float t;
  Axes rest;               // independent axes
  Axes joints;             // rows of the matrices
  Axes image;              // the blocked axes
  int64_t shift[MAX_AXES]; // the grid of blocks starts here, cyclically
  // An axis that the grid's steps do not divide goes on from its beginning, up to
  // `full`.  Entries there are read, but the block they belong to gives their result.
  int64_t full[MAX_AXES];
  bool extended;                            // whether some axis is
  int64_t first[MAX_AXES], count[MAX_AXES]; // the blocks along each axis
};

// Where entry i of a group is.  Inside a block, count in 32 bits: a card
// divides 64-bit numbers several times slower.
template <class I> MRLANG_HD int64_t place(const Axes &a, I i) {
  int64_t at = 0;
  for (int d = a.count - 1; d >= 0; --d) {
    const I n = static_cast<I>(a.size[d]);
    at += (i % n) * a.stride[d];
    i /= n;
  }
  return at;
}

// Where a block begins: the place of its corner, and the corner itself along
// every blocked axis.  True when the block runs over an edge of the image, to
// continue at the opposite one.  A corner beyond the edge is no address by itself.
MRLANG_HD bool corner(const Problem &p, int64_t b, int64_t &at, int64_t *start) {
  bool around = false;
  at = 0;
  for (int d = p.image.count - 1; d >= 0; --d) {
    const int64_t n = p.count[d];
    start[d] = (p.first[d] + b % n) * p.window[d] + p.shift[d] - (p.side[d] - p.window[d]) / 2;
    while (start[d] >= p.full[d])
      start[d] -= p.full[d];
    if (start[d] < 0)
      start[d] += p.full[d];
    around |= start[d] + p.side[d] > p.image.size[d];
    at += start[d] * p.image.stride[d];
    b /= n;
  }
  at += place(p.rest, b);
  return around;
}

// Where entry i of a block lies along axis d; `beyond`: past the image's end, where the
// image starts again.
MRLANG_HD int64_t along_axis(const Problem &p, int d, int64_t start, int64_t i, bool &beyond) {
  int64_t at = start + i;
  if (at >= p.full[d])
    at -= p.full[d];
  if (at >= p.image.size[d]) {
    at -= p.image.size[d];
    beyond = true;
  }
  return at;
}

// Voxel v of a block, from its corner; without `start`, of one that runs over
// no edge.
MRLANG_HD int64_t voxel(const Problem &p, const int64_t *start, int v) {
  int64_t at = 0;
  for (int d = p.image.count - 1; d >= 0; --d) {
    int64_t i = v % p.side[d];
    bool beyond;
    if (start)
      i = along_axis(p, d, start[d], i, beyond) - start[d];
    at += i * p.image.stride[d];
    v /= p.side[d];
  }
  return at;
}

// Whether the result for voxel v of a block is taken.
MRLANG_HD bool inside(const Problem &p, const int64_t *start, int v) {
  const bool over = p.extended && start;
  for (int d = p.image.count - 1; d >= 0 && (over || !p.whole); --d) {
    const int at = v % p.side[d], i = at - (p.side[d] - p.window[d]) / 2;
    if (i < 0 || i >= p.window[d])
      return false;
    bool beyond = false;
    if (over)
      along_axis(p, d, start[d], at, beyond);
    if (beyond)
      return false;
    v /= p.side[d];
  }
  return true;
}

// Entry i along the shorter and entry v along the longer side of a block.
MRLANG_HD int64_t near(const Problem &p, const int64_t *start, int i) {
  return p.by_joint ? place(p.joints, i) : voxel(p, start, i);
}
MRLANG_HD int64_t far(const Problem &p, const int64_t *start, int v) {
  return p.by_joint ? voxel(p, start, v) : place(p.joints, v);
}

// Where the result for the entry `at` goes.
MRLANG_HD void deliver(const Problem &p, cx *at, cx value) {
  if (p.sum) {
    cx &to = p.sum[at - p.data];
    to = to + p.part * value;
  } else if (p.along)
    p.along[at - p.data] = value;
  else
    *at = value;
}

// Scratch for one block, k rounded up to even as `n`:
//   G, V: n x n;  sums: n;  line: 5 n;  bound: 2;  more: 1
template <class T> struct Work {
  Complex<T> *G, *V;
  T *sums, *bound;
  int *more;
  T *line;
};

/// G, k x k and Hermitian  ->  its eigenvectors, the columns of V, and eigenvalues, in
/// `sums`, by way of a real tridiagonal matrix: G = Q T Q^H, T = Z diag(e) Z^H, V = Q Z.
/// That is two to four times faster than rotations of G itself (cyclic Jacobi, which
/// was here before), from 4 x 4 to 48 x 48, and a card's team meets far less often.
///
/// From LAPACK: the reduction by reflections (chetd2, clarfg, clarf) and Wilkinson's
/// shift with implicit steps between two entries of T that vanish (ssteqr; Golub and Van
/// Loan, algorithm 8.3.2).  Here every lane of T has its own such stretch and shift.
/// One thread of a team turns T; the others then each turn rows of Z of their own.
/// Entries of T under `small`, or under the rounding of their neighbours, are zero.
template <class T, class Team>
MRLANG_TEAM void by_tridiagonal(const Team &team, const int k, const T small, const Work<T> &w) {
  const int n = (k + 1) & ~1;
  using C = Complex<T>;
  C *const G = w.G, *const V = w.V;
  T *const d = w.sums, *const e = w.line, *const c = e + n, *const s = c + n;
  C *const p = reinterpret_cast<C *>(s + n);
  const T zero = all<T>(0), one = all<T>(1);
  // The trace is one, so entries of 1e-15 are none; dividing by their square overflows.
  const float nothing = 1e-30f;
  // Column j keeps the reflection's vector under the diagonal; tau is where its first
  // entry, a one, would be.
  MRLANG_EACH for (int j = 0; j < k - 1; ++j) {
    if (team.first()) {
      const C a = G[(j + 1) * n + j];
      T rest = zero;
      MRLANG_EACH for (int i = j + 2; i < k; ++i)
        rest += square<T>(G[i * n + j]);
      const T length = root(rest + square<T>(a));
      const T beta = select(a.x > 0.f, zero - length, length);
      const auto turn = rest + a.y * a.y > nothing;
      const T by = one / select(turn, beta, one);
      e[j] = select(turn, beta, a.x);
      const C tau{select(turn, (beta - a.x) * by, zero), select(turn, zero - a.y * by, zero)};
      const C u{a.x - beta, a.y};
      const T size = one / select(turn, square<T>(u), one);
      const C scale{select(turn, u.x * size, zero), select(turn, zero - u.y * size, zero)};
      MRLANG_EACH for (int i = j + 2; i < k; ++i)
        G[i * n + j] = scale * G[i * n + j];
      G[(j + 1) * n + j] = tau;
      c[0] = tau.x, c[1] = tau.y;
    }
    team.sync();
    const auto v = [&](int i) { return i == j + 1 ? C{one, zero} : G[i * n + j]; };
    const int m = k - 1 - j;
    team.each(m, [&](int r) {
      const int i = j + 1 + r;
      C sum{zero, zero};
      MRLANG_EACH for (int q = j + 1; q < k; ++q)
        sum = sum + G[i * n + q] * v(q);
      p[i] = C{c[0], c[1]} * sum;
    });
    team.sync();
    if (team.first()) {
      C sum{zero, zero};
      MRLANG_EACH for (int i = j + 1; i < k; ++i)
        sum = sum + conj(p[i]) * v(i);
      const C half = all<T>(-0.5f) * (C{c[0], c[1]} * sum);
      MRLANG_EACH for (int i = j + 1; i < k; ++i)
        p[i] = p[i] + half * v(i);
    }
    team.sync();
    team.each(m, m, [&](int r, int q) {
      const int i = j + 1 + r, l = j + 1 + q;
      G[i * n + l] = G[i * n + l] - v(i) * conj(p[l]) - p[i] * conj(v(l));
    });
    team.sync();
  }
  if (team.first())
    MRLANG_EACH for (int i = 0; i < n; ++i) {
      d[i] = i < k ? G[i * n + i].x : zero;
      if (i >= k - 1)
        e[i] = zero;
    }
  // The real part of V is Z meanwhile.
  for (int step = 0; step < 30 * k; ++step) {
    if (team.first()) {
      // The last stretch [low, high] without a zero in e, and the shift from its end.
      T low = zero, high = zero, end = zero, before = zero, beside = zero;
      MRLANG_EACH for (int i = k - 2; i >= 0; --i) {
        const T least = small + 6e-8f * (size(d[i]) + size(d[i + 1]));
        e[i] = select(size(e[i]) > least, e[i], zero);
        const auto there = size(e[i]) > 0.f;
        const auto found = high > 0.f;
        const T first = select(found, zero, select(there, one, zero)); // the stretch ends here
        end = select(first > 0.f, d[i + 1], end);
        before = select(first > 0.f, d[i], before);
        beside = select(first > 0.f, e[i], beside);
        high = select(first > 0.f, all<T>(i + 1.f), high);
        const auto joined =
            select(first > 0.f, one,
                   select(low - 1.f == all<T>(i * 1.f), select(there, one, zero), zero)) > 0.f;
        low = select(joined, all<T>(i * 1.f), low);
      }
      *w.more = any_lane(high > 0.f);
      if (*w.more) {
        const T half = 0.5f * (before - end), root_ = root(half * half + beside * beside);
        const T under = half + select(half < 0.f, zero - root_, root_);
        const T shift = end - beside * beside / select(size(under) > 0.f, under, one);
        T x = zero, z = zero;
        MRLANG_EACH for (int i = 0; i < k - 1; ++i) {
          const T at = all<T>(i * 1.f);
          const T on = select(at < low, zero, select(at < high, one, zero));
          const auto start = select(at == low, on, zero) > 0.f;
          x = select(start, d[i] - shift, x);
          z = select(start, e[i], z);
          const T length = root(x * x + z * z);
          const auto turn = on * length > 1e-15f;
          const T by = one / select(turn, length, one);
          const T C_ = select(turn, x * by, one), S = select(turn, zero - z * by, zero);
          const T sd = S * d[i] + C_ * e[i], dk = S * e[i] + C_ * d[i + 1];
          const T first = C_ * (C_ * d[i] - S * e[i]) - S * (C_ * e[i] - S * d[i + 1]);
          d[i + 1] = select(turn, S * sd + C_ * dk, d[i + 1]);
          d[i] = select(turn, first, d[i]);
          e[i] = select(turn, C_ * sd - S * dk, e[i]);
          if (i > 0)
            e[i - 1] = select(at > low, select(turn, C_ * e[i - 1] - S * z, e[i - 1]), e[i - 1]);
          x = e[i];
          if (i < k - 2) {
            const auto inside = select(at + 1.f < high, on, zero) > 0.f;
            z = select(inside, zero - S * e[i + 1], zero);
            e[i + 1] = select(inside, C_ * e[i + 1], e[i + 1]);
          }
          c[i] = C_, s[i] = S;
        }
      }
    }
    team.sync();
    const bool more = *w.more;
    team.sync();
    if (!more)
      break;
    team.each(k, [&](int row) {
      C *const Z = V + row * n;
      T x = Z[0].x;
      MRLANG_EACH for (int i = 0; i < k - 1; ++i) {
        const T y = Z[i + 1].x;
        Z[i].x = c[i] * x - s[i] * y;
        x = s[i] * x + c[i] * y;
      }
      Z[k - 1].x = x;
    });
    team.sync();
  }
  // Each column by itself through all reflections.
  team.each(k, [&](int column) {
    MRLANG_EACH for (int j = k - 2; j >= 0; --j) {
      C sum = V[(j + 1) * n + column];
      MRLANG_EACH for (int i = j + 2; i < k; ++i)
        sum = sum + conj(G[i * n + j]) * V[i * n + column];
      sum = G[(j + 1) * n + j] * sum;
      V[(j + 1) * n + column] = V[(j + 1) * n + column] - sum;
      MRLANG_EACH for (int i = j + 2; i < k; ++i)
        V[i * n + column] = V[i * n + column] - G[i * n + j] * sum;
    }
  });
  team.sync();
}

/// G = M M^H, k x k in rows of n  ->  its eigenvectors, the columns of V, and in
/// `sums` the singular values of M; zeros where none of a block exceeds t.
template <class T, class Team>
MRLANG_TEAM void decompose(const Team &team, const int k, const float t, const Work<T> &w) {
  const int n = (k + 1) & ~1;
  Complex<T> *const G = w.G, *const V = w.V;
  T *const sums = w.sums;
  const T zero = all<T>(0), one = all<T>(1);

  // Scaled to a trace of one, as LAPACK scales (cheev): squares of entries of G are
  // taken below, which images of 1e-10 or 1e10 would not survive in single precision.
  if (team.first()) {
    T trace = zero;
    MRLANG_EACH for (int i = 0; i < k; ++i)
      trace += G[i * n + i].x;
    w.bound[0] = trace;
    w.bound[1] = one / select(trace > 0.f, trace, one);
  }
  team.sync();
  team.each(n, n, [&](int i, int j) {
    V[i * n + j] = {all<T>(i == j), zero};
    G[i * n + j] = i < k && j < k ? w.bound[1] * G[i * n + j] : Complex<T>{zero, zero};
  });
  team.sync();
  // No eigenvalue exceeds the largest row sum of |G|, nor the trace.
  team.each(k, [&](int i) {
    T sum = zero;
    MRLANG_EACH for (int j = 0; j < k; ++j)
      sum += root(square<T>(G[i * n + j]));
    sums[i] = sum;
  });
  team.sync();
  if (team.first()) {
    T most = zero;
    MRLANG_EACH for (int i = 0; i < k; ++i)
      most = select(sums[i] > most, sums[i], most);
    w.bound[1] = select(most < 1.f, most, one) * w.bound[0];
    *w.more = 1;
  }
  team.sync();
  const T trace = w.bound[0];
  const auto some = w.bound[1] > t * t; // else the block goes to zero
  // Entries this small are left; where nothing is kept, all are.
  const T small = select(some, all<T>(1e-7f / std::sqrt(static_cast<float>(k))), all<T>(INFINITY));

  if (any_lane(some))
    by_tridiagonal(team, k, small, w);
  // Rounding lets the length of the columns of V drift; dividing it out here keeps the
  // accuracy of LAPACK.
  team.each(n, [&](int i) {
    T length = zero;
    MRLANG_EACH for (int m = 0; m < n; ++m)
      length += square<T>(V[m * n + i]);
    sums[i] = select(some, root(trace * select(sums[i] > 0.f, sums[i], zero)), zero);
    const T by = one / root(length);
    MRLANG_EACH for (int m = 0; m < n; ++m)
      V[m * n + i] = by * V[m * n + i];
  });
  team.sync();
}

/// max(1 - t / s, 0).
template <class T> MRLANG_HD T kept(T s, float t) {
  const auto some = s > t;
  return select(some, 1.f - t / select(some, s, all<T>(1)), all<T>(0));
}

/// G = V diag(kept) V^H.
template <class T, class Team>
MRLANG_TEAM void compose(const Team &team, const int k, const float t, const Work<T> &w) {
  const int n = (k + 1) & ~1;
  team.each(k, k, [&](int i, int j) {
    Complex<T> sum{all<T>(0), all<T>(0)};
    MRLANG_EACH for (int m = 0; m < n; ++m)
      sum = sum + w.V[i * n + m] * conj(kept(w.sums[m], t) * w.V[j * n + m]);
    w.G[i * n + j] = sum;
  });
  team.sync();
}

/// G = M M^H, k x k in rows of n  ->  S = V diag(max(1 - t / sqrt(e), 0)) V^H.
template <class T, class Team>
MRLANG_TEAM void shrinkage(const Team &team, const int k, const float t, const Work<T> &w) {
  decompose(team, k, t, w);
  compose(team, k, t, w);
}

/// The derivative of M -> S(M M^H) M along D: S D + B M, with S as above in G
/// and, from Q = D M^H + M D^H,
///
///   B = V (d o (V^H Q V)) V^H,   d_ij = (f(e_i) - f(e_j)) / (e_i - e_j),
///
/// f = max(1 - t / sqrt(e), 0), which stays finite where singular values coincide
/// or vanish (Daleckii and Krein; as _SpectralShrink in src/mrlang/_priors.py).
/// It is its own adjoint.  Q is replaced by B; `slope(i, x)` gets for each i a part
/// of Re <D, dS/dt M>.  Q is k x k in rows of n, with room for n x n.
template <class T, class Team, class Slope>
MRLANG_TEAM void derivative(const Team &team, const int k, const float t, const Work<T> &w,
                            Complex<T> *Q, const Slope &slope) {
  const int n = (k + 1) & ~1;
  decompose(team, k, t, w);
  Complex<T> *const G = w.G, *const V = w.V;
  T *const s = w.sums;
  const T zero = all<T>(0), one = all<T>(1);
  // The rows and columns that make n even are zero, and so are their products.
  const auto times = [&](const Complex<T> *A, const Complex<T> *B, Complex<T> *to, bool left,
                         bool right) { // A or A^H times B or B^H
    team.each(n, n, [&](int i, int j) {
      Complex<T> sum{zero, zero};
      for (int m = 0; m < n; ++m) {
        const Complex<T> a = left ? conj(A[m * n + i]) : A[i * n + m];
        const Complex<T> b = right ? conj(B[j * n + m]) : B[m * n + j];
        sum = sum + a * b;
      }
      to[i * n + j] = sum;
    });
    team.sync();
  };
  team.each(n, n, [&](int i, int j) {
    if (i >= k || j >= k)
      Q[i * n + j] = {zero, zero};
  });
  team.sync();
  times(Q, V, G, false, false);
  times(V, G, Q, true, false);
  team.each(n, [&](int i) {
    const auto on = s[i] > t;
    slope(i, select(on, -0.5f * Q[i * n + i].x / select(on, s[i], one), zero));
  });
  team.sync();
  team.each(n, n, [&](int i, int j) {
    const auto first = s[i] > s[j];
    const T a = select(first, s[i], s[j]), b = select(first, s[j], s[i]);
    const auto on = a > t, both = b > t;
    const T high = select(on, a, one), low = select(both, b, zero);
    const T apart = high * high - b * b; // both > 0 where only one is kept
    const auto one_kept = apart > 0.f;
    const T pair = t / (high * select(both, low, one) * (high + low));
    const T single = select(one_kept, (1.f - t / high) / select(one_kept, apart, one), zero);
    Q[i * n + j] = select(on, select(both, pair, single), zero) * Q[i * n + j];
  });
  team.sync();
  times(V, Q, G, false, false);
  times(G, V, Q, false, true);
  compose(team, k, t, w);
}

// The C interface shared by both devices.  `axes` holds, for every axis of
// the image, its group (0 independent, 1 joint, 2 blocked), size, stride in
// elements, shift, and the sides of a block and of its window, as rows of six.
// Returns null when it is not a problem this code takes.
constexpr int COLUMNS_OF_TABLE = 6;

inline const char *describe(Problem &p, void *data, int rank, const int64_t *axes, float t) {
  p = Problem{};
  p.data = static_cast<cx *>(data);
  p.t = t;
  p.blocks = p.voxels = p.joint = 1;
  p.whole = true;
  for (int a = 0; a < rank; ++a, axes += COLUMNS_OF_TABLE) {
    Axes &g = axes[0] == 0 ? p.rest : axes[0] == 1 ? p.joints : p.image;
    if (g.count == MAX_AXES)
      return "too many axes";
    int d = g.count++;
    g.size[d] = axes[1];
    g.stride[d] = axes[2];
    if (axes[0] == 0)
      p.blocks *= axes[1];
    else if (axes[0] == 1)
      p.joint *= axes[1];
    else {
      const int64_t side = axes[4], step = axes[5] ? axes[5] : side;
      if (side < 1 || step > side || side > axes[1])
        return "a block is larger than the image";
      const int64_t count = (axes[1] + step - 1) / step, full = count * step;
      // `in_order` below needs that of two blocks beyond the end, neither reads what
      // the other gives and the other way round.  Only two blocks an axis can.
      if (axes[5] == side && 2 * (full - axes[1]) > full - side + 1)
        return "a block meets itself around the image";
      p.full[d] = full;
      p.count[d] = count;
      p.extended |= full > axes[1];
      p.side[d] = static_cast<int>(side);
      p.window[d] = static_cast<int>(axes[5]);
      p.whole &= step == side;
      p.blocks *= count;
      p.voxels *= side;
      const int64_t around = axes[5] ? full : axes[1];
      p.shift[d] = ((axes[3] % around) + around) % around;
    }
  }
  p.by_joint = p.joint <= p.voxels;
  p.k = static_cast<int>(p.by_joint ? p.joint : p.voxels);
  if ((p.by_joint ? p.joint : p.voxels) > MAX_K)
    return "the matrices are too large";
  return nullptr;
}

/// Entries of the array.
inline int64_t entries(const Problem &p) {
  int64_t n = 1;
  for (const Axes *g : {&p.rest, &p.joints, &p.image})
    for (int d = 0; d < g->count; ++d)
      n *= g->size[d];
  return n;
}

/// Calls run(p) for all blocks at once, or where some read entries of others, for some
/// after others: a block that goes on at the beginning of an axis reads there what
/// others give, so it comes before them, and the result can replace the data.  Along
/// each axis there are up to two such blocks, of which the second starts the image again
/// and so comes after the first.  The derivative adds to what others give, and goes the
/// other way round.
template <class F> void in_order(const Problem &p, F run) {
  if (!p.extended || p.sum)
    return run(p);
  struct Stretch {
    int64_t first, count;
  } parts[MAX_AXES][3];
  int counts[MAX_AXES], total = 1, last = 0;
  for (int d = 0; d < p.image.count; ++d) {
    const int64_t n = p.image.size[d], full = p.full[d], side = p.side[d], all = p.count[d];
    int c = 0;
    int64_t at = 0;
    if (full > n) {
      const int64_t before = (n - p.shift[d] + full) % full;
      at = before / side; // the block that holds entry n, the first beyond the end
      parts[d][c++] = {at++, 1};
      if (n - before % side + side < full)
        parts[d][c++] = {at++, 1};
    }
    if (all > c) {
      parts[d][c] = {at, all - c};
      ++c;
    }
    counts[d] = c;
    total *= c;
    last += c - 1;
  }
  for (int turn = 0; turn <= last; ++turn)
    for (int i = 0; i < total; ++i) {
      Problem q = p;
      int left = i, sum = 0;
      for (int d = 0; d < p.image.count; ++d) {
        const int c = left % counts[d];
        left /= counts[d];
        sum += c;
        q.first[d] = parts[d][c].first;
        q.count[d] = parts[d][c].count;
        q.blocks = q.blocks / p.count[d] * q.count[d];
      }
      if (sum == (p.along ? last - turn : turn))
        run(q);
    }
}

/// A mean over every grid?
inline bool everywhere(const Problem &p) { return p.image.count && !p.window[0]; }

// Overlapping blocks, one grid after another (low_rank_everywhere.h has the way
// for few joint entries): the mean over every place the grid of blocks can
// have, so that each entry is in as many blocks as a block has voxels.  Calls
// run(p) for each, one after the other.
//
// From BART (`overlapping_blocks` in src/lowrank/lrthresh.c), except that
// blocks here continue at the opposite edge.  BART's do not, and it divides by
// the size of a block all the same, so that the image fades towards its edges:
// a corner is in one block only.
template <class F> void every_grid(Problem p, cx *sum, F run) {
  p.sum = sum;
  p.part = 1.f / static_cast<float>(p.voxels);
  std::copy_n(p.side, p.image.count, p.window);
  for (int64_t s = 0; s < p.voxels; ++s) {
    int64_t rest = s;
    for (int d = p.image.count - 1; d >= 0; --d) {
      p.shift[d] = rest % p.side[d];
      rest /= p.side[d];
    }
    run(p);
  }
}

} // namespace mrlang_low_rank
