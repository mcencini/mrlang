// Singular-value shrinkage of image blocks, in place: the proximal operator
// of the locally-low-rank prior, one block at a time.
//
// A block is a k x l matrix M whose entries are scattered over the image
// (k: the shorter side).  With N = M M^H = V diag(e) V^H, the shrunk block is
//
//   V diag(max(1 - t / sqrt(e), 0)) V^H M
//
// so what is needed beside the image is two k x k matrices.  N is
// diagonalised by cyclic Jacobi rotations, k/2 disjoint ones at a time.
//
// From BART: what is computed (batch_svthresh in src/lowrank/batchsvd.c, called
// by src/lowrank/lrthresh.c), and the bound on the largest eigenvalue that
// skips blocks which shrink to nothing.  BART decomposes each block with
// LAPACK on the CPU, and copies them there from a card.  Its one eigen-solver
// for the card, orthogonal iteration for coil maps (src/calib/calibcu.cu),
// suits the few leading vectors those need: for the whole spectrum of blocks
// of noise it was off by 3e-3 after BART's 30 iterations and 5e-6 to 5e-5
// after 300.  So the rotations below are our own; one thread block per matrix
// with everything in shared memory is as in calibcu.cu.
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
constexpr int MAX_SWEEPS = 14;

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
// continue at the opposite one.
MRLANG_HD bool corner(const Problem &p, int64_t b, int64_t &at, int64_t *start) {
  bool around = false;
  at = 0;
  for (int d = p.image.count - 1; d >= 0; --d) {
    const int64_t n = p.image.size[d] / p.window[d];
    start[d] = (b % n) * p.window[d] + p.shift[d] - (p.side[d] - p.window[d]) / 2;
    if (start[d] >= p.image.size[d])
      start[d] -= p.image.size[d];
    if (start[d] < 0)
      start[d] += p.image.size[d];
    around |= start[d] + p.side[d] > p.image.size[d];
    at += start[d] * p.image.stride[d];
    b /= n;
  }
  at += place(p.rest, b);
  return around;
}

// Voxel v of a block, from its corner; without `start`, of one that runs over
// no edge.
MRLANG_HD int64_t voxel(const Problem &p, const int64_t *start, int v) {
  int64_t at = 0;
  for (int d = p.image.count - 1; d >= 0; --d) {
    int64_t i = v % p.side[d];
    if (start && start[d] + i >= p.image.size[d])
      i -= p.image.size[d];
    at += i * p.image.stride[d];
    v /= p.side[d];
  }
  return at;
}

// Whether the result for voxel v of a block is taken.
MRLANG_HD bool inside(const Problem &p, int v) {
  for (int d = p.image.count - 1; d >= 0 && !p.whole; --d) {
    const int i = v % p.side[d] - (p.side[d] - p.window[d]) / 2;
    if (i < 0 || i >= p.window[d])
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

// Rounds of a tournament among n (even) players: the i-th pair of a round.
// Over n - 1 rounds every pair meets once.
MRLANG_HD void pair(int n, int round, int i, int &p, int &q) {
  int m = n - 1;
  p = i == 0 ? m : (round + i) % m;
  q = (round + m - i) % m;
  if (p > q) {
    int s = p;
    p = q;
    q = s;
  }
}

template <class T> struct Rotation { // columns p and q; none where s is zero
  T c, s;
  Complex<T> phase;
  int p, q;
};

// Scratch for one block, k rounded up to even as `n`:
//   G, V: n x n;  R: n / 2;  sums: n;  bound: 2;  more: 1
template <class T> struct Work {
  Complex<T> *G, *V;
  Rotation<T> *R;
  T *sums, *bound;
  int *more;
};

/// G = M M^H, k x k in rows of n  ->  its eigenvectors, the columns of V, and in
/// `sums` the singular values of M; zeros where none of a block exceeds t.
template <class T, class Team>
MRLANG_TEAM void decompose(const Team &team, const int k, const float t, const Work<T> &w) {
  const int n = (k + 1) & ~1;
  Complex<T> *const G = w.G, *const V = w.V;
  Rotation<T> *const R = w.R;
  T *const sums = w.sums;
  const T zero = all<T>(0), one = all<T>(1);

  // No eigenvalue exceeds the largest row sum of |G|, nor the trace.
  team.each(n, n, [&](int i, int j) {
    V[i * n + j] = {all<T>(i == j), zero};
    if (i >= k || j >= k)
      G[i * n + j] = {zero, zero};
  });
  team.each(k, [&](int i) {
    T sum = zero;
    for (int j = 0; j < k; ++j)
      sum += root(square<T>(G[i * n + j]));
    sums[i] = sum;
  });
  team.sync();
  if (team.first()) {
    T trace = zero, most = zero;
    for (int i = 0; i < k; ++i) {
      trace += G[i * n + i].x;
      most = select(sums[i] > most, sums[i], most);
    }
    w.bound[0] = trace;
    w.bound[1] = select(most < trace, most, trace);
    *w.more = 1;
  }
  team.sync();
  const auto some = w.bound[1] > t * t; // else the block goes to zero
  // Entries this small are left; where nothing is kept, all are.
  const T small =
      select(some, w.bound[0] * (1e-7f / std::sqrt(static_cast<float>(k))), all<T>(INFINITY));

  for (int sweep = 0; any_lane(some) && n > 1 && sweep < MAX_SWEEPS; ++sweep) {
    team.sync();
    const bool more = *w.more != 0;
    team.sync();
    if (!more)
      break;
    if (team.first())
      *w.more = 0;
    team.sync();
    for (int round = 0; round < n - 1; ++round) {
      team.each(n / 2, [&](int i) {
        Rotation<T> r{one, zero, {one, zero}, 0, 0};
        pair(n, round, i, r.p, r.q);
        const Complex<T> g = G[r.p * n + r.q];
        const T length = root(square<T>(g));
        const auto turn = length > small;
        if (any_lane(turn)) {
          const T by = 1.f / select(turn, length, one);
          const T tau = 0.5f * by * (G[r.q * n + r.q].x - G[r.p * n + r.p].x);
          const T tan = select(tau >= 0.f, one, -one) / (size(tau) + root(1.f + tau * tau));
          const T c = 1.f / root(1.f + tan * tan);
          r.c = select(turn, c, one);
          r.s = select(turn, tan * c, zero);
          r.phase = {select(turn, by * g.x, one), select(turn, by * g.y, zero)};
          *w.more = 1;
        }
        R[i] = r;
      });
      team.sync();
      // Columns of G and V:  p <- c p - s conj(phase) q,  q <- s phase p + c q
      team.each(n / 2, n, [&](int i, int row) {
        const Rotation<T> &r = R[i];
        if (!any_lane(r.s != 0.f))
          return;
        const Complex<T> up = r.s * r.phase, down = conj(up);
        for (Complex<T> *M : {G + row * n, V + row * n}) {
          const Complex<T> x = M[r.p], y = M[r.q];
          M[r.p] = r.c * x - down * y;
          M[r.q] = up * x + r.c * y;
        }
      });
      team.sync();
      // Rows of G, with the conjugate rotation.
      team.each(n / 2, n, [&](int i, int column) {
        const Rotation<T> &r = R[i];
        if (!any_lane(r.s != 0.f))
          return;
        const Complex<T> up = r.s * r.phase, down = conj(up);
        Complex<T> &p = G[r.p * n + column], &q = G[r.q * n + column];
        const Complex<T> x = p, y = q;
        p = r.c * x - up * y;
        q = down * x + r.c * y;
      });
      team.sync();
    }
  }
  team.sync();
  // Rounding lets the length of the columns of V drift over hundreds of
  // rotations, and e with its square; dividing it out here keeps the accuracy
  // of LAPACK.
  team.each(n, [&](int i) {
    T length = zero;
    for (int m = 0; m < n; ++m)
      length += square<T>(V[m * n + i]);
    const T e = G[i * n + i].x / length;
    const T s = root(select(e > 0.f, e, zero));
    sums[i] = select(some, s, zero);
    const T by = one / root(length);
    for (int m = 0; m < n; ++m)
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
    for (int m = 0; m < n; ++m)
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
      if (side < 1 || step > side || side > axes[1] || axes[1] % step)
        return "a blocked axis is not divisible by the block size";
      p.side[d] = static_cast<int>(side);
      p.window[d] = static_cast<int>(axes[5]);
      p.whole &= step == side;
      p.blocks *= axes[1] / step;
      p.voxels *= side;
      p.shift[d] = ((axes[3] % axes[1]) + axes[1]) % axes[1];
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
