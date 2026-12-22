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
// The same source runs on both kinds of device.  It is written as phases:
// PARALLEL(i, n) shares n independent items among the threads working on
// one block, and SYNC ends a phase.  On CUDA a block is a thread block and
// its matrices are in shared memory; on the CPU a block is one thread's, and
// the phases are plain loops.
//
// The includer defines DEVICE, BODY (as DEVICE, for what synchronises),
// PARALLEL, SYNC and ALONE (true on one thread).

#pragma once

#include <cmath>
#include <cstdint>

namespace mrlang_low_rank {

constexpr int MAX_AXES = 8;   // of each group
constexpr int MAX_K = 48;     // two matrices fit in 48 KiB of shared memory
constexpr int MAX_SWEEPS = 14;

struct cx {
  float re, im;
};

// A group of axes, last one fastest: sizes and strides (in elements).
struct Axes {
  int count;
  int64_t size[MAX_AXES], stride[MAX_AXES];
};

struct Problem {
  cx *data;
  int64_t blocks, voxels, joint;
  int block;       // entries along each blocked axis
  int k;           // min(joint, voxels)
  bool by_joint;   // k runs over the joint axes, l over the voxels
  float t;
  Axes rest;       // independent axes
  Axes joints;     // rows of the matrices
  Axes image;      // the blocked axes
  int64_t shift[MAX_AXES]; // the grid of blocks starts here, cyclically
};

DEVICE inline int64_t place(const Axes &a, int64_t i) {
  int64_t at = 0;
  for (int d = a.count - 1; d >= 0; --d) {
    at += (i % a.size[d]) * a.stride[d];
    i /= a.size[d];
  }
  return at;
}

// Where a block begins: its place along the independent axes, and its corner
// along every blocked axis.
DEVICE inline int64_t corner(const Problem &p, int64_t b, int64_t *start) {
  for (int d = p.image.count - 1; d >= 0; --d) {
    int64_t n = p.image.size[d] / p.block;
    start[d] = (b % n) * p.block + p.shift[d];
    b /= n;
  }
  return place(p.rest, b);
}

DEVICE inline int64_t voxel(const Problem &p, const int64_t *start, int64_t v) {
  int64_t at = 0;
  for (int d = p.image.count - 1; d >= 0; --d) {
    int64_t i = start[d] + v % p.block;
    if (i >= p.image.size[d])
      i -= p.image.size[d];
    at += i * p.image.stride[d];
    v /= p.block;
  }
  return at;
}

// Rounds of a tournament among n (even) players: the i-th pair of a round.
// Over n - 1 rounds every pair meets once.
DEVICE inline void pair(int n, int round, int i, int &p, int &q) {
  int m = n - 1;
  p = i == 0 ? m : (round + i) % m;
  q = (round + m - i) % m;
  if (p > q) {
    int s = p;
    p = q;
    q = s;
  }
}

struct Rotation { // columns p and q; none when s is zero
  float c, s;
  cx phase;
};

// Scratch for one block, k rounded up to even as `n`:
//   G, V: n x n;  R: n / 2;  at: k offsets;  trace: 2;  flag: 1
struct Work {
  cx *G, *V;
  Rotation *R;
  int64_t *at;
  float *trace;
  int *flag;
  const int64_t *to; // the l offsets, or null: computed as they are needed
};

// The offset of entry v along the longer side of a block.
DEVICE inline int64_t far(const Problem &p, const int64_t *start, int64_t v) {
  return p.by_joint ? voxel(p, start, v) : place(p.joints, v);
}

BODY inline void shrink_block(const Problem &p, int64_t b, const Work &w) {
  const int k = p.k, n = (k + 1) & ~1;
  const int64_t l = p.by_joint ? p.voxels : p.joint;
  int64_t start[MAX_AXES];
  cx *base = p.data + corner(p, b, start);
  cx *G = w.G, *V = w.V;
  Rotation *R = w.R;

  PARALLEL(i, k) { w.at[i] = p.by_joint ? place(p.joints, i) : voxel(p, start, i); }
  SYNC;
  // The Gram matrix, one entry and its mirror per item.
  PARALLEL(e, n * n) {
    int i = e / n, j = e % n;
    V[e] = cx{i == j ? 1.f : 0.f, 0.f};
    if (i >= k || j >= k)
      G[e] = cx{0.f, 0.f};
  }
  PARALLEL(e, k * (k + 1) / 2) {
    int i = 0, j = e;
    while (j > i)
      j -= ++i;
    float re = 0.f, im = 0.f;
    const cx *a = base + w.at[i], *c = base + w.at[j];
    for (int64_t v = 0; v < l; ++v) {
      int64_t at = w.to ? w.to[v] : far(p, start, v);
      cx x = a[at], y = c[at];
      re += x.re * y.re + x.im * y.im;
      im += x.im * y.re - x.re * y.im;
    }
    G[i * n + j] = cx{re, im};
    G[j * n + i] = cx{re, -im};
  }
  SYNC;
  // No eigenvalue exceeds the largest row sum of |G|, nor the trace.
  float *sums = reinterpret_cast<float *>(R);
  PARALLEL(i, k) {
    float sum = 0.f;
    for (int j = 0; j < k; ++j)
      sum += std::sqrt(G[i * n + j].re * G[i * n + j].re + G[i * n + j].im * G[i * n + j].im);
    sums[i] = sum;
  }
  SYNC;
  if (ALONE) {
    float trace = 0.f, most = 0.f;
    for (int i = 0; i < k; ++i) {
      trace += G[i * n + i].re;
      most = sums[i] > most ? sums[i] : most;
    }
    w.trace[0] = trace;
    w.trace[1] = most < trace ? most : trace;
    *w.flag = 1;
  }
  SYNC;
  const float trace = w.trace[0];
  const bool nothing = !(w.trace[1] > p.t * p.t); // the block goes to zero
  const float small = 1e-7f * trace / std::sqrt(static_cast<float>(k));

  for (int sweep = 0; !nothing && n > 1 && sweep < MAX_SWEEPS; ++sweep) {
    SYNC;
    const bool more = *w.flag != 0;
    SYNC;
    if (!more)
      break;
    if (ALONE)
      *w.flag = 0;
    SYNC;
    for (int round = 0; round < n - 1; ++round) {
      PARALLEL(i, n / 2) {
        int a, c;
        pair(n, round, i, a, c);
        cx g = G[a * n + c];
        float size = std::sqrt(g.re * g.re + g.im * g.im);
        Rotation r{1.f, 0.f, cx{1.f, 0.f}};
        if (size > small) {
          float tau = (G[c * n + c].re - G[a * n + a].re) / (2.f * size);
          float tan = (tau >= 0.f ? 1.f : -1.f) / (std::fabs(tau) + std::sqrt(1.f + tau * tau));
          r.c = 1.f / std::sqrt(1.f + tan * tan);
          r.s = tan * r.c;
          r.phase = cx{g.re / size, g.im / size};
          *w.flag = 1;
        }
        R[i] = r;
      }
      SYNC;
      // Columns of G and V:  a <- c a - s conj(phase) b,  b <- s phase a + c b
      PARALLEL(e, n / 2 * n) {
        int i = e / n, row = e % n, a, c;
        Rotation r = R[i];
        if (r.s != 0.f) {
          pair(n, round, i, a, c);
          for (int which = 0; which < 2; ++which) {
            cx *M = (which ? V : G) + row * n;
            cx x = M[a], y = M[c];
            cx yp{y.re * r.phase.re + y.im * r.phase.im, y.im * r.phase.re - y.re * r.phase.im};
            cx xp{x.re * r.phase.re - x.im * r.phase.im, x.im * r.phase.re + x.re * r.phase.im};
            M[a] = cx{r.c * x.re - r.s * yp.re, r.c * x.im - r.s * yp.im};
            M[c] = cx{r.s * xp.re + r.c * y.re, r.s * xp.im + r.c * y.im};
          }
        }
      }
      SYNC;
      // Rows of G, with the conjugate rotation.
      PARALLEL(e, n / 2 * n) {
        int i = e / n, col = e % n, a, c;
        Rotation r = R[i];
        if (r.s != 0.f) {
          pair(n, round, i, a, c);
          cx x = G[a * n + col], y = G[c * n + col];
          cx yp{y.re * r.phase.re - y.im * r.phase.im, y.im * r.phase.re + y.re * r.phase.im};
          cx xp{x.re * r.phase.re + x.im * r.phase.im, x.im * r.phase.re - x.re * r.phase.im};
          G[a * n + col] = cx{r.c * x.re - r.s * yp.re, r.c * x.im - r.s * yp.im};
          G[c * n + col] = cx{r.s * xp.re + r.c * y.re, r.s * xp.im + r.c * y.im};
        }
      }
      SYNC;
    }
  }
  SYNC;
  // The shrink factors, in R's storage.  Rounding lets the length of the
  // columns of V drift over hundreds of rotations, and e with its square;
  // dividing it out here keeps the accuracy of LAPACK.
  float *keep = reinterpret_cast<float *>(R);
  PARALLEL(i, n) {
    float length = 0.f;
    for (int m = 0; m < n; ++m)
      length += V[m * n + i].re * V[m * n + i].re + V[m * n + i].im * V[m * n + i].im;
    float e = G[i * n + i].re / length;
    float s = e > 0.f ? std::sqrt(e) : 0.f;
    keep[i] = !nothing && s > p.t ? (1.f - p.t / s) / length : 0.f;
  }
  SYNC;
  // V diag(keep) V^H, over G.
  PARALLEL(e, k * k) {
    int i = e / k, j = e % k;
    float re = 0.f, im = 0.f;
    for (int m = 0; m < n; ++m) {
      cx x = V[i * n + m], y = V[j * n + m];
      re += keep[m] * (x.re * y.re + x.im * y.im);
      im += keep[m] * (x.im * y.re - x.re * y.im);
    }
    G[i * n + j] = cx{re, im};
  }
  SYNC;
  PARALLEL(v, l) {
    int64_t at = w.to ? w.to[v] : far(p, start, v);
    cx x[MAX_K];
    for (int i = 0; i < k; ++i)
      x[i] = base[at + w.at[i]];
    for (int i = 0; i < k; ++i) {
      float re = 0.f, im = 0.f;
      const cx *row = G + i * n;
      for (int j = 0; j < k; ++j) {
        re += row[j].re * x[j].re - row[j].im * x[j].im;
        im += row[j].re * x[j].im + row[j].im * x[j].re;
      }
      base[at + w.at[i]] = cx{re, im};
    }
  }
}

// The C interface shared by both devices.  `axes` holds, for every axis of
// the image, its group (0 independent, 1 joint, 2 blocked), size, stride in
// elements and shift, as rows of four.  Returns null when it is not a problem
// this code takes.
inline const char *describe(Problem &p, void *data, int rank, const int64_t *axes, int block,
                            float t) {
  p = Problem{};
  p.data = static_cast<cx *>(data);
  p.block = block;
  p.t = t;
  p.blocks = p.voxels = p.joint = 1;
  for (int a = 0; a < rank; ++a, axes += 4) {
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
      if (axes[1] % block)
        return "a blocked axis is not divisible by the block size";
      p.blocks *= axes[1] / block;
      p.voxels *= block;
      p.shift[d] = ((axes[3] % axes[1]) + axes[1]) % axes[1];
    }
  }
  p.by_joint = p.joint <= p.voxels;
  p.k = static_cast<int>(p.by_joint ? p.joint : p.voxels);
  if ((p.by_joint ? p.joint : p.voxels) > MAX_K)
    return "the matrices are too large";
  return nullptr;
}

} // namespace mrlang_low_rank
