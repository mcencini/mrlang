// Iterative solvers in C++, on operators given as programs.
//
// A program is what mrlang's planner decided to run for one application of an
// operator: a list of steps from buffer to buffer.  A compiled kernel is
// called directly; its arguments are all pointers and 64-bit integers, so one
// generic call serves every kernel.  What has no such form (a library
// transform, a PyTorch function, an operator run in slabs) is a callback to
// the host, which knows the buffers by the same numbers.
//
// The caller owns every buffer.  The loops are written once, here, and so are
// the vector passes they consist of, in common/passes.h; solvers.cpp (CPU) and
// solvers.cu (CUDA) run them.
//
// Algorithms: conjgrad of BART's src/iter/italgos.c.  Its fista and the admm of
// src/iter/admm.c are lists of operations, see layers.h and common/schedule.h.  Vector
// operations that follow one another are merged into one pass over the arrays, and
// scalars stay on the device unless a stopping test reads them.

#ifndef MRLANG_SOLVERS_H
#define MRLANG_SOLVERS_H

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "common/differences.h"
#include "common/lines.h"
#include "common/ops.h"
#include "common/passes.h"
#include "common/pointwise.h"
#include "common/search.h"
#include "parts.h"

namespace mrlang_solvers {

/// A solver's copy between distinct numbered buffers. _native._Copy describes
/// both views in destination order. Reuse the same tiled moves as Parts and
/// wavelets, including the zero extension of an extracted block's adjoint.
struct SolverCopy {
  int64_t shape[4], from[4], into[4], shift[4];
  int64_t read, write, clear, threads;
};

template <class V>
inline void solver_copy(V &v, const SolverCopy &q, const cx *in, cx *out) {
  if (q.clear)
    v.zero(out, q.clear);
  if (q.shift[0] || q.shift[1] || q.shift[2] || q.shift[3])
    v.roll(in, q.from, out, q.into, 4, q.shape, q.shift, 1);
  else
    v.carry(in + q.read, q.from, out + q.write, q.into, q.shape);
}

enum Kind : int32_t { KERNEL = 0, HOST = 1, SCALE = 2, ADD = 3, LINES = 4 };

/// Buffers a step names: the operator's own input and output, or a number.
enum : int32_t { INPUT = -1, OUTPUT = -2 };

constexpr int MAX_RANK = 8;

/// The weight that starts at argument `at`, of `rank` axes, the second being
/// the places, and `bytes` an entry; its strides, counted in `unit` bytes, say
/// how it lies.  Without the last axis of a pair, which is contiguous.
struct Gather {
  int64_t at, rank, bytes, unit;
  int64_t dims; // of the argument: rank, and one more for a pair
  /// Null, or a volume of complex numbers that multiplies every coil, with the strides
  /// of the weight's axes from the second on, counted in entries.
  const Complex<float> *times;
  int64_t by[MAX_RANK];
};

/// One step.  Mirrors _native.Step in Python.
struct Step {
  void *fn;      // KERNEL: the function;  LINES: a card's generated kernel (Lines)
  int64_t *args; // KERNEL, LINES: its arguments; the buffers' slots are filled in
  union {
    double factor; // SCALE: out = factor in;  ADD: out += factor in
    // KERNEL: null, or the settings of a line kernel's library (mrlang_lines_tune),
    // which `how` needs.  The kernel has said that it can (_native.Program._spare).
    int (*tune)(int, int);
  };
  int64_t size;  // SCALE, ADD: complex entries
  int32_t kind, count, output_slot, in, out;
  int32_t how; // KERNEL: SPENDS, KEEPS. KERNEL or LINES: DEFAULT_STREAM
  void *plain; // KERNEL: null, or fn is a line kernel, which answers 1 or
               // 4 to what it does not take, and this one runs instead
  // KERNEL: null, or every place along the first axis of the image, `shape`,
  // is a problem of its own.  What a place more changes in each argument: 0,
  // PLACES (it is how many there are), or how far a pointer moves, in bytes.
  const int64_t *moves, *shape;
  int64_t rank;
  // Null, or a weight (coils, places, ...) that lies in memory in another
  // order of its axes, and is brought into this one a few places at a time.
  const Gather *gather;
  int64_t begin[2]; // of what it reads and writes, in bytes from their buffers' start
};

/// The input may be written over, and may be the output; the answer is added to what
/// the output holds.
enum How : int32_t { SPENDS = 1, KEEPS = 2, DEFAULT_STREAM = 4 };

constexpr int64_t PLACES = -1;

using Host = int (*)(void *context, int32_t step, int32_t in, int32_t out);

/// What the kernel that applies a normal operator may do in its last store,
/// to spare the pass behind it (runtime/cuda/lines/lines.cuh, the same
/// struct): q = K p + lam p and the parts of <p, q>.  With `b` instead
/// p = of_p p + of_answer K p + of_b b, and q nowhere; of that sum the step `then`
/// (common/pointwise.h).
struct Ends {
  const void *p;
  double *parts;
  double lam;
  int64_t size;
  int32_t count, done;
  const void *b;
  double of_p, of_answer, of_b;
  int64_t entries; // `size`, where there is a `b`: a kernel from before finds 0 there
  double rho;
  const Grid *grid; // null, or q = K p + lam p + rho G^H G p
  int32_t knows;    // the kernel was compiled with the last two
  int32_t then;     // `mrlang_point::Kind`, with
  double by, high;
};

struct Program {
  Step *steps;
  void **buffers;
  Host host;
  void *context;
  int64_t count;
  Ends *ends; // null where its last kernel cannot
  // The image is known to be real, and only the real part of a product counts, which
  // nothing has taken yet: `cg` does.
  int32_t is_real;
};

using mrlang_lines_call::Caller;
using mrlang_lines_call::MAX_ARGS;

/// The kernel of a step, or the one that stands in for it, with these
/// arguments.  Non-zero: it failed.
inline int launch(const Step &s, const int64_t *args) {
  const Caller go = mrlang_lines_call::caller(s.count);
  const auto told = [&s](int on) {
    if (s.how & SPENDS)
      s.tune(8, on);
    if (s.how & KEEPS)
      s.tune(6, on);
  };
  told(1);
  const int code = go(s.fn, args, s.plain || s.tune);
  told(0);
  if (!s.plain || s.how & KEEPS || !mrlang_lines_call::passed_on(code))
    return code;
  go(s.plain, args, false);
  return 0;
}

/// y = A x, between two numbered buffers.  Non-zero: a host step failed.
template <class V> int apply(V &v, const Program &A, int32_t x, int32_t y) {
  if (v.joins(A, x, y)) // put off, to run with the passes around it
    return 0;
  const auto alone = v.alone(); // its steps are in order, each complete
  auto named = [&](int32_t b) { return b == INPUT ? x : b == OUTPUT ? y : b; };
  for (int64_t i = 0; i < A.count; ++i) {
    Step &s = A.steps[i];
    const int32_t in = named(s.in), out = named(s.out);
    void *const from = static_cast<char *>(A.buffers[in]) + s.begin[0];
    void *const to = static_cast<char *>(A.buffers[out]) + s.begin[1];
    switch (s.kind) {
    case LINES:
    case KERNEL: {
      // A memref starts with two pointers to its data.
      s.args[0] = s.args[1] = reinterpret_cast<int64_t>(from);
      int64_t *o = s.args + s.output_slot;
      o[0] = o[1] = reinterpret_cast<int64_t>(to);
      int bad = v.ordered(s, [&](void *stream) {
        if (s.kind == LINES) {
          const auto &lines = *static_cast<const mrlang_lines_call::Lines *>(s.fn);
          Ends *const ends = A.ends && A.ends->parts ? A.ends : nullptr;
          return mrlang_lines_call::run(lines, s.args, s.count, stream, ends);
        }
        return s.gather ? v.spread(s, from, to) : launch(s, s.args);
      });
      if (bad)
        return bad;
      break;
    }
    case HOST:
      if (int bad = A.host(A.context, static_cast<int32_t>(i), in, out))
        return bad;
      break;
    default:
      v.combine(s.kind == ADD, s.factor, from, to, s.size);
    }
  }
  return 0;
}

/// One side of a solver's linear system: normal + rho sum_j terms[j] + lam.
/// Finite differences are no term: the solver's own passes take them.
struct System {
  const Program *normal;
  const Program *terms; // G_j^H G_j, of the priors that have a transform
  int64_t count;
  double rho, lam;
  int32_t t;              // the buffer for a term's image
  int32_t z;              // with a preconditioner, the buffer for its image of the residual
  const Program *inverse; // the preconditioner, near K^-1, or null
  const Grid *grid;       // the differences G of terms rho G^H G, or null
  const Parts *parts;     // to solve for a few places at a time (parts.h), or null
  // What rounding leaves of the residual, as a share of the tolerance, or zero: a part
  // of an image, whose tolerance follows from the whole, has the rounding of the whole.
  double noise;
};

inline void **buffers_of(const System &K) { return K.normal->buffers; }

/// q = K p but for the last term, the differences and lam: the pass that
/// follows adds them, the term from the buffer `rest` (negative: there is none).
template <class V>
int apply(V &v, const System &K, int32_t p, int32_t q, int64_t n, int32_t &rest) {
  rest = -1;
  void **buffers = K.normal->buffers;
  if (int bad = apply(v, *K.normal, p, q))
    return bad;
  for (int64_t j = 0; j < K.count; ++j) {
    if (int bad = apply(v, K.terms[j], p, K.t))
      return bad;
    if (j + 1 < K.count)
      v.combine(true, K.rho, buffers[K.t], buffers[q], n);
    else
      rest = K.t;
  }
  return 0;
}

/// y += f sum_j terms[j] x
template <class V> int add_terms(V &v, const System &K, int32_t x, int32_t y, double f, int64_t n) {
  void **buffers = K.normal->buffers;
  if (K.grid)
    Differences<V>{v, *K.grid, n}.add(buffers[x], buffers[y], f);
  for (int64_t j = 0; j < K.count; ++j) {
    if (int bad = apply(v, K.terms[j], x, K.t))
      return bad;
    v.combine(true, f, buffers[K.t], buffers[y], n);
  }
  return 0;
}

/// What solves inside others took since somebody asked: a solve that never meets its
/// tolerance gives the right image, only late, so no comparison of images finds it.
struct Solves {
  std::atomic<int64_t> count{0}, steps{0}, most{0}, open{0};

  /// One more, of `did` steps; `ended`: it met its tolerance, or had none.
  int64_t add(int64_t did, bool ended) {
    ++count, steps += did, open += !ended;
    for (int64_t m = most; m < did && !most.compare_exchange_weak(m, did);)
      ;
    return did;
  }
  void take(int64_t *out) {
    out[0] = count.exchange(0), out[1] = steps.exchange(0);
    out[2] = most.exchange(0), out[3] = open.exchange(0);
  }
};
inline Solves linear, smooth; // `cg`; `nmapg` and `downhill`

/// The buffers of conjugate gradients, by number.
enum : int32_t { CG_X = 0, CG_R = 1, CG_P = 2, CG_Q = 3 };
constexpr int APART = 2, READY = 3;

/// K x = b.  On entry x is the start and r is b; `started` says that x is not
/// zero; as APART, also that x is in host memory, page-locked, where a card's
/// passes reach it but an operator does not.  (r may be there without a
/// preconditioner, which would read it: only the passes here touch it.)
/// As READY, r is the residual at x already, and SIZE is set for a `tol`.
/// Stops when the residual falls below `tol` times b, for a positive `tol`, or below `drop`
/// times the residual at the start.  Returns the iterations done, or -1 when a host step failed.
///
/// With a preconditioner M the search directions start from z = M r, and the
/// scalars are <r, z>; the residual that is tested is still r.
template <class V>
int64_t cg(V &v, const System &K, int64_t n, int started, double tol, int64_t iters, int64_t check,
           double drop = 0) {
  void **buffers = K.normal->buffers;
  if (K.parts) {
    const int from = started == APART ? 1 : started; // the parts are never in host memory
    return solve_apart(v, *K.parts, static_cast<cx *>(buffers[CG_X]),
                       static_cast<cx *>(buffers[CG_R]), n, started != 0, started == READY, tol,
                       [&](System few, int64_t m, double limit) {
                         few.rho = K.rho, few.lam = K.lam, few.noise = K.noise;
                         return cg(v, few, m, from, limit, iters, check, drop);
                       });
  }
  void *x = buffers[CG_X], *r = buffers[CG_R], *p = buffers[CG_P], *q = buffers[CG_Q];
  int32_t rest;
  auto other = [&] { return rest < 0 ? nullptr : buffers[rest]; };
  const bool differences = K.grid && K.rho != 0;
  // A product that has the places of the image apart runs in one trip with
  // the update of its direction and the scalar behind it.
  const auto trips = v.trips(*K.normal);
  if (started && started != READY) {
    if (started == APART)
      v.combine(false, 1.0, x, p, n); // p is free until the first direction
    const int32_t from = started == APART ? CG_P : CG_X;
    if (apply(v, K, from, CG_Q, n, rest))
      return -1;
    if (differences) // size = |r|^2;  r -= K x
      Differences<V>{v, *K.grid, n}.residual(buffers[from], r, q, other(), K.rho, K.lam);
    else
      v.residual(x, r, q, other(), K.rho, K.lam, n);
  }
  const bool plain = K.inverse == nullptr;
  void *z = plain ? r : buffers[K.z];
  v.solving(plain);
  if (plain) {
    v.start(r, p, started, n, K.normal->is_real); // p = r;  rs = |r|^2 = size unless started
  } else {
    if (apply(v, *K.inverse, CG_R, K.z))
      return -1;
    if (drop > 0)
      v.norm(r, S4, n);
    v.lead(r, z, p, started, n); // p = z;  rs = <r, z>;  size = |r|^2 unless started
  }
  double first = -1;
  // Only a system that nothing regularizes can be singular.  As READY without a
  // tolerance nobody has written SIZE.
  const bool guarded = K.rho == 0 && K.lam == 0 && (started != READY || tol > 0);
  if (guarded && !started && plain) // else |r|^2 is not known yet; a warm start moves
    v.guarded(K.noise * tol);
  for (int64_t i = 0; i < iters; ++i) {
    // q = K p;  pq = <p, q>: in the operator's own last store where it can.
    Ends *const ends = K.count ? nullptr : K.normal->ends;
    if (ends) {
      const Grid *const grid = differences ? K.grid : nullptr;
      *ends = {p, nullptr, K.lam, n, 0, 0, nullptr, 0, 0, 0, 0, K.rho, grid, 0};
      v.asked(*ends, n);
    }
    if (apply(v, K, CG_P, CG_Q, n, rest))
      return -1;
    const bool done_there = ends && ends->done;
    if (differences && !(done_there && ends->knows)) {
      if (done_there)
        v.asked(*ends, n); // a kernel from before has seen to lam p: the sum again
      const double lam = done_there ? 0.0 : K.lam;
      Differences<V>{v, *K.grid, n}.curvature(p, q, other(), K.rho, lam);
    } else if (!differences && !done_there) {
      v.curvature(p, q, other(), K.rho, K.lam, n);
    }
    if (ends)
      ends->parts = nullptr; // asked for this product alone
    v.reduce(r, q, n, K.normal->is_real); // a = rs / pq;  r -= a q;  rs' = |r|^2
    // After the step, as in BART: a warm start always moves at least once.
    const bool done = (tol > 0 || drop > 0) && (i + 1) % check == 0 &&
                      (drop > 0 ? v.fallen(tol, drop, plain, first) : v.converged(tol));
    const bool last = done || i + 1 == iters;
    if (!plain && !last) {
      if (apply(v, *K.inverse, CG_R, K.z))
        return -1;
      v.inner(r, z, n); // rs' = <r, z>
    }
    // x waits for the pass that reads p anyway.
    v.turn(x, z, p, last, n); // x += a p;  unless last: p = z + (rs' / rs) p
    if (guarded && i == 0)
      v.guarded(K.noise * tol);
    if (done)
      return linear.add(i + 1, true);
  }
  return linear.add(iters, !(tol > 0));
}

/// The largest eigenvalue of the symmetric tridiagonal matrix with `d` on its
/// diagonal and `e` beside it, by bisection on the signs of its pivots.
inline double largest(const std::vector<double> &d, const std::vector<double> &e) {
  double low = d[0], high = d[0];
  for (size_t i = 0; i < d.size(); ++i) {
    const double left = i ? e[i - 1] : 0, right = i < e.size() ? e[i] : 0;
    low = std::max(low, d[i]);
    high = std::max(high, d[i] + std::fabs(left) + std::fabs(right));
  }
  for (int i = 0; i < 100 && high - low > 1e-12 * high; ++i) {
    const double middle = 0.5 * (low + high);
    double pivot = middle - d[0];
    bool above = pivot > 0; // every eigenvalue is below the middle
    for (size_t j = 1; above && j < d.size(); ++j) {
      pivot = middle - d[j] - e[j - 1] * e[j - 1] / pivot;
      above = pivot > 0;
    }
    (above ? high : low) = middle;
  }
  return high;
}

/// The largest eigenvalue, by Lanczos' method: the steps of conjugate
/// gradients from a random right-hand side, whose scalars are the tridiagonal
/// matrix.  12 products come closer to it than 30 of BART's `power`, which
/// looks at the last vector alone (at most 1.4 % below against 3.7 over six
/// encodings).  The buffers are those of `cg`, but x is not used; r is the start.
/// `most`: no eigenvalue is above it.  It is returned, and no further product made, as
/// soon as one is known to be within `CLOSE` of it.  Zero: nothing is known.
/// Negative: a host step failed.
constexpr double CLOSE = 1.05;
template <class V>
double lanczos(V &v, const Program &A, int64_t n, int64_t iters, double most = 0) {
  void **buffers = A.buffers;
  void *r = buffers[CG_R], *p = buffers[CG_P], *q = buffers[CG_Q];
  const auto trips = v.trips(A);
  std::vector<double> d, e;
  double kept = 0, first = 0; // beta / alpha of the step before; |r|^2 at the start
  // The start is a product already: what the operator takes to zero (samples
  // that were not measured) would otherwise stay in the residual, and the
  // scalars of an equation without a solution mean nothing.
  if (apply(v, A, CG_R, CG_Q))
    return -1;
  v.combine(false, 1, q, r, n);
  v.solving(true);
  v.start(r, p, false, n);
  for (int64_t i = 1; i < std::max<int64_t>(iters, 2); ++i) {
    if (apply(v, A, CG_P, CG_Q))
      return -1;
    v.curvature(p, q, nullptr, 0, 0, n);
    v.reduce(r, q, n);
    v.turn(nullptr, r, p, false, n);
    double s[3];
    v.moved(s);
    const double pq = s[0], old = s[1], fresh = s[2];
    if (!(pq > 0 && old > 0)) // nothing is left of the start
      break;
    first = d.empty() ? old : first;
    const double beta = fresh / old, over = pq / old; // 1 / alpha
    d.push_back(over + kept);
    if (most > 0 && CLOSE * largest(d, e) >= most)
      return most;
    e.push_back(std::sqrt(beta) * over);
    kept = beta * over;
    if (fresh < 1e-10 * first) // solved: what follows is rounding
      break;
  }
  if (d.empty())
    return 0;
  e.pop_back();
  return largest(d, e);
}

// --- proximal steps -------------------------------------------------------------

enum ProxKind : int32_t {
  PROX_HOST = 0,  // a function of the host
  PROX_SOFT = 1,  // soft thresholding of joint magnitudes
  PROX_SCALE = 2, // z / (1 + weight step)
  PROX_CLAMP = 3, // the parts of z are at least zero
  PROX_LOW_RANK = 4,
  PROX_WAVELET = 5,     // soft thresholding of a transform, on a shifted grid
  PROX_TANGENT = 6,     // the derivative of PROX_SOFT, at a point
  PROX_ABOVE = 7,       // z is real, and at least `weight`
  PROX_LIST = 8,        // `count` steps one after the other, each on a part of z
  PROX_AVERAGE = 9,     // the mean of `count` steps, each `count` times as long, on one z
  PROX_NORMALIZED = 10, // the step each[0] of z over its norms, times these
  PROX_BALL = 11,       // sizes of at most `weight`, over the joint entries of `layout`
  PROX_BOX = 12,        // both parts of z between `weight` and `high`
  PROX_TENSOR_BOX = 13, // function holds TensorBounds over both components
};


struct Prox {
  int32_t kind, rank;
  double weight; // the threshold is weight times the step
  int64_t size;  // complex entries
  Layout layout;
  // PROX_LOW_RANK: mrlang_*_low_rank, its table of axes (low_rank.h).  PROX_WAVELET:
  // mrlang_*_wavelet, the image's shape, that of the coefficients, their steps there and back
  // (wavelet.h), and the filters and the mode of both.
  void *function;
  int64_t *table;
  int64_t shape[MAX_RANK], whole[MAX_RANK];
  const void *steps, *back;
  int64_t count;
  const float *filters;
  int32_t taps, modes[2];
  const int64_t *shifts; // rank numbers per application, or null
  int64_t shift_count;   // applications there are shifts for
  int64_t coefficients;  // the buffer for those of PROX_WAVELET; for
                         // PROX_LOW_RANK its working memory, for PROX_AVERAGE see
                         // `average`, else -1
  void *point;           // PROX_TANGENT: where the derivative is taken.  With one,
                         // PROX_LOW_RANK and PROX_WAVELET are `prox_back` there.
                         // PROX_NORMALIZED: a double for every norm,
                         // given if `ahead`, else the room for them
  Prox *each;            // PROX_LIST, PROX_AVERAGE: none of them PROX_HOST
  int64_t from;          // in such a list, the first entry of its part
  void *levels;          // PROX_WAVELET: mrlang_cuda_wavelet_levels, or null
  void *derivative;      // PROX_LOW_RANK: mrlang_*_low_rank_derivative, or null
  int64_t ahead;         // PROX_WAVELET at a point: the derivative, not its transpose
  double high;           // PROX_BOX; PROX_TANGENT: what the shrinkage took off, where the
                         // point is what it returned, else 0
};

using Monitor = int (*)(void *context, int64_t iteration, int32_t buffer);
template <class V> int prox(V &v, void **buffers, Prox &g, int32_t z, double step, int64_t turn);

/// Steps work in the same memory, each with a layout of its own: one that does so
/// begins when those before it have ended.
template <class V> struct InTurn {
  V &v;
  int64_t used = 0;
  InTurn(V &v, const Prox &g) : v(v) {
    for (int64_t j = 0; j < g.count; ++j)
      used += g.each[j].coefficients >= 0;
  }
  void next(const Prox &g) {
    if (used > 1 && g.coefficients >= 0)
      v.flush();
  }
};

/// The proximal average (Bauschke et al., SIAM J Optim 2008; 19:766-785; Yu, NIPS 2013):
/// every step from the same z.  The working memory holds the sum so far; from three
/// steps on, the copy of z that the next one is for; then what the steps work in.
template <class V>
int average(V &v, void **buffers, Prox &g, int32_t z, double step, int64_t turn) {
  void *const given = buffers[z], *const work = buffers[g.coefficients];
  cx *const image = static_cast<cx *>(given) + g.from;
  cx *const sum = static_cast<cx *>(work), *const copy = g.count > 2 ? sum + g.size : sum;
  buffers[g.coefficients] = copy + g.size;
  InTurn<V> turns(v, g);
  int bad = 0;
  for (int64_t j = 0; j < g.count && !bad; ++j) {
    cx *const here = j == g.count - 1 ? image : j ? copy : sum;
    if (here != image)
      v.combine(false, 1, image, here, g.size);
    buffers[z] = here;
    turns.next(g.each[j]);
    bad = prox(v, buffers, g.each[j], z, step * double(g.count), turn);
    if (here == copy && here != sum)
      v.combine(true, 1, copy, sum, g.size);
  }
  buffers[z] = given;
  buffers[g.coefficients] = work;
  const real part = real(1) / real(g.count);
  if (!bad)
    v.assign(Sum<2>{{image, sum}, {part, part}}, image, g.size);
  return bad;
}

/// What `g` works in is this buffer.
inline void works_in(Prox &g, int64_t buffer) {
  if (g.coefficients >= 0)
    g.coefficients = buffer;
  for (int64_t j = 0; g.each && j < g.count; ++j)
    works_in(g.each[j], buffer);
}

template <class V>
int prox_back(V &v, void **buffers, Prox &g, void *z, void *point, double step, int64_t turn,
              int slot);

/// `g` with this step length, where it takes each of the `n` entries of an image by itself:
/// true, and what it does to one.
inline bool pointwise(const Prox &g, double step, int64_t n, mrlang_point::Any<real> &one) {
  if (g.size != n || g.from || g.point)
    return false;
  const Layout &l = g.layout;
  const double t = g.weight * step;
  switch (g.kind) {
  case PROX_SOFT:
    one = {t > 0 ? mrlang_point::SOFT : mrlang_point::NONE, real(t), 0};
    return l.kept[0] * l.kept[1] == n && l.joint[0] * l.joint[1] == 1 && !l.pairs && !l.where &&
           (t <= 0 || one.by > 0);
  case PROX_SCALE:
    one = {mrlang_point::SCALE, real(1.0 / (1.0 + t)), 0};
    return true;
  case PROX_CLAMP:
    one = {mrlang_point::CLAMP, 0, 0};
    return true;
  case PROX_ABOVE:
    one = {mrlang_point::ABOVE, real(g.weight), 0};
    return true;
  case PROX_BOX:
    one = {mrlang_point::BOX, real(g.weight), real(g.high)};
    return true;
  default:
    return false;
  }
}

/// The buffer z becomes prox(z).
template <class V> int prox(V &v, void **buffers, Prox &g, int32_t z, double step, int64_t turn) {
  if (g.kind == PROX_LIST) {
    InTurn<V> turns(v, g);
    for (int64_t j = 0; j < g.count; ++j) {
      turns.next(g.each[j]);
      if (int bad = prox(v, buffers, g.each[j], z, step, turn))
        return bad;
    }
    return 0;
  }
  if (g.kind == PROX_AVERAGE)
    return average(v, buffers, g, z, step, turn);
  if (g.kind == PROX_NORMALIZED) {
    void *const whole = buffers[z];
    cx *const own = static_cast<cx *>(whole) + g.from;
    double *const norms = static_cast<double *>(g.point);
    if (g.ahead)
      v.scale(own, norms, g.layout, true);
    else
      v.normalize(own, norms, g.layout);
    buffers[z] = own;
    const int bad = prox(v, buffers, g.each[0], z, step, turn);
    buffers[z] = whole;
    v.scale(own, norms, g.layout, false);
    return bad;
  }
  const double t = g.weight * step;
  const int64_t *shift =
      g.shifts ? g.shifts + (turn < g.shift_count ? turn : g.shift_count - 1) * g.rank : nullptr;
  void *a = static_cast<cx *>(buffers[z]) + g.from;
  if (g.point && g.kind != PROX_TANGENT)
    return prox_back(v, buffers, g, a, g.point, step, turn, -1);
  switch (g.kind) {
  case PROX_SOFT:
    if (t > 0) {
      if (g.rank <= MAX_RANK && g.shape[0] > 0)
        v.shaped(g.rank, g.shape);
      v.shrink(a, t, g.layout);
    }
    return 0;
  case PROX_SCALE:
    v.combine(false, 1.0 / (1.0 + t), a, a, g.size);
    return 0;
  case PROX_CLAMP:
    v.clamp(a, g.size);
    return 0;
  case PROX_ABOVE:
    v.above(a, g.weight, g.size);
    return 0;
  case PROX_BALL:
    v.shrink(a, g.weight, g.layout, true);
    return 0;
  case PROX_TENSOR_BOX:
    v.numbers(Projected<real, 2>{reinterpret_cast<real *>(a),
                                 *static_cast<const TensorBounds *>(g.function)},
              g.size);
    return 0;
  case PROX_BOX:
    v.boxed(a, g.weight, g.high, g.size);
    return 0;
  case PROX_TANGENT:
    if (t > 0) {
      if (g.rank <= MAX_RANK && g.shape[0] > 0)
        v.shaped(g.rank, g.shape);
      v.tangent(a, static_cast<const cx *>(g.point), t, g.high, g.layout, -1);
    }
    return 0;
  case PROX_LOW_RANK:
    if (t > 0) {
      if (shift)
        for (int k = 0; k < g.rank; ++k)
          g.table[6 * k + 3] = shift[k];
      void *room = g.coefficients < 0 ? nullptr : buffers[g.coefficients];
      return v.low_rank(g.function, a, g.rank, g.table, t, room);
    }
    return 0;
  case PROX_WAVELET: {
    if (t <= 0)
      return 0;
    void *const c = buffers[g.coefficients];
    int64_t dense[MAX_RANK], inside[MAX_RANK], none[MAX_RANK] = {};
    for (int64_t k = g.rank - 1, a = 1, b = 1; k >= 0; --k) {
      dense[k] = a;
      inside[k] = b;
      a *= g.shape[k];
      b *= g.whole[k];
    }
    if (!shift)
      shift = none;
    // In one pass a level where the device has that; the threshold is part of it
    // unless coefficients shrink together.
    const bool alone = g.layout.joint[0] * g.layout.joint[1] == 1;
    if (int done = v.levels(g, a, c, shift, alone ? t : 0.0, true, alone); done != 2) {
      if (done || alone)
        return done;
      v.shrink(c, t, g.layout);
      return v.levels(g, a, c, shift, 0.0, false, true);
    }
    v.roll(a, dense, c, inside, g.rank, g.shape, shift, 1);
    if (v.wavelet(g.function, c, g.rank, inside, g.steps, g.count, g.filters, g.taps, g.modes[0]))
      return 1;
    v.shaped(g.rank, g.whole);
    v.shrink(c, t, g.layout);
    if (v.wavelet(g.function, c, g.rank, inside, g.back, g.count, g.filters + 2 * g.taps, g.taps,
                  g.modes[1]))
      return 1;
    v.roll(c, inside, a, dense, g.rank, g.shape, shift, -1);
    return 0;
  }
  }
  return 1;
}

/// z <- the transpose of the derivative of prox(point), applied to z; `point` is kept.
/// For PROX_WAVELET, whose buffer has room for two arrays of coefficients, and
/// PROX_LOW_RANK.  To `slot`, unless negative, the derivative by the threshold of
/// Re <z, prox(point)>.  With `ahead` not the transpose, but the derivative itself.
template <class V>
int prox_back(V &v, void **buffers, Prox &g, void *z, void *point, double step, int64_t turn,
              int slot) {
  const double t = g.weight * step;
  int64_t none[MAX_RANK] = {};
  const int64_t *shift =
      g.shifts ? g.shifts + (turn < g.shift_count ? turn : g.shift_count - 1) * g.rank : none;
  void *const room = g.coefficients < 0 ? nullptr : buffers[g.coefficients];
  if (t <= 0)
    return 0;
  if (g.kind == PROX_LOW_RANK && g.derivative) {
    if (g.shifts)
      for (int k = 0; k < g.rank; ++k)
        g.table[6 * k + 3] = shift[k];
    return v.low_rank_back(g.derivative, point, g.rank, g.table, t, z, room, slot);
  }
  if (g.kind != PROX_WAVELET)
    return 1;
  int64_t dense[MAX_RANK], inside[MAX_RANK], whole = 1;
  for (int64_t k = g.rank - 1, a = 1; k >= 0; --k) {
    dense[k] = a;
    inside[k] = whole;
    a *= g.shape[k];
    whole *= g.whole[k];
  }
  cx *const p = static_cast<cx *>(room), *const q = p + whole;
  // The step is S T W, with the synthesis S.  Its transpose is W^H T S^H, where S^H is an
  // analysis with the second pair of filters, and W^H a synthesis with the first.
  auto analysis = [&](void *image, cx *c, const float *filters, int mode, void *work) {
    if (g.levels) { // what lies between the bands stays as it is
      v.zero(c, whole);
      Prox h = g;
      h.filters = filters;
      h.modes[0] = h.modes[1] = mode;
      if (int done = v.levels(h, image, c, shift, 0.0, true, false, work); done != 2)
        return done;
    }
    v.roll(image, dense, c, inside, g.rank, g.shape, shift, 1);
    return v.wavelet(g.function, c, g.rank, inside, g.steps, g.count, filters, g.taps, mode);
  };
  const float *const second = g.filters + 2 * g.taps;
  // The card's fused levels otherwise keep their intermediate low bands in the
  // image itself (Levels::place, runtime/cuda/levels.cuh).  The point is read-only,
  // but q is unused until its own analysis.  Every intermediate low band is
  // matched in size by a disjoint high band in the coefficients, so q has room
  // for all of them.  The analysis of z needs no such room: z is to be replaced.
  if (analysis(point, p, g.filters, g.modes[0], q) ||
      analysis(z, q, g.ahead ? g.filters : second, g.modes[0] & (g.ahead ? -1 : g.modes[1]),
               nullptr))
    return 1;
  v.tangent(q, static_cast<const cx *>(p), t, 0, g.layout, slot);
  const float *const back = g.ahead ? second : g.filters;
  const int mode = g.ahead ? g.modes[1] : g.modes[0] | g.modes[1];
  if (g.levels) {
    Prox h = g;
    h.filters = back - 2 * g.taps; // those of the way back come second there
    h.modes[1] = mode;
    if (int done = v.levels(h, z, q, shift, 0.0, false, true); done != 2)
      return done;
  }
  if (v.wavelet(g.function, q, g.rank, inside, g.back, g.count, back, g.taps, mode))
    return 1;
  v.roll(q, inside, z, dense, g.rank, g.shape, shift, -1);
  return 0;
}

// --- proximal gradient steps ---------------------------------------------------------

/// The list of FISTA or POGM (common/schedule.h) has these buffers: the image, the rest
/// of its state, b, and what the product makes.
enum : int32_t { FISTA_X = 0, FISTA_Z = 1, FISTA_B = 2, FISTA_G = 3 };

/// A solver that is a list (layers.h), as often as it says
template <class V> int64_t layers(V &v, Layer &f);

// --- solvers taken apart ----------------------------------------------------------

/// All iterations on a few places before the next ones: see parts.h.
template <class V> int64_t each(V &v, Each &f) {
  const Parts &parts = f.parts;
  auto *const system = static_cast<System *>(f.run);
  auto *const list = static_cast<Layer *>(f.run);
  auto *const inner = static_cast<Each *>(f.run);
  v.flush();
  if (f.kind == EACH_LARGEST) {
    f.tol = 0;
    for (int64_t at = 0; at < parts.count; at += parts.size) {
      Cut<V> cut(v, parts, at);
      if (cut.open())
        return -1;
      void **const own = system->normal->buffers;
      v.zero(own[CG_X], cut.few());
      v.combine(false, 1.0, f.b, own[CG_R], cut.few());
      v.clear(0, SLOTS);
      const double found = lanczos(v, *system->normal, cut.few(), f.iters, f.most);
      if (!(found >= 0) || v.failed)
        return -1;
      f.tol = std::max(f.tol, found);
      if (f.most > 0 && found >= f.most) // no part has more
        break;
    }
    return 0;
  }
  std::vector<double> all(f.images, 0.0);
  for (int64_t k = 0; f.tol > 0 && k < f.images; ++k) {
    v.clear(0, SLOTS);
    v.norm(static_cast<cx *>(f.b) + k * f.n, SIZE, f.n);
    v.read(SIZE, 1, &all[k]);
  }
  int64_t most = 0;
  // An image in one piece of memory is read where it is.
  const bool there =
      f.kind == EACH_PARTS && parts.size == 1 && parts.shape[1] * parts.shape[2] == 1;
  for (int64_t at = 0; at < parts.count; at += parts.size) {
    Cut<V> cut(v, parts, at);
    if (cut.open())
      return -1;
    for (int64_t k = 0; k < f.images; ++k) {
      if (there) {
        const int64_t first = k * f.n + at * parts.stride[0];
        inner->b = static_cast<cx *>(f.b) + first;
        inner->x = static_cast<cx *>(f.x) + first;
        inner->tol = cut.limit(f.tol, all[k], static_cast<const cx *>(inner->b));
        const int64_t did = each(v, *inner);
        if (did < 0 || v.failed)
          return -1;
        most = std::max(most, did);
        continue;
      }
      // Another part may have programs, and with them buffers, of its own.
      void **const own = f.kind == EACH_LIST ? list->buffers : nullptr;
      cx *x = static_cast<cx *>(own ? own[0] : inner->x);
      cx *const b = static_cast<cx *>(own ? own[list->given] : inner->b);
      cx *const out = static_cast<cx *>(f.x) + k * f.n;
      if (f.started)
        cut.bring(out, x);
      else
        v.zero(x, cut.few());
      cut.bring(static_cast<const cx *>(f.b) + k * f.n, b);
      const double limit = cut.limit(f.tol, all[k], b);
      v.clear(0, SLOTS);
      int64_t did = 0;
      if (own) {
        list->begin(list->context, 0, 0, 0, limit);
        did = layers(v, *list) ? -1 : list->done;
        x = static_cast<cx *>(own[0]);
      } else {
        inner->tol = limit;
        did = each(v, *inner);
      }
      if (did < 0 || v.failed)
        return -1;
      most = std::max(most, did);
      v.flush();
      cut.back(x, out);
    }
  }
  return most;
}

// --- Gauss-Newton ------------------------------------------------------------------

/// The products with the derivative J of a model at one point: J^H E^H E J and
/// J^H.  `inverse`, or null, is a preconditioner for the first.
struct Point {
  Program normal, adjoint;
  const Program *inverse;
  const Program *damped; // with a prior: the first, plus lam times the ridge
};

/// The model at the unknowns in buffer x, its images to buffer `images`; with
/// `derivative`, points[point] too.
using Evaluate = int (*)(void *context, int32_t point, int32_t x, int32_t derivative);
/// points[point].inverse for a damping of lam.  With a prior: points[point].damped,
/// and in CG_R the vector that `lanczos` starts from.
using Prepare = int (*)(void *context, int32_t point, double lam);
/// Twice what comes with lam at the unknowns in buffer x: 2 g(x) + <x, ridge x>.
using Penalty = int (*)(void *context, int32_t x, double *value);

struct Newton {
  const Program *encoding; // E^H E on the images, or null for none
  Point *points;           // two, or one: see `single`
  Evaluate evaluate;
  Prepare prepare; // or null
  Monitor monitor; // or null
  void *context;
  int64_t n, m, iters, cg_iters, cg_check; // n unknowns, m entries of images
  const double *weights;                   // lam of every step
  double cg_tol, damping, energy;          // |y|^2
  int32_t x, centre;                       // centre: x0 of lam |x - x0|^2, or -1 for zero
  int32_t held;                            // damped: the right-hand side while a step is tried
  // The same buffer without an encoding.  Or -1, undamped: `evaluate` holds no
  // images of its own and leaves J^H (y - F(x)) in `held`, without a prior in CG_R.
  int32_t images, normal_images;
  int32_t data;  // E^H y
  int32_t z;     // see System
  int32_t taken; // on return, how many steps were
  // Damped, with one derivative held for two: a refused step makes that of the
  // point before it once more.
  int32_t single;
  // Or a prior, and no damping: every linear problem is solved by `inner`, a list
  // with the product of points[0].damped, whose turns and steps are said here.  It takes turns[i]
  // iterations in step i, `step` of the longest safe step long, from where the
  // last one ended.  The largest eigenvalue comes from `products` products.
  Layer *inner;
  const int64_t *turns;
  int64_t products;
  double step;
  int64_t relaxed; // the first steps, which go `ratio` of the way
  double ratio;
  // A step that does not lower the cost enough is tried again, shorter, before the next
  // linear problem (common/search.h).  Undamped, `held` is then the right-hand side.
  // With a prior, `penalty` is there too.
  int32_t search;
  Penalty penalty;
  double misfit; // |y - F(x)|^2 by `evaluate`, for a search that has no images
};

/// The shifts of the first `turns` applications are used up.
inline void drawn(Prox &g, int64_t turns) {
  if (g.shifts && g.shift_count > turns)
    g.shifts += turns * g.rank, g.shift_count -= turns;
  for (int64_t j = 0; g.each && j < g.count; ++j)
    drawn(g.each[j], turns);
}

/// The steps with a prior g: BART's moba (src/moba/iter_l1.c), u minimizes
/// 1/2 |J u - r|^2 + lam (g(u) + 1/2 <u, ridge u>) for r = y - F(x) + J x.  With `search`
/// a step goes only as far towards u as lowers the cost of x, by the share that this
/// problem foretells.
template <class V> int64_t gauss_newton_with_prior(V &v, Newton &f) {
  auto at = [&](int32_t k) { return f.points[0].normal.buffers[k]; };
  const Point &here = f.points[0];
  Layer &g = *f.inner;
  double misfit = 0, penalty = 0; // |y - F(x)|^2, and what comes with lam
  // The misfit at the images that wait, and what `adjoint` takes to the gradient.
  auto compare = [&] {
    if (f.images < 0) {
      misfit = f.misfit;
      return 0;
    }
    if (f.search)
      v.clear(S0, 2); // sums over the unknowns
    if (f.encoding && apply(v, *f.encoding, f.images, f.normal_images))
      return 1;
    v.misfit(at(f.images), at(f.normal_images), at(f.data), at(f.normal_images), S0, f.m);
    if (f.search) {
      v.read(S0, 1, &misfit);
      misfit += f.energy;
    }
    return 0;
  };
  if (f.search && f.penalty(f.context, f.x, &penalty))
    return -1;
  bool seen = false; // the search was at x last
  for (int64_t i = 0; i < f.iters; ++i) {
    const double lam = f.weights[i];
    if ((!seen && f.evaluate(f.context, 0, f.x, true)) || f.prepare(f.context, 0, lam))
      return -1;
    // First, while the images wait: no vector has to.
    v.combine(false, 0, at(CG_X), at(CG_X), f.n);
    const double largest = lanczos(v, here.normal, f.n, f.products);
    if (largest < 0 || v.failed)
      return -1;
    if (!seen && compare())
      return -1;
    const int32_t gradient = f.images >= 0 ? int32_t(CG_R) : f.held;
    if (f.images >= 0 && apply(v, here.adjoint, f.normal_images, CG_R))
      return -1;
    if (f.search && f.images >= 0)
      v.combine(false, 1, at(CG_R), at(f.held), f.n);
    if (apply(v, here.normal, f.x, FISTA_B))
      return -1;
    v.combine(true, 1, at(gradient), at(FISTA_B), f.n);
    v.combine(false, 1, at(f.x), at(FISTA_X), f.n);
    v.clear(S0, 2); // sums over the images
    const double step = f.step / (lam + largest);
    g.begin(g.context, f.turns[i], step, step * lam, f.cg_tol * lam);
    if (layers(v, g))
      return -1;
    for (int64_t k = 0; k < g.count; ++k)
      if (g.ops[k].kind == STEP && g.ops[k].when != AHEAD)
        drawn(*g.ops[k].prox, f.turns[i] + 1);
    if (f.search) {
      const bool last = i + 1 == f.iters;
      // Free by now, and no operator of the model works in it.
      constexpr int32_t made = FISTA_X, trial = FISTA_B;
      double there = 0, now = 0, along[2];
      if (f.penalty(f.context, made, &there))
        return -1;
      v.clear(S0, 2);
      v.overlap(at(f.held), at(made), S0, f.n);
      v.overlap(at(f.held), at(f.x), S1, f.n);
      v.read(S0, 2, along);
      mrlang::Backtrack way{misfit + lam * penalty, 0, 1e-6 * f.energy};
      way.slope = 2 * (along[0] - along[1]) - lam * (there - penalty);
      way.length = i < f.relaxed ? f.ratio : 1.0;
      for (bool more = true; more;) {
        const bool whole = way.length == 1;
        const int32_t next = whole ? made : trial;
        now = there;
        if (!whole) {
          v.combine(false, 1, at(f.x), at(trial), f.n);
          v.mix(at(trial), at(made), 1.0 - way.length, way.length, f.n);
          if (f.penalty(f.context, trial, &now))
            return -1;
        }
        if (f.evaluate(f.context, 0, next, !last) || compare())
          return -1;
        const double value = misfit + lam * now;
        seen = way.enough(value);
        if (seen) { // where the next step begins
          v.combine(false, 1, at(next), at(f.x), f.n);
          penalty = now;
          ++f.taken;
          break;
        }
        more = way.shorter(value);
      }
      if (f.monitor && f.monitor(f.context, i, f.x))
        return -1;
      continue;
    }
    if (i < f.relaxed)
      v.mix(at(f.x), at(FISTA_X), 1.0 - f.ratio, f.ratio, f.n);
    else
      v.combine(false, 1, at(FISTA_X), at(f.x), f.n);
    ++f.taken;
    if (f.monitor && f.monitor(f.context, i, f.x))
      return -1;
  }
  return v.failed ? -1 : f.iters;
}

/// min_x |E M(x) - y|^2 + lam |x - x0|^2 in the image domain.  With no damping
/// every step is taken: BART's irgnm (src/iter/italgos.c), whose lam falls from
/// step to step.  With it (Levenberg and Marquardt) a step that would raise
/// the cost is not taken, and the next is shorter.  With `search` a step is shortened
/// first, along the same direction, and undamped ones have to lower their cost too, the
/// one with their own lam.  Returns the steps tried, or -1 when a host step failed.
template <class V> int64_t gauss_newton(V &v, Newton &f) {
  auto at = [&](int32_t k) { return k < 0 ? nullptr : f.points[0].normal.buffers[k]; };
  const bool damped = f.damping > 0, search = f.search;
  double off[2] = {}; // where `look` was last: the misfit, and |x - x0|^2
  // The cost at buffer x, and with `derivative` the right-hand side in CG_R.
  auto look = [&](int32_t point, int32_t x, double lam, bool derivative, double &cost) {
    if (f.evaluate(f.context, point, x, derivative))
      return 1;
    if (f.encoding && apply(v, *f.encoding, f.images, f.normal_images))
      return 1;
    if (f.images >= 0)
      v.misfit(at(f.images), at(f.normal_images), at(f.data), at(f.normal_images), S0, f.m);
    if (derivative && f.images >= 0 && apply(v, f.points[point].adjoint, f.normal_images, CG_R))
      return 1;
    const bool pulled = lam != 0 || (search && !damped);
    if (pulled) // without a derivative CG_R is of no more use
      v.pull(at(x), at(f.centre), at(CG_R), lam, S1, f.n);
    if (damped || search) {
      off[1] = 0;
      v.read(S0, pulled ? 2 : 1, off);
      off[0] = f.images < 0 ? f.misfit : off[0] + f.energy;
      cost = off[0] + lam * off[1];
    }
    return 0;
  };
  int32_t point = 0;
  double cost = 0, mu = 0;
  f.taken = 0;
  if (f.iters < 1)
    return 0;
  if (f.inner)
    return gauss_newton_with_prior(v, f);
  if (look(point, f.x, f.weights[0], true, cost))
    return -1;
  if (damped) { // relative to the size of the operator
    if (apply(v, f.points[point].normal, CG_R, CG_Q))
      return -1;
    v.overlap(at(CG_R), at(CG_Q), S2, f.n);
    v.norm(at(CG_R), S3, f.n);
    double s[2];
    v.read(S2, 2, s);
    mu = s[1] > 0 ? f.damping * s[0] / s[1] : 0;
  }
  for (int64_t i = 0; i < f.iters; ++i) {
    const bool last = i + 1 == f.iters;
    const double lam = f.weights[i] + mu;
    if (damped || search)
      v.combine(false, 1, at(CG_R), at(f.held), f.n);
    if (f.prepare && f.prepare(f.context, point, lam))
      return -1;
    const Point &here = f.points[point];
    const System K = {&here.normal, nullptr, 0, 0.0, lam, -1, f.z, here.inverse};
    v.combine(false, 0, at(CG_X), at(CG_X), f.n);
    if (cg(v, K, f.n, false, f.cg_tol, f.cg_iters, f.cg_check) < 0 || v.failed)
      return -1;
    // The misfit is a difference of large numbers: allow for rounding.
    mrlang::Backtrack way{cost, 0, 1e-6 * f.energy};
    if (search) { // the derivative of |r|^2 is twice that of its half
      v.overlap(at(f.held), at(CG_X), S2, f.n);
      v.read(S2, 1, &way.slope);
      way.slope *= 2;
    }
    if (!damped && search) {
      way.before = off[0] + f.weights[i] * off[1];
      way.length = i < f.relaxed ? f.ratio : 1.0;
      double gone = 0, other = 0;
      for (bool more = true; more;) {
        v.combine(true, way.length - gone, at(CG_X), at(f.x), f.n);
        gone = way.length;
        if (look(point, f.x, f.weights[last ? i : i + 1], !last, other))
          return -1;
        const double value = off[0] + f.weights[i] * off[1];
        if (way.enough(value)) {
          ++f.taken;
          break;
        }
        more = way.shorter(value);
        if (!more) { // back to where it was
          v.combine(true, -gone, at(CG_X), at(f.x), f.n);
          if (!last && look(point, f.x, f.weights[i + 1], true, other))
            return -1;
        }
      }
    } else if (!damped) {
      v.combine(true, i < f.relaxed ? f.ratio : 1.0, at(CG_X), at(f.x), f.n);
      ++f.taken;
      if (!last && look(point, f.x, f.weights[i + 1], true, cost))
        return -1;
    } else {
      const int32_t trial = CG_P; // free between two solves
      double other = 0;
      const int32_t next = f.single ? point : 1 - point;
      bool taken = false;
      do {
        v.gap(at(f.x), at(CG_X), nullptr, way.length, at(trial), f.n);
        if (look(next, trial, f.weights[i], !last, other))
          return -1;
        taken = way.enough(other);
      } while (!taken && search && way.shorter(other));
      if (taken) {
        v.combine(false, 1, at(trial), at(f.x), f.n);
        point = next, cost = other;
        mu *= way.length == 1 ? 0.2 : 1.0;
        ++f.taken;
      } else {
        if (f.single && !last && f.evaluate(f.context, point, f.x, true))
          return -1;
        v.combine(false, 1, at(f.held), at(CG_R), f.n);
        mu *= 10;
      }
    }
    if (f.monitor && f.monitor(f.context, i, f.x))
      return -1;
  }
  return f.iters;
}

} // namespace mrlang_solvers

#endif
