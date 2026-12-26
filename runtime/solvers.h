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
// Algorithms: conjgrad and fista of BART's src/iter/italgos.c, and admm of
// src/iter/admm.c.  Vector operations that follow one another are
// merged into one pass over the arrays, and scalars stay on the device unless
// a stopping test reads them.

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
#include "common/search.h"
#include "parts.h"

namespace mrlang_solvers {

enum Kind : int32_t { KERNEL = 0, HOST = 1, SCALE = 2, ADD = 3, LINES = 4 };

/// Buffers a step names: the operator's own input and output, or a number.
enum : int32_t { INPUT = -1, OUTPUT = -2 };

/// The weight that starts at argument `at`, of `rank` axes, the second being
/// the places, and `bytes` an entry; its strides, counted in `unit` bytes, say
/// how it lies.  Without the last axis of a pair, which is contiguous.
struct Gather {
  int64_t at, rank, bytes, unit;
  int64_t dims; // of the argument: rank, and one more for a pair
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
  int32_t how; // KERNEL: SPENDS, KEEPS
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
enum How : int32_t { SPENDS = 1, KEEPS = 2 };

constexpr int64_t PLACES = -1;

using Host = int (*)(void *context, int32_t step, int32_t in, int32_t out);

/// What the kernel that applies a normal operator may do in its last store,
/// to spare the pass behind it (runtime/cuda/lines/lines.cuh, the same
/// struct): q = K p + lam p and the parts of <p, q>.  With `b` instead
/// p = of_p p + of_answer K p + of_b b, and q nowhere.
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
};

struct Program {
  Step *steps;
  void **buffers;
  Host host;
  void *context;
  int64_t count;
  Ends *ends; // null where its last kernel cannot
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
      if (s.kind == LINES) {
        const auto &lines = *static_cast<const mrlang_lines_call::Lines *>(s.fn);
        Ends *const ends = A.ends && A.ends->parts ? A.ends : nullptr;
        if (int bad = mrlang_lines_call::run(lines, s.args, s.count, v.queue(), ends))
          return bad;
        break;
      }
      if (int bad = s.gather ? v.spread(s, from, to) : launch(s, s.args))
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
    v.start(r, p, started, n); // p = r;  rs = |r|^2;  size = rs unless started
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
    v.reduce(r, q, n);       // a = rs / pq;  r -= a q;  rs' = |r|^2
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
/// Negative: a host step failed.
template <class V> double lanczos(V &v, const Program &A, int64_t n, int64_t iters) {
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
};

constexpr int MAX_RANK = 8;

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
  double high;           // PROX_BOX
};

using HostProx = int (*)(void *context, int32_t prior, int32_t buffer, double step);
using Monitor = int (*)(void *context, int64_t iteration, int32_t buffer);
/// Makes the preconditioner anew for another rho.
using Tune = int (*)(void *context, double rho, double lam);

struct Hooks {
  HostProx prox;
  Monitor monitor;
  void *context;
  Tune tune;
};

template <class V>
int prox(V &v, void **buffers, Prox &g, int32_t index, int32_t z, double step, int64_t turn,
         const Hooks &hooks);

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
int average(V &v, void **buffers, Prox &g, int32_t index, int32_t z, double step, int64_t turn,
            const Hooks &hooks) {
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
    bad = prox(v, buffers, g.each[j], index, z, step * double(g.count), turn, hooks);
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

/// The buffer z becomes prox(z).
template <class V>
int prox(V &v, void **buffers, Prox &g, int32_t index, int32_t z, double step, int64_t turn,
         const Hooks &hooks) {
  if (g.kind == PROX_LIST) {
    InTurn<V> turns(v, g);
    for (int64_t j = 0; j < g.count; ++j) {
      turns.next(g.each[j]);
      if (int bad = prox(v, buffers, g.each[j], index, z, step, turn, hooks))
        return bad;
    }
    return 0;
  }
  if (g.kind == PROX_AVERAGE)
    return average(v, buffers, g, index, z, step, turn, hooks);
  if (g.kind == PROX_NORMALIZED) {
    void *const whole = buffers[z];
    cx *const own = static_cast<cx *>(whole) + g.from;
    double *const norms = static_cast<double *>(g.point);
    if (g.ahead)
      v.scale(own, norms, g.layout, true);
    else
      v.normalize(own, norms, g.layout);
    buffers[z] = own;
    const int bad = prox(v, buffers, g.each[0], index, z, step, turn, hooks);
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
  case PROX_HOST:
    v.flush();
    return hooks.prox(hooks.context, index, z, step);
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
  case PROX_BOX:
    v.boxed(a, g.weight, g.high, g.size);
    return 0;
  case PROX_TANGENT:
    if (t > 0)
      v.tangent(a, g.point, t, 0, g.layout, -1);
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
  auto analysis = [&](void *image, cx *c, const float *filters, int mode) {
    if (g.levels) { // what lies between the bands stays as it is
      v.zero(c, whole);
      Prox h = g;
      h.filters = filters;
      h.modes[0] = h.modes[1] = mode;
      if (int done = v.levels(h, image, c, shift, 0.0, true, false); done != 2)
        return done;
    }
    v.roll(image, dense, c, inside, g.rank, g.shape, shift, 1);
    return v.wavelet(g.function, c, g.rank, inside, g.steps, g.count, filters, g.taps, mode);
  };
  const float *const second = g.filters + 2 * g.taps;
  if (analysis(point, p, g.filters, g.modes[0]) ||
      analysis(z, q, g.ahead ? g.filters : second, g.modes[0] & (g.ahead ? -1 : g.modes[1])))
    return 1;
  v.tangent(q, p, t, 0, g.layout, slot);
  const float *const back = g.ahead ? second : g.filters;
  const int mode = g.ahead ? g.modes[1] : g.modes[0] | g.modes[1];
  if (g.levels && (g.ahead || g.modes[0] == (g.modes[0] & g.modes[1]))) { // no mirror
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

// --- FISTA ------------------------------------------------------------------------

enum : int32_t { FISTA_X = 0, FISTA_Z = 1, FISTA_G = 2, FISTA_B = 3 };

struct Fista {
  const Program *normal;
  Prox *prior;
  Hooks hooks;
  int64_t n, iters, check;
  const double *steps;   // of every iteration
  const double *shrinks; // the prox's, which continuation makes smaller
  double p, q, r;        // FISTA's momentum: t <- (p + sqrt(q + r t^2)) / 2
  double tol;
  int32_t started; // x is not zero: it gets the first prox
  int32_t result;  // on return, the buffer that holds the image
  int32_t optimized; // see `pogm`; p, q and r are not used then
  // The momentum starts again where the image moves by less than in the step before,
  // after so many steps at the least; 0: never.  W. Su, S. Boyd, E. J. Candes, J. Mach.
  // Learn. Res. 17 (2016), section 5 ("speed restart").
  int32_t restart;
};

/// The momentum of the proximal optimized gradient method: D. Kim, J. A. Fessler,
/// "Adaptive restart of the optimized gradient method for convex optimization", J.
/// Optim. Theory Appl. 178 (2018), algorithm 3.  Its t grows without end, and on a
/// problem that is better conditioned than the worst the image then swings around
/// the solution.  The paper starts again where that shows; a limit that grows slowly
/// takes as many steps or fewer (docs/design/solvers.md), and as it does not look at the
/// image, places and frames solved apart take the steps of the whole.
///
/// The method goes `OVER` = 1 times t / t_next further along the gradient than FISTA,
/// which is 0 here, and grows without bound from a step of 1 over the largest eigenvalue
/// on, where FISTA forgives 4/3: in the limit of large t the bound is 1 + (1 - OVER) /
/// (3 + OVER).  As the eigenvalue is an estimate from below, a little less: 1.096.
struct Leaps {
  static constexpr double OVER = 0.65;
  double t = 1, gamma = 0; // of the step before
  double of_new = 0, of_old = 0, of_x = 0;

  /// For step `i` of size `step`: t, and what w - w_before, w - x and the prox's
  /// argument before weigh in the prox's new argument.
  void next(int64_t i, double step) {
    const double longer = (1 + std::sqrt(1 + 4 * t * t)) / 2;
    of_new = (t - 1) / longer;
    of_x = OVER * t / longer;
    of_old = i ? of_new * step / gamma : 0;
    gamma = step * (1 + of_new + of_x); // so that a solution stays where it is
    t = std::min(longer, std::max(10.0, 10.0 + double(i - 19) / 8));
  }
};

/// FISTA's problem, a product and a prox a step, and FISTA's memory, in fewer steps.
/// The two arrays the method keeps beside the image, the gradient step w and the
/// prox's argument, are only read as one sum whose weights are known a step ahead: u.
template <class V> int64_t pogm(V &v, Fista &f) {
  void **buffers = f.normal->buffers;
  constexpr int32_t x = FISTA_X, u = FISTA_Z;
  void *b = buffers[FISTA_B];
  f.result = x;
  if (f.iters <= 0)
    return 0;
  if (f.started && prox(v, buffers, *f.prior, 0, x, f.shrinks[0], 0, f.hooks))
    return -1;
  v.combine(false, 0.0, buffers[x], buffers[u], f.n);
  if (f.tol > 0)
    v.norm(b, S1, f.n);
  v.together(f.prior->kind != PROX_HOST && f.prior->kind != PROX_LOW_RANK);
  const bool shares =
      f.prior->coefficients >= 0 && buffers[f.prior->coefficients] == buffers[FISTA_G];
  Leaps now;
  now.next(0, f.steps[0]);
  for (int64_t i = 0; i < f.iters; ++i) {
    Leaps then = now;
    then.next(i + 1, f.steps[i + 1 < f.iters ? i + 1 : i]);
    const Leap leap{static_cast<cx *>(buffers[x]),
                    static_cast<cx *>(buffers[u]),
                    nullptr,
                    static_cast<cx *>(b),
                    real(f.steps[i]),
                    real(1 + now.of_new + now.of_x),
                    real(-now.of_x - now.of_old),
                    real(-then.of_new),
                    real(then.of_old)};
    const bool still = i == 0 && !f.started; // N 0 = 0
    const bool look = f.tol > 0 && i % f.check == 0 && !still;
    if (look || still || !v.through(*f.normal, x, leap, &Leap::g, f.n)) {
      if (shares)
        v.flush();
      if (still)
        v.combine(false, 0.0, buffers[x], buffers[FISTA_G], f.n);
      else if (apply(v, *f.normal, x, FISTA_G))
        return -1;
      if (look) {
        v.distance(buffers[FISTA_G], b, S0, f.n);
        double s[2];
        v.read(S0, 2, s);
        if (s[0] < f.tol * f.tol * s[1]) {
          v.together(false);
          return v.failed ? -1 : i;
        }
      }
      Leap whole = leap;
      whole.g = static_cast<const cx *>(buffers[FISTA_G]);
      v.leap(whole, f.n);
      if (shares)
        v.flush();
    }
    // The weight is the next iteration's, as in `fista`.
    const double shrink = f.shrinks[i + 1 < f.iters ? i + 1 : i] * now.gamma / f.steps[i];
    if (prox(v, buffers, *f.prior, 0, x, shrink, i + 1, f.hooks))
      return -1;
    if (f.hooks.monitor) {
      v.flush();
      if (f.hooks.monitor(f.hooks.context, i, x))
        return -1;
    }
    now = then;
  }
  v.together(false);
  return v.failed ? -1 : f.iters;
}

/// BART's loop is prox, momentum, gradient, and one more prox at the end.
/// This is the same sequence, cut before the gradient: the first prox acts on
/// the start, and the first momentum has the weight zero.
template <class V> int64_t fista(V &v, Fista &f) {
  if (f.optimized)
    return pogm(v, f);
  void **buffers = f.normal->buffers;
  // The gradient's memory is free from the step on, for the prox.
  void *b = buffers[FISTA_B];
  int32_t x = FISTA_X, z = FISTA_Z;
  auto longer = [&](double t) { return (f.p + std::sqrt(f.q + f.r * t * t)) / 2.0; };
  f.result = x;
  if (f.iters <= 0)
    return 0;
  if (f.started && prox(v, buffers, *f.prior, 0, x, f.shrinks[0], 0, f.hooks))
    return -1;
  if (f.started)
    v.combine(false, 1.0, buffers[x], buffers[z], f.n);
  if (f.tol > 0)
    v.norm(b, S1, f.n);
  double t = longer(1.0);
  // Between the products there is nothing but passes, unless the prior is the
  // host's: a backend may run them together, and the products with them.
  v.together(f.prior->kind != PROX_HOST && f.prior->kind != PROX_LOW_RANK);
  // The wavelet's coefficients may take the gradient's memory, where a place of
  // theirs is not that of the image.
  const bool shares =
      f.prior->coefficients >= 0 && buffers[f.prior->coefficients] == buffers[FISTA_G];
  double speed = 0;
  int64_t since = 0;
  for (int64_t i = 0; i < f.iters; ++i) {
    const bool still = i == 0 && !f.started; // N 0 = 0
    const bool look = f.tol > 0 && i % f.check == 0 && !still;
    // z -= step (N z - b), where N z need not be an array.
    const bool through = !look && !still &&
                         v.through(*f.normal, z,
                                   Descend{static_cast<cx *>(buffers[z]), nullptr,
                                           static_cast<cx *>(b), real(f.steps[i])},
                                   &Descend::g, f.n);
    if (!through && !still) {
      if (shares)
        v.flush();
      if (apply(v, *f.normal, z, FISTA_G))
        return -1;
    }
    if (look) {
      v.distance(buffers[FISTA_G], b, S0, f.n);
      double s[2];
      v.read(S0, 2, s);
      if (s[0] < f.tol * f.tol * s[1]) {
        f.result = z;
        if (prox(v, buffers, *f.prior, 0, z, f.shrinks[i], i + 1, f.hooks))
          return -1;
        v.together(false);
        return v.failed ? -1 : i;
      }
    }
    if (!through) {
      if (still)
        v.combine(false, f.steps[0], b, buffers[z], f.n);
      else
        v.descend(buffers[z], buffers[FISTA_G], b, f.steps[i], f.n);
      if (shares)
        v.flush();
    }
    // The prox that follows belongs to the next iteration, if there is one.
    const double shrink = f.shrinks[i + 1 < f.iters ? i + 1 : i];
    if (prox(v, buffers, *f.prior, 0, z, shrink, i + 1, f.hooks))
      return -1;
    if (f.hooks.monitor) {
      v.flush();
      if (f.hooks.monitor(f.hooks.context, i, z))
        return -1;
    }
    if (f.restart > 0 && i + 1 < f.iters) {
      double moved;
      v.distance(buffers[z], buffers[x], S0, f.n);
      v.read(S0, 1, &moved);
      if (++since > f.restart && moved < speed) {
        t = 1.0;
        since = 0;
      }
      speed = moved;
    }
    const double next = longer(t), m = (t - 1.0) / next;
    t = next;
    // z <- z + m (z - x);  x <- z, with two arrays in play.
    if (i + 1 < f.iters)
      v.mix(buffers[x], buffers[z], -m, 1.0 + m, f.n);
    std::swap(x, z);
  }
  v.together(false);
  f.result = x;
  return v.failed ? -1 : f.iters;
}

// --- ADMM -------------------------------------------------------------------------

/// One prior g(G x): its transform (null for the identity), its proximal step,
/// and the buffers of the split z and of the scaled dual u.
///
/// BART holds both.  Where the proximal step takes few operations an entry,
/// one array does: w = z + u, what the step was applied to, from which z =
/// prox(w) and u = w - z are formed where they are read.  Every step of ADMM
/// is then of_g g + of_z z + of_w w, and u is -1 here.  With a transform that
/// is for finite differences alone (`grid`), and neither G x nor G^H z has an
/// array.  Total generalized variation is such a split of two parts, each with
/// its step, and a field that belongs to the unknowns: see differences.h.
struct Split {
  const Program *forward, *adjoint; // null with a grid too
  Prox *prox;
  int64_t size;
  int32_t z, u, v; // z: or w;  v: room for G x, or -1
  int32_t behind;  // z holds z - u, which the next right-hand side needs
  const Grid *grid;
  int32_t kept, field; // with a grid: room for the factors of Shorter or
  int64_t each;        // Leaning, and how far apart those of the directions are
  Prox *second;        // null without a field, in buffer `field`
  int32_t half;        // one array, in half precision: see halves.h
  int32_t pairs;       // an entry is two real numbers, each shrunk by itself (one array only)
};

/// out = of_g g + of_z z + of_w w, for z = prox(w)
template <class V, class W, class O>
void blend(V &v, const Prox &g, double t, const Blend<W, O> &b, bool pairs = false) {
  if (g.kind == PROX_CLAMP)
    v.run(Blended<true, W, O>{b, 0}, g.size, {}, {}, false);
  else if (g.kind == PROX_SCALE || t <= 0)
    v.run(Blended<false, W, O>{b, real(g.kind == PROX_SCALE ? 1 / (1 + t) : 1)}, g.size, {}, {},
          false);
  else if (g.kind == PROX_TANGENT)
    v.leaning(b.w, static_cast<cx *>(g.point), t, g.layout,
              Leaned<W, O>{b, static_cast<cx *>(g.point)});
  else {
    if (g.rank <= MAX_RANK && g.shape[0] > 0)
      v.shaped(g.rank, g.shape); // for the very next one, which takes it
    if (pairs)
      v.shrunk_pairs(b.w, t, g.layout, Shrunk<W, O>{b});
    else
      v.shrunk(b.w, t, g.layout, Shrunk<W, O>{b});
  }
}

struct Admm {
  System system; // its rho and lam are set here
  Split *splits;
  Hooks hooks;
  int64_t count, n, iters;
  const double *rhos; // one per iteration, or one
  int64_t rho_count;
  double alpha, cg_tol, cg_drop; // see `cg`
  int64_t cg_iters;
  double abstol, reltol, mu, tau_max;
  int32_t b, t;          // buffers: the right-hand side; room for one image
  int32_t hz, hu, fresh; // sums of G^H z, of G^H u, and room for one more
  int32_t started, residuals, dynamic_rho, dynamic_tau, relative_norm, hogwild;
  int32_t image_only; // nobody reads z and u afterwards
  int32_t apart;      // x is in host memory: see `cg`.  No prior has a transform
  int32_t padding;
  // On return:
  double rho;
  int64_t cg_done;
};

template <class V> int64_t admm(V &v, Admm &f) {
  void **buffers = f.system.normal->buffers;
  void *x = buffers[CG_X], *r = buffers[CG_R];
  void *b = buffers[f.b];
  // Not kept: a prior that is called back may move it.
  auto image = [&] { return buffers[f.t]; };
  double rho = f.rhos[0], tau = 2.0, tuned = -1.0;
  int64_t identities = 0, splits = 0;
  bool started = f.started;
  // The last step of a linear solve, those of the splits and the first one of
  // the next solve are passes, which a backend may run together.
  v.together(true);
  // But where a split works in memory of the linear solve, one waits for the
  // other: its entries lie at other places there.
  bool shares = false;
  for (int64_t j = 0; j < f.count; ++j)
    shares |= f.splits[j].forward || f.splits[j].grid || f.splits[j].prox->coefficients >= 0;
  auto settle = [&](bool shared) {
    if (shared)
      v.flush();
  };
  f.cg_done = 0;

  // act(w), the one array of a split
  double unit = 0; // of those in half precision; zero as long as they are
  auto held_in = [&](Split &s, auto act) {
    if constexpr (sizeof(real) == 4)
      if (s.half) {
        const double u = unit > 0 ? unit : 1;
        return act(Halved{static_cast<Half *>(buffers[s.z]), float(u), float(1 / u)});
      }
    act(Whole{static_cast<cx *>(buffers[s.z])});
  };
  // Once there is an image.  Its root mean square is 8 of them: up to 8000 times
  // that and down to 1e-5 of it, entries have all their digits.
  auto measure = [&] {
    if (unit > 0)
      return;
    double most = 0, size = 0;
    bool any = false;
    for (int64_t j = 0; j < f.count; ++j)
      if (f.splits[j].half) {
        any = true;
        most = std::max(most, f.splits[j].prox->weight / rho);
      }
    if (!any)
      return;
    v.norm(x, S0, f.n);
    v.read(S0, 1, &size);
    unit = std::max(std::sqrt(size / double(f.n)) / 8, most / 4096);
    unit = unit > 1e-30 && unit < 1e30 ? unit : 1;
  };
  // The steps of a split with one array: out = of_g g + of_z z + of_w w.
  auto single = [&](Split &s, void *g, double of_g, double of_z, double of_w, void *out) {
    held_in(s, [&](auto w) {
      blend(v, *s.prox, s.prox->weight / rho,
            Blend<decltype(w), Whole>{w,
                                      static_cast<cx *>(g),
                                      {static_cast<cx *>(out)},
                                      real(of_g),
                                      real(of_z),
                                      real(of_w)},
            s.pairs != 0);
    });
  };
  // w = of_g g + of_z z + of_w w, all of it
  auto within = [&](Split &s, void *g, double of_g, double of_z, double of_w) {
    held_in(s, [&](auto w) {
      using W = decltype(w);
      const real a = real(of_g), b = real(of_z), c = real(of_w);
      blend(v, *s.prox, s.prox->weight / rho, Blend<W, W>{w, static_cast<cx *>(g), w, a, b, c},
            s.pairs != 0);
      if (!s.second)
        return;
      w = w + s.grid->rank * f.n; // the part for E v
      blend(v, *s.second, s.second->weight / rho, Blend<W, W>{w, nullptr, w, 0, b, c});
    });
  };
  const Split *known = nullptr; // whose factors are there already
  // act(z1, z2) from the factors of w as it is: z2 is that of `second`, if any
  auto shrinkage = [&](Split &s, auto act) {
    void *room = buffers[s.kept];
    const int64_t shared = s.each ? 0 : f.n;
    const bool there = known == &s;
    known = &s;
    auto leaning = [&](const Prox &g, auto w, cx *c) {
      auto *p = static_cast<cx *>(g.point);
      if (!there)
        v.leaning(w, p, g.weight / rho, g.layout, Keep<cx>{c, shared});
      return Leaning<decltype(w)>{w, c, f.n, s.each, p};
    };
    auto shorter = [&](const Prox &g, auto w, real *c) {
      const double t = g.weight / rho;
      if (!there && t > 0)
        v.shrunk(w, t, g.layout, Keep<real>{c, shared});
      else if (!there)
        v.zero(c, (f.n + 1) / 2 * (s.each ? s.grid->rank : 1));
      return Shorter<decltype(w)>{w, c, f.n, s.each};
    };
    held_in(s, [&](auto w) {
      if (s.pairs) { // total variation alone: no point and no field
        auto *c = static_cast<cx *>(room);
        const double t = s.prox->weight / rho;
        if (!there && t > 0)
          v.shrunk_pairs(w, t, s.prox->layout, Keep<cx>{c, shared});
        else if (!there)
          v.zero(c, f.n * (s.each ? s.grid->rank : 1));
        const ShorterPairs<decltype(w)> z{w, c, f.n, s.each};
        return act(z, z);
      }
      auto both = [&](auto make, auto *c, int64_t apart) {
        const auto z = make(*s.prox, w, c);
        act(z, s.second ? make(*s.second, w + s.grid->rank * f.n, c + apart) : z);
      };
      if (s.prox->kind == PROX_TANGENT && s.prox->weight > 0)
        both(leaning, static_cast<cx *>(room), f.n);
      else
        both(shorter, static_cast<real *>(room), (f.n + 1) / 2 * 2);
    });
  };
  auto field = [&](Split &s) { return s.second ? buffers[s.field] : nullptr; };
  // out = base + factor G^H (z - u)
  auto diverge = [&](Split &s, void *base, double factor, void *out) {
    if (s.grid)
      shrinkage(s, [&](auto z, auto) {
        Differences<V>{v, *s.grid, f.n}.diverge(z, base, field(s), factor, out);
      });
    else
      single(s, base, 1.0, 2 * factor, -factor, out);
  };
  // w += a (G x - z)
  auto advance = [&](Split &s, double a) {
    if (s.grid)
      shrinkage(s, [&](auto z1, auto z2) {
        const Differences<V> d{v, *s.grid, f.n};
        if (s.second)
          d.advance(x, z1, z2, field(s), z1.w, a);
        else
          d.advance(x, z1, z1.w, a);
      });
    else
      within(s, x, a, -a, 1.0);
    known = nullptr;
  };
  // The fields, for x as it is: before a linear solve and, `back`, after it.
  // In memory of that solve, as the factors are.
  auto fields = [&](bool back) {
    for (int64_t j = 0; j < f.count; ++j) {
      Split &s = f.splits[j];
      if (s.second)
        shrinkage(s, [&](auto z1, auto z2) {
          Differences<V>{v, *s.grid, f.n}.settle(z1, z2, x, field(s), buffers[CG_Q], back);
        });
    }
  };

  for (int64_t j = 0; j < f.count; ++j) {
    Split &s = f.splits[j];
    identities += s.forward == nullptr && s.grid == nullptr;
    splits += s.size;
    s.behind = false;
    if (s.u < 0) { // w = G x
      if (f.started)
        measure();
      if (!f.started || s.grid)
        v.zero(buffers[s.z], s.half ? (s.size + 1) / 2 : s.size);
      else
        held_in(s, [&](auto w) {
          v.run(Store<decltype(w)>{static_cast<cx *>(x), w}, s.size, {}, {}, false);
        });
      if (s.second)
        v.zero(buffers[s.field], s.grid->rank * f.n);
      if (f.started && s.grid)
        advance(s, 1.0);
      continue;
    }
    void *z = buffers[s.z], *u = buffers[s.u];
    if (f.started) { // do_warmstart: v = G x;  z = prox(v);  u = v - z
      if (s.forward) {
        if (apply(v, *s.forward, CG_X, s.u))
          return -1;
      } else {
        v.combine(false, 1.0, x, u, f.n);
      }
      v.combine(false, 1.0, u, z, s.size);
      if (prox(v, buffers, *s.prox, int32_t(j), s.z, 1.0 / rho, 0, f.hooks))
        return -1;
      v.combine(true, -1.0, z, u, s.size);
    } else {
      v.combine(false, 0.0, u, u, s.size);
      v.combine(false, 0.0, z, z, s.size);
    }
  }
  // sum_j G_j^H of the splits or of the duals, into the buffer `to`.
  auto gather = [&](bool dual, int32_t to) {
    for (int64_t j = 0; j < f.count; ++j) {
      Split &s = f.splits[j];
      const int32_t from = dual ? s.u : s.z, at = j ? f.t : to;
      if (!s.forward) {
        v.combine(j > 0, 1.0, buffers[from], buffers[to], f.n);
        continue;
      }
      if (apply(v, *s.adjoint, from, at))
        return 1;
      if (j)
        v.combine(true, 1.0, image(), buffers[to], f.n);
    }
    return 0;
  };
  // The scaled duals carry 1 / rho, which is still the old one here.
  auto rescale = [&](double factor) {
    known = nullptr;
    for (int64_t j = 0; j < f.count; ++j) {
      Split &s = f.splits[j];
      if (s.u < 0) {
        within(s, nullptr, 0, 1 - factor, factor);
        continue;
      }
      void *z = buffers[s.z], *u = buffers[s.u];
      if (s.behind)
        v.combine(true, 1.0, u, z, s.size);
      s.behind = false;
      v.combine(false, factor, u, u, s.size);
    }
    if (f.residuals)
      v.combine(false, factor, buffers[f.hu], buffers[f.hu], f.n);
  };
  if (f.residuals && (gather(false, f.hz) || gather(true, f.hu)))
    return -1;

  // A linear solve ends with its residual, r = b + rho S - (N + rho K) x, where
  // S is the sum of G_j^H (z_j - u_j) and K that of G_j^H G_j.  The next one
  // starts from the same x: its residual is this one with another S and rho,
  // without another product with N.  `held` is the rho in r once S is out of
  // it, zero when r is not kept.  Rounding adds up, so it is formed anew
  // every REFRESH solves.
  constexpr int64_t REFRESH = 10;
  double held = 0;
  auto part = [&](double factor) { // r += factor S, before z and u move on
    if (f.residuals) {
      v.gap(r, buffers[f.hz], buffers[f.hu], factor, r, f.n);
      return 0;
    }
    for (int64_t j = 0; j < f.count; ++j) {
      Split &s = f.splits[j];
      if (s.u < 0) {
        diverge(s, r, factor, r);
        continue;
      }
      if (!s.forward) {
        v.gap(r, buffers[s.z], buffers[s.u], factor, r, f.n);
        continue;
      }
      if (apply(v, *s.adjoint, s.z, f.t)) // z holds the difference
        return 1;
      v.gap(r, image(), nullptr, factor, r, f.n);
    }
    return 0;
  };
  auto shift = [&](double factor) { // r += factor K x
    if (identities)
      v.combine(true, factor * double(identities), x, r, f.n);
    return add_terms(v, f.system, CG_X, CG_R, factor, f.n);
  };

  int64_t i = 0;
  for (; i < f.iters; ++i) {
    const double wanted = f.rho_count > 1 ? f.rhos[i < f.rho_count ? i : f.rho_count - 1] : rho;
    if (wanted != rho) {
      rescale(rho / wanted);
      rho = wanted;
    }

    if (held != 0 && held != rho && shift(held - rho))
      return -1;
    fields(false);
    // r = b + rho sum_j G_j^H (z_j - u_j), or that added to what is kept: at once,
    // or, for a stopping test, which needs its size, in q first
    const bool sized = held != 0 && f.cg_tol > 0;
    void *from = held != 0 && !sized ? r : b, *rhs = sized ? buffers[CG_Q] : r;
    if (f.residuals) {
      v.gap(from, buffers[f.hz], buffers[f.hu], rho, rhs, f.n);
    } else {
      void *base = from;
      for (int64_t j = 0; j < f.count; ++j) {
        Split &s = f.splits[j];
        if (s.u < 0) {
          diverge(s, base, rho, rhs);
        } else if (s.forward) {
          if (!s.behind)
            v.combine(true, -1.0, buffers[s.u], buffers[s.z], s.size);
          s.behind = true;
          if (apply(v, *s.adjoint, s.z, f.t))
            return -1;
          v.gap(base, image(), nullptr, rho, rhs, f.n);
        } else {
          v.gap(base, buffers[s.z], buffers[s.u], rho, rhs, f.n);
        }
        base = rhs;
      }
    }
    if (sized)
      v.join(rhs, b, r, f.n); // size = |rhs|^2;  r += rhs - b
    f.system.rho = rho;
    f.system.lam = rho * double(identities);
    if (f.system.inverse && rho != tuned) {
      v.flush();
      if (f.hooks.tune(f.hooks.context, rho, f.system.lam))
        return -1;
      tuned = rho;
    }
    const int start = held != 0 ? READY : started && f.apart ? APART : started;
    known = nullptr; // its memory is the linear solve's again
    settle(shares);
    const int64_t did = cg(v, f.system, f.n, start, f.cg_tol, f.cg_iters, 1, f.cg_drop);
    settle(shares);
    if (did < 0 || v.failed)
      return -1;
    f.cg_done += did;
    started = true;
    measure();
    if (f.image_only && i + 1 == f.iters && !f.residuals) {
      // The priors would only change z and u, and one may be a large network.
      v.flush();
      if (f.hooks.monitor && f.hooks.monitor(f.hooks.context, i, CG_X))
        return -1;
      ++i;
      break;
    }

    held = 0;
    if (f.cg_iters > 0 && (i + 1) % REFRESH != 0 && i + 1 < f.iters) {
      if (part(-rho))
        return -1;
      held = rho;
    }

    fields(true);

    if (f.residuals)
      v.clear(S0, 3);
    const double a = f.alpha;
    for (int64_t j = 0; j < f.count; ++j) {
      Split &s = f.splits[j];
      if (s.u < 0) { // u + the relaxed G x
        advance(s, a);
        continue;
      }
      known = nullptr;
      void *z = buffers[s.z], *u = buffers[s.u], *gx = x;
      const double t = s.prox->weight / rho;
      const bool soft = s.prox->kind == PROX_SOFT && t > 0;
      // u <- the relaxed G x + u, whose prox is the new z;  u <- u - z.
      // The relaxation adds (1 - a) times the old z, which is z + u where z
      // holds the difference.
      double of_u = 1.0, of_z = 1.0 - a;
      if (s.behind)
        of_u += of_z;
      if (s.forward) {
        const bool apart = s.v >= 0 && (f.residuals || soft);
        if (!apart) { // G x goes where z is: use that first
          if (of_z != 0)
            v.mix(u, z, of_u, of_z, s.size);
          of_u = 1.0;
          of_z = 0.0;
        }
        const int32_t to = apart ? s.v : s.z;
        if (apply(v, *s.forward, CG_X, to))
          return -1;
        gx = buffers[to];
      }
      s.behind = false;
      if (soft) {
        // Everything in one pass, with the next iteration's z - u.
        s.behind = s.forward && !f.residuals;
        if (s.prox->rank <= MAX_RANK && s.prox->shape[0] > 0)
          v.shaped(s.prox->rank, s.prox->shape);
        v.shrink(Relaxed{(cx *)u, (cx *)z, (cx *)gx, real(of_u), real(of_z), real(a)}, s.behind, t,
                 s.prox->layout);
      } else {
        const bool room = s.prox->coefficients >= 0;
        v.absorb(u, z, gx, of_u, of_z, a, s.size); // u = of_u u + of_z z + a gx;  z = u
        settle(room);
        if (prox(v, buffers, *s.prox, int32_t(j), s.z, 1.0 / rho, i + 1, f.hooks))
          return -1;
        settle(room);
        v.combine(true, -1.0, z, u, s.size);
      }
      if (f.residuals)
        v.measure(gx, z, s.size); // += |gx - z|^2, |gx|^2, |z|^2
    }
    if (f.hooks.monitor) {
      v.flush();
      if (f.hooks.monitor(f.hooks.context, i, CG_X))
        return -1;
    }

    double factor = 1.0;
    if (f.residuals) {
      if (gather(false, f.fresh))
        return -1;
      v.replace(buffers[f.fresh], buffers[f.hz], S3, f.n); // |new - old|^2;  old = new
      if (gather(true, f.hu))
        return -1;
      v.norm(buffers[f.hu], S4, f.n);
      double m[5]; // one read for all of them
      v.read(S0, 5, m);
      const double primal = std::sqrt(m[0]), scale = std::sqrt(m[1] > m[2] ? m[1] : m[2]);
      const double dual = rho * std::sqrt(m[3]), dual_scale = rho * std::sqrt(m[4]);
      if (primal < f.abstol * std::sqrt(2.0 * splits) + f.reltol * scale &&
          dual < f.abstol * std::sqrt(2.0 * f.n) + f.reltol * dual_scale) {
        ++i;
        break;
      }
      if (f.dynamic_rho) {
        if (f.dynamic_tau) {
          double w = dual > 0 ? std::sqrt(primal / dual) : INFINITY;
          w = w > 0 ? (w > 1 / w ? w : 1 / w) : INFINITY;
          tau = w < f.tau_max ? w : f.tau_max;
        }
        double one = primal, two = dual;
        if (f.relative_norm) {
          one = scale > 0 ? one / scale : 0;
          two = dual_scale > 0 ? two / dual_scale : 0;
        }
        factor = one > f.mu * two ? tau : two > f.mu * one ? 1.0 / tau : 1.0;
      }
    }
    if (f.hogwild && ((i + 2) & (i + 1)) == 0) // after 1, 3, 7, ... iterations
      factor = 2.0;
    if (factor != 1.0 && i + 1 < f.iters) {
      rescale(1.0 / factor);
      rho *= factor;
    }
  }
  if (!f.image_only) // the duals are asked for
    for (int64_t j = 0; j < f.count; ++j)
      if (f.splits[j].u < 0)
        within(f.splits[j], nullptr, 0, -1, 1);
  f.rho = rho;
  return i;
}

// --- solvers taken apart ----------------------------------------------------------

/// All iterations on a few places before the next ones: see parts.h.
template <class V> int64_t each(V &v, Each &f) {
  const Parts &parts = f.parts;
  auto *const system = static_cast<System *>(f.run);
  auto *const fast = static_cast<Fista *>(f.run);
  auto *const split = static_cast<Admm *>(f.run);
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
      const double found = lanczos(v, *system->normal, cut.few(), f.iters);
      if (!(found >= 0) || v.failed)
        return -1;
      f.tol = std::max(f.tol, found);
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
      void **const own = f.kind == EACH_CG      ? system->normal->buffers
                         : f.kind == EACH_FISTA ? fast->normal->buffers
                         : f.kind == EACH_ADMM  ? split->system.normal->buffers
                                                : nullptr;
      cx *x = static_cast<cx *>(own ? own[0] : inner->x);
      cx *const b = static_cast<cx *>(f.kind == EACH_CG      ? own[CG_R]
                                      : f.kind == EACH_FISTA ? own[FISTA_B]
                                      : f.kind == EACH_ADMM  ? own[split->b]
                                                             : inner->b);
      cx *const out = static_cast<cx *>(f.x) + k * f.n;
      if (f.started)
        cut.bring(out, x);
      else
        v.zero(x, cut.few());
      cut.bring(static_cast<const cx *>(f.b) + k * f.n, b);
      const double limit = cut.limit(f.tol, all[k], b);
      v.clear(0, SLOTS);
      int64_t did = 0;
      switch (f.kind) {
      case EACH_CG:
        did = cg(v, *system, cut.few(), f.started, limit, f.iters, f.check);
        break;
      case EACH_FISTA:
        fast->tol = limit;
        did = fista(v, *fast);
        x = static_cast<cx *>(own[fast->result]);
        break;
      case EACH_ADMM:
        did = admm(v, *split);
        break;
      default:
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
  // Or a prior, and no damping: every linear problem is solved by `inner`, whose
  // normal operator, turns and steps are filled in here.  It takes turns[i]
  // iterations in step i, `step` of the longest safe step long, from where the
  // last one ended.  The largest eigenvalue comes from `products` products.
  Fista *inner;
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
  Fista &g = *f.inner;
  std::vector<double> steps, shrinks;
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
    steps.assign(f.turns[i], step), shrinks.assign(f.turns[i], step * lam);
    g.normal = here.damped, g.iters = f.turns[i], g.tol = f.cg_tol * lam;
    g.steps = steps.data(), g.shrinks = shrinks.data();
    if (fista(v, g) < 0)
      return -1;
    drawn(*g.prior, g.iters + 1);
    if (f.search) {
      const bool last = i + 1 == f.iters;
      // Free by now, and no operator of the model works in it.
      const int32_t trial = g.result == FISTA_B ? int32_t(FISTA_X) : int32_t(FISTA_B);
      double there = 0, now = 0, along[2];
      if (f.penalty(f.context, g.result, &there))
        return -1;
      v.clear(S0, 2);
      v.overlap(at(f.held), at(g.result), S0, f.n);
      v.overlap(at(f.held), at(f.x), S1, f.n);
      v.read(S0, 2, along);
      mrlang::Backtrack way{misfit + lam * penalty, 0, 1e-6 * f.energy};
      way.slope = 2 * (along[0] - along[1]) - lam * (there - penalty);
      way.length = i < f.relaxed ? f.ratio : 1.0;
      for (bool more = true; more;) {
        const bool whole = way.length == 1;
        const int32_t next = whole ? g.result : trial;
        now = there;
        if (!whole) {
          v.combine(false, 1, at(f.x), at(trial), f.n);
          v.mix(at(trial), at(g.result), 1.0 - way.length, way.length, f.n);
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
      v.mix(at(f.x), at(g.result), 1.0 - f.ratio, f.ratio, f.n);
    else
      v.combine(false, 1, at(g.result), at(f.x), f.n);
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
