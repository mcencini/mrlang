// Iterative solvers in C++, on operators given as programs.
//
// A program is what mrlang's planner decided to run for one application of an
// operator: a list of steps from buffer to buffer.  A compiled kernel is
// called directly; its arguments are all pointers and 64-bit integers, so one
// generic call serves every kernel.  What has no such form (a library
// transform, a PyTorch function, an operator run in slabs) is a callback to
// the host, which knows the buffers by the same numbers.
//
// The caller owns every buffer.  The loops are written once, here, on the few
// vector passes that solvers.cpp (CPU) and solvers.cu (CUDA) provide.
//
// Algorithms: conjgrad of BART's src/iter/italgos.c.  Its vector operations
// are merged into three passes per iteration, and its scalars stay on the
// device unless a stopping test reads them.

#ifndef MRLANG_SOLVERS_H
#define MRLANG_SOLVERS_H

#include <cstddef>
#include <cstdint>
#include <utility>

namespace mrlang_solvers {

enum Kind : int32_t { KERNEL = 0, HOST = 1, SCALE = 2, ADD = 3 };

/// Buffers a step names: the operator's own input and output, or a number.
enum : int32_t { INPUT = -1, OUTPUT = -2 };

/// One step.  Mirrors _native.Step in Python.
struct Step {
  void *fn;       // KERNEL: the function
  int64_t *args;  // KERNEL: its arguments; the buffers' slots are filled in
  double factor;  // SCALE: out = factor in;  ADD: out += factor in
  int64_t size;   // SCALE, ADD: complex entries
  int32_t kind, count, output_slot, in, out, padding;
};

using Host = int (*)(void *context, int32_t step, int32_t in, int32_t out);

struct Program {
  Step *steps;
  void **buffers;
  Host host;
  void *context;
  int64_t count;
};

constexpr int MAX_ARGS = 160;

template <std::size_t> using Word = int64_t;

template <std::size_t... I> void call(void *fn, const int64_t *a, std::index_sequence<I...>) {
  reinterpret_cast<void (*)(Word<I>...)>(fn)(a[I]...);
}

template <std::size_t N> void callN(void *fn, const int64_t *a) {
  call(fn, a, std::make_index_sequence<N>{});
}

using Caller = void (*)(void *, const int64_t *);

template <std::size_t... N> Caller caller(int count, std::index_sequence<N...>) {
  static const Caller table[] = {callN<N>...};
  return table[count];
}

/// y = A x, between two numbered buffers.  Non-zero: a host step failed.
template <class V> int apply(V &v, const Program &A, int32_t x, int32_t y) {
  auto named = [&](int32_t b) { return b == INPUT ? x : b == OUTPUT ? y : b; };
  for (int64_t i = 0; i < A.count; ++i) {
    Step &s = A.steps[i];
    const int32_t in = named(s.in), out = named(s.out);
    switch (s.kind) {
    case KERNEL: {
      // A memref starts with two pointers to its data.
      s.args[0] = s.args[1] = reinterpret_cast<int64_t>(A.buffers[in]);
      int64_t *o = s.args + s.output_slot;
      o[0] = o[1] = reinterpret_cast<int64_t>(A.buffers[out]);
      caller(s.count, std::make_index_sequence<MAX_ARGS + 1>{})(s.fn, s.args);
      break;
    }
    case HOST:
      if (int bad = A.host(A.context, static_cast<int32_t>(i), in, out))
        return bad;
      break;
    default:
      v.combine(s.kind == ADD, s.factor, A.buffers[in], A.buffers[out], s.size);
    }
  }
  return 0;
}

/// The buffers of conjugate gradients, by number, in A.buffers.
enum : int32_t { CG_X = 0, CG_R = 1, CG_P = 2, CG_Q = 3 };

/// (A + lam) x = b.  On entry x is the start and r is b; `started` says that x
/// is not zero.  `stop` is the squared norm of the residual to reach, or
/// negative.  Returns the iterations done, or -1 when a host step failed.
template <class V>
int64_t cg(V &v, const Program &A, int64_t n, bool started, double lam, double stop,
           int64_t iters, int64_t check) {
  void *x = A.buffers[CG_X], *r = A.buffers[CG_R];
  void *p = A.buffers[CG_P], *q = A.buffers[CG_Q];
  if (started) {
    if (apply(v, A, CG_X, CG_Q))
      return -1;
    v.residual(x, r, q, lam, n); // r -= q + lam x
  }
  v.start(r, p, n);              // p = r;  rs = |r|^2
  for (int64_t i = 0; i < iters; ++i) {
    if (apply(v, A, CG_P, CG_Q))
      return -1;
    v.curvature(p, q, lam, n);   // q += lam p;  pq = <p, q>
    v.reduce(r, q, n);           // a = rs / pq;  r -= a q;  rs' = |r|^2
    // After the step, as in BART: a warm start always moves at least once.
    const bool done = stop >= 0 && (i + 1) % check == 0 && v.residual_norm2() <= stop;
    const bool last = done || i + 1 == iters;
    // x waits for the pass that reads p anyway.
    v.turn(x, r, p, last, n);    // x += a p;  unless last: p = r + (rs' / rs) p
    if (done)
      return i + 1;
  }
  return iters;
}

} // namespace mrlang_solvers

#endif
