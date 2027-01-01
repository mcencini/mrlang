// Proximal steps that need one entry alone: what a pass over an image, or the last store of
// a product, can do with an entry just before it is written.
//
// One body for the solvers (runtime/layers.h) and the generated kernels of a card
// (runtime/cuda/lines/lines.cuh).  The arithmetic is that of the passes they stand for:
// `Cpu::shrink` and the step of its name on a card, `Clamp`, `Above` and `Boxed` in passes.h.

#ifndef MRLANG_COMMON_POINTWISE_H
#define MRLANG_COMMON_POINTWISE_H

#include <cstdint>
#include <cstdlib>
#ifndef __CUDACC__
#include <cmath>
#endif

#ifdef __CUDACC__
#define MRLANG_POINT __host__ __device__ __forceinline__
#else
#define MRLANG_POINT inline __attribute__((always_inline))
#endif

namespace mrlang_point {

/// Only the new composed stores and optimized momentum need an explicit
/// request until their timing on a physical card is known.
inline bool trial_on_card() {
  const char *value = std::getenv("MRLANG_STEP_INSIDE");
  return value && value[0] == '1' && value[1] == '\0';
}

enum Kind : int32_t {
  NONE = 0,
  SOFT = 1,  // the size less `by`, which is above zero
  SCALE = 2, // times `by`
  CLAMP = 3, // both parts at least zero
  ABOVE = 4, // real, and at least `by`
  BOX = 5,   // both parts between `by` and `high`
};

MRLANG_POINT float root(float a) {
#ifdef __CUDACC__
  return sqrtf(a);
#else
  return std::sqrt(a);
#endif
}
MRLANG_POINT double root(double a) {
#ifdef __CUDACC__
  return sqrt(a);
#else
  return std::sqrt(a);
#endif
}

template <int32_t K, class C, class R> MRLANG_POINT C step(C a, R by, R high) {
  if constexpr (K == SOFT) {
    const R size = root(a.x * a.x + a.y * a.y), left = 1 - by / (size > by ? size : by);
    return {left * a.x, left * a.y};
  } else if constexpr (K == SCALE) {
    return {by * a.x, by * a.y};
  } else if constexpr (K == CLAMP) {
    return {a.x < 0 ? R(0) : a.x, a.y < 0 ? R(0) : a.y};
  } else if constexpr (K == ABOVE) {
    return {a.x < by ? by : a.x, R(0)};
  } else if constexpr (K == BOX) {
    const R x = a.x < by ? by : a.x, y = a.y < by ? by : a.y;
    return {x > high ? high : x, y > high ? high : y};
  } else {
    return a;
  }
}

/// One of them, known to the compiler ...
template <int32_t K, class R> struct Known {
  R by, high;
  template <class C> MRLANG_POINT C operator()(C a) const { return step<K>(a, by, high); }
};

/// ... or not, for a card, where a branch that all threads take costs little.
template <class R> struct Any {
  int32_t kind;
  R by, high;
  template <class C> MRLANG_POINT C operator()(C a) const {
    switch (kind) {
    case SOFT:
      return step<SOFT>(a, by, high);
    case SCALE:
      return step<SCALE>(a, by, high);
    case CLAMP:
      return step<CLAMP>(a, by, high);
    case ABOVE:
      return step<ABOVE>(a, by, high);
    case BOX:
      return step<BOX>(a, by, high);
    default:
      return a;
    }
  }
};

/// f(the step as its own type).
template <class R, class F> auto known(const Any<R> &a, F f) {
  switch (a.kind) {
  case SOFT:
    return f(Known<SOFT, R>{a.by, a.high});
  case SCALE:
    return f(Known<SCALE, R>{a.by, a.high});
  case CLAMP:
    return f(Known<CLAMP, R>{a.by, a.high});
  case ABOVE:
    return f(Known<ABOVE, R>{a.by, a.high});
  case BOX:
    return f(Known<BOX, R>{a.by, a.high});
  default:
    return f(Known<NONE, R>{a.by, a.high});
  }
}

} // namespace mrlang_point

#undef MRLANG_POINT
#endif
