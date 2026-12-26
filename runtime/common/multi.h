// A number with its derivatives along K directions, over a plain float or
// double, a vector of floats, or over another Multi, whose derivatives are then
// second ones.
//
// Ported from BlochSim's src/blochsim/_layout_numbers.hpp (Multi).

#ifndef MRLANG_COMMON_MULTI_H
#define MRLANG_COMMON_MULTI_H

#include <type_traits>

#include "numbers.h"

namespace mrlang {

/// The type of its constants.
template <class N> struct Innermost {
  using type = N;
};
#ifndef __CUDACC__
template <> struct Innermost<Lanes> {
  using type = float;
};
/// Whether a type is a decision that lanes take each on their own.
// What comparing two Lanes gives is named apart from Ints: where long is 32
// bits wide (Windows) the compiler makes it a vector of long.
template <class W>
struct PerLane : std::integral_constant<bool, std::is_same<W, Ints>::value ||
                                                  std::is_same<W, decltype(Lanes{} < Lanes{})>::value> {};
template <class W> using IfPerLane = std::enable_if_t<PerLane<W>::value, int>;
#endif

template <int K, class S> struct Multi {
  using F = typename Innermost<S>::type;
  S v, d[K];

  static MRLANG_HD Multi fixed(S v) {
    Multi out;
    out.v = v;
    for (int k = 0; k < K; ++k)
      out.d[k] = S{};
    return out;
  }
  /// f of this number: its value and its slope there.
  MRLANG_HD Multi through(S value, S slope) const {
    Multi out;
    out.v = value;
    for (int k = 0; k < K; ++k)
      out.d[k] = slope * d[k];
    return out;
  }

  friend MRLANG_HD Multi operator+(const Multi &a, const Multi &b) {
    Multi out;
    out.v = a.v + b.v;
    for (int k = 0; k < K; ++k)
      out.d[k] = a.d[k] + b.d[k];
    return out;
  }
  friend MRLANG_HD Multi operator-(const Multi &a, const Multi &b) {
    Multi out;
    out.v = a.v - b.v;
    for (int k = 0; k < K; ++k)
      out.d[k] = a.d[k] - b.d[k];
    return out;
  }
  friend MRLANG_HD Multi operator*(const Multi &a, const Multi &b) {
    Multi out;
    out.v = a.v * b.v;
    for (int k = 0; k < K; ++k)
      out.d[k] = a.d[k] * b.v + a.v * b.d[k];
    return out;
  }
  friend MRLANG_HD Multi operator/(const Multi &a, const Multi &b) {
    Multi out;
    const S by = F(1) / b.v;
    out.v = a.v * by;
    for (int k = 0; k < K; ++k)
      out.d[k] = (a.d[k] - out.v * b.d[k]) * by;
    return out;
  }
  friend MRLANG_HD Multi operator-(const Multi &a) { return a * F(-1); }
  friend MRLANG_HD Multi operator+(Multi a, F b) {
    a.v = a.v + b;
    return a;
  }
  friend MRLANG_HD Multi operator+(F a, const Multi &b) { return b + a; }
  friend MRLANG_HD Multi operator-(const Multi &a, F b) { return a + (-b); }
  friend MRLANG_HD Multi operator-(F a, const Multi &b) { return b * F(-1) + a; }
  friend MRLANG_HD Multi operator*(Multi a, F b) {
    a.v = a.v * b;
    for (int k = 0; k < K; ++k)
      a.d[k] = a.d[k] * b;
    return a;
  }
  friend MRLANG_HD Multi operator*(F a, const Multi &b) { return b * a; }
  friend MRLANG_HD Multi operator/(F a, const Multi &b) {
    const S by = F(1) / b.v;
    return b.through(a * by, by * by * -a);
  }
};
template <int K, class S> struct Innermost<Multi<K, S>> {
  using type = typename Innermost<S>::type;
};

template <class N> struct Innermost<Complex<N>> {
  using type = typename Innermost<N>::type;
};

template <class F> MRLANG_HD F primal(const F &x) { return x; }
template <int K, class S> MRLANG_HD auto primal(const Multi<K, S> &x) { return primal(x.v); }

// Decisions, one for a scalar and one per lane for a vector.
MRLANG_HD bool all_(bool x) { return x; }
MRLANG_HD bool mixed_(bool) { return false; }
template <class F> MRLANG_HD F where_(bool which, const F &a, const F &b) { return which ? a : b; }

// Functions, in the library's accuracy; on vectors for arguments up to zero in
// exact_exp, as exp_.
#define MRLANG_PLAIN(NAME, HOW)                                                                    \
  MRLANG_HD float NAME(float x) { return HOW(x); }                                                 \
  MRLANG_HD double NAME(double x) { return HOW(x); }
MRLANG_PLAIN(exact_exp, exp)
MRLANG_PLAIN(exact_sqrt, sqrt)
MRLANG_PLAIN(exact_sin, sin)
MRLANG_PLAIN(exact_cos, cos)
MRLANG_PLAIN(exact_acos, acos)
#undef MRLANG_PLAIN

#ifndef __CUDACC__
MRLANG_HD bool all_(const Ints &x) {
  int32_t v[LANES], every = -1;
  std::memcpy(v, &x, sizeof v);
  for (int w = 0; w < LANES; ++w)
    every &= v[w];
  return every != 0;
}
MRLANG_HD bool mixed_(const Ints &x) { return !all_(~x); } // given that not all are
MRLANG_HD Lanes where_(const Ints &which, const Lanes &a, const Lanes &b) { return which ? a : b; }
template <class W, int K, class S, IfPerLane<W> = 0>
MRLANG_HD Multi<K, S> where_(const W &which, const Multi<K, S> &a, const Multi<K, S> &b) {
  Multi<K, S> out;
  out.v = where_(which, a.v, b.v);
  for (int k = 0; k < K; ++k)
    out.d[k] = where_(which, a.d[k], b.d[k]);
  return out;
}
template <class W, class N, IfPerLane<W> = 0>
MRLANG_HD Complex<N> where_(const W &which, const Complex<N> &a, const Complex<N> &b) {
  return {where_(which, a.re, b.re), where_(which, a.im, b.im)};
}
MRLANG_HD Lanes exact_exp(const Lanes &x) { return exp_(x); }
MRLANG_HD Lanes exact_sqrt(const Lanes &x) {
  float v[LANES];
  std::memcpy(v, &x, sizeof v);
  for (int w = 0; w < LANES; ++w)
    v[w] = __builtin_sqrtf(v[w]);
  Lanes out;
  std::memcpy(&out, v, sizeof out);
  return out;
}
MRLANG_HD Lanes exact_sin(const Lanes &x) {
  Lanes s, c;
  sincos_(x, s, c);
  return s;
}
MRLANG_HD Lanes exact_cos(const Lanes &x) {
  Lanes s, c;
  sincos_(x, s, c);
  return c;
}
#endif
template <int K, class S> MRLANG_HD Multi<K, S> exact_exp(const Multi<K, S> &x) {
  const S e = exact_exp(x.v);
  return x.through(e, e);
}
template <int K, class S> MRLANG_HD Multi<K, S> exact_sqrt(const Multi<K, S> &x) {
  using F = typename Innermost<S>::type;
  const S root = exact_sqrt(x.v);
  return x.through(root, F(0.5) / root);
}
template <int K, class S> MRLANG_HD Multi<K, S> exact_sin(const Multi<K, S> &x) {
  return x.through(exact_sin(x.v), exact_cos(x.v));
}
template <int K, class S> MRLANG_HD Multi<K, S> exact_cos(const Multi<K, S> &x) {
  return x.through(exact_cos(x.v), -exact_sin(x.v));
}
template <int K, class S> MRLANG_HD Multi<K, S> exact_acos(const Multi<K, S> &x) {
  using F = typename Innermost<S>::type;
  return x.through(exact_acos(x.v), F(-1) / exact_sqrt(F(1) - x.v * x.v));
}

/// One lane of a number, in double precision.
template <class N> struct Lane {
  using type = double;
  static constexpr int COUNT = 1;
  static MRLANG_HD double get(const N &x, int) { return x; }
  static MRLANG_HD void set(N &x, int, double v) { x = N(v); }
};
#ifndef __CUDACC__
template <> struct Lane<Lanes> {
  using type = double;
  static constexpr int COUNT = LANES;
  static double get(const Lanes &x, int w) { return x[w]; }
  static void set(Lanes &x, int w, double v) { x[w] = float(v); }
};
#endif
template <int K, class S> struct Lane<Multi<K, S>> {
  using type = Multi<K, typename Lane<S>::type>;
  static constexpr int COUNT = Lane<S>::COUNT;
  static MRLANG_HD type get(const Multi<K, S> &x, int w) {
    type out;
    out.v = Lane<S>::get(x.v, w);
    for (int k = 0; k < K; ++k)
      out.d[k] = Lane<S>::get(x.d[k], w);
    return out;
  }
  static MRLANG_HD void set(Multi<K, S> &x, int w, const type &v) {
    Lane<S>::set(x.v, w, v.v);
    for (int k = 0; k < K; ++k)
      Lane<S>::set(x.d[k], w, v.d[k]);
  }
};

// A complex number of them with a plain one.
template <class N>
MRLANG_HD Complex<N> operator*(const Complex<N> &a, typename Innermost<N>::type b) {
  return {a.re * b, a.im * b};
}
template <class N>
MRLANG_HD Complex<N> operator+(const Complex<N> &a, typename Innermost<N>::type b) {
  return {a.re + b, a.im};
}

} // namespace mrlang

#endif
