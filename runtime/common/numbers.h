// The numbers simulations are written in: a float on a card, a vector with
// one voxel per lane on a CPU, and Dual of either, a value with its derivative
// along one direction.  Code written once over them is the simulation, its
// adjoint, or the derivative of either.
//
// Dual is ported from BlochSim's src/blochsim/_layout_numbers.hpp.  exp and
// sincos on vectors are the polynomials (Cephes) that LowerEPG.cpp emits.

#ifndef MRLANG_COMMON_NUMBERS_H
#define MRLANG_COMMON_NUMBERS_H

#include <cmath>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define MRLANG_HD __host__ __device__ __forceinline__
#else
#define MRLANG_HD inline __attribute__((always_inline))
#endif

namespace mrlang {

#ifndef __CUDACC__
#if defined(__AVX512F__)
constexpr int LANES = 16;
#elif defined(__AVX__)
constexpr int LANES = 8;
#else
constexpr int LANES = 4;
#endif
using Lanes = float __attribute__((vector_size(4 * LANES)));
/// 32-bit integers, of the type a comparison of `Lanes` has: Clang makes it of
/// `long` on Windows, elsewhere it is of `int`.
using Ints = decltype(Lanes{} < Lanes{});
static_assert(sizeof(Lanes{}[0]) == 4 && sizeof(Ints) == sizeof(Lanes));

/// The sum of the lanes, by halves: a sum lane after lane waits for each one.
MRLANG_HD float sum_(const Lanes &x) {
  float v[LANES];
  std::memcpy(v, &x, sizeof v);
  if constexpr (LANES > 4) {
    using Four = float __attribute__((vector_size(16)));
    Four four[LANES / 4];
    std::memcpy(four, v, sizeof v);
    for (int half = LANES / 8; half > 0; half /= 2)
      for (int i = 0; i < half; ++i)
        four[i] += four[i + half];
    std::memcpy(v, four, sizeof *four);
  }
  return (v[0] + v[2]) + (v[1] + v[3]);
}

MRLANG_HD Lanes exp_(Lanes x) { // for x <= 0
  const Lanes low = x - x - 87.0f;
  x = x < low ? low : x;
  const Ints n = __builtin_convertvector(x * 1.44269504088896341f - 0.5f, Ints);
  const Lanes nf = __builtin_convertvector(n, Lanes);
  const Lanes r = x - nf * 0.693359375f + nf * 2.12194440e-4f;
  Lanes y = 1.9875691500e-4f * r + 1.3981999507e-3f;
  y = y * r + 8.3334519073e-3f;
  y = y * r + 4.1665795894e-2f;
  y = y * r + 1.6666665459e-1f;
  y = y * r + 5.0000001201e-1f;
  const Ints bits = (n + 127) << 23;
  Lanes scale;
  std::memcpy(&scale, &bits, sizeof scale);
  return scale * (y * r * r + r) + scale;
}

MRLANG_HD void sincos_(Lanes x, Lanes &s, Lanes &c) {
  const Lanes half = x - x + 0.5f;
  const Ints q =
      __builtin_convertvector(x * 0.636619772367581343f + (x < 0.0f ? -half : half), Ints);
  const Lanes qf = __builtin_convertvector(q, Lanes);
  const Lanes r = x - qf * 1.5703125f - qf * 4.83826794896619e-4f;
  const Lanes z = r * r;
  const Lanes sr = ((-1.9515295891e-4f * z + 8.3321608736e-3f) * z - 1.6666654611e-1f) * z * r + r;
  const Lanes cr =
      ((2.443315711809948e-5f * z - 1.388731625493765e-3f) * z + 4.166664568298827e-2f) * z * z -
      0.5f * z + 1.0f;
  const Ints odd = (q & 1) != 0;
  const Lanes sine = odd ? cr : sr, cosine = odd ? sr : cr;
  s = (q & 2) != 0 ? -sine : sine;
  c = ((q + 1) & 2) != 0 ? -cosine : cosine;
}
#else
__device__ __forceinline__ float exp_(float x) { return __expf(x); }
__device__ __forceinline__ void sincos_(float x, float &s, float &c) { sincosf(x, &s, &c); }
#endif

template <class F> struct Dual {
  F v, d;
};

template <class F> MRLANG_HD Dual<F> operator+(Dual<F> a, Dual<F> b) {
  return {a.v + b.v, a.d + b.d};
}
template <class F> MRLANG_HD Dual<F> operator-(Dual<F> a, Dual<F> b) {
  return {a.v - b.v, a.d - b.d};
}
template <class F> MRLANG_HD Dual<F> operator-(Dual<F> a) { return {-a.v, -a.d}; }
template <class F> MRLANG_HD Dual<F> operator*(Dual<F> a, Dual<F> b) {
  return {a.v * b.v, a.d * b.v + a.v * b.d};
}
template <class F> MRLANG_HD Dual<F> operator/(Dual<F> a, Dual<F> b) {
  const F q = a.v / b.v;
  return {q, (a.d - q * b.d) / b.v};
}
// With plain numbers, which are the same for every voxel.
template <class F> MRLANG_HD Dual<F> operator+(Dual<F> a, float b) { return {a.v + b, a.d}; }
template <class F> MRLANG_HD Dual<F> operator-(Dual<F> a, float b) { return {a.v - b, a.d}; }
template <class F> MRLANG_HD Dual<F> operator-(float a, Dual<F> b) { return {a - b.v, -b.d}; }
template <class F> MRLANG_HD Dual<F> operator*(Dual<F> a, float b) { return {a.v * b, a.d * b}; }
template <class F> MRLANG_HD Dual<F> operator*(float a, Dual<F> b) { return {a * b.v, a * b.d}; }
template <class F> MRLANG_HD Dual<F> operator/(float a, Dual<F> b) {
  const F q = a / b.v;
  return {q, -q * b.d / b.v};
}
template <class F> MRLANG_HD Dual<F> exp_(Dual<F> x) {
  const F e = exp_(x.v);
  return {e, e * x.d};
}
template <class F> MRLANG_HD void sincos_(Dual<F> x, Dual<F> &s, Dual<F> &c) {
  sincos_(x.v, s.v, c.v);
  s.d = c.v * x.d;
  c.d = -s.v * x.d;
}

/// How many plain numbers make one, and the plain number under it.
template <class N> struct Traits {
  static constexpr int PARTS = 1;
  using Plain = N;
  static MRLANG_HD N make(N v, N) { return v; }
  static MRLANG_HD N part(N x, int) { return x; }
};
template <class F> struct Traits<Dual<F>> {
  static constexpr int PARTS = 2;
  using Plain = F;
  static MRLANG_HD Dual<F> make(F v, F d) { return {v, d}; }
  static MRLANG_HD F part(Dual<F> x, int i) { return i ? x.d : x.v; }
};

/// A complex number of them.
template <class N> struct Complex {
  N re, im;
};
template <class N> MRLANG_HD Complex<N> operator+(Complex<N> a, Complex<N> b) {
  return {a.re + b.re, a.im + b.im};
}
template <class N> MRLANG_HD Complex<N> operator-(Complex<N> a, Complex<N> b) {
  return {a.re - b.re, a.im - b.im};
}
template <class N> MRLANG_HD Complex<N> operator*(Complex<N> a, Complex<N> b) {
  return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
template <class N> MRLANG_HD Complex<N> operator*(N a, Complex<N> b) {
  return {a * b.re, a * b.im};
}
template <class N> MRLANG_HD Complex<N> conj(Complex<N> a) { return {a.re, -a.im}; }
/// The real part of conj(a) b.
template <class N> MRLANG_HD N dot(Complex<N> a, Complex<N> b) { return a.re * b.re + a.im * b.im; }

/// One where x < y, else zero.
MRLANG_HD float below_(float x, float y) { return x < y ? 1.0f : 0.0f; }
#ifndef __CUDACC__
MRLANG_HD Lanes below_(Lanes x, float y) { return x < y ? x - x + 1.0f : x - x; }
#endif

/// The same plain value in every lane, with no derivative.
template <class N> MRLANG_HD N constant(float v) {
  using F = typename Traits<N>::Plain;
  F f = F{} + v;
  return Traits<N>::make(f, F{});
}

} // namespace mrlang

#endif
