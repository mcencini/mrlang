// Complex numbers for code that runs on every device: CPU sources and .cu
// files include the same header.

#ifndef MRLANG_COMMON_COMPLEX_H
#define MRLANG_COMMON_COMPLEX_H

#ifdef __CUDACC__
#define MRLANG_HD __host__ __device__ __forceinline__
#else
#define MRLANG_HD inline __attribute__((always_inline))
#endif

namespace mrlang {

/// Laid out as float2, std::complex<float> and torch.complex64.
struct alignas(8) cx {
  float x, y;
};

MRLANG_HD cx operator+(cx a, cx b) { return {a.x + b.x, a.y + b.y}; }
MRLANG_HD cx operator-(cx a, cx b) { return {a.x - b.x, a.y - b.y}; }
MRLANG_HD cx operator*(float f, cx a) { return {f * a.x, f * a.y}; }
/// Re conj(a) b, and |a|^2, in the type sums are taken in.
template <class S> MRLANG_HD S dot(cx a, cx b) { return S(a.x) * b.x + S(a.y) * b.y; }
template <class S> MRLANG_HD S square(cx a) { return dot<S>(a, a); }

} // namespace mrlang

#endif
