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

/// A complex number whose parts are of type T: float, or several floats of
/// as many problems done at once (lanes.h).
template <class T> struct alignas(2 * sizeof(T)) Complex {
  using Real = T;
  T x, y;
};

/// Laid out as float2, std::complex<float> and torch.complex64.
using cx = Complex<float>;

template <class T> MRLANG_HD Complex<T> operator+(Complex<T> a, Complex<T> b) {
  return {a.x + b.x, a.y + b.y};
}
template <class T> MRLANG_HD Complex<T> operator-(Complex<T> a, Complex<T> b) {
  return {a.x - b.x, a.y - b.y};
}
template <class T> MRLANG_HD Complex<T> operator*(typename Complex<T>::Real f, Complex<T> a) {
  return {f * a.x, f * a.y};
}
template <class T> MRLANG_HD Complex<T> operator*(Complex<T> a, Complex<T> b) {
  return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}
template <class T> MRLANG_HD Complex<T> conj(Complex<T> a) { return {a.x, -a.y}; }
/// Re conj(a) b, and |a|^2, in the type sums are taken in.
template <class S, class T> MRLANG_HD S dot(Complex<T> a, Complex<T> b) {
  return S(a.x) * b.x + S(a.y) * b.y;
}
template <class S, class T> MRLANG_HD S square(Complex<T> a) { return dot<S>(a, a); }

} // namespace mrlang

#endif
