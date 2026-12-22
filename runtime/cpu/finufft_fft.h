// The FFT inside FINUFFT, handed to the mrlang runtime.
//
// tools/build_nufft.py includes this in FINUFFT's src/fft.cpp and turns its
// ducc0::c2c calls into mrlang_fft::c2c.  FINUFFT keeps what it does with
// DUCC0, transforming only the lines of the fine grid that hold image content,
// while the lines are computed by the library the runtime chose, on the
// threads that spread.  (bartorch reaches oneMKL here through its FFTW3
// interface instead, which needs the `mkl` package and transforms every line.)

#ifndef MRLANG_FINUFFT_FFT_H
#define MRLANG_FINUFFT_FFT_H

#include <complex>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "ducc0/infra/mav.h"

namespace mrlang_fft {

// mrlang_cpu_fft_strided_f32 and _f64 of the runtime; set by
// mrlang_cpu_nufft_set_fft (nufft.cpp) before the first plan is made.
using Strided = void (*)(void *data, int64_t rank, const int64_t *shape, const int64_t *strides,
                         int64_t axes_mask, int64_t forward, double scale, int64_t threads);
extern Strided strided[2];

template <typename T>
void c2c(const ducc0::vfmav<std::complex<T>> &in, const ducc0::vfmav<std::complex<T>> &,
         const std::vector<size_t> &axes, bool forward, T scale, size_t threads) {
  int64_t shape[8], strides[8], mask = 0;
  for (size_t d = 0; d < in.ndim(); ++d) {
    shape[d] = int64_t(in.shape(d));
    strides[d] = int64_t(in.stride(d));
  }
  for (size_t axis : axes)
    mask |= int64_t(1) << axis;
  strided[std::is_same<T, float>::value ? 0 : 1](in.data(), int64_t(in.ndim()), shape, strides,
                                                 mask, forward, double(scale), int64_t(threads));
}

} // namespace mrlang_fft

#endif
