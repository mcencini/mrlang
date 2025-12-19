#pragma once
#include <vector>
#include <complex>

extern "C" {
#include "linops/someops.h" // linop_fft_generic_create
#include "linops/linop.h"   // linop_free, linop_forward_unchecked, linop_adjoint_unchecked
}

#include "mrlang/tensor.h"  // TensorView

namespace mrlang {

class FFTLinOp {
    struct linop_s* linop_;
    std::vector<long> shape_;

public:
    // Constructor exposes all BART linop_fft_generic_create args
    FFTLinOp(const std::vector<long>& shape,
             unsigned long flags = 0,
             unsigned long center_flags = 0,
             unsigned long unitary_flags = 0,
             unsigned long pre_flag = 0,
             const std::complex<float>* pre_diag = nullptr,
             unsigned long post_flag = 0,
             const std::complex<float>* post_diag = nullptr);

    ~FFTLinOp();

    TensorView forward(const TensorView& x);
    TensorView adjoint(const TensorView& x);
};


class iFFTLinOp {
    struct linop_s* linop_;
    std::vector<long> shape_;

public:
    // Constructor exposes all BART linop_ifft_generic_create args
    iFFTLinOp(const std::vector<long>& shape,
              unsigned long flags = 0,
              unsigned long center_flags = 0,
              unsigned long unitary_flags = 0,
              unsigned long pre_flag = 0,
              const std::complex<float>* pre_diag = nullptr,
              unsigned long post_flag = 0,
              const std::complex<float>* post_diag = nullptr);

    ~iFFTLinOp();

    TensorView forward(const TensorView& x);
    TensorView adjoint(const TensorView& x);
};

} // namespace mrlang
