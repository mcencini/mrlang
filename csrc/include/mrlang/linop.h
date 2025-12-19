#pragma once

#include <vector>



#include "mrlang/tensor.h"  // TensorView

namespace mrlang {

// Abstract base class for linear operators
class LinOp {
public:
    virtual ~LinOp() = default;
    virtual TensorView forward(const TensorView& x) = 0;
    virtual TensorView adjoint(const TensorView& x) = 0;
};

// FFT linear operator
class FFTLinOp : public LinOp {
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

    TensorView forward(const TensorView& x) override;
    TensorView adjoint(const TensorView& x) override;
};

// Inverse FFT linear operator
class iFFTLinOp : public LinOp {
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

    TensorView forward(const TensorView& x) override;
    TensorView adjoint(const TensorView& x) override;
};

} // namespace mrlang
