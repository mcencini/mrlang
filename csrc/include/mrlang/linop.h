#pragma once

#include <iostream>

#include "tensor.h"

namespace mrlang {

// Base linear operator
class LinOp {
public:
    virtual ~LinOp() = default;
    virtual TensorView forward(const TensorView& x) = 0;
    virtual TensorView adjoint(const TensorView& x) = 0;
};

// Example derived operator wrapping BART FFT
class FFTLinOp : public LinOp {
public:
    FFTLinOp() = default;

    TensorView forward(const TensorView& x) override;
    TensorView adjoint(const TensorView& x) override;
};

// Additional operators (CoilCombine, etc.) can be added here in the same header
} // namespace mrlang
