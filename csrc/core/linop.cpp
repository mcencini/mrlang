#include "mrlang/linop.h"

namespace mrlang {

// FFT operator
TensorView FFTLinOp::forward(const TensorView& x) {
    std::cout << "[BART] FFT forward called, shape:";
    for (auto s : x.shape) std::cout << " " << s;
    std::cout << std::endl;
    return x; // placeholder for BART call
}

TensorView FFTLinOp::adjoint(const TensorView& x) {
    std::cout << "[BART] FFT adjoint called" << std::endl;
    return x; // placeholder
}

// Other derived operators can be implemented here similarly
} // namespace mrlang

