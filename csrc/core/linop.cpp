#include "mrlang/linop.h"

namespace mrlang {

FFTLinOp::FFTLinOp(const std::vector<long>& shape,
                   unsigned long flags,
                   unsigned long center_flags,
                   unsigned long unitary_flags,
                   unsigned long pre_flag,
                   const std::complex<float>* pre_diag,
                   unsigned long post_flag,
                   const std::complex<float>* post_diag)
    : shape_(shape)
{
    linop_ = linop_fft_generic_create(
        static_cast<int>(shape.size()),
        shape.data(),
        flags,
        center_flags,
        unitary_flags,
        pre_flag,
        reinterpret_cast<const _Complex float*>(pre_diag),
        post_flag,
        reinterpret_cast<const _Complex float*>(post_diag)
    );
}

FFTLinOp::~FFTLinOp() {
    if (linop_) linop_free(linop_);
}

TensorView FFTLinOp::forward(const TensorView& x) {
    TensorView out(shape_, x.backend());
    linop_forward_unchecked(linop_, x.ptr(), out.ptr());
    return out;
}

TensorView FFTLinOp::adjoint(const TensorView& x) {
    TensorView out(shape_, x.backend());
    linop_adjoint_unchecked(linop_, x.ptr(), out.ptr());
    return out;
}


// --------------------------------------------------

iFFTLinOp::iFFTLinOp(const std::vector<long>& shape,
                     unsigned long flags,
                     unsigned long center_flags,
                     unsigned long unitary_flags,
                     unsigned long pre_flag,
                     const std::complex<float>* pre_diag,
                     unsigned long post_flag,
                     const std::complex<float>* post_diag)
    : shape_(shape)
{
    linop_ = linop_ifft_generic_create(
        static_cast<int>(shape.size()),
        shape.data(),
        flags,
        center_flags,
        unitary_flags,
        pre_flag,
        reinterpret_cast<const _Complex float*>(pre_diag),
        post_flag,
        reinterpret_cast<const _Complex float*>(post_diag)
    );
}

iFFTLinOp::~iFFTLinOp() {
    if (linop_) linop_free(linop_);
}

TensorView iFFTLinOp::forward(const TensorView& x) {
    TensorView out(shape_, x.backend());
    linop_forward_unchecked(linop_, x.ptr(), out.ptr());
    return out;
}

TensorView iFFTLinOp::adjoint(const TensorView& x) {
    TensorView out(shape_, x.backend());
    linop_adjoint_unchecked(linop_, x.ptr(), out.ptr());
    return out;
}

} // namespace mrlang
