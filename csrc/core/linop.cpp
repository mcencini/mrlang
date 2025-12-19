#ifdef __cplusplus
extern "C" {
#endif
#include "linops/someops.h" // linop_fft_generic_create
#include "linops/linop.h"   // linop_free, linop_forward_unchecked, linop_adjoint_unchecked
#ifdef __cplusplus
}
#endif

#include <complex.h>

#include "mrlang/linop.h"

extern "C" {

void linop_forward(const struct linop_s* op,
    int DN, const long ddims[__VLA(DN)],
    _Complex float* dst,
    int SN, const long sdims[__VLA(SN)],
    const _Complex float* src);

void linop_adjoint(const struct linop_s* op,
    int DN, const long ddims[__VLA(DN)],
    _Complex float* dst,
    int SN, const long sdims[__VLA(SN)],
    const _Complex float* src);

void linop_normal(const struct linop_s* op, 
    int N, const long dims[__VLA(N)], 
    _Complex float* dst, const _Complex float* src);

}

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
    // Output shape is the operator's output shape (here, same as input for FFT)
    TensorView out(shape_, x.backend(), x.is_complex(), x.elem_size());
    linop_forward(
        linop_,
        out.ndim(), out.shape().data(), reinterpret_cast<_Complex  float*>(out.data()),
        x.ndim(), x.shape().data(), reinterpret_cast<const _Complex  float*>(x.data())
    );
    return out;
}

TensorView FFTLinOp::adjoint(const TensorView& x) {
    TensorView out(shape_, x.backend(), x.is_complex(), x.elem_size());
    linop_adjoint(
        linop_,
        out.ndim(), out.shape().data(), reinterpret_cast<_Complex  float*>(out.data()),
        x.ndim(), x.shape().data(), reinterpret_cast<const _Complex  float*>(x.data())
    );
    return out;
}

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
    TensorView out(shape_, x.backend(), x.is_complex(), x.elem_size());
    linop_forward(
        linop_,
        out.ndim(), out.shape().data(), reinterpret_cast<_Complex  float*>(out.data()),
        x.ndim(), x.shape().data(), reinterpret_cast<const _Complex  float*>(x.data())
    );
    return out;
}

TensorView iFFTLinOp::adjoint(const TensorView& x) {
    TensorView out(shape_, x.backend(), x.is_complex(), x.elem_size());
    linop_adjoint(
        linop_,
        out.ndim(), out.shape().data(), reinterpret_cast<_Complex  float*>(out.data()),
        x.ndim(), x.shape().data(), reinterpret_cast<const _Complex  float*>(x.data())
    );
    return out;
}

} // namespace mrlang
