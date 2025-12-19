#pragma once
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include "tensor.h"

namespace py = pybind11;

namespace numpy_helpers {

// Wrap a NumPy array into TensorView zero-copy
inline mrlang::TensorView wrap_numpy(py::array_t<std::complex<float>>& arr) {
    py::buffer_info info = arr.request();
    std::vector<long> shape(info.shape.begin(), info.shape.end());
    return mrlang::TensorView(arr.mutable_data(), shape, mrlang::Backend::CPU);
}

// Convert TensorView → NumPy array (zero-copy if owns_data==false, copy otherwise)
inline py::array_t<std::complex<float>> tensor_to_numpy(mrlang::TensorView& t) {
    auto shape = t.shape();
    if (!t.owns_data) {
        return py::array_t<std::complex<float>>(shape, t.ptr());
    } else {
        py::array_t<std::complex<float>> arr(shape);
        std::memcpy(arr.mutable_data(), t.ptr(), sizeof(std::complex<float>) * shape[0] * shape[1]);
        return arr;
    }
}

// Generic wrappers for LinOp forward/adjoint
template <typename LinOpType>
py::array_t<std::complex<float>> forward_wrapper(LinOpType &op, py::array_t<std::complex<float>> arr) {
    mrlang::TensorView t = wrap_numpy(arr);
    mrlang::TensorView out = op.forward(t);
    return tensor_to_numpy(out);
}

template <typename LinOpType>
py::array_t<std::complex<float>> adjoint_wrapper(LinOpType &op, py::array_t<std::complex<float>> arr) {
    mrlang::TensorView t = wrap_numpy(arr);
    mrlang::TensorView out = op.adjoint(t);
    return tensor_to_numpy(out);
}

} // namespace numpy_helpers
