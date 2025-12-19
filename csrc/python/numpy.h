#pragma once

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include "mrlang/tensor.h"

namespace py = pybind11;

namespace numpy_helpers {


// Wrap a NumPy array into TensorView zero-copy (assumes std::complex<float> dtype)
inline mrlang::TensorView wrap_numpy(py::array_t<std::complex<float>>& arr) {
    py::buffer_info info = arr.request();
    std::vector<long> shape(info.shape.begin(), info.shape.end());
    return mrlang::TensorView(info.ptr, shape, mrlang::Backend::CPU, true, sizeof(std::complex<float>));
}

// Convert TensorView → NumPy array (zero-copy if not owned, copy otherwise)
inline py::array_t<std::complex<float>> tensor_to_numpy(mrlang::TensorView& t) {
    auto shape = t.shape();
    if (!t.owns_data()) {
        return py::array_t<std::complex<float>>(shape, reinterpret_cast<std::complex<float>*>(t.data()));
    } else {
        py::array_t<std::complex<float>> arr(shape);
        std::memcpy(arr.mutable_data(), t.data(), t.elem_size() * std::accumulate(shape.begin(), shape.end(), 1L, std::multiplies<long>()));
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
