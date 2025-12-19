#pragma once
#include <cstdint>
#include <vector>

namespace mrlang {

enum class Device { CPU, GPU };

struct TensorView {
    void* data = nullptr;
    int ndim = 0;
    std::vector<int64_t> shape;
    std::vector<int64_t> stride;
    int dtype = 0; // 0=float32, 1=complex64
    Device device = Device::CPU;

    TensorView() = default;
    TensorView(void* data_, int ndim_, const std::vector<int64_t>& shape_,
               const std::vector<int64_t>& stride_, int dtype_, Device device_)
        : data(data_), ndim(ndim_), shape(shape_), stride(stride_), dtype(dtype_), device(device_) {}
};

} // namespace mrlang
