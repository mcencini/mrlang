#pragma once

#include <vector>
#include <complex>

extern "C" {
#include "num/multind.h"   // md_alloc, md_free
}

namespace mrlang {

enum class Backend {
    CPU,
    GPU
};

class TensorView {
    struct mdarray* data;   // underlying BART array
    std::vector<long> shape_;

public:
    TensorView() : data(nullptr) {}

    // Create new tensor with given shape and backend
    TensorView(const std::vector<long>& shape, Backend backend)
        : shape_(shape)
    {
        int N = static_cast<int>(shape.size());
        std::vector<long> dims(shape.begin(), shape.end());

        if (backend == Backend::CPU) {
            data = md_alloc(N, dims.data(), CFL_SIZE);
        } else {
            data = md_alloc_gpu(N, dims.data(), CFL_SIZE);
        }
    }

    // Wrap existing pointer
    TensorView(void* ptr, const std::vector<long>& shape, Backend backend)
        : shape_(shape)
    {
        data = new mdarray;
        data->data = ptr;
        data->N = static_cast<int>(shape.size());
        data->dims = new long[shape.size()];
        for (size_t i = 0; i < shape.size(); i++)
            data->dims[i] = shape[i];
        data->size = CFL_SIZE; // element size
        data->flags = (backend == Backend::GPU) ? MD_CUDA : 0;
    }

    ~TensorView() {
        if (!data) return;

        if (data->flags & MD_CUDA)
            md_free_gpu(data);
        else
            md_free(data);

        delete[] data->dims;
        delete data;
    }

    size_t ndim() const { return data->N; }

    std::vector<long> shape() const {
        return std::vector<long>(data->dims, data->dims + data->N);
    }

    std::complex<float>* ptr() const {
        return reinterpret_cast<std::complex<float>*>(data->data);
    }

    Backend backend() const {
        return (data->flags & MD_CUDA) ? Backend::GPU : Backend::CPU;
    }
};

} // namespace mrlang
