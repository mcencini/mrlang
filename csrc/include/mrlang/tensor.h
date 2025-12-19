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
    int N_;
    std::vector<long> dims_;
    void* data_;
    size_t elem_size_;
    bool is_complex_;
    Backend backend_;
    bool owns_data_;

public:
    // Default constructor
    TensorView();

    // Allocate new tensor (optionally complex, default float)
    TensorView(const std::vector<long>& shape, Backend backend, bool is_complex = true, size_t elem_size = sizeof(std::complex<float>));

    // Wrap existing pointer
    TensorView(void* ptr, const std::vector<long>& shape, Backend backend, bool is_complex = true, size_t elem_size = sizeof(std::complex<float>));

    // Destructor (frees only if owns_data_)
    ~TensorView();

    int ndim() const { return N_; }
    const std::vector<long>& shape() const { return dims_; }
    void* data() const { return data_; }
    size_t elem_size() const { return elem_size_; }
    bool is_complex() const { return is_complex_; }
    Backend backend() const { return backend_; }
    bool owns_data() const { return owns_data_; }
};

} // namespace mrlang
