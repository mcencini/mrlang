#include "mrlang/tensor.h"

extern "C" {
#include "num/multind.h"
// Add other BART headers as needed for allocation/free
}

namespace mrlang {

TensorView::TensorView()
	: N_(0), dims_(), data_(nullptr), elem_size_(0), is_complex_(true), backend_(Backend::CPU), owns_data_(false) {}

TensorView::TensorView(const std::vector<long>& shape, Backend backend, bool is_complex, size_t elem_size)
	: N_(static_cast<int>(shape.size())), dims_(shape), elem_size_(elem_size), is_complex_(is_complex), backend_(backend), owns_data_(true)
{
	// For now, only support complex float (CFL_SIZE)
	// TODO: Add support for real/other types if needed
	size_t size = 1;
	for (auto d : dims_) size *= d;
	if (backend_ == Backend::CPU) {
		data_ = md_alloc(N_, dims_.data(), elem_size_);
	} else {
		// If you have GPU support, use md_alloc_gpu
		// data_ = md_alloc_gpu(N_, dims_.data(), elem_size_);
		data_ = nullptr; // Placeholder
	}
}

TensorView::TensorView(void* ptr, const std::vector<long>& shape, Backend backend, bool is_complex, size_t elem_size)
	: N_(static_cast<int>(shape.size())), dims_(shape), data_(ptr), elem_size_(elem_size), is_complex_(is_complex), backend_(backend), owns_data_(false)
{
}

TensorView::~TensorView() {
	if (owns_data_ && data_) {
		if (backend_ == Backend::CPU) {
			md_free(data_);
		} else {
			// If you have GPU support, use md_free_gpu
			// md_free_gpu(data_);
		}
	}
}

} // namespace mrlang
