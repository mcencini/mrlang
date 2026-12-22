/* The stream the kernels are queued on: PyTorch's current one, handed over
 * by the caller before each walk (mrlang_cuda_paired_stream). */
#pragma once
#include <cuda_runtime_api.h>
extern "C" cudaStream_t mrlang_cuda_paired_current(void);
#define cuda_get_stream() mrlang_cuda_paired_current()
#define CUDA_KERNEL_ERROR ((void)0)
