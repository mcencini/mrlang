/* mrlang's side of bartorch's pair kernels: the stream they run on. */
#include <cuda_runtime_api.h>

static thread_local cudaStream_t current = 0;

extern "C" cudaStream_t mrlang_cuda_paired_current(void) { return current; }
extern "C" void mrlang_cuda_paired_stream(void* stream) { current = (cudaStream_t)stream; }
extern "C" int mrlang_cuda_paired_last_error(void) { return (int)cudaGetLastError(); }
