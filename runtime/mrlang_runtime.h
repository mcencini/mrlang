/* mrlang runtime: the functions compiled operator code calls into.
 *
 * Plain C ABI.  Buffers arrive as MLIR unranked memref descriptors: a rank
 * and a pointer to { allocated, aligned, offset, sizes[rank], strides[rank] }
 * with offset and strides counted in elements.  Each device backend provides
 * its own implementation of the same symbols; for the CUDA backend the
 * pointers are device pointers.
 */
#ifndef MRLANG_RUNTIME_H
#define MRLANG_RUNTIME_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Flags of the FFT kernels.  Keep in step with LowerToRuntime.cpp. */
enum {
  MRLANG_FFT_INVERSE = 1,    /* exponent sign +1 instead of -1 */
  MRLANG_FFT_CENTERED = 2,   /* origin at index n/2 on every transformed axis */
  MRLANG_FFT_NORMALIZED = 4, /* scale by 1/sqrt(product of transformed sizes) */
};

/* Every backend exports its functions under its own prefix (mrlang_cpu_,
 * mrlang_cuda_), so several backends can be loaded in one process.
 *
 * In-place complex FFT over the axes whose bit is set in `axes_mask`. */
void mrlang_cpu_fft_c2c_f32(int64_t rank, void *descriptor, int64_t axes_mask, int64_t flags);
void mrlang_cpu_fft_c2c_f64(int64_t rank, void *descriptor, int64_t axes_mask, int64_t flags);
void mrlang_cuda_fft_c2c_f32(int64_t rank, void *descriptor, int64_t axes_mask, int64_t flags);
void mrlang_cuda_fft_c2c_f64(int64_t rank, void *descriptor, int64_t axes_mask, int64_t flags);

/* Number of FFT kernel calls so far, and of those the ones that had to do
 * centering or scaling themselves because the compiler could not fold it. */
uint64_t mrlang_cpu_fft_call_count(void);
uint64_t mrlang_cpu_fft_unfolded_count(void);
uint64_t mrlang_cuda_fft_call_count(void);
uint64_t mrlang_cuda_fft_unfolded_count(void);

/* Threads (CPU backend).  The host passes the entry points of its own thread
 * pool: `parallel(fn, data, 0, 0)` runs fn(data) once on every thread of a
 * team (the signature of GOMP_parallel), and the other two return the calling
 * thread's index in the team and the team's size.  All NULL = single thread. */
void mrlang_set_thread_backend(void *parallel, void *thread_num, void *num_threads);
/* The same for the LLVM and Intel OpenMP runtimes: __kmpc_fork_call instead
 * of GOMP_parallel. */
void mrlang_set_openmp_fork(void *fork_call, void *thread_num, void *num_threads);
int mrlang_has_thread_backend(void);
/* Run body(context, begin, end) over [0, count) split across the team. */
void mrlang_parallel_for(void (*body)(void *, int64_t, int64_t), void *context, int64_t count);

#ifdef __cplusplus
}
#endif

#endif /* MRLANG_RUNTIME_H */
