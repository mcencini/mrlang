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

/* The library CPU transforms run on.  `interface` says what `entries` holds:
 *   "dfti"        DftiCreateDescriptor_s_md, _d_md, DftiSetValue,
 *                 DftiCommitDescriptor, DftiComputeForward, DftiComputeBackward,
 *                 DftiFreeDescriptor
 *   "fftw"        fftwf_plan_guru64_dft, fftwf_execute_dft, fftwf_destroy_plan,
 *                 then the same three of fftw_
 *   "accelerate"  vDSP_DFT_Interleaved_CreateSetup, _Execute, _DestroySetup,
 *                 then their double-precision (D) forms
 *   "built-in"    nothing: DUCC0, compiled in
 * Returns -1 for any other name.  Not to be called while a transform runs. */
int mrlang_cpu_fft_use(const char *interface, void *const *entries);
/* Whether the processor is Intel's, where oneMKL is the fastest. */
int mrlang_cpu_is_intel(void);
/* Plans the library in use refused, made with DUCC0 instead. */
uint64_t mrlang_cpu_fft_builtin_count(void);
/* The same in-place transform on a plain strided array (strides counted in
 * complex elements), on at most `threads` threads.  The NUFFT module is given
 * these, so that it uses the same library and the same thread pool. */
void mrlang_cpu_fft_strided_f32(void *data, int64_t rank, const int64_t *shape,
                                const int64_t *strides, int64_t axes_mask, int64_t forward,
                                double scale, int64_t threads);
void mrlang_cpu_fft_strided_f64(void *data, int64_t rank, const int64_t *shape,
                                const int64_t *strides, int64_t axes_mask, int64_t forward,
                                double scale, int64_t threads);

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
/* How many threads the next region will have: omp_get_max_threads of the same
 * runtime, handed over by the host; 1 without a backend. */
void mrlang_set_max_threads(void *max_threads);
int mrlang_max_threads(void);
/* Run body(context, begin, end) over [0, count), one part for each thread. */
void mrlang_parallel_for(void (*body)(void *, int64_t, int64_t), void *context, int64_t count);
/* The same, a few items at a time, where the parts do not depend on each other:
 * a thread that is through with its own takes from the others. */
void mrlang_parallel_items(void (*body)(void *, int64_t, int64_t), void *context, int64_t count);

/* Working memory of compiled CPU code: malloc and free that keep a few blocks
 * between calls, 256 MiB unless told otherwise.  `give_back` frees those and
 * says how many bytes they were; `keep_at_most` returns the bound before. */
void *mrlang_take(uint64_t bytes);
void mrlang_give(void *data);
uint64_t mrlang_give_back(void);
uint64_t mrlang_keep_at_most(uint64_t bytes);

#ifdef __cplusplus
}
#endif

#endif /* MRLANG_RUNTIME_H */
