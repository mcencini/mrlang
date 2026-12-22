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

/* In-place complex FFT over the axes whose bit is set in `axes_mask`. */
void mrlang_fft_c2c_f32(int64_t rank, void *descriptor, int64_t axes_mask, int64_t flags);
void mrlang_fft_c2c_f64(int64_t rank, void *descriptor, int64_t axes_mask, int64_t flags);

/* Number of FFT kernel calls so far, and of those the ones that had to do
 * centering or scaling themselves because the compiler could not fold it. */
uint64_t mrlang_fft_call_count(void);
uint64_t mrlang_fft_unfolded_count(void);

#ifdef __cplusplus
}
#endif

#endif /* MRLANG_RUNTIME_H */
