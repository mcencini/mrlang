/* Shared between the files of the CUDA backend; not part of the ABI. */
#ifndef MRLANG_CUDA_INTERNAL_H
#define MRLANG_CUDA_INTERNAL_H

#include <stdint.h>

typedef int CUresult;
typedef void *CUcontext;
typedef unsigned long long CUdeviceptr;

/* Record a failure (the first one wins).  `code` is a CUDA driver result or
 * 0 when the message stands on its own. */
void mrlang_cuda_set_error(const char *what, int code);
/* Non-zero once a failure is recorded and until it is cleared. */
int mrlang_cuda_failed(void);
/* The calling thread's CUDA context; -1 (with the error recorded) if none. */
int mrlang_cuda_current_context(CUcontext *ctx);
/* Wait for what the current context was given to do. */
void mrlang_cuda_synchronize(void);
/* Card memory outside the cache of temporaries; 0 if there is none left. */
CUdeviceptr mrlang_cuda_take(uint64_t size);
void mrlang_cuda_give(CUdeviceptr ptr);

#endif
