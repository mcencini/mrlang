/* CUDA FFT kernels of the mrlang runtime, on cuFFT.
 *
 * cuFFT is not linked: it is looked up at run time, and in a PyTorch process
 * that finds the copy PyTorch has already loaded.  Plans are cached per
 * context and shape.  Transforms run on the default stream, in order with
 * the generated kernels and with PyTorch.
 *
 * Supported for now: contiguous data, transforms over the last one to three
 * dimensions (the leading ones are a batch), centering and scaling already
 * folded into neighbouring passes by the compiler.
 */

#include "internal.h"
#include "mrlang_runtime.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>

#if defined(__x86_64__) && defined(__GLIBC__)
__asm__(".symver dlopen,dlopen@GLIBC_2.2.5");
__asm__(".symver dlsym,dlsym@GLIBC_2.2.5");
#endif

enum { CUFFT_C2C = 0x29, CUFFT_Z2Z = 0x69, CUFFT_FORWARD = -1, CUFFT_INVERSE = 1 };
typedef int cufftHandle;

static int (*cufft_PlanMany)(cufftHandle *, int, int *, int *, int, int, int *,
                             int, int, int, int);
static int (*cufft_ExecC2C)(cufftHandle, void *, void *, int);
static int (*cufft_ExecZ2Z)(cufftHandle, void *, void *, int);

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static int cufft_state; /* 0 unknown, 1 ready, -1 unavailable */
static uint64_t calls;

#define MAX_PLANS 32
static struct {
  CUcontext ctx;
  int type, rank, n[3], batch, stride;
  cufftHandle handle;
} plans[MAX_PLANS];
static int n_plans;

uint64_t mrlang_cuda_fft_call_count(void) { return calls; }
uint64_t mrlang_cuda_fft_unfolded_count(void) { return 0; }

static int load_cufft(void) {
  if (cufft_state)
    return cufft_state;
  static const char *names[] = {"libcufft.so.12", "libcufft.so.11",
                                "libcufft.so.10", "libcufft.so"};
  void *lib = NULL;
  for (unsigned i = 0; i < sizeof names / sizeof *names && !lib; i++)
    lib = dlopen(names[i], RTLD_NOW | RTLD_GLOBAL);
  if (!lib) {
    mrlang_cuda_set_error("the cuFFT library (libcufft.so) could not be loaded", 0);
    return cufft_state = -1;
  }
  cufft_PlanMany = dlsym(lib, "cufftPlanMany");
  cufft_ExecC2C = dlsym(lib, "cufftExecC2C");
  cufft_ExecZ2Z = dlsym(lib, "cufftExecZ2Z");
  if (!cufft_PlanMany || !cufft_ExecC2C || !cufft_ExecZ2Z) {
    mrlang_cuda_set_error("the cuFFT library is missing an expected function", 0);
    return cufft_state = -1;
  }
  return cufft_state = 1;
}

static void fft(int64_t rank, void *descriptor, int64_t axes_mask,
                int64_t flags, int type, int64_t elem_size) {
  struct Header {
    void *allocated;
    char *aligned;
    int64_t offset;
    int64_t dims[]; /* sizes[rank] then strides[rank] */
  } *h = descriptor;
  const int64_t *shape = h->dims, *strides = h->dims + rank;
  char message[160];

  if (mrlang_cuda_failed())
    return;
  if (flags & (MRLANG_FFT_CENTERED | MRLANG_FFT_NORMALIZED)) {
    mrlang_cuda_set_error(
        "a centered FFT over an odd size does not run on CUDA yet", 0);
    return;
  }
  /* The transformed axes are 1 to 3 neighbours, on contiguous data: the last
   * ones, or with `trail` dimensions after them (kz of a stack's samples, the
   * axes a Cartesian pattern varies along).  In the second case the entries
   * of the dimensions after them are cuFFT's batch, at distance one and with
   * the transform striding over them, once per entry of the dimensions in
   * front: cufftPlanMany's advanced data layout. */
  /* Bit d of the mask is dimension d. */
  int64_t trail = 0;
  while (trail < rank && !((axes_mask >> (rank - 1 - trail)) & 1))
    trail++;
  int nt = 0;
  while (trail + nt < rank && (axes_mask >> (rank - 1 - trail - nt)) & 1)
    nt++;
  if (nt < 1 || nt > 3 ||
      (axes_mask & (((int64_t)1 << (rank - trail - nt)) - 1)) != 0) {
    snprintf(message, sizeof message,
             "the CUDA FFT kernel transforms 1 to 3 neighbouring dimensions "
             "(axes mask %lld, rank %lld)", (long long)axes_mask, (long long)rank);
    mrlang_cuda_set_error(message, 0);
    return;
  }
  int64_t expected = 1, batch = 1, stride = 1;
  int n[3] = {1, 1, 1};
  for (int64_t d = rank - 1; d >= 0; d--) {
    if (shape[d] == 0)
      return;
    if (shape[d] != 1 && strides[d] != expected) {
      mrlang_cuda_set_error("the CUDA FFT kernel needs contiguous data", 0);
      return;
    }
    expected *= shape[d];
    if (d >= rank - trail)
      stride *= shape[d];
    else if (d >= rank - trail - nt)
      n[d - (rank - trail - nt)] = (int)shape[d];
    else
      batch *= shape[d];
  }
  int64_t block = expected / batch; /* entries of one transform with its trail */
  int64_t repeats = 1;
  if (stride > 1) { /* cuFFT's batch is the trail; the front is looped over */
    repeats = batch;
    batch = stride;
  }
  if (block > 0x7fffffff || batch > 0x7fffffff) {
    mrlang_cuda_set_error("transform too large for this cuFFT interface", 0);
    return;
  }

  CUcontext ctx = NULL;
  if (mrlang_cuda_current_context(&ctx) < 0)
    return;
  cufftHandle handle = 0;
  int found = 0;
  pthread_mutex_lock(&lock);
  if (load_cufft() < 0) {
    pthread_mutex_unlock(&lock);
    return;
  }
  for (int i = 0; i < n_plans && !found; i++)
    if (plans[i].ctx == ctx && plans[i].type == type && plans[i].rank == nt &&
        plans[i].n[0] == n[0] && plans[i].n[1] == n[1] &&
        plans[i].n[2] == n[2] && plans[i].batch == (int)batch &&
        plans[i].stride == (int)stride) {
      handle = plans[i].handle;
      found = 1;
    }
  if (!found) {
    int rc = stride == 1
                 ? cufft_PlanMany(&handle, nt, n, NULL, 1, 0, NULL, 1, 0, type,
                                  (int)batch)
                 : cufft_PlanMany(&handle, nt, n, n, (int)stride, 1, n,
                                  (int)stride, 1, type, (int)batch);
    if (rc) {
      snprintf(message, sizeof message, "cufftPlanMany failed with code %d", rc);
      mrlang_cuda_set_error(message, 0);
      pthread_mutex_unlock(&lock);
      return;
    }
    if (n_plans < MAX_PLANS) {
      plans[n_plans].ctx = ctx;
      plans[n_plans].type = type;
      plans[n_plans].rank = nt;
      plans[n_plans].n[0] = n[0];
      plans[n_plans].n[1] = n[1];
      plans[n_plans].n[2] = n[2];
      plans[n_plans].batch = (int)batch;
      plans[n_plans].stride = (int)stride;
      plans[n_plans].handle = handle;
      n_plans++;
    } /* else: the plan is leaked; 32 distinct shapes per process is ample
         for the spike and a real cache with eviction comes with plans */
  }
  pthread_mutex_unlock(&lock);

  char *data = h->aligned + h->offset * elem_size;
  int direction = (flags & MRLANG_FFT_INVERSE) ? CUFFT_INVERSE : CUFFT_FORWARD;
  for (int64_t r = 0; r < repeats; r++) {
    void *at = data + r * block * elem_size;
    int rc = type == CUFFT_C2C ? cufft_ExecC2C(handle, at, at, direction)
                               : cufft_ExecZ2Z(handle, at, at, direction);
    if (rc) {
      snprintf(message, sizeof message, "cuFFT execution failed with code %d", rc);
      mrlang_cuda_set_error(message, 0);
      return;
    }
  }
  __sync_fetch_and_add(&calls, 1);
}

void mrlang_cuda_fft_c2c_f32(int64_t rank, void *descriptor, int64_t axes_mask, int64_t flags) {
  fft(rank, descriptor, axes_mask, flags, CUFFT_C2C, 8);
}

void mrlang_cuda_fft_c2c_f64(int64_t rank, void *descriptor, int64_t axes_mask, int64_t flags) {
  fft(rank, descriptor, axes_mask, flags, CUFFT_Z2Z, 16);
}
