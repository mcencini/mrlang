/* Minimal CUDA launch runtime for MLIR-generated host code.
 *
 * MLIR lowers gpu.launch_func to calls to the mgpu* functions below.  This
 * file implements them on the CUDA *driver* API, loaded with dlopen, so the
 * library needs no CUDA toolkit to build and no CUDA runtime library beyond
 * the driver every NVIDIA installation has (libcuda.so.1).
 *
 * Choices made for the spike:
 *  - The current context is used (PyTorch's, once it has touched the card).
 *    Nothing here creates or switches a context.
 *  - Kernels launch on the default stream, which is the stream PyTorch uses
 *    unless told otherwise, so work is ordered with PyTorch's without any
 *    synchronisation call.
 *  - A PTX image is compiled by the driver once and cached for the process
 *    (MLIR's generated code asks to load and unload it around every launch).
 *    The cache assumes a single context.
 */

#include <dlfcn.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* Bind dlopen and dlsym to their original versions in libdl, so the library
 * loads on glibc older than 2.34 (where they moved into libc) as well as on
 * newer ones, which keep these versions for compatibility. */
#if defined(__x86_64__) && defined(__GLIBC__)
__asm__(".symver dlopen,dlopen@GLIBC_2.2.5");
__asm__(".symver dlsym,dlsym@GLIBC_2.2.5");
#endif

typedef int CUresult;
typedef void *CUcontext, *CUmodule, *CUfunction, *CUstream;

static CUresult (*cu_Init)(unsigned);
static CUresult (*cu_CtxGetCurrent)(CUcontext *);
static CUresult (*cu_ModuleLoadData)(CUmodule *, const void *);
static CUresult (*cu_ModuleGetFunction)(CUfunction *, CUmodule, const char *);
static CUresult (*cu_LaunchKernel)(CUfunction, unsigned, unsigned, unsigned,
                                   unsigned, unsigned, unsigned, unsigned,
                                   CUstream, void **, void **);
static CUresult (*cu_GetErrorString)(CUresult, const char **);

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static int driver_state; /* 0 unknown, 1 ready, -1 unavailable */
static char last_error[512];
static uint64_t launches;

#define MAX_IMAGES 64
static struct {
  const void *image;
  CUmodule module;
} images[MAX_IMAGES];
static int n_images;

static void set_error(const char *what, CUresult code) {
  const char *text = NULL;
  if (code && cu_GetErrorString)
    cu_GetErrorString(code, &text);
  if (code)
    snprintf(last_error, sizeof last_error, "%s: CUDA error %d (%s)", what,
             code, text ? text : "unknown");
  else
    snprintf(last_error, sizeof last_error, "%s", what);
}

/* Message of the first failure since the last call, or "" when there is none. */
const char *mrlang_cuda_last_error(void) { return last_error; }
void mrlang_cuda_clear_error(void) { last_error[0] = 0; }
/* Number of kernels launched; lets a test assert the device path really ran. */
uint64_t mrlang_cuda_launch_count(void) { return launches; }

static int load_driver(void) {
  if (driver_state)
    return driver_state;
  void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
  if (!lib)
    lib = dlopen("libcuda.so", RTLD_NOW | RTLD_GLOBAL);
  if (!lib) {
    set_error("the NVIDIA driver library libcuda.so.1 could not be loaded", 0);
    return driver_state = -1;
  }
#define SYM(var, name)                                                         \
  if (!(var = dlsym(lib, name))) {                                             \
    set_error("libcuda is missing " name, 0);                                  \
    return driver_state = -1;                                                  \
  }
  SYM(cu_Init, "cuInit")
  SYM(cu_CtxGetCurrent, "cuCtxGetCurrent")
  SYM(cu_ModuleLoadData, "cuModuleLoadData")
  SYM(cu_ModuleGetFunction, "cuModuleGetFunction")
  SYM(cu_LaunchKernel, "cuLaunchKernel")
  SYM(cu_GetErrorString, "cuGetErrorString")
#undef SYM
  CUresult rc = cu_Init(0);
  if (rc) {
    set_error("cuInit", rc);
    return driver_state = -1;
  }
  return driver_state = 1;
}

void *mgpuModuleLoadJIT(void *image, int opt_level) {
  (void)opt_level;
  CUmodule module = NULL;
  pthread_mutex_lock(&lock);
  if (load_driver() < 0)
    goto done;
  for (int i = 0; i < n_images; i++)
    if (images[i].image == image) {
      module = images[i].module;
      goto done;
    }
  CUcontext ctx = NULL;
  CUresult rc = cu_CtxGetCurrent(&ctx);
  if (rc || !ctx) {
    set_error("no current CUDA context; touch the device with PyTorch first",
              rc);
    goto done;
  }
  rc = cu_ModuleLoadData(&module, image);
  if (rc) {
    set_error("cuModuleLoadData (PTX compile)", rc);
    module = NULL;
    goto done;
  }
  if (n_images < MAX_IMAGES) {
    images[n_images].image = image;
    images[n_images].module = module;
    n_images++;
  }
done:
  pthread_mutex_unlock(&lock);
  return module;
}

void *mgpuModuleGetFunction(void *module, const char *name) {
  CUfunction fn = NULL;
  if (!module)
    return NULL;
  CUresult rc = cu_ModuleGetFunction(&fn, module, name);
  if (rc) {
    set_error("cuModuleGetFunction", rc);
    return NULL;
  }
  return fn;
}

void *mgpuStreamCreate(void) { return NULL; /* the default stream */ }
void mgpuStreamSynchronize(void *stream) { (void)stream; }
void mgpuStreamDestroy(void *stream) { (void)stream; }
void mgpuModuleUnload(void *module) { (void)module; /* cached */ }

void mgpuLaunchKernel(void *function, intptr_t grid_x, intptr_t grid_y,
                      intptr_t grid_z, intptr_t block_x, intptr_t block_y,
                      intptr_t block_z, int32_t shared_bytes, void *stream,
                      void **params, void **extra, size_t n_params) {
  (void)n_params;
  if (!function) {
    if (!last_error[0])
      set_error("kernel was not loaded", 0);
    return;
  }
  if (grid_x <= 0 || grid_y <= 0 || grid_z <= 0)
    return; /* empty problem */
  CUresult rc = cu_LaunchKernel(function, (unsigned)grid_x, (unsigned)grid_y,
                                (unsigned)grid_z, (unsigned)block_x,
                                (unsigned)block_y, (unsigned)block_z,
                                (unsigned)shared_bytes, stream, params, extra);
  if (rc)
    set_error("cuLaunchKernel", rc);
  else
    __sync_fetch_and_add(&launches, 1);
}
