/* CUDA backend of the mrlang runtime: kernel launches and device memory.
 *
 * MLIR lowers gpu.launch_func, gpu.alloc and gpu.dealloc to calls to the
 * mgpu* functions below.  This file implements them on the CUDA *driver* API, loaded with dlopen, so the
 * library needs no CUDA toolkit to build and no CUDA runtime library beyond
 * the driver every NVIDIA installation has (libcuda.so.1).
 *
 * Choices:
 *  - The current context is used (PyTorch's, once it has touched the card).
 *    Nothing here creates or switches a context.
 *  - Kernels launch on the default stream, which is the stream PyTorch uses
 *    unless told otherwise, so work is ordered with PyTorch's without any
 *    synchronisation call.
 *  - A PTX image is compiled by the driver once and cached for the process
 *    (MLIR's generated code asks to load and unload it around every launch).
 *    A module belongs to the context it was loaded in, so there is one for
 *    every card the process uses.
 *  - Temporaries come from a small cache of device blocks.  A block handed
 *    back is reused, never freed while work may still be queued on it:
 *    reuse is ordered by the stream, a free would not be.
 *  - After a failure nothing more is launched until the error is cleared, so
 *    a failed allocation cannot turn into a kernel writing through a null
 *    pointer (which would poison the whole CUDA context).
 */

#include "internal.h"
#include "puff.h"


#include <dlfcn.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Bind dlopen and dlsym to their original versions in libdl, so the library
 * loads on glibc older than 2.34 (where they moved into libc) as well as on
 * newer ones, which keep these versions for compatibility. */
#if defined(__x86_64__) && defined(__GLIBC__)
__asm__(".symver dlopen,dlopen@GLIBC_2.2.5");
__asm__(".symver dlsym,dlsym@GLIBC_2.2.5");
#endif

typedef void *CUmodule, *CUfunction, *CUstream;

static CUresult (*cu_Init)(unsigned);
CUresult (*mrlang_cu_CtxGetCurrent)(CUcontext *);
#define cu_CtxGetCurrent mrlang_cu_CtxGetCurrent
static CUresult (*cu_MemAlloc)(CUdeviceptr *, size_t);
static CUresult (*cu_MemFree)(CUdeviceptr);
static CUresult (*cu_CtxSynchronize)(void);
static CUresult (*cu_ModuleLoadData)(CUmodule *, const void *);
/* Optional (every driver has it): the same with the compiler's error log. */
static CUresult (*cu_ModuleLoadDataEx)(CUmodule *, const void *, unsigned, int *, void **);
static CUresult (*cu_ModuleGetFunction)(CUfunction *, CUmodule, const char *);
static CUresult (*cu_LaunchKernel)(CUfunction, unsigned, unsigned, unsigned,
                                   unsigned, unsigned, unsigned, unsigned,
                                   CUstream, void **, void **);
static CUresult (*cu_GetErrorString)(CUresult, const char **);
/* What a kernel and a card are like; the size of a block is chosen by them. */
static CUresult (*cu_FuncGetAttribute)(int *, int, CUfunction);
static CUresult (*cu_CtxGetDevice)(int *);
static CUresult (*cu_DeviceGetAttribute)(int *, int, int);

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static int driver_state; /* 0 unknown, 1 ready, -1 unavailable */
static char last_error[512];
static uint64_t launches;

#define MAX_IMAGES 4096
static struct {
  CUcontext ctx;
  const void *image;
  CUmodule module;
} images[MAX_IMAGES];
static int n_images;

void mrlang_cuda_set_error(const char *what, int code) {
  if (last_error[0])
    return; /* keep the first failure */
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

int mrlang_cuda_failed(void) { return last_error[0] != 0; }

static int load_driver(void) {
  if (driver_state)
    return driver_state;
  void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
  if (!lib)
    lib = dlopen("libcuda.so", RTLD_NOW | RTLD_GLOBAL);
  if (!lib) {
    mrlang_cuda_set_error("the NVIDIA driver library libcuda.so.1 could not be loaded", 0);
    return driver_state = -1;
  }
#define SYM(var, name)                                                         \
  if (!(var = dlsym(lib, name))) {                                             \
    mrlang_cuda_set_error("libcuda is missing " name, 0);                                  \
    return driver_state = -1;                                                  \
  }
  SYM(cu_Init, "cuInit")
  SYM(cu_CtxGetCurrent, "cuCtxGetCurrent")
  SYM(cu_ModuleLoadData, "cuModuleLoadData")
  cu_ModuleLoadDataEx = dlsym(lib, "cuModuleLoadDataEx");
  SYM(cu_ModuleGetFunction, "cuModuleGetFunction")
  SYM(cu_LaunchKernel, "cuLaunchKernel")
  SYM(cu_MemAlloc, "cuMemAlloc_v2")
  SYM(cu_MemFree, "cuMemFree_v2")
  SYM(cu_CtxSynchronize, "cuCtxSynchronize")
  SYM(cu_GetErrorString, "cuGetErrorString")
  cu_FuncGetAttribute = dlsym(lib, "cuFuncGetAttribute");
  cu_CtxGetDevice = dlsym(lib, "cuCtxGetDevice");
  cu_DeviceGetAttribute = dlsym(lib, "cuDeviceGetAttribute");
#undef SYM
  CUresult rc = cu_Init(0);
  if (rc) {
    mrlang_cuda_set_error("cuInit", rc);
    return driver_state = -1;
  }
  return driver_state = 1;
}

int mrlang_cuda_current_context(CUcontext *ctx) {
  pthread_mutex_lock(&lock);
  int state = load_driver();
  pthread_mutex_unlock(&lock);
  if (state < 0)
    return -1;
  CUresult rc = cu_CtxGetCurrent(ctx);
  if (rc || !*ctx) {
    mrlang_cuda_set_error(
        "no current CUDA context; touch the device with PyTorch first", rc);
    return -1;
  }
  return 0;
}

void mrlang_cuda_synchronize(void) {
  if (cu_CtxSynchronize)
    cu_CtxSynchronize();
}

/* Called when the card is short of memory, for whoever else holds some idle
 * (PyTorch's allocator) to hand it back.  Without a lock held. */
static void (*on_shortage)(void);
void mrlang_cuda_on_shortage(void (*give_back)(void)) { on_shortage = give_back; }

void mrlang_cuda_release_cache(void);
void mrlang_cuda_fft_release_idle(void);

/* Memory from the driver.  What is idle in our own cache or in PyTorch's was
 * counted as free by whoever planned this, so both go back to the driver
 * before the card is called full.  No lock may be held: the host's part runs
 * Python. */
static CUresult device_memory(CUdeviceptr *ptr, uint64_t size) {
  CUresult rc = cu_MemAlloc(ptr, size);
  if (!rc)
    return rc;
  mrlang_cuda_release_cache();
  mrlang_cuda_fft_release_idle();
  if (on_shortage)
    on_shortage();
  return cu_MemAlloc(ptr, size);
}

CUdeviceptr mrlang_cuda_take(uint64_t size) {
  CUdeviceptr ptr = 0;
  return cu_MemAlloc && device_memory(&ptr, size) == 0 ? ptr : 0;
}

void mrlang_cuda_give(CUdeviceptr ptr) {
  if (ptr)
    cu_MemFree(ptr);
}

/* ---- device memory for temporaries -------------------------------------- */

#define MAX_BLOCKS 32
static struct {
  CUcontext ctx;
  CUdeviceptr ptr;
  uint64_t size;
  int in_use;
} blocks[MAX_BLOCKS];
static uint64_t device_allocations;

/* Device allocations made so far (cache misses), and bytes currently held. */
uint64_t mrlang_cuda_allocation_count(void) { return device_allocations; }
uint64_t mrlang_cuda_cached_bytes(void) {
  uint64_t total = 0;
  pthread_mutex_lock(&lock);
  for (int i = 0; i < MAX_BLOCKS; i++)
    if (blocks[i].ptr)
      total += blocks[i].size;
  pthread_mutex_unlock(&lock);
  return total;
}

/* Give cached blocks that are not in use back to the driver. */
void mrlang_cuda_release_cache(void) {
  pthread_mutex_lock(&lock);
  if (driver_state == 1) {
    cu_CtxSynchronize();
    for (int i = 0; i < MAX_BLOCKS; i++)
      if (blocks[i].ptr && !blocks[i].in_use) {
        cu_MemFree(blocks[i].ptr);
        blocks[i].ptr = 0;
      }
  }
  pthread_mutex_unlock(&lock);
}

void *mgpuMemAlloc(uint64_t size, void *stream, int host_shared) {
  (void)stream;
  (void)host_shared;
  CUcontext ctx = NULL;
  if (last_error[0] || mrlang_cuda_current_context(&ctx) < 0)
    return NULL;
  if (size == 0)
    size = 1;
  CUdeviceptr ptr = 0;
  pthread_mutex_lock(&lock);
  for (int i = 0; i < MAX_BLOCKS; i++)
    if (blocks[i].ptr && !blocks[i].in_use && blocks[i].ctx == ctx &&
        blocks[i].size == size) {
      blocks[i].in_use = 1;
      ptr = blocks[i].ptr;
      break;
    }
  pthread_mutex_unlock(&lock);
  if (ptr)
    return (void *)(uintptr_t)ptr;
  CUresult rc = device_memory(&ptr, size);
  if (rc) {
    mrlang_cuda_set_error("device memory for a temporary (cuMemAlloc)", rc);
    return NULL;
  }
  pthread_mutex_lock(&lock);
  device_allocations++;
  for (int i = 0; i < MAX_BLOCKS; i++)
    if (!blocks[i].ptr) {
      blocks[i].ctx = ctx;
      blocks[i].ptr = ptr;
      blocks[i].size = size;
      blocks[i].in_use = 1;
      break;
    }
  pthread_mutex_unlock(&lock);
  return (void *)(uintptr_t)ptr;
}

void mgpuMemFree(void *pointer, void *stream) {
  (void)stream;
  CUdeviceptr ptr = (CUdeviceptr)(uintptr_t)pointer;
  if (!ptr)
    return;
  pthread_mutex_lock(&lock);
  int cached = 0;
  for (int i = 0; i < MAX_BLOCKS; i++)
    if (blocks[i].ptr == ptr) {
      blocks[i].in_use = 0;
      cached = 1;
      break;
    }
  if (!cached) { /* the cache was full when this block was made */
    cu_CtxSynchronize();
    cu_MemFree(ptr);
  }
  pthread_mutex_unlock(&lock);
}

/* ---- kernels ------------------------------------------------------------ */

void *mgpuModuleLoadJIT(void *image, int opt_level) {
  (void)opt_level;
  CUmodule module = NULL;
  pthread_mutex_lock(&lock);
  if (load_driver() < 0)
    goto done;
  CUcontext ctx = NULL;
  CUresult rc = cu_CtxGetCurrent(&ctx);
  if (rc || !ctx) {
    mrlang_cuda_set_error("no current CUDA context; touch the device with PyTorch first",
              rc);
    goto done;
  }
  for (int i = 0; i < n_images; i++)
    if (images[i].image == image && images[i].ctx == ctx) {
      module = images[i].module;
      goto done;
    }
  /* The libraries store a kernel's PTX text deflated (_deflate_images in
   * src/mrlang/_compile.py): "MRZ1", the text's length, the data's length,
   * a raw deflate stream.  Inflated here, the first time the kernel is used,
   * and dropped again once the driver has compiled it. */
  void *key = image;
  char *text = NULL;
  if (0 == memcmp(image, "MRZ1", 4)) {
    const unsigned char *head = (const unsigned char *)image;
    unsigned long raw = head[4] | head[5] << 8 | head[6] << 16 | (unsigned long)head[7] << 24;
    unsigned long packed = head[8] | head[9] << 8 | head[10] << 16 | (unsigned long)head[11] << 24;
    unsigned long want = raw;
    text = malloc(raw + 1);
    if (!text || puff((unsigned char *)text, &raw, head + 12, &packed) || raw != want) {
      free(text);
      mrlang_cuda_set_error("a kernel's stored PTX text could not be unpacked", 0);
      goto done;
    }
    text[raw] = 0;
    image = text;
  }
  static char log[384];
  log[0] = 0;
  if (cu_ModuleLoadDataEx) {
    /* CU_JIT_ERROR_LOG_BUFFER = 5, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6 */
    int options[2] = {5, 6};
    void *values[2] = {log, (void *)(uintptr_t)sizeof log};
    rc = cu_ModuleLoadDataEx(&module, image, 2, options, values);
    log[sizeof log - 1] = 0;
  } else {
    rc = cu_ModuleLoadData(&module, image);
  }
  if (rc) {
    static char what[448];
    snprintf(what, sizeof what, "the driver refused a kernel (PTX compile)%s%s",
             log[0] ? ": " : "", log);
    mrlang_cuda_set_error(what, rc);
    module = NULL;
    free(text);
    goto done;
  }
  free(text);
  if (n_images < MAX_IMAGES) {
    images[n_images].ctx = ctx;
    images[n_images].image = key;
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
    mrlang_cuda_set_error("cuModuleGetFunction", rc);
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
  if (last_error[0])
    return; /* an earlier step failed; do not run on its leftovers */
  if (!function) {
    mrlang_cuda_set_error("kernel was not loaded", 0);
    return;
  }
  if (grid_x <= 0 || grid_y <= 0 || grid_z <= 0)
    return; /* empty problem */
  CUresult rc = cu_LaunchKernel(function, (unsigned)grid_x, (unsigned)grid_y,
                                (unsigned)grid_z, (unsigned)block_x,
                                (unsigned)block_y, (unsigned)block_z,
                                (unsigned)shared_bytes, stream, params, extra);
  if (rc)
    mrlang_cuda_set_error("cuLaunchKernel", rc);
  else
    __sync_fetch_and_add(&launches, 1);
}

/* ---- the threads of a block ---------------------------------------------- */

/* A processor of a card keeps many threads under way and turns to another
 * warp (32 threads) whenever one waits.  How many it can hold follows from its
 * registers (65536 on every card so far, given out by eights to a thread) and
 * from the registers a kernel takes, which the driver's compiler decides for
 * each card.  Threads come in whole blocks: a kernel of 176 registers has room
 * for 11 warps, of which two blocks of 128 threads use 8, five of 64 use 10.
 *
 * The largest block that uses at least nine tenths of what is possible is
 * taken, the generated size first.  Where that leaves fewer than two and a half
 * blocks a processor, some would have twice the work of others, and blocks are
 * halved, as in the line kernels (lines/lines.cuh). */
enum { WARP = 32, FILE_REGISTERS = 65536, MOST_WARPS = 64, MOST_BLOCKS = 16 };

static int warps_held(int registers, int threads) {
  int held = FILE_REGISTERS / (WARP * ((registers + 7) / 8 * 8));
  held = held < MOST_WARPS ? held : MOST_WARPS;
  int blocks = held / (threads / WARP);
  return (blocks < MOST_BLOCKS ? blocks : MOST_BLOCKS) * (threads / WARP);
}

/* The threads of a block for a kernel generated with `given` of them. */
int64_t mrlang_cuda_block(int64_t total, int64_t given, int registers, int most,
                          int processors) {
  if (given < WARP || given % WARP || registers <= 0)
    return given; /* not a block of whole warps, or nothing is known */
  int64_t chosen = given;
  int best = 0;
  for (int64_t t = WARP; t <= given; t += t)
    if (t <= most && warps_held(registers, (int)t) > best)
      best = warps_held(registers, (int)t);
  while (chosen > WARP && (chosen / 2) % WARP == 0 &&
         (chosen > most || 10 * warps_held(registers, (int)chosen) < 9 * best))
    chosen /= 2;
  while (chosen > WARP && (chosen / 2) % WARP == 0 &&
         2 * total < 5 * processors * chosen)
    chosen /= 2;
  return chosen;
}

/* The choice for one kernel and card, asked of the driver once. */
#define MAX_KERNELS 4096 /* a power of two */
static struct {
  CUfunction function;
  int registers, most, processors;
} kernels[MAX_KERNELS];
static int forced = -1;

/* Threads to a block for every launch from now on; 0: chosen for the card. */
void mrlang_cuda_force_block(int threads) { forced = threads; }

static int64_t block_for(CUfunction function, int64_t total, int64_t given) {
  if (forced < 0) {
    const char *asked = getenv("MRLANG_BLOCK");
    forced = asked ? atoi(asked) : 0;
  }
  if (forced > 0)
    return forced % WARP ? given : forced;
  if (!cu_FuncGetAttribute || !cu_CtxGetDevice || !cu_DeviceGetAttribute)
    return given;
  unsigned at = (unsigned)(((uintptr_t)function >> 4) * 2654435761u) % MAX_KERNELS;
  pthread_mutex_lock(&lock);
  if (kernels[at].function != function) {
    /* CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0, _NUM_REGS = 4;
     * CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16 */
    int registers = 0, most = 0, processors = 0, device = 0;
    if (cu_FuncGetAttribute(&registers, 4, function) ||
        cu_FuncGetAttribute(&most, 0, function) || cu_CtxGetDevice(&device) ||
        cu_DeviceGetAttribute(&processors, 16, device))
      registers = 0;
    kernels[at].function = function;
    kernels[at].registers = registers;
    kernels[at].most = most;
    kernels[at].processors = processors;
  }
  int registers = kernels[at].registers, most = kernels[at].most,
      processors = kernels[at].processors;
  pthread_mutex_unlock(&lock);
  return mrlang_cuda_block(total, given, registers, most, processors);
}

/* A kernel of ours, whose threads find their place by the size of the block
 * they are in (mri-blocks-at-launch in compiler/lib/Dialect/MRI). */
void mrlang_cuda_launch_tiled(void *function, intptr_t grid_x, intptr_t grid_y,
                              intptr_t grid_z, intptr_t block_x, intptr_t block_y,
                              intptr_t block_z, int32_t shared_bytes, void *stream,
                              void **params, void **extra, size_t n_params) {
  if (function && !last_error[0] && grid_x > 0) {
    int64_t total = (int64_t)grid_x * block_x;
    int64_t threads = block_for(function, total, block_x);
    grid_x = (intptr_t)((total + threads - 1) / threads);
    block_x = (intptr_t)threads;
  }
  mgpuLaunchKernel(function, grid_x, grid_y, grid_z, block_x, block_y, block_z,
                   shared_bytes, stream, params, extra, n_params);
}
