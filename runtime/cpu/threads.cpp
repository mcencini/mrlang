// Threads for compiled CPU code, on the host's thread pool.
//
// The library owns no threads.  The host hands it a "run this on your pool"
// function (for PyTorch on Linux, GOMP_parallel of the OpenMP runtime PyTorch
// already uses), so there is one pool in the process and PyTorch's thread
// settings govern it.  Without a backend everything runs on the calling
// thread.
//
// MLIR lowers parallel loops to five OpenMP runtime entry points.  They are
// implemented here on that backend, under mrlang_kmpc_* names (the build
// renames the calls) so that they can never be mistaken for, or interfere
// with, a real OpenMP runtime in the same process.

#include "mrlang_runtime.h"

#include <cstdarg>
#include <cstdint>

namespace {

using Region = void (*)(void *);
void (*g_parallel)(Region, void *, unsigned, unsigned) = nullptr;
int (*g_thread_num)() = nullptr;
int (*g_num_threads)() = nullptr;
int (*g_max_threads)() = nullptr;

int threadNum() { return g_thread_num ? g_thread_num() : 0; }
int numThreads() { return g_num_threads ? g_num_threads() : 1; }

struct Fork {
  void (*microtask)(int32_t *, int32_t *, ...);
  int argc;
  void *args[8];
};

// The LLVM and Intel OpenMP runtimes (PyTorch's on macOS and Windows) have
// no GOMP_parallel: a region is started with __kmpc_fork_call, wrapped here in
// the same "run fn(data) on every thread" shape.
struct Ident {
  int32_t reserved1, flags, reserved2, reserved3;
  const char *source;
};
Ident g_ident = {0, 2 /* KMP_IDENT_KMPC */, 0, 0, ";mrlang;mrlang;0;0;;"};
using Microtask = void (*)(int32_t *, int32_t *, ...);
void (*g_fork_call)(Ident *, int32_t, Microtask, ...) = nullptr;

struct Call {
  Region fn;
  void *data;
};

// A runtime calls a microtask with its arguments as ordinary ones, so it is
// declared with them, never as variadic: on Apple's arm64 the two are passed
// differently.
void callRegion(int32_t *, int32_t *, Call *call) { call->fn(call->data); }

void kmpParallel(Region fn, void *data, unsigned, unsigned) {
  Call call{fn, data};
  g_fork_call(&g_ident, 1, reinterpret_cast<Microtask>(callRegion), &call);
}

template <typename... Args> void invoke(Fork *f, Args... args) {
  int32_t gtid = threadNum(), btid = 0;
  reinterpret_cast<void (*)(int32_t *, int32_t *, Args...)>(f->microtask)(&gtid, &btid, args...);
}

void runMicrotask(void *data) {
  auto *f = static_cast<Fork *>(data);
  void **a = f->args;
  switch (f->argc) {
  case 0: invoke(f); break;
  case 1: invoke(f, a[0]); break;
  case 2: invoke(f, a[0], a[1]); break;
  case 3: invoke(f, a[0], a[1], a[2]); break;
  case 4: invoke(f, a[0], a[1], a[2], a[3]); break;
  default: invoke(f, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
  }
}

struct Slabs {
  void (*body)(void *, int64_t, int64_t);
  void *context;
  int64_t count;
};

void runSlab(void *data) {
  auto *s = static_cast<Slabs *>(data);
  int64_t n = numThreads(), t = threadNum();
  int64_t small = s->count / n, extra = s->count % n;
  int64_t begin = t * small + (t < extra ? t : extra);
  int64_t end = begin + small + (t < extra ? 1 : 0);
  if (end > begin)
    s->body(s->context, begin, end);
}

} // namespace

extern "C" {

void mrlang_set_thread_backend(void *parallel, void *thread_num, void *num_threads) {
  g_parallel = reinterpret_cast<void (*)(Region, void *, unsigned, unsigned)>(parallel);
  g_thread_num = reinterpret_cast<int (*)()>(thread_num);
  g_num_threads = reinterpret_cast<int (*)()>(num_threads);
}

void mrlang_set_openmp_fork(void *fork_call, void *thread_num, void *num_threads) {
  g_fork_call = reinterpret_cast<void (*)(Ident *, int32_t, Microtask, ...)>(fork_call);
  g_parallel = fork_call ? kmpParallel : nullptr;
  g_thread_num = reinterpret_cast<int (*)()>(thread_num);
  g_num_threads = reinterpret_cast<int (*)()>(num_threads);
}

int mrlang_has_thread_backend(void) { return g_parallel != nullptr; }

void mrlang_set_max_threads(void *max_threads) {
  g_max_threads = reinterpret_cast<int (*)()>(max_threads);
}

// One where the caller is a thread of a region already: a kernel that a solver
// runs on one place of the image for each thread has nobody to share with.
int mrlang_max_threads(void) {
  if (!g_parallel || !g_max_threads || numThreads() > 1)
    return 1;
  return g_max_threads();
}

void mrlang_parallel_for(void (*body)(void *, int64_t, int64_t), void *context, int64_t count) {
  if (count <= 0)
    return;
  if (!g_parallel || count == 1) {
    body(context, 0, count);
    return;
  }
  Slabs slabs{body, context, count};
  g_parallel(runSlab, &slabs, 0, 0);
}

void mrlang_kmpc_fork_call(void *, int32_t argc, void *microtask, ...) {
  Fork f{reinterpret_cast<void (*)(int32_t *, int32_t *, ...)>(microtask), argc, {}};
  va_list list;
  va_start(list, microtask);
  for (int i = 0; i < argc && i < 8; ++i)
    f.args[i] = va_arg(list, void *);
  va_end(list);
  if (g_parallel)
    g_parallel(runMicrotask, &f, 0, 0);
  else
    runMicrotask(&f);
}

// Static schedule, one contiguous chunk per thread (schedule kind 34).
void mrlang_kmpc_for_static_init_8u(void *, int32_t, int32_t, int32_t *last, uint64_t *lower,
                                    uint64_t *upper, int64_t *stride, int64_t, int64_t) {
  uint64_t lo = *lower, hi = *upper;
  if (hi < lo)
    return; // empty loop: leave as is
  uint64_t trip = hi - lo + 1, n = uint64_t(numThreads()), t = uint64_t(threadNum());
  uint64_t small = trip / n, extra = trip % n;
  uint64_t begin = lo + t * small + (t < extra ? t : extra);
  uint64_t count = small + (t < extra ? 1 : 0);
  *stride = int64_t(trip);
  if (count == 0) {
    *lower = hi + 1; // nothing for this thread
    *last = 0;
    return;
  }
  *lower = begin;
  *upper = begin + count - 1;
  *last = *upper == hi;
}

void mrlang_kmpc_for_static_fini(void *, int32_t) {}
void mrlang_kmpc_barrier(void *, int32_t) {} // each region holds one loop and ends after it
int32_t mrlang_kmpc_global_thread_num(void *) { return threadNum(); }

} // extern "C"
