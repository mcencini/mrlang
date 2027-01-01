/* How many threads a block should have on the card at hand.
 *
 * A processor of a card keeps many threads under way and turns to another
 * warp (32 threads) whenever one waits.  How many it can hold follows from its
 * registers (estimated in four parts, given out by eights to a
 * thread; those of a warp lie in one part), from the registers a kernel takes, which
 * the driver's compiler decides for each card, and from what the card's generation
 * can keep track of.  Threads come in whole blocks: a kernel of 176 registers has
 * room for two warps in each part, a block of 256 threads or two of 128.
 *
 * C, for driver.c; C++ with nvcc has `Fitted` as well, for the kernels written
 * by hand.  The fallback limits are those of the CUDA programming guide,
 * "Compute Capabilities". Query each available attribute for live launches. */
#ifndef MRLANG_CUDA_FITTED_H
#define MRLANG_CUDA_FITTED_H

#include <stdint.h>

enum { MRLANG_WARP = 32, MRLANG_FILE_REGISTERS = 65536, MRLANG_FILE_PARTS = 4 };

/* What a processor of a card can hold at once. */
typedef struct {
  int warps, blocks;
  int shared; /* bytes of shared memory */
  int file;   /* 32-bit registers per multiprocessor */
  int optin;  /* dynamic shared bytes per block, 0 if unavailable */
  int reserved; /* shared bytes the driver keeps per block, 0 if unavailable */
} mrlang_limits;

static inline mrlang_limits mrlang_limits_of(int major, int minor) {
  const int at = 10 * major + minor;
  mrlang_limits l = {48, 16, 100 << 10, MRLANG_FILE_REGISTERS, 0, 0}; /* 8.6, and cards not known */
  if (at < 75)
    l.warps = 64, l.blocks = 32, l.shared = (at == 70 || at == 72 ? 96 : 64) << 10;
  else if (at == 75)
    l.warps = 32, l.shared = 64 << 10;
  else if (at == 80)
    l.warps = 64, l.blocks = 32, l.shared = 164 << 10;
  else if (at == 87)
    l.shared = 164 << 10;
  else if (at == 89 || (at >= 120 && at < 130))
    l.blocks = 24;
  else if (at == 110)
    l.blocks = 24, l.shared = 228 << 10;
  else if (at == 90 || at == 100 || at == 103)
    l.warps = 64, l.blocks = 32, l.shared = 228 << 10;
  else if (at == 107)
    l.warps = 32, l.shared = 328 << 10;
  return l;
}

/* CUdevice_attribute and cudaDeviceAttr use the same numbers here.
 * Newer attributes can fail independently with an older driver. */
typedef int (*mrlang_attribute)(int *, int, int);
static inline mrlang_limits mrlang_queried_limits(int major, int minor, int device,
                                                 mrlang_attribute get) {
  mrlang_limits l = mrlang_limits_of(major, minor);
  int n;
  if (!get(&n, 39, device) && n >= MRLANG_WARP) /* MAX_THREADS_PER_MULTIPROCESSOR */
    l.warps = n / MRLANG_WARP;
  if (!get(&n, 81, device) && n > 0) /* MAX_SHARED_MEMORY_PER_MULTIPROCESSOR */
    l.shared = n;
  if (!get(&n, 82, device) && n > 0) /* MAX_REGISTERS_PER_MULTIPROCESSOR */
    l.file = n;
  if (!get(&n, 97, device) && n > 0) /* MAX_SHARED_MEMORY_PER_BLOCK_OPTIN */
    l.optin = n;
  if (!get(&n, 111, device) && n >= 0) /* RESERVED_SHARED_MEMORY_PER_BLOCK */
    l.reserved = n;
  if (!get(&n, 106, device) && n > 0) /* MAX_BLOCKS_PER_MULTIPROCESSOR */
    l.blocks = n;
  return l;
}

#if defined(__CUDACC__) && !defined(MRLANG_CARD_ON_HOST)
#include <cuda_runtime.h>
static inline int mrlang_get_attribute(int *out, int what, int device) {
  if (cudaSuccess == cudaDeviceGetAttribute(out, (enum cudaDeviceAttr)what, device))
    return 0;
  cudaGetLastError();
  return 1;
}
static inline mrlang_limits mrlang_runtime_limits(int major, int minor, int device) {
  return mrlang_queried_limits(major, minor, device, mrlang_get_attribute);
}
#else
static inline mrlang_limits mrlang_runtime_limits(int major, int minor, int device) {
  (void)device;
  return mrlang_limits_of(major, minor);
}
#endif

/* Estimated allocation granularity is separate from the queried capacity. */
static inline int mrlang_warps_fit(mrlang_limits l, int registers) {
  const int warp = MRLANG_WARP * ((registers + 7) / 8 * 8);
  return MRLANG_FILE_PARTS * (l.file / MRLANG_FILE_PARTS / warp);
}

/* Shared memory available to whole blocks, including driver overhead. */
static inline int mrlang_shared_blocks(mrlang_limits l, int64_t shared) {
  if (shared < 0 || shared > l.shared || (l.optin > 0 && shared > l.optin))
    return 0;
  shared += l.reserved;
  return shared > 0 && l.shared / shared < l.blocks ? (int)(l.shared / shared) : l.blocks;
}

/* Warps a processor holds in whole blocks of `threads` with `shared` bytes. */
static inline int mrlang_warps_held(mrlang_limits l, int registers, int threads,
                                    int64_t shared) {
  int held = mrlang_warps_fit(l, registers);
  held = held < l.warps ? held : l.warps;
  int64_t blocks = held / (threads / MRLANG_WARP);
  const int room = mrlang_shared_blocks(l, shared);
  blocks = blocks < room ? blocks : room;
  return (int)blocks * (threads / MRLANG_WARP);
}

/* The threads of a block for a kernel written for `given` of them, that uses
 * no shared memory: the largest size, `given` first, that uses at least nine
 * tenths of what is possible.  Where that leaves fewer than two and a half
 * blocks a processor, some would have twice the work of others, and blocks are
 * halved, as in the line kernels (lines/lines.cuh). */
static inline int64_t mrlang_fitted_block(mrlang_limits l, int64_t total, int64_t given,
                                          int registers, int most, int processors) {
  if (given < MRLANG_WARP || given % MRLANG_WARP || registers <= 0)
    return given; /* not a block of whole warps, or nothing is known */
  int64_t chosen = given;
  int best = 0;
  for (int64_t t = MRLANG_WARP; t <= given; t += t)
    if (t <= most && mrlang_warps_held(l, registers, (int)t, 0) > best)
      best = mrlang_warps_held(l, registers, (int)t, 0);
  while (chosen > MRLANG_WARP && (chosen / 2) % MRLANG_WARP == 0 &&
         (chosen > most || 10 * mrlang_warps_held(l, registers, (int)chosen, 0) < 9 * best))
    chosen /= 2;
  while (chosen > MRLANG_WARP && (chosen / 2) % MRLANG_WARP == 0 &&
         2 * total < 5 * processors * chosen)
    chosen /= 2;
  return chosen;
}

#if (defined(__CUDACC__) || defined(MRLANG_CARD_ON_HOST)) && defined(__cplusplus)
#include <cuda_runtime.h>

namespace mrlang {

/// A kernel on the current card.  Nothing is known (`registers` 0) where the
/// driver does not answer; then the sizes stay as they are written.
struct Fitted {
  mrlang_limits limits = {};
  int registers = 0, most = 0, processors = 0;

  Fitted() = default;
  template <class K> explicit Fitted(K *kernel) {
    int device = 0, major = 0, minor = 0;
    cudaFuncAttributes a;
    if (cudaFuncGetAttributes(&a, reinterpret_cast<const void *>(kernel)) || cudaGetDevice(&device) ||
        cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, device) ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device)) {
      cudaGetLastError(); // the launch itself reports what is wrong
      return;
    }
    limits = mrlang_runtime_limits(major, minor, device);
    registers = a.numRegs, most = a.maxThreadsPerBlock;
  }

  /// Threads to a block for `total` of them, at most `given`.
  int block(int64_t total, int given) const {
    return int(mrlang_fitted_block(limits, total, given, registers, most, processors));
  }

  /// `less` or `more` threads to a block, each doing one entry of a row of
  /// `row` with shared(threads) bytes: the one with more entries under way.
  template <class F> int span(int64_t row, int less, int more, F shared) const {
    if (!registers || more > most)
      return less;
    const auto under_way = [&](int t) {
      return double(mrlang_warps_held(limits, registers, t, shared(t))) * row /
             double((row + t - 1) / t * t);
    };
    return under_way(more) > under_way(less) ? more : less;
  }
};

} // namespace mrlang
#endif
#endif
