// Working memory of compiled CPU code.
//
// A kernel takes its temporaries at the start of a call and gives them back at
// its end.  Straight from malloc, large ones come as fresh pages each time:
// every page is cleared and mapped at its first touch, up to a third of a
// call's time (a solve calls the same kernel again and again).  So a few
// blocks are kept from one call to the next, up to a bound small beside any
// volume that matters, and larger ones ask for pages of 2 MiB, which take one
// fault where 512 were.
//
// The build points the malloc and free of compiled code here
// (src/mrlang/_compile.py).

#include "mrlang_runtime.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <limits>
#ifdef __linux__
#include <sys/mman.h>
#endif

namespace {

constexpr size_t kPage = size_t(2) << 20;
// Before what the caller gets, which starts at the border of a cache line: else a register
// as wide as a line is read from two of them, every time.  malloc's large blocks start 16
// bytes behind one.
constexpr size_t kLine = 64, kHeader = kLine;
constexpr size_t kSmall = 256 * 1024;  // malloc keeps those itself
constexpr int kSlots = 64;

// The most that is kept while no kernel runs.
std::atomic<uint64_t> g_most{uint64_t(256) << 20};

struct Block {
  void *base;
  size_t size; // of the whole, header included; 0 for a small one
};

struct Lock {
  static std::atomic_flag flag;
  Lock() {
    while (flag.test_and_set(std::memory_order_acquire)) {
    }
  }
  ~Lock() { flag.clear(std::memory_order_release); }
};
std::atomic_flag Lock::flag = ATOMIC_FLAG_INIT;

// Oldest first.
Block g_kept[kSlots];
int g_count = 0;
uint64_t g_bytes = 0;

Block remove(int i) {
  Block b = g_kept[i];
  g_bytes -= b.size;
  for (--g_count; i < g_count; ++i)
    g_kept[i] = g_kept[i + 1];
  return b;
}

void *fresh(size_t size) {
#ifdef __linux__
  void *base = nullptr;
  if (size >= 2 * kPage && posix_memalign(&base, kPage, size) == 0) {
    madvise(base, size, MADV_HUGEPAGE); // a wish: it may well fail
    return base;
  }
#endif
  return std::malloc(size);
}

} // namespace

extern "C" {

void *mrlang_take(uint64_t bytes) {
  // Refuse an unrepresentable payload and header before narrowing or adding.
  if (bytes > std::numeric_limits<size_t>::max() - kHeader - kLine)
    return nullptr;
  size_t size = size_t(bytes) + kHeader + kLine;
  Block found{nullptr, 0};
  if (size >= kSmall) {
    Lock lock;
    int best = -1;
    for (int i = 0; i < g_count; ++i)
      if (g_kept[i].size >= size && g_kept[i].size - size <= size / 4 &&
          (best < 0 || g_kept[i].size < g_kept[best].size))
        best = i;
    if (best >= 0)
      found = remove(best);
  }
  if (!found.base) {
    found.base = fresh(size);
    found.size = size >= kSmall ? size : 0;
    if (!found.base) { // what is kept may be what is missing
      mrlang_give_back();
      found.base = fresh(size);
    }
    if (!found.base)
      return nullptr;
  }
  const uintptr_t end = reinterpret_cast<uintptr_t>(found.base) + kHeader + kLine - 1;
  char *const data = reinterpret_cast<char *>(end / kLine * kLine);
  *reinterpret_cast<Block *>(data - kHeader) = found;
  return data;
}

void mrlang_give(void *data) {
  if (!data)
    return;
  Block b = *reinterpret_cast<Block *>(static_cast<char *>(data) - kHeader);
  const uint64_t most = g_most.load(std::memory_order_relaxed);
  if (b.size == 0 || b.size > most) {
    std::free(b.base);
    return;
  }
  Block out[kSlots]; // what goes, the longest unused first
  int n = 0;
  {
    Lock lock;
    while (g_count > 0 && (g_count == kSlots || g_bytes + b.size > most))
      out[n++] = remove(0);
    g_kept[g_count++] = b;
    g_bytes += b.size;
  }
  for (int i = 0; i < n; ++i)
    std::free(out[i].base);
}

uint64_t mrlang_give_back(void) {
  Block out[kSlots];
  int n = 0;
  uint64_t bytes = 0;
  {
    Lock lock;
    while (g_count > 0) {
      out[n] = remove(g_count - 1);
      bytes += out[n++].size;
    }
  }
  for (int i = 0; i < n; ++i)
    std::free(out[i].base);
  return bytes;
}

uint64_t mrlang_keep_at_most(uint64_t bytes) {
  const uint64_t was = g_most.exchange(bytes);
  if (bytes < was)
    mrlang_give_back();
  return was;
}

} // extern "C"
