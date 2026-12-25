// Counts what kernels on the processor read and write in the card's memory: linked
// beside code compiled with -fsanitize-coverage=func,trace-loads,trace-stores (clang),
// which calls these for every load and store that the optimizer left. An address in one
// of the arrays that were named (`count_array`) or allocated by the kernels
// themselves is the card's memory; all others are shared memory or a thread's own.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

extern "C" {
extern int card_launches; // cuda_lines.h

namespace {
constexpr int ARRAYS = 32, LAUNCHES = 4096;
struct Array {
  uintptr_t from, to;
} arrays[ARRAYS];
std::atomic<int> held{0};
std::atomic<uint64_t> total[LAUNCHES][ARRAYS][2];

struct Mine { // a thread's own, added up when it ends
  uint64_t bytes[ARRAYS][2] = {};
  int last = 0;
  ~Mine() {
    const int launch = std::min(card_launches, LAUNCHES - 1);
    for (int a = 0; a < held; ++a)
      for (int w = 0; w < 2; ++w)
        if (bytes[a][w]) total[launch][a][w] += bytes[a][w];
  }
};
thread_local Mine mine;

inline void saw(const void *at, int bytes, int write) {
  const uintptr_t p = uintptr_t(at);
  const int many = held.load(std::memory_order_relaxed);
  if (!many) return;
  Mine &m = mine;
  int a = m.last;
  if (p < arrays[a].from || p >= arrays[a].to)
    for (a = 0; a < many && (p < arrays[a].from || p >= arrays[a].to); ++a) {
    }
  if (a < many) m.last = a, m.bytes[a][write] += bytes;
}
} // namespace

#define SHOWN __attribute__((visibility("default")))
/// The number of an array of the card's from now on, or -1 where there are too many.
SHOWN int count_array(const void *at, size_t bytes) {
  const int a = held;
  if (a == ARRAYS) return -1;
  arrays[a] = {uintptr_t(at), uintptr_t(at) + bytes};
  return ++held, a;
}
/// Bytes that are cleared, by the launch before.
SHOWN void count_set(const void *at, size_t bytes) {
  const uintptr_t p = uintptr_t(at);
  for (int a = 0; a < held; ++a)
    if (p >= arrays[a].from && p < arrays[a].to)
      total[std::min(card_launches, LAUNCHES - 1)][a][1] += bytes;
}
/// Bytes read and written by launch and array; launches count from 1,
/// and 0 has what was cleared before the first.
SHOWN uint64_t count_of(int launch, int array, int write) {
  return launch < LAUNCHES ? total[launch][array][write].load() : 0;
}
SHOWN int count_arrays() { return held; }
SHOWN int count_bytes(int array) { return int(arrays[array].to - arrays[array].from); }
SHOWN void count_forget() {
  held = 0, card_launches = 0;
  for (auto &launch : total)
    for (auto &array : launch) array[0] = array[1] = 0;
}

#define COUNTED(n)                                                                     \
  SHOWN void __sanitizer_cov_load##n(const void *at) { saw(at, n, 0); }                \
  SHOWN void __sanitizer_cov_store##n(const void *at) { saw(at, n, 1); }
COUNTED(1)
COUNTED(2)
COUNTED(4)
COUNTED(8)
COUNTED(16)
}
