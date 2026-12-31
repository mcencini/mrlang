// Counts what kernels on the processor read and write in the card's memory: linked
// beside code compiled with -fsanitize-coverage=func,trace-loads,trace-stores (clang),
// which calls these for every load and store that the optimizer left. An address in one
// of the arrays that were named (`count_array`) or allocated by the kernels
// themselves is the card's memory; all others are shared memory or a thread's own.
// Besides, how much of it a launch touches at all, number by number: what a card has to
// move if its cache keeps all that is read once more.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

extern "C" {
extern int card_launches; // cuda_lines.h

namespace {
constexpr int ARRAYS = 32, LAUNCHES = 4096, PIECE = 2; // a bfloat16
struct Array {
  uintptr_t from, to;
} arrays[ARRAYS];
std::atomic<int> held{0};
std::atomic<uint64_t> total[LAUNCHES][ARRAYS][2];

// Which pieces of an array the launch at work has read and has written.
using Bits = std::unique_ptr<std::atomic<uint64_t>[]>;
Bits touched[ARRAYS][2];
std::atomic<uint64_t> pieces[LAUNCHES][ARRAYS][2];
size_t words(int a) {
  return (arrays[a].to - arrays[a].from + PIECE - 1) / PIECE / 64 + 1;
}
void piece(int a, uintptr_t p, int write) {
  const size_t k = (p - arrays[a].from) / PIECE;
  auto &word = touched[a][write][k / 64];
  const uint64_t bit = uint64_t(1) << k % 64;
  if (!write && touched[a][1][k / 64].load(std::memory_order_relaxed) & bit) return;
  if (!(word.load(std::memory_order_relaxed) & bit) &&
      !(word.fetch_or(bit, std::memory_order_relaxed) & bit))
    pieces[std::min(card_launches, LAUNCHES - 1)][a][write].fetch_add(
        1, std::memory_order_relaxed);
}

struct Mine { // a thread's own, added up when it or its launch ends
  uint64_t bytes[ARRAYS][2] = {};
  int last = 0;
  ~Mine() { add(); }
  void add() {
    const int launch = std::min(card_launches, LAUNCHES - 1);
    for (int a = 0; a < held; ++a)
      for (int w = 0; w < 2; ++w)
        if (bytes[a][w]) total[launch][a][w] += std::exchange(bytes[a][w], 0);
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
  for (int k = 0; a < many && k < bytes; k += PIECE) piece(a, p + k, write);
}
} // namespace

#define SHOWN __attribute__((visibility("default")))
/// The number of an array of the card's from now on, or -1 where there are too many.
SHOWN int count_array(const void *at, size_t bytes) {
  const int a = held;
  if (a == ARRAYS) return -1;
  arrays[a] = {uintptr_t(at), uintptr_t(at) + bytes};
  for (Bits &bits : touched[a]) bits.reset(new std::atomic<uint64_t>[words(a)]());
  return ++held, a;
}
/// The end of a launch, whose threads may have taken turns on the caller's (`fibers`).
SHOWN void count_ended() {
  mine.add();
  for (int a = 0; a < held; ++a)
    for (Bits &bits : touched[a])
      std::fill_n(bits.get(), words(a), 0);
}
/// Bytes that are cleared, by the launch before.
SHOWN void count_set(const void *at, size_t bytes) {
  const uintptr_t p = uintptr_t(at);
  for (int a = 0; a < held; ++a)
    if (p >= arrays[a].from && p < arrays[a].to)
      total[std::min(card_launches, LAUNCHES - 1)][a][1] += bytes,
          pieces[std::min(card_launches, LAUNCHES - 1)][a][1] += bytes / PIECE;
}
/// Bytes read and written by launch and array; launches count from 1,
/// and 0 has what was cleared before the first.
SHOWN uint64_t count_of(int launch, int array, int write) {
  return launch < LAUNCHES ? total[launch][array][write].load() : 0;
}
/// The same of what it touches, each piece once and not read where it was just written.
SHOWN uint64_t count_touched(int launch, int array, int write) {
  return launch < LAUNCHES ? pieces[launch][array][write].load() * PIECE : 0;
}
SHOWN int count_arrays() { return held; }
SHOWN int count_bytes(int array) { return int(arrays[array].to - arrays[array].from); }
SHOWN void count_forget() {
  held = 0, card_launches = 0;
  for (auto &launch : total)
    for (auto &array : launch) array[0] = array[1] = 0;
  for (auto &launch : pieces)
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
