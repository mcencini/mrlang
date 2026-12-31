// CPU development probe. Included only in a private copy of the lines library.
// Reset and read on the caller between synchronous public operations.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>

namespace cpu_waits {
enum Key { regions, region_ns, callbacks, busy_ns, checks, stalls, wait_ns,
           transforms, fft_bytes, scratch_requested, keys };

struct alignas(128) Slot {
  uint64_t value[keys]{};
  bool inside = false;
};
inline Slot slots[128];
inline std::atomic<unsigned> used{0};

inline Slot &local() {
  thread_local unsigned i = used.fetch_add(1, std::memory_order_relaxed);
  if (i >= 128)
    std::abort();
  return slots[i];
}

inline uint64_t now() {
  using namespace std::chrono;
  return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

// A coil worker can run serial subregions. Count only the outer team.
struct Span {
  Slot &s = local();
  const bool worker, outer;
  const uint64_t start;

  explicit Span(bool work)
      : worker(work), outer(!s.inside), start(outer ? now() : 0) {
    if (worker)
      s.inside = true;
  }
  ~Span() {
    if (outer) {
      s.value[worker ? busy_ns : region_ns] += now() - start;
      ++s.value[worker ? callbacks : regions];
      if (worker)
        s.inside = false;
    }
  }
};

struct Wait {
  uint64_t start = 0;
  Wait() { ++local().value[checks]; }
  void blocked() { start = now(); }
  ~Wait() {
    if (start) {
      local().value[wait_ns] += now() - start;
      ++local().value[stalls];
    }
  }
};
} // namespace cpu_waits
