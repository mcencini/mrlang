// Compile Last::total's __CUDA_ARCH__ publication branch on the host.
// Model only the double atomicAdd intrinsic, with one lock per address.
// Each thread gets a private address window, so a regression to plain +=
// fails the trace check without introducing a data race in this test.
#include <array>
#include <cstring>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
constexpr unsigned capacity = 8;
struct Slot {
  std::mutex lock;
  double value = 0;
  std::vector<unsigned> order;
  std::vector<double> reads;
};

thread_local unsigned leader;
thread_local std::array<double, capacity> window;
thread_local Slot *bank;
thread_local unsigned width;

double atomicAdd(double *p, double x) {
  const auto i = p - window.data();
  if (i < 0 || i >= width || x != double(1u << leader))
    throw std::runtime_error("incorrect publication");
  auto &slot = bank[i];
  std::lock_guard<std::mutex> hold(slot.lock);
  const auto old = slot.value;
  slot.value += x;
  slot.order.push_back(leader);
  slot.reads.push_back(old);
  return old;
}

// Required by the device BF16 reader in the same header.
float __uint_as_float(unsigned bits) {
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}
} // namespace

#include "cuda/lines/climb.h"
#define __CUDA_ARCH__ 800
#include "cuda/lines/lines.cuh"
#undef __CUDA_ARCH__

static void trial(unsigned count, unsigned blocks, bool reverse) {
  std::array<Slot, capacity> slots;
  std::vector<std::thread> leaders;
  for (unsigned j = 0; j < blocks; ++j) {
    leaders.emplace_back([&, j] {
      leader = reverse ? blocks - 1 - j : j;
      bank = slots.data();
      width = count;
      mrlang_lines::cplx input{};
      mrlang_lines::Last last{};
      last.p = &input;
      last.parts = window.data();
      last.count = count;
      double room;
      last.total(double(1u << leader), &room, leader, 0, 1);
    });
  }
  for (auto &t : leaders)
    t.join();

  // Serialize the per-address logs only after all leaders have finished.
  // Powers of two make every contributing subset distinguishable exactly.
  std::cout << "example : checks " << capacity << ' ' << count << ' ' << blocks << " [";
  bool first = true;
  for (unsigned i = 0; i < count; ++i) {
    double expected = 0;
    for (unsigned b = i; b < blocks; b += count)
      expected += double(1u << b);
    if (slots[i].value != expected)
      throw std::runtime_error("missing or misplaced atomic addition");
    const auto &order = slots[i].order;
    double previous = 0;
    for (unsigned k = 0; k < order.size(); ++k) {
      if (slots[i].reads[k] != previous)
        throw std::runtime_error("stale read in modification order");
      previous += double(1u << order[k]);
      std::cout << (first ? "" : ", ") << "⟨" << order[k] << ", " << i << ", [";
      for (unsigned j = k; j > 0; --j)
        std::cout << (j == k ? "" : ", ") << order[j - 1];
      std::cout << "], true⟩";
      first = false;
    }
  }
  std::cout << "] := by decide\n";
}

int main() {
  std::cout << "import MriVerification.PassAtomic\nopen MriVerification.PassAtomic\n";
  for (unsigned n : {1u, 2u, 3u, 5u, 8u})
    for (unsigned blocks : {1u, 5u, 11u})
      for (bool reverse : {false, true})
        trial(n, blocks, reverse);
}
