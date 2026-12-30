// CPU correspondence for the block accumulator between asked and reduce.
// Replay serial orders of the host implementation. Calling the plain host
// += concurrently would race. The device atomic itself is not executed.
#include "common/passes.h"
#include "cuda/lines/lines.cuh"

#include <algorithm>
#include <array>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
void require(bool ok) {
  if (!ok)
    throw std::runtime_error("invalid block reduction protocol");
}

using namespace mrlang_solvers;

// A recording backend for the real solver passes. Leave guard cells on
// either side of PQ, and clear the whole slot including its unused suffix.
struct Probe : Passes<Probe> {
  static constexpr int capacity = 8;
  std::array<double, capacity + 2> memory;
  int width;
  double expected = 0;

  explicit Probe(int count) : width(count) { memory.fill(-7.); }

  void clear(int slot, int n) {
    require(slot == PQ && n == 1);
    std::fill_n(memory.data() + 1, capacity, 0.);
    std::cout << ".clear, ";
  }

  double *parts(int slot, int64_t, int32_t &count) {
    require(slot == PQ);
    count = width;
    return memory.data() + 1;
  }

  void run(Reduce pass, int64_t, std::array<int, Reduce::In> in,
           std::array<int, Reduce::Out>, bool) {
    require(in[1] == PQ && memory.front() == -7. && memory.back() == -7.);
    const double pq = std::accumulate(memory.begin() + 1, memory.begin() + 1 + width, 0.);
    require(pq == expected);
    const double values[] = {expected, pq, expected, expected};
    pass.prepare(values);
    require(pass.a == -1.);
    std::cout << ".consume";
  }
};

void check(int count, unsigned blocks) {
  Probe backend(count);
  mrlang_lines::cplx input{};
  std::vector<unsigned> order(blocks);
  std::iota(order.begin(), order.end(), 0);
  for (int generation : {1, 2}) {
    std::cout << "example : accepts " << Probe::capacity << " " << count << " " << blocks << " [";
    mrlang_lines::Ends ends{};
    ends.p = &input;
    backend.asked(ends, 1);
    const auto last = mrlang_lines::last_of(&ends, true, 0);
    require(last.p == &input && last.parts == backend.memory.data() + 1 &&
            last.count == unsigned(count));

    // Powers of two identify the blocks in each bucket, exactly in double.
    // After generation one, reuse the same storage in reverse block order.
    std::array<double, Probe::capacity> reference{};
    for (unsigned b : order) {
      const double value = generation * double(1u << b);
      double room = -1.;
      last.total(value, &room, b, 0, 1);
      reference[b % count] += value;
      require(std::equal(reference.begin(), reference.end(), last.parts));
      std::cout << ".add " << b << ", ";
    }
    backend.expected = generation * double((1u << blocks) - 1);
    backend.reduce(nullptr, nullptr, 1);
    std::cout << "] := by decide\n";
    std::reverse(order.begin(), order.end());
  }
}
} // namespace

int main() {
  std::cout << "import MriVerification.PassBlocks\nopen MriVerification.PassBlocks\n";
  for (int count : {1, 2, 3, 5, 8})
    for (unsigned blocks : {1u, 5u, 11u})
      check(count, blocks);
}
