// Exercise the solver's actual CG loop, LINES dispatch and both Turn
// variants. Record submissions only. Device FIFO is a Lean hypothesis.
#include "solvers.h"

#include <array>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
using namespace mrlang_solvers;

void require(bool ok) {
  if (!ok)
    throw std::runtime_error("unexpected fused CG submission");
}

struct Probe : Passes<Probe> {
  double pq;
  unsigned tick = 0;
  std::vector<unsigned> clears, launches, reductions, turns;

  void clear(int slot, int n) {
    require(slot == PQ && n == 1);
    clears.push_back(tick++);
  }
  double *parts(int slot, int64_t, int32_t &count) {
    require(slot == PQ);
    count = 1;
    return &pq;
  }
  template <class P>
  void run(P, int64_t, std::array<int, P::In> in, std::array<int, P::Out>, bool) {
    if constexpr (std::is_same_v<P, Reduce>) {
      require(in[1] == PQ);
      reductions.push_back(tick);
    } else if constexpr (std::is_same_v<P, Turn<false>> || std::is_same_v<P, Turn<true>>) {
      require(in[1] == PQ);
      turns.push_back(tick);
    } else {
      require(std::is_same_v<P, Start>);
    }
    ++tick;
  }
  void *queue() { return this; }
  bool joins(const Program &, int32_t, int32_t) { return false; }
  struct Scope { ~Scope() {} };
  Scope trips(const Program &) { return {}; }
  Scope alone() { return {}; }
  bool failed = false;
  void flush() {}
  int spread(const Step &, const void *, void *) { throw std::logic_error("spread"); }
  void same(int, int) { throw std::logic_error("same"); }
  void read(int, int, double *) { throw std::logic_error("read"); }
  void zero(void *, int64_t) { throw std::logic_error("zero"); }
  template <class... T> void near(T...) { throw std::logic_error("near"); }
  template <class... T> void carry(T...) { throw std::logic_error("carry"); }
};

// The generated library gets the stream and Ends through separate hooks.
Probe v;
Ends out{};
bool queued, bound;
int publish(int64_t p, int64_t, int64_t, int64_t) {
  require(queued && bound && out.p == reinterpret_cast<void *>(p));
  require(out.parts == &v.pq && out.count == 1 && !out.done);
  v.launches.push_back(v.tick++);
  out.done = 1;
  queued = bound = false;
  return mrlang_lines_call::DONE;
}
} // namespace

int main() {
  mrlang_lines_call::Way way{};
  way.fn = reinterpret_cast<void *>(&publish);
  way.stream = [](void *s) { queued = s == &v; };
  way.ends = [](void *e) { bound = e == &out; };
  int64_t ran[2]{}, args[4]{};
  mrlang_lines_call::Lines lines{};
  lines.ways = &way;
  lines.count = 1;
  lines.ran = ran;
  Step step{};
  step.kind = LINES;
  step.in = INPUT;
  step.out = OUTPUT;
  step.args = args;
  step.output_slot = 2;
  step.count = 4;
  step.fn = &lines;
  cx x{}, r{}, p{}, q{};
  void *buffers[] = {&x, &r, &p, &q};
  Program normal{&step, buffers, nullptr, nullptr, 1, &out};
  System system{};
  system.normal = &normal;
  constexpr unsigned rounds = 3;
  require(cg(v, system, 1, READY, 0, rounds, 1) == rounds);
  require(ran[0] == rounds && ran[1] == 0 && !out.parts);
  require(v.clears.size() == rounds && v.launches.size() == rounds &&
          v.reductions.size() == rounds && v.turns.size() == rounds);
  std::cout << "import MriVerification.PassOrdering\nopen MriVerification.PassOrdering\n";
  for (unsigned i = 0; i < rounds; ++i) {
    std::cout << "example : valid [] ⟨(0," << v.clears[i] << "), (0," << v.launches[i]
              << "), (0," << v.reductions[i] << "), (0," << v.turns[i] << ")⟩ := by decide\n";
    if (i)
      std::cout << "example : link [] (0," << v.turns[i - 1] << ") (0," << v.clears[i]
                << ") := by decide\n";
  }
}
