// Exercise the solver's actual CG loop, LINES dispatch and both Turn
// variants. Record submissions on one queue. Device FIFO is a Lean hypothesis.
#include "solvers.h"

#include <array>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
using namespace mrlang_solvers;

void require(bool ok) {
  if (!ok)
    throw std::runtime_error("unexpected CG submission");
}

// Single publishing launch, two kinds of declined fusion, and an older
// fused kernel that handled lam but did not know about differences.
enum Path { Fused, Plain, Stencil, Legacy };
constexpr int width = 256, entries = 2 * width + 1;
constexpr int blocks = (entries + width - 1) / width;
using Image = std::array<cx, entries>;

struct Probe : Passes<Probe> {
  Path path;
  std::array<double, blocks> pq{};
  unsigned tick = 0;
  std::vector<unsigned> clears, launches, replacements, reductions, turns;
  std::vector<int> writes;

  void clear(int slot, int n) {
    require(slot == PQ && n == 1);
    pq.fill(0);
    clears.push_back(tick++);
  }
  double *parts(int slot, int64_t n, int32_t &count) {
    require(slot == PQ && n == entries);
    count = blocks;
    return pq.data();
  }

  // Serial replay of block-private stores with a partial final block.
  template <class F> void replace(F entry) {
    replacements.push_back(tick++);
    for (int b = blocks - 1; b >= 0; --b) {
      double sum = 0;
      for (int i = b * width; i < (b + 1) * width && i < entries; ++i)
        entry(i, &sum);
      pq[b] = sum;
      writes.push_back(b);
    }
  }

  template <class P> void near(P pass, const Grid &grid, int64_t n, int slot) {
    if constexpr (std::is_same_v<P, NearCurvature<1, false>>) {
      require((path == Legacy || path == Stencil) && n == entries && slot == PQ);
      require(pass.lam == (path == Legacy ? 0 : 3) && pass.rho == 2);
      replace([&](int i, double *sum) {
        Near<1> beside;
        beside.set(0, i, grid);
        pass(i, beside, sum);
      });
    } else {
      throw std::logic_error("unexpected stencil");
    }
  }

  template <class P>
  void run(P pass, int64_t n, std::array<int, P::In> in, std::array<int, P::Out> out, bool add) {
    require(n == entries && !add);
    if constexpr (std::is_same_v<P, Curvature<false, true>>) {
      require(path == Plain && out[0] == PQ && pass.lam == 3);
      replace([&](int i, double *sum) { pass(i, sum); });
      return;
    } else if constexpr (std::is_same_v<P, Start>) {
      ++tick;
      return;
    } else if constexpr (std::is_same_v<P, Reduce>) {
      require(in[1] == PQ);
      reductions.push_back(tick++);
    } else if constexpr (std::is_same_v<P, Turn<false>> || std::is_same_v<P, Turn<true>>) {
      require(in[1] == PQ);
      turns.push_back(tick++);
    } else {
      throw std::logic_error("unexpected pass");
    }
    // p = [3,1,...,1], K = I, lam = 3. Two jumps of size 2 in
    // periodic G add rho * 8 to the dot product on the stencil paths.
    const int extra = path == Legacy || path == Stencil ? 16 : 0;
    require(std::accumulate(pq.begin(), pq.end(), 0.) == 4 * (entries + 8) + extra);
  }
  void *queue() { return this; }
  template <class F> int ordered(const Step &step, F run) {
    require(step.kind == LINES);
    const auto before = launches.size();
    const int status = run(queue());
    require(launches.size() == before + 1);
    return status;
  }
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
  template <class... T> void carry(T...) { throw std::logic_error("carry"); }
};

// The generated library gets the stream and Ends through separate hooks.
Probe v;
Ends out{};
bool queued, bound;
int publish(int64_t p, int64_t, int64_t q, int64_t) {
  require(queued && bound && out.p == reinterpret_cast<void *>(p));
  require(out.parts == v.pq.data() && out.count == blocks && !out.done && !out.knows);
  require(out.lam == 3 && bool(out.grid) == (v.path == Legacy || v.path == Stencil));
  v.launches.push_back(v.tick++);
  const auto *from = reinterpret_cast<const cx *>(p);
  auto *to = reinterpret_cast<cx *>(q);
  out.done = v.path == Fused || v.path == Legacy;
  for (int i = 0; i < entries; ++i) {
    to[i] = out.done ? real(4) * from[i] : from[i];
    if (out.done)
      out.parts[i / width] += dot<double>(from[i], to[i]);
  }
  queued = bound = false;
  return mrlang_lines_call::DONE;
}

void check(Path path) {
  v = Probe{};
  v.path = path;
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
  Image x{}, r{}, p{}, q{};
  p.fill({1, 0});
  p[0].x = 3;
  void *buffers[] = {x.data(), r.data(), p.data(), q.data()};
  Program normal{&step, buffers, nullptr, nullptr, 1, &out};
  System system{};
  system.normal = &normal;
  system.lam = 3;
  Grid grid{};
  if (path == Legacy || path == Stencil) {
    grid.rank = grid.stride[0] = 1;
    grid.size[0] = entries;
    grid.scale[0] = grid.times[0] = 1;
    system.grid = &grid;
    system.rho = 2;
  }
  constexpr unsigned rounds = 3;
  require(cg(v, system, entries, READY, 0, rounds, 1) == rounds);
  require(ran[0] == rounds && ran[1] == 0 && !out.parts);
  const unsigned clears = path == Legacy ? 2 : 1;
  require(v.clears.size() == rounds * clears && v.launches.size() == rounds &&
          v.reductions.size() == rounds && v.turns.size() == rounds);
  require(v.replacements.size() == (path == Fused ? 0 : rounds));
  require(v.writes.size() == blocks * v.replacements.size());
  for (unsigned i = 0; i < rounds; ++i) {
    const unsigned start = v.clears[clears * i];
    if (path == Fused) {
      std::cout << "example : valid [] ⟨(0," << start << "), (0," << v.launches[i];
    } else {
      std::cout << "example : covers " << v.pq.size() << " " << blocks << " " << blocks << " "
                << blocks << " [";
      for (int b = 0; b < blocks; ++b)
        std::cout << (b ? "," : "") << v.writes[i * blocks + b];
      std::cout << "] := by decide\nexample : validRetry [] " << std::boolalpha << (path == Legacy)
                << " ⟨(0," << start << "), (0," << v.launches[i] << "), ⟨(0,"
                << v.clears[clears * (i + 1) - 1] << "), (0," << v.replacements[i];
    }
    std::cout << "), (0," << v.reductions[i] << "), (0," << v.turns[i] << ")⟩"
              << (path == Fused ? "" : "⟩") << " := by decide\n";
    if (i)
      std::cout << "example : link [] (0," << v.turns[i - 1] << ") (0," << start
                << ") := by decide\n";
  }
}
} // namespace

int main() {
  std::cout << "import MriVerification.PassFallback\n"
               "open MriVerification.PassOrdering MriVerification.PassFallback\n";
  for (auto path : {Fused, Plain, Stencil, Legacy})
    check(path);
}
