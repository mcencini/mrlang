// The transposes of finite differences that write into the sums behind them, against the
// same passes and sums one after the other, and which sums may be taken along.
#include "runtime/layers.h"

#include <iostream>
#include <random>
#include <stdexcept>

namespace {
using namespace mrlang_solvers;
using Array = std::vector<cx>;

std::mt19937_64 rng;
double number() { return std::uniform_real_distribution<double>(-1, 1)(rng); }
Array filled(int64_t n) {
  Array a(n);
  for (cx &v : a)
    v = {real(number()), real(number())};
  return a;
}
void require(bool condition, const char *why) {
  if (!condition)
    throw std::runtime_error(why);
}

/// Every entry of a pass, one after the other.
struct Plain {
  template <class P> void near(P pass, const Grid &grid, int64_t n, int) {
    double none = 0;
    for (int64_t i = 0; i < n; ++i) {
      Near<P::Rank> near;
      for (int k = 0; k < P::Rank; ++k)
        near.set(k, i / grid.stride[k] % grid.size[k], grid);
      pass(i, near, &none);
    }
  }
};

double off(const Array &a, const Array &b) {
  double most = 0;
  for (size_t i = 0; i < a.size(); ++i)
    most = std::max({most, std::fabs(double(a[i].x - b[i].x)), std::fabs(double(a[i].y - b[i].y))});
  return most;
}

/// run(out): a pass that writes n entries.  `op` as the list has it, its arrays from 4 on.
template <class Run> void same(Op op, int64_t n, int others, bool in_dual, Run run) {
  Array first = filled(n), second = filled(n), made(n), other(n), wrong = filled(n);
  void *buffers[8] = {first.data(), second.data(), made.data(), other.data(), wrong.data()};
  op.out = 2;
  Op sum = {};
  sum.kind = SUM, sum.terms = 3, sum.size = n;
  sum.in[0] = 0, sum.in[1] = 2, sum.in[2] = others == 2 ? 1 : 4; // 4: counts for nothing
  for (int k = 0; k < (others == 2 ? 3 : 2); ++k)
    sum.c[k] = number(), sum.d[k] = number();
  sum.out = in_dual ? 3 : 2, sum.dual = in_dual ? 2 : 3;
  for (cx &v : wrong)
    v = {NAN, NAN};

  Array want(n), beside(n);
  run(want.data());
  for (int64_t i = 0; i < n; ++i) {
    const cx s = want[i], a = first[i], b = others == 2 ? second[i] : cx{0, 0};
    want[i] = real(sum.c[1]) * s + real(sum.c[0]) * a + real(sum.c[2]) * b;
    beside[i] = real(sum.d[1]) * s + real(sum.d[0]) * a + real(sum.d[2]) * b;
  }
  Into to = {};
  require(summed_into(op, sum, n, buffers, to), "a sum that may be taken along was not");
  run(to);
  require(off(in_dual ? other : made, want) < 1e-5, "the first sum differs");
  require(off(in_dual ? made : other, beside) < 1e-5, "the second sum differs");

  // An array without a second one is an array.
  Into plain = {};
  plain.out = other.data();
  run(plain);
  run(made.data());
  require(off(other, made) == 0, "an array alone differs");

  Op no = sum;
  no.dual = -1;
  require(!summed_into(op, no, n, buffers, to), "taken with one result");
  no = sum, no.size = n + 1;
  require(!summed_into(op, no, n, buffers, to), "taken with another size");
  no = sum, no.in[1] = 1;
  require(!summed_into(op, no, n, buffers, to), "taken without the pass");
  no = sum, no.out = 0, no.dual = 1;
  require(!summed_into(op, no, n, buffers, to), "taken where the pass is kept");
  no = sum, (in_dual ? no.out : no.dual) = op.in[0];
  require(!summed_into(op, no, n, buffers, to), "taken into what the pass reads");
}
} // namespace

int main() try {
  for (int seed = 0; seed < 200; ++seed) {
    rng.seed(seed);
    Grid grid = {};
    grid.rank = 1 + seed % 4;
    int64_t n = 1;
    for (int64_t k = grid.rank; k-- > 0;) {
      grid.size[k] = 1 + int64_t(rng() % 5), grid.stride[k] = n;
      grid.scale[k] = number();
      n *= grid.size[k];
    }
    const int others = 1 + seed / 4 % 2;
    const bool in_dual = seed / 8 % 2;
    Plain v;
    const Differences<Plain> of{v, grid, n};
    const int64_t rank = grid.rank, strains = rank * (rank + 1) / 2;
    Array w = filled(n * (rank + strains));
    std::vector<real> c(n * (rank + strains));
    for (real &f : c)
      f = real(number());
    Op op = {};
    op.kind = DROP, op.in[0] = 5, op.in[1] = -1, op.factors = -1;
    const Whole held{w.data()};
    same(op, n, others, in_dual, [&](auto to) { of.drop(held, to, false); });
    same(op, n * rank, others, in_dual, [&](auto to) { of.drop(held, to, true); });
    op.kind = DIVERGE;
    const Shared<Whole> z{held, c.data(), n, n, real(number()), real(number())};
    same(op, n, others, in_dual, [&](auto to) { of.diverge(z, nullptr, to); });
    same(op, n, others, in_dual, [&](auto to) { of.diverge(z, w.data() + n * rank, to); });
    const Shared<Whole> bent{held + n * rank, c.data() + n * rank, n, n, z.both, z.of_z};
    same(op, n * rank, others, in_dual, [&](auto to) { of.pull(z, bent, to); });
  }
  std::cout << "200 grids\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << "\n";
  return 1;
}
