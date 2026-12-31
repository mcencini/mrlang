// Standalone diagnostic of the draw identity domain, not a production change.
// From the repo root: c++ -std=c++17 -O2 -ffp-contract=off -fsanitize=undefined \
// bench/check_moments_counter.cpp -o /tmp/check-counter && /tmp/check-counter
#include "../runtime/moments.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

using namespace mrlang_moments;

// A real lower triangular three-channel factor, as complex pairs.
constexpr float factor[] = {1,0, 0,0, 0,0, .25f,0, 1,0, 0,0, -.5f,0, .125f,0, 1,0};
using Buffer = std::array<float, 3 * 7 * 2>;

Buffer sample(uint64_t seed, uint64_t source, uint64_t number, int parts, bool mixed) {
  Buffer out{};
  Draw d{};
  d.out = out.data();
  d.factor = mixed ? factor : nullptr;
  d.outer = 1;
  d.inner = 7;
  d.C = d.channels = mixed ? 3 : 1;
  d.parts = parts;
  d.by = 1.f;
  d.seed = seed;
  d.source = source;
  d.number = number;
  const auto key = key_of(d);
  for (int64_t place = 0; place < d.places(); ++place)
    draw_place(d, key, place);
  return out;
}

int main() {
  constexpr uint64_t period = uint64_t{1} << 44;
  int passed = 0;
  auto check = [&](bool ok) {
    if (!ok) std::abort();
    ++passed;
  };
  for (uint64_t seed : {uint64_t{0}, uint64_t{1}, uint64_t{42}, std::numeric_limits<uint64_t>::max()})
    for (uint64_t source : {uint64_t{0}, uint64_t{17}})
      for (int parts : {1, 2})
        for (bool mixed : {false, true}) {
          auto a = sample(seed, source, 0, parts, mixed);
          auto b = sample(seed, source, period, parts, mixed);
          auto c = sample(seed, source, 1, parts, mixed);
          auto d = sample(seed, source, period + 1, parts, mixed);
          auto e = sample(seed, source, period - 1, parts, mixed);
          auto f = sample(seed, source, std::numeric_limits<uint64_t>::max(), parts, mixed);
          auto equal = [](const Buffer &x, const Buffer &y) {
            return std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
          };
          // Counter collisions, not statistical tests. Entire draws repeat bitwise.
          check(equal(a, b));
          check(equal(c, d));
          check(equal(e, f));
          // Non-alias controls, not a general independence guarantee.
          check(!equal(a, c));
          check(!equal(a, e));
          check(!equal(c, e));
        }
  std::printf("%d counter-domain controls passed (96 expected aliases, 96 non-alias controls)\n", passed);
}
