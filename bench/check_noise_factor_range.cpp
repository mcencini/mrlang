// Standalone range controls for runtime/moments.h, no package or device timing.
// g++ -std=c++17 -O2 -ffp-contract=off -fsanitize=undefined \
//     bench/check_noise_factor_range.cpp -o /tmp/noise-range && /tmp/noise-range
#include "../runtime/moments.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <initializer_list>

using namespace mrlang_moments;

static Draw one(float *out, const float *factor, float scale, int parts) {
  Draw d{};
  d.out = out;
  d.factor = factor;
  d.outer = d.inner = d.C = d.channels = 1;
  d.parts = parts;
  d.by = scale;
  d.seed = 7; // fixed independent arithmetic control, not a campaign seed
  return d;
}

static void back(int parts, float l, float s, float g, bool good) {
  const float factor[] = {l, 0};
  float out[] = {g, -g};
  Draw d = one(out, factor, s, parts);
  back_place(d, 0);
  const float reference = float(double(l) * double(s) * double(g));
  assert(std::isfinite(reference) && reference != 0);
  const float variance = float(double(reference) * reference);
  assert(std::isfinite(variance) && variance != 0);
  for (int p = 0; p < parts; ++p) {
    const float expected = p ? -reference : reference;
    if (good)
      assert(out[p] == expected);
    else
      assert(!std::isfinite(out[p]) || out[p] == 0);
  }
  std::printf("back parts=%d l=%a s=%a g=%a got=%a ref=%a variance=%a\n",
              parts, l, s, g, out[0], reference, variance);
}

static int forward(int parts, float l, float s, bool good) {
  const float factor[] = {l, 0};
  int failures = 0;
  for (uint64_t number = 0; number < 64; ++number) {
    float out[2]{}, unit[2]{};
    Draw a = one(out, factor, s, parts), b = one(unit, nullptr, 1, parts);
    a.number = b.number = number;
    draw_place(a, key_of(a), 0);
    draw_place(b, key_of(b), 0);
    for (int p = 0; p < parts; ++p) {
      const float ref = float(double(s) * double(l) * double(unit[p]));
      assert(std::isfinite(ref));
      if (!std::isfinite(out[p])) {
        assert(!good);
        ++failures;
      } else {
        assert(out[p] == ref);
      }
    }
  }
  if (!good) assert(failures > 0);
  std::printf("forward parts=%d l=%a s=%a nonfinite=%d/%d\n",
              parts, l, s, failures, 64 * parts);
  return failures;
}

int main() {
  for (int parts : {1, 2}) {
    back(parts, 0x1p-10f, 0x1p10f, 0x1p5f, true);
    back(parts, 0x1p-100f, 0x1p100f, 0x1p40f, false);
    back(parts, 0x1p100f, 0x1p-100f, 0x1p-60f, false);
    forward(parts, 0x1p10f, 0x1p-10f, true);
    forward(parts, 0x1p127f, 0x1p-100f, false);
  }
}
