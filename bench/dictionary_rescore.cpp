// CPU bench only. Reuse the native FP32 dot product and original-index tie rule.
#include "cpu/nearest.h"
#include <vector>

using namespace mrlang_formula;

// Use the very same compiled function on both sides of selection.
static __attribute__((noinline)) void evaluate(const float *rows, const float *s, int K,
                                               int paired, float *out) {
  if (paired)
    scores<true, true>(rows, s, K, out);
  else
    scores<false, false>(rows, s, K, out);
}

// Unit rows and signals have K real components followed by K imaginary ones if paired.
// Inputs are finite, with nonzero signals. The last retained score tests cutoff ties.
extern "C" int shortlist(const float *rows, const float *original, const float *x,
                         int count, int voxels, int K, int paired, int keep,
                         int *ids, float *rounded, float *exact) {
  if (keep < 2 || keep > GROUP || count < keep || count % GROUP)
    return 0;
  const int components = K * (1 + paired);
  std::vector<float> s(components), data(components * GROUP);
  float out[GROUP];
  for (int i = 0; i < voxels; ++i) {
    float peak = 0;
    for (int j = 0; j < components; ++j)
      peak = std::max(peak, std::abs(x[j]));
    const float by = near_one(peak);
    for (int j = 0; j < components; ++j)
      s[j] = by * x[j];
    std::fill_n(rounded, keep, -1.f);
    std::fill_n(ids, keep, -1);
    for (int base = 0; base < count; base += GROUP) {
      for (int j = 0; j < components; ++j)
        for (int k = 0; k < GROUP; ++k)
          data[j * GROUP + k] = rows[(base + k) * components + j];
      evaluate(data.data(), s.data(), K, paired, out);
      // Increasing row order. Equal scores leave the earlier ID ahead.
      for (int k = 0; k < GROUP; ++k) {
        if (out[k] <= rounded[keep - 1])
          continue;
        int pos = keep - 1;
        while (pos > 0 && out[k] > rounded[pos - 1]) {
          ids[pos] = ids[pos - 1];
          rounded[pos] = rounded[pos - 1];
          --pos;
        }
        ids[pos] = base + k;
        rounded[pos] = out[k];
      }
    }
    if (ids[keep - 1] < 0)
      return 0;
    // One padded group. Only the lanes for actual candidates are used.
    std::fill(data.begin(), data.end(), 0.f);
    for (int j = 0; j < components; ++j)
      for (int k = 0; k < keep - 1; ++k)
        data[j * GROUP + k] = original[ids[k] * components + j];
    evaluate(data.data(), s.data(), K, paired, out);
    std::copy_n(out, keep - 1, exact);
    ids += keep;
    rounded += keep;
    exact += keep - 1;
    x += components;
  }
  return 1;
}
