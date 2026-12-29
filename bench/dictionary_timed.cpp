// Decode one group, score the whole batch against it, then fetch original rows
// only for the successive prefixes needed by each signal.
#include "dictionary_score.h"

namespace {
struct Candidate {
  float score;
  int row;
};

template <bool BF>
void decode(const uint16_t *packed, const double *norm, float *rows, int components) {
  for (int j = 0; j < components; ++j)
    for (int k = 0; k < GROUP; ++k) {
      const int i = j * GROUP + k;
      float value;
      if constexpr (BF) {
        const uint32_t bits = uint32_t(packed[i]) << 16;
        std::memcpy(&value, &bits, sizeof(value));
      } else {
        _Float16 half;
        std::memcpy(&half, packed + i, sizeof(half));
        value = float(half);
      }
      rows[i] = float(double(value) / norm[k]);
    }
}
} // namespace

// Fixture inputs are finite and nonzero. A negative index requests full fallback.
extern "C" int adaptive(const void *table, const double *norm,
                        const float *original, const float *x,
                        int count, int voxels, int K, int paired, int bf, int cap,
                        double chord, double slack, int *index, int *width) {
  if ((cap != 0 && cap != 16 && cap != 63) || count < GROUP || count % GROUP || K != 32 ||
      voxels <= 0 || voxels > 256)
    return 0;
  const int components = K * (1 + paired);
  const double cosine = 1 - chord * chord / 2, sine = std::sqrt(1 - cosine * cosine);
  const int keep = cap + 1;
  std::vector<Candidate> top(voxels * keep, {-1.f, -1});
  std::vector<float> signals(voxels * components), data(components * GROUP);
  std::vector<double> norms(voxels);
  float out[GROUP];
  for (int i = 0; i < voxels; ++i) {
    const float *v = x + i * components;
    float peak = 0;
    for (int j = 0; j < components; ++j)
      peak = std::max(peak, std::abs(v[j]));
    const float by = near_one(peak);
    double sum = 0;
    for (int j = 0; j < components; ++j) {
      const float a = v[j] * by;
      signals[i * components + j] = a;
      sum += double(a) * a;
    }
    norms[i] = std::sqrt(sum);
  }
  for (int base = 0; base < count; base += GROUP) {
    if (cap == 0) {
      // Same traversal and FP32 score, no compressed storage or shortlist.
      const float *rows = static_cast<const float *>(table) + base * components;
      for (int i = 0; i < voxels; ++i) {
        evaluate(rows, signals.data() + i * components, K, paired, out);
        const float peak = across<float>(largest(out, GROUP));
        if (peak > top[i].score)
          top[i] = {peak, base + int(find(out, peak))};
      }
      continue;
    }
    const auto *packed = static_cast<const uint16_t *>(table);
    (bf ? decode<true> : decode<false>)(packed + base * components, norm + base,
                                       data.data(), components);
    for (int i = 0; i < voxels; ++i) {
      evaluate(data.data(), signals.data() + i * components, K, paired, out);
      Candidate *best = top.data() + i * keep;
      for (int k = 0; k < GROUP; ++k) {
        if (out[k] <= best[cap].score)
          continue;
        int pos = cap;
        while (pos > 0 && out[k] > best[pos - 1].score) {
          best[pos] = best[pos - 1];
          --pos;
        }
        best[pos] = {out[k], base + k};
      }
    }
  }

  for (int i = 0; i < voxels; ++i) {
    if (cap == 0) {
      index[i] = top[i].row;
      width[i] = 0;
      continue;
    }
    const Candidate *best = top.data() + i * keep;
    if (best[cap].row < 0)
      return 0;
    index[i] = -1;
    width[i] = 0;
    int seen = 0;
    Candidate winner{-1.f, -1};
    for (int end : {1, 2, 4, 8, 16, 32, 63}) {
      if (end > cap)
        break;
      // Other lanes contain prior data and never enter the reduction.
      for (int k = seen; k < end; ++k)
        for (int j = 0; j < components; ++j)
          data[j * GROUP + k] = original[best[k].row * components + j];
      evaluate(data.data(), signals.data() + i * components, K, paired, out);
      for (int k = seen; k < end; ++k)
        if (out[k] > winner.score || (out[k] == winner.score && best[k].row < winner.row))
          winner = {out[k], best[k].row};
      seen = end;
      const double c = std::sqrt(double(best[end].score)) / norms[i] + slack;
      const double ceiling = c >= cosine ? 1 : c * cosine + std::sqrt(1 - c * c) * sine;
      if (std::sqrt(double(winner.score)) / norms[i] > ceiling + slack) {
        index[i] = winner.row;
        width[i] = end;
        break;
      }
    }
  }
  return 1;
}
