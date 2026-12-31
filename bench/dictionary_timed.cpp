// Decode one group, score the whole batch against it, then fetch original rows
// only for the successive prefixes needed by each signal.
#include "dictionary_score.h"
#include "dictionary_decode.h"

namespace {
struct Candidate {
  float score;
  int row;
};

} // namespace

// Fixture inputs are finite and nonzero. A negative index requests full fallback.
static int adaptive_in(const void *table, const double *norm,
                        const float *original, const float *x,
                        int count, int voxels, int K, int paired, int format, int cap, int fixed, int refine,
                        double chord, double slack, int *index, int *width, int64_t *audit,
                        Candidate *top, float *signals, float *data, double *norms,
                        float *out) {
  if ((fixed ? (cap < 1 || cap > 63) : (cap != 0 && cap != 16 && cap != 63)) ||
      (refine && (fixed || !cap)) || count < GROUP || count % GROUP || K != 32 ||
      voxels <= 0 || voxels > 256)
    return 0;
  const int components = K * (1 + paired);
  const double cosine = 1 - chord * chord / 2, sine = std::sqrt(1 - cosine * cosine);
  const int keep = cap + 1;
  std::fill_n(top, voxels * keep, Candidate{-1.f, -1});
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
  auto unpack = [&](int base) {
    if (format == 3) {
      // One symmetric INT8 scale per row. It cancels during normalization.
      const auto *packed = static_cast<const int8_t *>(table) + base * components;
      for (int j = 0; j < components; ++j)
        for (int k = 0; k < GROUP; ++k)
          data[j * GROUP + k] = float(packed[j * GROUP + k] / norm[base + k]);
    } else if (format == 2) {
      const auto *packed = static_cast<const uint8_t *>(table) + 3LL * base * components;
      decode24(packed, norm + base, data, components);
    } else {
      const auto *packed = static_cast<const uint16_t *>(table);
      (format ? decode<true> : decode<false>)(packed + base * components, norm + base,
                                             data, components);
    }
  };
  for (int base = 0; base < count; base += GROUP) {
    if (cap == 0) {
      // Same traversal and FP32 score, no compressed storage or shortlist.
      const float *rows = static_cast<const float *>(table) + base * components;
      for (int i = 0; i < voxels; ++i) {
        evaluate(rows, signals + i * components, K, paired, out);
        const float peak = across<float>(largest(out, GROUP));
        if (peak > top[i].score)
          top[i] = {peak, base + int(find(out, peak))};
      }
      continue;
    }
    unpack(base);
    for (int i = 0; i < voxels; ++i) {
      evaluate(data, signals + i * components, K, paired, out);
      Candidate *best = top + i * keep;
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
    const Candidate *best = top + i * keep;
    if (best[cap].row < 0)
      return 0;
    index[i] = -1;
    width[i] = 0;
    int seen = 0;
    Candidate winner{-1.f, -1};
    auto excluded = [&](float score) {
      const double c = std::sqrt(double(score)) / norms[i] + slack;
      const double ceiling = c >= cosine ? 1 : c * cosine + std::sqrt(1 - c * c) * sine;
      return std::sqrt(double(winner.score)) / norms[i] > ceiling + slack;
    };
    auto consider = [&](float score, int row) {
      if (score > winner.score || (score == winner.score && row < winner.row))
        winner = {score, row};
    };
    for (int end : {1, 2, 4, 8, 16, 32, 63}) {
      if (fixed && end < cap)
        continue;
      if (fixed)
        end = cap;
      if (end > cap)
        break;
      // Other lanes contain prior data and never enter the reduction.
      for (int k = seen; k < end; ++k)
        for (int j = 0; j < components; ++j)
          data[j * GROUP + k] = original[best[k].row * components + j];
      evaluate(data, signals + i * components, K, paired, out);
      for (int k = seen; k < end; ++k)
        consider(out[k], best[k].row);
      seen = end;
      if (fixed || excluded(best[end].score)) {
        index[i] = winner.row;
        width[i] = end;
        break;
      }
    }
    if (!refine || index[i] >= 0)
      continue;

    // Unresolved after the bounded prefix. Stream one rounded group at
    // a time. Reuse its storage for FP32 and retain survivors in a mask.
    static_assert(GROUP <= 64);
    if (audit)
      ++audit[0]; // repeated scans
    const float *signal = signals + i * components;
    for (int base = 0; base < count; base += GROUP) {
      unpack(base);
      evaluate(data, signal, K, paired, out);
      if (excluded(across<float>(largest(out, GROUP))))
        continue;
      uint64_t survivors = 0;
      for (int k = 0; k < GROUP; ++k)
        if (!excluded(out[k]))
          survivors |= uint64_t(1) << k;
      for (int j = 0; j < cap; ++j) {
        const int lane = best[j].row - base;
        if (lane >= 0 && lane < GROUP)
          survivors &= ~(uint64_t(1) << lane);
      }
      if (!survivors)
        continue;
      for (int k = 0; k < GROUP; ++k)
        if ((survivors >> k) & 1) {
          ++seen;
          for (int j = 0; j < components; ++j)
            data[j * GROUP + k] = original[(base + k) * components + j];
        }
      if (audit)
        ++audit[1]; // groups with original survivors
      evaluate(data, signal, K, paired, out);
      for (int k = 0; k < GROUP; ++k)
        if ((survivors >> k) & 1)
          consider(out[k], base + k);
    }
    index[i] = winner.row;
    width[i] = seen;
  }
  return 1;
}

extern "C" int adaptive(const void *table, const double *norm,
                        const float *original, const float *x,
                        int count, int voxels, int K, int paired, int format, int cap, int fixed, int refine,
                        double chord, double slack, int *index, int *width, int64_t *audit) {
  if (voxels <= 0 || voxels > 256 || K != 32 || cap < 0 || cap > 63 ||
      (paired != 0 && paired != 1))
    return 0;
  const int components = K * (1 + paired);
  std::vector<Candidate> top(voxels * (cap + 1));
  std::vector<float> signals(voxels * components), data(components * GROUP);
  std::vector<double> norms(voxels);
  float out[GROUP];
  return adaptive_in(table, norm, original, x, count, voxels, K, paired, format,
                     cap, fixed, refine, chord, slack, index, width, audit,
                     top.data(), signals.data(), data.data(), norms.data(), out);
}
