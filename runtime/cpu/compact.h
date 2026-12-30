// Consecutive groups for short, ordered FP16 dictionaries. Share the
// CPU NEAREST score, cone test and tie convention with ordinary tables.
#ifndef MRLANG_CPU_COMPACT_H
#define MRLANG_CPU_COMPACT_H

#include "nearest.h"

namespace mrlang_formula {

#ifdef __FLT16_MANT_DIG__
struct Compact {
  const uint16_t *codes;
  const float *length;
  int k, parts;

  // Match PyTorch's complex-by-real division (reciprocal multiplication).
  // prepare rejects a backend whose rounding differs on these codes.
  float entry(int64_t row, int i) const {
    _Float16 x;
    std::memcpy(&x, codes + row * k * parts + i, sizeof x);
    return parts == 2 ? float(x) * (1.f / length[row]) : float(x) / length[row];
  }

  // Check the decoder against the actual rounded directions. Bound
  // projective angles by real angles to the middle row of each group.
  // Use the unit check and outward margins of enclosed() in cones_maker.h.
  bool prepare(const float *unit, int rows, float *reach) const {
    const int n = k * parts;
    for (int first = 0; first < rows; first += GROUP) {
      const int count = std::min(GROUP, rows - first);
      const float *centre = unit + (first + count / 2) * n;
      double norm = 0, least = 1;
      for (int i = 0; i < n; ++i)
        norm += double(centre[i]) * centre[i];
      for (int j = first; j < first + count; ++j) {
        double dot = 0, size = 0;
        for (int i = 0; i < n; ++i) {
          const double a = unit[j * n + i];
          if (a != entry(j, i))
            return false;
          dot += a * centre[i];
          size += a * a;
        }
        if (!(std::fabs(size - 1) < 1e-6))
          return false;
        least = std::min(least, std::fabs(dot) / std::sqrt(size * norm));
      }
      const double e = Limits<float>::STEP;
      const double cosine = least * (1 - 2 * e);
      *reach++ = float(cosine);
      *reach++ = float(std::sqrt(1 - cosine * cosine) * (1 + 2 * e));
    }
    return true;
  }

  // Decode one row into the layout used by scores().
  MRLANG_HD void put(int64_t row, float *to) const {
    for (int i = 0; i < k; ++i) {
      to[i * GROUP] = entry(row, parts * i);
      if (parts == 2)
        to[(k + i) * GROUP] = entry(row, 2 * i + 1);
    }
  }

  template <bool TWO, bool PAIRED>
  MRLANG_HD void score(const float *packed, const float *s, float *out) const {
    if (k == 4)
      scores<TWO, PAIRED>(packed, s, 4, out);
    else
      scores<TWO, PAIRED>(packed, s, k, out);
  }

  template <bool TWO, bool PAIRED>
  bool match(const float *reach, int64_t rows, const float *x, int count,
             int64_t *to, float *signals) const {
    static_assert(GROUP == 64, "one word per group");
    constexpr int batch = 1024;
    if (count < 1 || count > batch)
      return false;
    const int width = k * (PAIRED ? 2 : 1);
    float norm[batch], best[batch]{};
    float packed[16 * GROUP]{};
    const Cones<float> c(packed, nullptr, GROUP, k, parts);
    for (int i = 0; i < count; ++i) {
      Search<TWO, PAIRED, float> search(c, true, signals + i * width);
      search.template load<PAIRED>(x + i * width, 1);
      if (!std::isfinite(search.norm2))
        return false;
      norm[i] = search.norm2;
      to[i] = 0;
    }
    for (int64_t start = 0; start < rows; start += GROUP * GROUP) {
      const int size = int(std::min<int64_t>(GROUP * GROUP, rows - start));
      const int groups = (size + GROUP - 1) / GROUP;
      float cosine[GROUP]{}, sine[GROUP]{};
      for (int g = 0; g < groups; ++g) {
        const int64_t first = start + g * GROUP;
        put(first + std::min(GROUP, size - g * GROUP) / 2, packed + g);
        cosine[g] = reach[2 * (first / GROUP)];
        sine[g] = reach[2 * (first / GROUP) + 1];
      }
      // A centre is an actual row, so its score provides a lower bound.
      // Keep just one bit per group and voxel, then decode each group once.
      uint64_t active[GROUP][batch / 64]{};
      for (int i = 0; i < count; ++i) {
        float v[GROUP];
        Search<TWO, PAIRED, float> search(c, true, signals + i * width);
        score<TWO, PAIRED>(packed, search.s, v);
        std::fill(v + groups, v + GROUP, 0.f);
        search.best = std::max(best[i], across<float>(largest(v, GROUP)));
        search.norm2 = norm[i];
        if (norm[i] > 0)
          search.needed(v, cosine, sine, groups, [&](int64_t g) {
            active[g][i / 64] |= uint64_t(1) << (i % 64);
          });
      }
      // Visit consecutive rows in order. Only strict improvements move
      // the winner, including across panel boundaries and padded tails.
      for (int g = 0; g < groups; ++g) {
        const int64_t first = start + g * GROUP;
        const int held = std::min(GROUP, size - g * GROUP);
        bool decoded = false;
        for (int base = 0; base < count; base += 64)
          for (uint64_t mask = active[g][base / 64]; mask; mask &= mask - 1) {
            if (!decoded) {
              if (k == 4 && held == GROUP) {
                const Compact full{codes, length, 4, TWO ? 2 : 1};
                for (int j = 0; j < GROUP; ++j)
                  full.put(first + j, packed + j);
              } else {
                for (int j = 0; j < GROUP; ++j)
                  put(first + std::min(j, held - 1), packed + j);
              }
              decoded = true;
            }
            const int i = base + __builtin_ctzll(mask);
            float v[GROUP];
            score<TWO, PAIRED>(packed, signals + i * width, v);
            const auto most = largest(v, GROUP);
            if (any(most > best[i])) {
              best[i] = across<float>(most);
              to[i] = first + find(v, best[i]);
            }
          }
      }
    }
    return true;
  }
};
#endif

} // namespace mrlang_formula
#endif
