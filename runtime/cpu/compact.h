// Consecutive or regrouped rows of short FP16 dictionaries. Share the
// CPU NEAREST score, cone test and tie convention with ordinary tables.
#ifndef MRLANG_CPU_COMPACT_H
#define MRLANG_CPU_COMPACT_H

#include "nearest.h"

#include <numeric>

namespace mrlang_formula {

#ifdef __FLT16_MANT_DIG__
struct Compact {
  const uint16_t *codes;
  const float *length;
  int k, parts;
  const int32_t *order = nullptr;

  int64_t original(int64_t row) const { return order ? order[row] : row; }

  float component(int64_t row, int i) const {
    _Float16 x;
    std::memcpy(&x, codes + row * k * parts + i, sizeof x);
    return float(x);
  }

  // Split on the widest component of the normalized FP16 rows. Only the
  // index moves. Sorting each leaf by original position resolves local ties.
  void split(int32_t *ids, int count) const {
    if (count <= GROUP) {
      std::sort(ids, ids + count);
      return;
    }
    const int n = k * parts;
    float low[16], high[16];
    for (int j = 0; j < n; ++j)
      low[j] = high[j] = component(ids[0], j);
    for (int i = 1; i < count; ++i)
      for (int j = 0; j < n; ++j) {
        const float a = component(ids[i], j);
        low[j] = std::min(low[j], a);
        high[j] = std::max(high[j], a);
      }
    int axis = 0;
    for (int j = 1; j < n; ++j)
      if (high[j] - low[j] > high[axis] - low[axis])
        axis = j;
    const int half = ((count - 1) / GROUP + 1) / 2 * GROUP;
    std::nth_element(ids, ids + half, ids + count, [&](int a, int b) {
      const float x = component(a, axis), y = component(b, axis);
      return x == y ? a < b : x < y;
    });
    split(ids, half);
    split(ids + half, count - half);
  }

  // Match PyTorch's complex-by-real division (reciprocal multiplication).
  // prepare rejects a backend whose rounding differs on these codes.
  float entry(int64_t row, int i) const {
    const float x = component(row, i);
    return parts == 2 ? x * (1.f / length[row]) : x / length[row];
  }

  // After sorting by original position the middle row is arbitrary.
  // Choose an actual row close to the group mean as the lower bound.
  int representative(const float *unit, int count) const {
    float mean[16]{};
    const int n = k * parts;
    for (int j = 0; j < count; ++j)
      for (int i = 0; i < n; ++i)
        mean[i] += unit[j * n + i];
    float best = -FLT_MAX;
    int which = 0;
    for (int j = 0; j < count; ++j) {
      float dot = 0;
      for (int i = 0; i < n; ++i)
        dot += unit[j * n + i] * mean[i];
      if (dot > best)
        best = dot, which = j;
    }
    return which;
  }

  // Check the decoder against the actual rounded directions. Use the
  // unit check and outward margins of enclosed() in cones_maker.h.
  bool prepare(const float *unit, int rows, float *reach, bool indexed = false) const {
    const int n = k * parts;
    for (int first = 0; first < rows; first += GROUP) {
      const int count = std::min(GROUP, rows - first);
      const int which = indexed ? representative(unit + first * n, count) : count / 2;
      const float *centre = unit + (first + which) * n;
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
        double along = std::fabs(dot);
        if (indexed && parts == 2) {
          double im = 0;
          for (int i = 0; i < n; i += 2)
            im += double(unit[j * n + i]) * centre[i + 1] -
                  double(unit[j * n + i + 1]) * centre[i];
          along = std::sqrt(dot * dot + im * im);
        }
        least = std::min(least, along / std::sqrt(size * norm));
      }
      const double e = Limits<float>::STEP;
      const double cosine = least * (1 - 2 * e);
      *reach++ = float(cosine);
      *reach++ = float(std::sqrt(1 - cosine * cosine) * (1 + 2 * e));
      if (indexed)
        *reach++ = float(which);
    }
    return true;
  }

  // Decode one row into the layout used by scores().
  MRLANG_HD void put(int64_t row, float *to) const {
    row = original(row);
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
        const float *bounds = reach + (order ? 3 : 2) * (first / GROUP);
        const int offset = order ? int(bounds[2]) : std::min(GROUP, size - g * GROUP) / 2;
        put(first + offset, packed + g);
        cosine[g] = bounds[0];
        sine[g] = bounds[1];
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
      // Groups are internally in original order. Across regrouped leaves
      // and panels an equal score can still have an earlier original row.
      for (int g = 0; g < groups; ++g) {
        const int64_t first = start + g * GROUP;
        const int held = std::min(GROUP, size - g * GROUP);
        bool decoded = false;
        for (int base = 0; base < count; base += 64)
          for (uint64_t mask = active[g][base / 64]; mask; mask &= mask - 1) {
            if (!decoded) {
              if (k == 4 && held == GROUP) {
                const Compact full{codes, length, 4, TWO ? 2 : 1, order};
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
            if (order ? any(most >= best[i]) : any(most > best[i])) {
              const float top = across<float>(most);
              const int64_t row = original(first + find(v, top));
              if (top > best[i] || row < to[i]) {
                best[i] = top;
                to[i] = row;
              }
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
