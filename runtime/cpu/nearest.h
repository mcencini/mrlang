// CPU NEAREST uses lanes for the rows of a group or for a group of voxels.

#ifndef MRLANG_CPU_NEAREST_H
#define MRLANG_CPU_NEAREST_H

#include "../common/numbers.h"
#include "../cones.h"

#include <algorithm>

namespace mrlang_formula {

/// As many numbers as `Lanes` has bytes for.
template <class T> struct Wide {
  typedef T type __attribute__((vector_size(sizeof(mrlang::Lanes))));
  static constexpr int LANES = sizeof(type) / sizeof(T);
};
template <class T> using Side = typename Wide<T>::type;

/// Squared correlations of GROUP vectors d with one vector s. Usually d
/// holds dictionary rows. In a short exhaustive search d holds voxels and
/// s is one dense row. Keep the order of the complex products either way.
template <bool TWO, bool PAIRED, bool VOXELS = false, class T>
MRLANG_HD void scores(const T *d, const T *s, int K, T *out) {
  using Lanes = Side<T>;
  constexpr int LANES = Wide<T>::LANES;
  constexpr int SIDE = GROUP / LANES < 4 ? GROUP / LANES : 4;
  constexpr int STEP = VOXELS && TWO ? 2 : 1;
  const T *const e = d + int64_t(K) * GROUP;
  for (int at = 0; at < GROUP; at += SIDE * LANES) {
    Lanes re[SIDE]{}, im[SIDE]{};
    for (int k = 0; k < K; ++k)
      for (int i = 0; i < SIDE; ++i) {
        Lanes a, b;
        std::memcpy(&a, d + k * GROUP + at + i * LANES, sizeof a);
        const T real = s[k * STEP];
        re[i] += a * real;
        if constexpr (TWO || (VOXELS && PAIRED))
          std::memcpy(&b, e + k * GROUP + at + i * LANES, sizeof b);
        if constexpr (PAIRED) {
          if constexpr (VOXELS)
            im[i] += b * real;
          else
            im[i] += a * s[K + k];
        }
        if constexpr (TWO) {
          const T imag = s[VOXELS ? 2 * k + 1 : K + k];
          re[i] += b * imag;
          if constexpr (VOXELS)
            im[i] -= a * imag;
          else
            im[i] -= b * real;
        }
      }
    for (int i = 0; i < SIDE; ++i) {
      Lanes v = re[i] * re[i];
      if constexpr (PAIRED)
        v += im[i] * im[i];
      std::memcpy(out + at + i * LANES, &v, sizeof v);
    }
  }
}

/// Whether any lane of a comparison is true.
template <class M> MRLANG_HD bool any(const M &mask) {
  int64_t word[sizeof(M) / 8], out = 0;
  std::memcpy(word, &mask, sizeof word);
  for (int64_t w : word)
    out |= w;
  return out != 0;
}

template <class T> MRLANG_HD Side<T> lanes(const T *from) {
  Side<T> v;
  std::memcpy(&v, from, sizeof v);
  return v;
}

/// Lane by lane the largest of `count` numbers, GROUP by GROUP.
template <class T> MRLANG_HD Side<T> largest(const T *v, int64_t count) {
  constexpr int LANES = Wide<T>::LANES;
  Side<T> most = lanes(v);
  for (int64_t i = LANES; i < count; i += LANES) {
    const Side<T> a = lanes(v + i);
    most = a > most ? a : most;
  }
  return most;
}

template <class T> MRLANG_HD T across(const Side<T> &v) {
  T out = v[0];
  for (int i = 1; i < Wide<T>::LANES; ++i)
    out = v[i] > out ? v[i] : out;
  return out;
}

/// The first of `count` numbers, GROUP by GROUP, that is `what`, which one of them is.
template <class T> MRLANG_HD int64_t find(const T *v, T what) {
  int64_t i = 0;
  while (!any(lanes(v + i) == what))
    i += Wide<T>::LANES;
  while (v[i] != what)
    ++i;
  return i;
}

/// What a thread searches with.
template <bool TWO, bool PAIRED, class T> struct Search {
  static constexpr int LANES = Wide<T>::LANES;
  const Cones<T> &c;
  const bool whole;
  const int64_t stride;
  const T error;
  T *const s, *const far, *const near; // the voxel; its scores with tops and centres
  T norm2, best;                       // squares
  int64_t place;

  Search(const Cones<T> &c, bool whole, T *room)
      : c(c), whole(whole), stride(int64_t(c.n) * GROUP), error(slack<T>(c.n)), s(room),
        far(room + 2 * c.K), near(far + c.wide * GROUP) {}

  void look(int64_t group) {
    T v[GROUP];
    scores<TWO, PAIRED>(c.rows + group * stride, s, c.K, v);
    const Side<T> most = largest(v, GROUP);
    if (!any(most >= best))
      return;
    const T top = across<T>(most);
    const int64_t at = group * GROUP + find(v, top);
    if (top > best || c.order[at] < c.order[place])
      best = top, place = at;
  }

  /// `then(i)` for every one of `count` cones whose rows may win, given the scores of
  /// their middles.
  template <class F>
  MRLANG_HD void needed(const T *score, const T *cosine, const T *sine, int64_t count,
                        const F &then) {
    Needed<T> now(std::sqrt(best), norm2, error);
    for (int64_t at = 0; at < count; at += LANES) {
      const Side<T> least =
          now.along * lanes(cosine + at) - now.across * lanes(sine + at) - now.less;
      if (!any((least <= T(0)) | (lanes(score + at) >= least * least)))
        continue;
      for (int64_t i = at; i < std::min(at + LANES, count); ++i) {
        const T one = now(cosine[i], sine[i]); // the best may have got better since
        if (one > T(0) && score[i] < one * one)
          continue;
        const T before = best;
        then(i);
        if (best != before)
          now = Needed<T>(std::sqrt(best), norm2, error);
      }
    }
  }

  void middles(int64_t panel) {
    scores<TWO, PAIRED>(c.centres + panel * stride, s, c.K, near + panel * GROUP);
  }

  template <bool INTERLEAVED = false>
  void load(const T *x, int64_t apart) {
    const int numbers = (PAIRED ? 2 : 1) * c.K;
    T size = 0;
    for (int k = 0; k < numbers; ++k) {
      const int i = INTERLEAVED ? (k < c.K ? 2 * k : 2 * (k - c.K) + 1) : k;
      s[k] = x[i * apart];
      size = std::max(size, std::fabs(s[k]));
    }
    const T by = near_one(size);
    norm2 = 0;
    for (int k = 0; k < numbers; ++k)
      s[k] *= by, norm2 += s[k] * s[k];
  }

  /// Exhaustive search of one dense tile in original row order. Transpose
  /// the traversal so each lane keeps its maximum across all dictionary
  /// rows. The caller supplies contiguous voxels, complex pairs interleaved.
  bool dense(const T *x, int count, int rows, int64_t *to, T *winning) {
    using mrlang::Ints;
    using mrlang::Lanes;
    constexpr int N = GROUP / LANES;
    T block[16 * GROUP]{};
    const int numbers = c.K * (PAIRED ? 2 : 1);
    if (numbers > 16)
      return false;
    for (int first = 0; first < count; first += GROUP) {
      const int size = std::min(GROUP, count - first);
      for (int i = 0; i < size; ++i) {
        load<PAIRED>(x + (first + i) * numbers, 1);
        if (!std::isfinite(norm2))
          return false;
        for (int k = 0; k < numbers; ++k)
          block[k * GROUP + i] = s[k];
      }
      Lanes maxima[N]{};
      Ints index[N]{};
      for (int j = 0; j < rows; ++j) {
        T v[GROUP];
        const T *row = c.rows + j * c.n;
        if (c.K == 4)
          scores<TWO, PAIRED, true>(block, row, 4, v);
        else
          scores<TWO, PAIRED, true>(block, row, c.K, v);
        for (int l = 0; l < N; ++l) {
          const auto score = lanes(v + l * LANES);
          const auto take = score > maxima[l];
          index[l] = take ? Ints{} + j : index[l];
          maxima[l] = take ? score : maxima[l];
        }
      }
      for (int i = 0; i < size; ++i) {
        to[first + i] = index[i / LANES][i % LANES];
        if (winning)
          winning[first + i] = maxima[i / LANES][i % LANES];
      }
    }
    return true;
  }

  /// The row for the voxel whose numbers are `apart` from each other; 0 for one that is
  /// zero or no number.
  int32_t operator()(const T *x, int64_t apart) {
    load(x, apart);
    if (!something(norm2)) {
      best = T(0);
      return 0;
    }
    best = T(-1), place = 0;
    if (whole) {
      for (int64_t g = 0; g < c.groups; ++g)
        look(g);
      return c.order[place];
    }
    // The group whose middle is nearest, of the panel whose middle is: a good row to
    // begin with, from which most others need not be looked at.
    for (int64_t w = 0; w < c.wide; ++w)
      scores<TWO, PAIRED>(c.tops + w * stride, s, c.K, far + w * GROUP);
    const int64_t panel = find(far, across<T>(largest(far, c.wide * GROUP)));
    middles(panel);
    const T *const of = near + panel * GROUP;
    const int64_t nearest = panel * GROUP + find(of, across<T>(largest(of, GROUP)));
    look(nearest);
    const T *const cosine = c.reach, *const sine = cosine + c.panels * GROUP;
    needed(far, c.spans, c.spans + c.wide * GROUP, c.panels, [&](int64_t q) {
      if (q != panel)
        middles(q);
      const int64_t from = q * GROUP;
      needed(near + from, cosine + from, sine + from, std::min<int64_t>(GROUP, c.groups - from),
             [&](int64_t g) {
               if (from + g != nearest)
                 look(from + g);
             });
    });
    return c.order[place];
  }
};

/// Numbers that a thread needs for it.
template <class T> int64_t room_of(const Cones<T> &c) {
  return 2 * c.K + (c.wide + c.panels) * GROUP;
}

/// The rows for `count` voxels side by side, whose numbers are `apart` from each other.
template <bool TWO, bool PAIRED, class T>
void nearest(const Cones<T> &c, bool whole, const T *x, float *to, int count, int64_t apart,
             T *room, T *scores = nullptr) {
  Search<TWO, PAIRED, T> search(c, whole, room);
  for (int i = 0; i < count; ++i) {
    to[i] = float(search(x + i, apart));
    if (scores)
      scores[i] = search.best;
  }
}

} // namespace mrlang_formula

#endif
