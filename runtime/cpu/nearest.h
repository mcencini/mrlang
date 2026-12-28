// NEAREST of ../cones.h on the CPU: the rows of a group side by side in the lanes, a voxel
// after the other.

#ifndef MRLANG_CPU_NEAREST_H
#define MRLANG_CPU_NEAREST_H

#include "../common/numbers.h"
#include "../cones.h"

#include <algorithm>

namespace mrlang_formula {

using mrlang::Lanes;
using mrlang::LANES;

/// |<d, s>|^2 of GROUP signals d with a voxel, whose real parts come first.
template <bool TWO, bool PAIRED> MRLANG_HD void scores(const float *d, const float *s, int K, float *out) {
  constexpr int SIDE = GROUP / LANES < 4 ? GROUP / LANES : 4;
  const float *const y = s + K, *const e = d + int64_t(K) * GROUP;
  for (int at = 0; at < GROUP; at += SIDE * LANES) {
    Lanes re[SIDE]{}, im[SIDE]{};
    for (int k = 0; k < K; ++k)
      for (int i = 0; i < SIDE; ++i) {
        Lanes a, b;
        std::memcpy(&a, d + k * GROUP + at + i * LANES, sizeof a);
        re[i] += a * s[k];
        if constexpr (PAIRED)
          im[i] += a * y[k];
        if constexpr (TWO) {
          std::memcpy(&b, e + k * GROUP + at + i * LANES, sizeof b);
          re[i] += b * y[k];
          im[i] -= b * s[k];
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

MRLANG_HD Lanes lanes(const float *from) {
  Lanes v;
  std::memcpy(&v, from, sizeof v);
  return v;
}

/// Lane by lane the largest of `count` numbers, GROUP by GROUP.
MRLANG_HD Lanes largest(const float *v, int64_t count) {
  Lanes most = lanes(v);
  for (int64_t i = LANES; i < count; i += LANES) {
    const Lanes a = lanes(v + i);
    most = a > most ? a : most;
  }
  return most;
}

MRLANG_HD float across(const Lanes &v) {
  float out = v[0];
  for (int i = 1; i < LANES; ++i)
    out = v[i] > out ? v[i] : out;
  return out;
}

/// The first of `count` numbers, GROUP by GROUP, that is `what`, which one of them is.
MRLANG_HD int64_t find(const float *v, float what) {
  int64_t i = 0;
  while (!any(lanes(v + i) == what))
    i += LANES;
  while (v[i] != what)
    ++i;
  return i;
}

/// What a thread searches with.
template <bool TWO, bool PAIRED> struct Search {
  const Cones &c;
  const bool whole;
  const int64_t stride;
  const float error;
  float *const s, *const far, *const near; // the voxel; its scores with tops and centres
  float norm2, best;                       // squares
  int64_t place;

  Search(const Cones &c, bool whole, float *room)
      : c(c), whole(whole), stride(int64_t(c.n) * GROUP), error(slack(c.n)), s(room),
        far(room + 2 * c.K), near(far + c.wide * GROUP) {}

  void look(int64_t group) {
    float v[GROUP];
    scores<TWO, PAIRED>(c.rows + group * stride, s, c.K, v);
    const Lanes most = largest(v, GROUP);
    if (!any(most >= best))
      return;
    const float top = across(most);
    const int64_t at = group * GROUP + find(v, top);
    if (top > best || c.order[at] < c.order[place])
      best = top, place = at;
  }

  /// `then(i)` for every one of `count` cones whose rows may win, given the scores of
  /// their middles.
  template <class F>
  MRLANG_HD void needed(const float *score, const float *cosine, const float *sine, int64_t count,
                        const F &then) {
    Needed now(std::sqrt(best), norm2, error);
    for (int64_t at = 0; at < count; at += LANES) {
      const Lanes least = now.along * lanes(cosine + at) - now.across * lanes(sine + at) - now.less;
      if (!any((least <= 0.f) | (lanes(score + at) >= least * least)))
        continue;
      for (int64_t i = at; i < std::min(at + LANES, count); ++i) {
        const float one = now(cosine[i], sine[i]); // the best may have got better since
        if (one > 0.f && score[i] < one * one)
          continue;
        const float before = best;
        then(i);
        if (best != before)
          now = Needed(std::sqrt(best), norm2, error);
      }
    }
  }

  void middles(int64_t panel) {
    scores<TWO, PAIRED>(c.centres + panel * stride, s, c.K, near + panel * GROUP);
  }

  /// The row for the voxel whose numbers are `apart` from each other; 0 for one that is
  /// zero or no number.
  int32_t operator()(const float *x, int64_t apart) {
    const int numbers = (PAIRED ? 2 : 1) * c.K;
    float size = 0;
    for (int k = 0; k < numbers; ++k)
      s[k] = x[k * apart], size = std::max(size, std::fabs(s[k]));
    const float by = near_one(size);
    norm2 = 0;
    for (int k = 0; k < numbers; ++k)
      s[k] *= by, norm2 += s[k] * s[k];
    if (!something(norm2))
      return 0;
    best = -1.f, place = 0;
    if (whole) {
      for (int64_t g = 0; g < c.groups; ++g)
        look(g);
      return c.order[place];
    }
    // The group whose middle is nearest, of the panel whose middle is: a good row to
    // begin with, from which most others need not be looked at.
    for (int64_t w = 0; w < c.wide; ++w)
      scores<TWO, PAIRED>(c.tops + w * stride, s, c.K, far + w * GROUP);
    const int64_t panel = find(far, across(largest(far, c.wide * GROUP)));
    middles(panel);
    const float *const of = near + panel * GROUP;
    const int64_t nearest = panel * GROUP + find(of, across(largest(of, GROUP)));
    look(nearest);
    const float *const cosine = c.reach, *const sine = cosine + c.panels * GROUP;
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
inline int64_t room_of(const Cones &c) { return 2 * c.K + (c.wide + c.panels) * GROUP; }

/// The rows for `count` voxels side by side, from numbers `apart` floats from each other.
template <bool TWO, bool PAIRED>
void nearest(const Cones &c, bool whole, const float *x, float *to, int count, int64_t apart,
             float *room) {
  Search<TWO, PAIRED> search(c, whole, room);
  for (int i = 0; i < count; ++i)
    to[i] = float(search(x + i, apart));
}

} // namespace mrlang_formula

#endif
