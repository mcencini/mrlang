// ../dictionary.h on the CPU: the atoms of a group side by side in the lanes, a voxel
// after the other, and the voxels shared among PyTorch's OpenMP threads.

#include "../dictionary.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <vector>

#include <omp.h>

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using namespace mrlang_dictionary;

namespace {

#if defined(__AVX512F__)
constexpr int BYTES = 64;
#elif defined(__AVX__)
constexpr int BYTES = 32;
#else
constexpr int BYTES = 16;
#endif

template <class T> struct Wide {
  typedef T type __attribute__((vector_size(BYTES)));
  static constexpr int LANES = BYTES / sizeof(T);
};

/// |<d, s>|^2 of GROUP signals d with a voxel, whose real parts come first.
template <bool TWO, bool PAIRED, class T>
MRLANG_HD void scores(const T *d, const T *s, int K, T *out) {
  using V = typename Wide<T>::type;
  constexpr int L = Wide<T>::LANES, SIDE = GROUP / L < 4 ? GROUP / L : 4;
  const T *const y = s + K, *const e = d + int64_t(K) * GROUP;
  for (int at = 0; at < GROUP; at += SIDE * L) {
    V re[SIDE]{}, im[SIDE]{};
    for (int k = 0; k < K; ++k)
      for (int i = 0; i < SIDE; ++i) {
        V a, b;
        std::memcpy(&a, d + k * GROUP + at + i * L, sizeof a);
        re[i] += a * s[k];
        if constexpr (PAIRED)
          im[i] += a * y[k];
        if constexpr (TWO) {
          std::memcpy(&b, e + k * GROUP + at + i * L, sizeof b);
          re[i] += b * y[k];
          im[i] -= b * s[k];
        }
      }
    for (int i = 0; i < SIDE; ++i) {
      V v = re[i] * re[i];
      if constexpr (PAIRED)
        v += im[i] * im[i];
      std::memcpy(out + at + i * L, &v, sizeof v);
    }
  }
}

/// Whether any lane of a comparison is true.
template <class M> MRLANG_HD bool any(const M &mask) {
  int64_t word[BYTES / 8], out = 0;
  std::memcpy(word, &mask, sizeof word);
  for (int64_t w : word)
    out |= w;
  return out != 0;
}

template <class T> MRLANG_HD typename Wide<T>::type load(const T *from) {
  typename Wide<T>::type v;
  std::memcpy(&v, from, sizeof v);
  return v;
}

/// Lane by lane the largest of `count` numbers, GROUP by GROUP.
template <class T> MRLANG_HD typename Wide<T>::type largest(const T *v, int64_t count) {
  auto most = load(v);
  for (int64_t i = Wide<T>::LANES; i < count; i += Wide<T>::LANES) {
    const auto a = load(v + i);
    most = a > most ? a : most;
  }
  return most;
}

template <class T, class V> MRLANG_HD T across(const V &v) {
  T out = v[0];
  for (int i = 1; i < Wide<T>::LANES; ++i)
    out = v[i] > out ? v[i] : out;
  return out;
}

/// The first of `count` numbers, GROUP by GROUP, that is `what`, which one of them is.
template <class T> MRLANG_HD int64_t find(const T *v, T what) {
  int64_t i = 0;
  while (!any(load(v + i) == what))
    i += Wide<T>::LANES;
  while (v[i] != what)
    ++i;
  return i;
}

/// What a thread searches with.
template <bool TWO, bool PAIRED, class T> struct Search {
  static constexpr int L = Wide<T>::LANES;
  const Problem<T> &p;
  const int64_t stride, panels, wide;
  const T error;
  std::vector<T> s, far, near; // the voxel; its scores with the tops and the centres
  T norm2, best;               // squares
  int64_t place;

  explicit Search(const Problem<T> &p)
      : p(p), stride(int64_t(p.K) * p.parts * GROUP), panels((p.groups + GROUP - 1) / GROUP),
        wide((panels + GROUP - 1) / GROUP), error(slack<T>(p.K * p.parts)), s(2 * p.K),
        far(wide * GROUP), near(panels * GROUP) {}

  void look(int64_t group) {
    T v[GROUP];
    scores<TWO, PAIRED>(p.atoms + group * stride, s.data(), p.K, v);
    const auto most = largest(v, GROUP);
    if (!any(most >= best))
      return;
    const T top = across<T>(most);
    const int64_t at = group * GROUP + find(v, top);
    if (top > best || p.order[at] < p.order[place])
      best = top, place = at;
  }

  /// `then(i)` for every one of `count` cones whose atoms may win, given the scores of
  /// their middles.
  template <class F>
  MRLANG_HD void needed(const T *score, const T *cosine, const T *sine, int64_t count,
                        const F &then) {
    Needed<T> now(std::sqrt(best), norm2, error);
    for (int64_t at = 0; at < count; at += L) {
      const auto least = now.along * load(cosine + at) - now.across * load(sine + at) - now.less;
      const auto in = (least <= T(0)) | (load(score + at) >= least * least);
      if (!any(in))
        continue;
      for (int64_t i = at; i < std::min(at + L, count); ++i) {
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
    scores<TWO, PAIRED>(p.centres + panel * stride, s.data(), p.K, &near[panel * GROUP]);
  }

  int64_t operator()(int64_t voxel) {
    const int64_t o = voxel / p.inner, i = voxel % p.inner;
    const int each = PAIRED ? 2 : 1;
    const T *const image = p.image + each * (o * p.K * p.inner + i);
    const int64_t step = each * p.inner;
    T size = 0;
    for (int k = 0; k < p.K; ++k)
      for (int c = 0; c < each; ++c) {
        s[c * p.K + k] = image[k * step + c];
        size = std::max(size, std::fabs(image[k * step + c]));
      }
    const T by = near_one(size);
    norm2 = 0;
    for (int k = 0; k < each * p.K; ++k)
      s[k] *= by, norm2 += s[k] * s[k];
    if (!something(norm2))
      return p.first; // nothing, or no number
    best = T(-1), place = 0;
    if (p.whole > 0) {
      for (int64_t g = 0; g < p.groups; ++g)
        look(g);
      return place;
    }
    // The group whose middle is nearest, of the panel whose middle is: a good atom to
    // begin with, from which most others need not be looked at.
    for (int64_t w = 0; w < wide; ++w)
      scores<TWO, PAIRED>(p.tops + w * stride, s.data(), p.K, &far[w * GROUP]);
    const int64_t panel = find(far.data(), across<T>(largest(far.data(), wide * GROUP)));
    middles(panel);
    const T *const of = &near[panel * GROUP];
    const int64_t nearest = panel * GROUP + find(of, across<T>(largest(of, GROUP)));
    look(nearest);
    const T *const cosine = p.reach, *const sine = cosine + panels * GROUP;
    const T *const cosines = p.spans, *const sines = cosines + wide * GROUP;
    needed(far.data(), cosines, sines, panels, [&](int64_t q) {
      if (q != panel)
        middles(q);
      const int64_t from = q * GROUP;
      needed(&near[from], cosine + from, sine + from, std::min<int64_t>(GROUP, p.groups - from),
             [&](int64_t g) {
               if (from + g != nearest)
                 look(from + g);
             });
    });
    return place;
  }
};

template <bool TWO, bool PAIRED, class T> void run(const Problem<T> &p) {
  const int64_t voxels = p.outer * p.inner, some = 256;
  const bool alone = double(voxels) * p.groups * p.K < 4096;
#pragma omp parallel if (!alone)
  {
    Search<TWO, PAIRED, T> search(p);
    // Voxels that are far from every atom take longer than others.
#pragma omp for schedule(dynamic)
    for (int64_t from = 0; from < voxels; from += some)
      for (int64_t v = from; v < std::min(voxels, from + some); ++v) {
        const int64_t at = p.known ? p.place[v] : search(v);
        const T *const d = p.atoms + at / GROUP * search.stride + at % GROUP;
        finish(p, v, int32_t(at), [&](int k) { return d[int64_t(k) * GROUP]; });
      }
  }
}

template <class T> int64_t pick(const Problem<T> &p) {
  if (p.parts == 2)
    run<true, true>(p);
  else
    p.paired ? run<false, true>(p) : run<false, false>(p);
  return 0;
}

// --- groups ----------------------------------------------------------------------

/// Signals of n numbers, of norm one, and the inner products with one of them.
struct Signals {
  const double *of;
  int K, parts, n;

  const double *operator[](int64_t i) const { return of + i * n; }
  /// <c, d>
  void inner(const double *c, const double *d, double &re, double &im) const {
    re = im = 0;
    for (int k = 0; k < n; ++k)
      re += c[k] * d[k];
    if (parts == 2)
      for (int k = 0; k < K; ++k)
        im += c[k] * d[K + k] - c[K + k] * d[k];
  }
  /// `d` times conj(re + i im), added to `to`
  void turned(const double *d, double re, double im, double *to) const {
    for (int k = 0; k < n; ++k)
      to[k] += re * d[k];
    if (parts == 2)
      for (int k = 0; k < K; ++k)
        to[k] += im * d[K + k], to[K + k] -= im * d[k];
  }
};

bool unit(double *v, int n) {
  double s = 0;
  for (int k = 0; k < n; ++k)
    s += v[k] * v[k];
  if (!(s > 0))
    return false;
  s = 1 / std::sqrt(s);
  for (int k = 0; k < n; ++k)
    v[k] *= s;
  return true;
}

/// The signal nearest to all of some, whatever their signs or phases: the first left
/// singular vector, by a few steps of the power method.
void middle(const Signals &all, const int32_t *which, int64_t count, double *c) {
  std::vector<double> sum(all.n);
  std::copy(all[which[0]], all[which[0]] + all.n, c);
  for (int turn = 0; turn < 6; ++turn) {
    std::fill(sum.begin(), sum.end(), 0.0);
    for (int64_t i = 0; i < count; ++i) {
      double re, im;
      all.inner(c, all[which[i]], re, im);
      all.turned(all[which[i]], re, im, sum.data());
    }
    if (!unit(sum.data(), all.n))
      return;
    std::copy(sum.begin(), sum.end(), c);
  }
}

/// Puts the atoms of `which` that belong together before and behind `half`: by where
/// they are along the direction in which they differ most.
void halve(const Signals &all, int32_t *which, int64_t count, int64_t half) {
  const int n = all.n;
  std::vector<double> c(n), mean(n), along(n), sum(n), y(n);
  middle(all, which, count, c.data());
  const auto aligned = [&](int32_t i, double *to) {
    double re, im;
    all.inner(c.data(), all[i], re, im);
    const double size = std::hypot(re, im);
    std::fill(to, to + n, 0.0);
    size > 0 ? all.turned(all[i], re / size, im / size, to) : all.turned(all[i], 1, 0, to);
  };
  for (int64_t i = 0; i < count; ++i) {
    aligned(which[i], y.data());
    for (int k = 0; k < n; ++k)
      mean[k] += y[k] / count;
  }
  double farthest = -1;
  for (int64_t i = 0; i < count; ++i) {
    aligned(which[i], y.data());
    double far = 0;
    for (int k = 0; k < n; ++k)
      y[k] -= mean[k], far += y[k] * y[k];
    if (far > farthest)
      farthest = far, along = y;
  }
  for (int turn = 0; turn < 8 && unit(along.data(), n); ++turn) {
    std::fill(sum.begin(), sum.end(), 0.0);
    for (int64_t i = 0; i < count; ++i) {
      aligned(which[i], y.data());
      double t = 0;
      for (int k = 0; k < n; ++k)
        y[k] -= mean[k], t += y[k] * along[k];
      for (int k = 0; k < n; ++k)
        sum[k] += t * y[k];
    }
    along = sum;
  }
  std::vector<std::pair<double, int32_t>> at(count);
  for (int64_t i = 0; i < count; ++i) {
    aligned(which[i], y.data());
    double t = 0;
    for (int k = 0; k < n; ++k)
      t += y[k] * along[k];
    at[i] = {t, which[i]};
  }
  std::nth_element(at.begin(), at.begin() + half, at.end());
  for (int64_t i = 0; i < count; ++i)
    which[i] = at[i].second;
}

/// Groups by halves of halves, which takes N log N steps.  BlochSim's grouping takes the
/// atoms nearest to one and goes on with the rest, N^2 steps, and leaves out as many.
/// Returns one more than the number of an atom that is zero or not finite, or 0.
template <class T> int64_t group(Atoms<T> &a) {
  const int n = a.K * a.parts;
  std::vector<double> all(a.count * n), over(a.count);
  int64_t bad = 0;
#pragma omp parallel for schedule(static) reduction(max : bad)
  for (int64_t i = 0; i < a.count; ++i) {
    double s = 0, *const d = &all[i * n];
    for (int k = 0; k < a.K; ++k)
      for (int c = 0; c < a.parts; ++c) {
        const double v = a.given[(i * a.K + k) * a.parts + c];
        d[c * a.K + k] = v;
        s += v * v;
      }
    over[i] = 1 / std::sqrt(s);
    if (!(s > 0) || !std::isfinite(s) || !std::isfinite(T(over[i])))
      bad = std::max(bad, i + 1);
    for (int k = 0; k < n; ++k)
      d[k] *= over[i];
  }
  if (bad)
    return bad;

  const Signals signals{all.data(), a.K, a.parts, n};
  std::vector<int32_t> which(a.count);
  std::iota(which.begin(), which.end(), 0);
  struct Node {
    int64_t from, to;
  };
  std::vector<Node> nodes{{0, a.count}};
  while (true) {
    std::vector<Node> next;
    for (const Node &node : nodes) {
      const int64_t groups = (node.to - node.from + GROUP - 1) / GROUP;
      if (groups < 2)
        continue;
      // Panels of GROUP groups are of a part each, too.
      const int64_t whole = groups > GROUP ? GROUP : 1;
      const int64_t half = node.from + (groups + whole - 1) / whole / 2 * whole * GROUP;
      next.push_back({node.from, half}), next.push_back({half, node.to});
    }
    if (next.empty())
      break;
#pragma omp parallel for schedule(dynamic)
    for (int64_t i = 0; i < int64_t(next.size()); i += 2)
      halve(signals, &which[next[i].from], next[i + 1].to - next[i].from,
            next[i].to - next[i].from);
    nodes = std::move(next);
  }

  const auto fill = [&](int64_t g) {
    const int64_t from = g * GROUP, held = std::min<int64_t>(GROUP, a.count - from);
    std::sort(&which[from], &which[from] + held); // of equal ones the first is found first
    for (int64_t i = 0; i < GROUP; ++i) {
      const int32_t atom = which[from + std::min(i, held - 1)];
      a.order[from + i] = atom;
      a.over[from + i] = T(over[atom]);
      for (int k = 0; k < n; ++k)
        a.atoms[(g * n + k) * GROUP + i] = T(signals[atom][k]);
    }
  };
#pragma omp parallel for schedule(static)
  for (int64_t g = 0; g < a.groups; ++g)
    fill(g);
  a.first = std::find(a.order, a.order + a.count, 0) - a.order;

  // Cone `i` of `cones` has `each` atoms, but for the last one.
  const auto enclose = [&](int64_t cones, int64_t each, T *middles, T *reach) {
    const int64_t room = (cones + GROUP - 1) / GROUP * GROUP;
    std::fill(middles, middles + room * n, T(0));
    std::fill(reach, reach + room, T(1));
    std::fill(reach + room, reach + 2 * room, T(0));
#pragma omp parallel for schedule(dynamic)
    for (int64_t i = 0; i < cones; ++i) {
      const int64_t from = i * each, held = std::min(each, a.count - from);
      std::vector<double> c(n), d(n);
      middle(signals, &which[from], held, c.data());
      // Between what is kept, in the precision that it is kept in.
      for (int k = 0; k < n; ++k)
        c[k] = middles[(i / GROUP * n + k) * GROUP + i % GROUP] = T(c[k]);
      double least = unit(c.data(), n);
      for (int64_t j = from; j < from + held; ++j) {
        for (int k = 0; k < n; ++k)
          d[k] = T(signals[which[j]][k]);
        double re, im;
        unit(d.data(), n);
        signals.inner(c.data(), d.data(), re, im);
        least = std::min(least, std::hypot(re, im));
      }
      const double e = Limits<T>::STEP;
      const double cosine = std::max(0.0, least * (1 - 2 * e));
      reach[i] = T(cosine);
      reach[room + i] = T(std::sqrt(1 - cosine * cosine) * (1 + 2 * e));
    }
  };
  enclose(a.groups, GROUP, a.centres, a.reach);
  enclose((a.groups + GROUP - 1) / GROUP, GROUP * GROUP, a.tops, a.spans);
  return 0;
}

} // namespace

extern "C" MRLANG_EXPORT int64_t mrlang_cpu_dictionary(const void *p, int32_t twice) {
  return twice ? pick(*static_cast<const Problem<double> *>(p))
               : pick(*static_cast<const Problem<float> *>(p));
}

extern "C" MRLANG_EXPORT int64_t mrlang_cpu_dictionary_atoms(void *a, int32_t twice) {
  return twice ? group(*static_cast<Atoms<double> *>(a))
               : group(*static_cast<Atoms<float> *>(a));
}
