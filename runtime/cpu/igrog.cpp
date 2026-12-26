// iGROG on the host: see ../igrog.h.
//
// bartorch's grog.c does a target at a time.  Here as many as a vector
// register has lanes are solved side by side, as the blocks of low_rank.cpp
// are: the systems are small (18 x 18 for 3 sources of 6 coils), and a
// Cholesky factorization of one alone has little to vectorize.

#include "../common/lanes.h"
#include "../igrog.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <new>
#include <omp.h>
#include <vector>

#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using namespace mrlang_igrog;
using namespace mrlang;

namespace {

using Z = Complex<Wide>;

inline float *lane(Z *z, int w) { return reinterpret_cast<float *>(z) + w; }

/// a -= b c, and a -= conj(b) c
inline void less(Z &a, const Z &b, const Z &c) {
  a.x -= b.x * c.x - b.y * c.y;
  a.y -= b.x * c.y + b.y * c.x;
}
inline void less_conj(Z &a, const Z &b, const Z &c) {
  a.x -= b.x * c.x + b.y * c.y;
  a.y -= b.x * c.y - b.y * c.x;
}

/// Q at the taps t, (C, C): a vector of its entries at a time, summed over the
/// nodes without leaving the registers.
void interpolate(const Problem &p, const Taps &t, float *__restrict q) {
  const int64_t entries = 2 * p.C * p.C, m = nodes(p);
  const float *table = reinterpret_cast<const float *>(p.table) + t.base * entries;
  const int planes = p.axes == 3 ? 4 : 1;
  const float *last = t.cubic[p.axes - 1];
  // The last axis is contiguous: four nodes at once from each run.
  const float *runs[16];
  float outer[16];
  for (int i = 0; i < planes; ++i)
    for (int j = 0; j < 4; ++j) {
      runs[4 * i + j] = table + (planes == 4 ? (i * m + j) * m : j * m) * entries;
      outer[4 * i + j] = planes == 4 ? t.cubic[0][i] * t.cubic[1][j] : t.cubic[0][j];
    }
  const int count = 4 * planes;
  int64_t e = 0;
  auto sum = [&](auto zero) {
    using V = decltype(zero);
    constexpr int64_t W = sizeof(V) / sizeof(float);
    for (; e + W <= entries; e += W) {
      V s[4] = {};
      for (int r = 0; r < count; ++r)
        for (int l = 0; l < 4; ++l) {
          V v;
          std::memcpy(&v, runs[r] + l * entries + e, sizeof v);
          s[l] += outer[r] * v;
        }
      const V v = last[0] * s[0] + last[1] * s[1] + last[2] * s[2] + last[3] * s[3];
      std::memcpy(q + e, &v, sizeof v);
    }
  };
  sum(Wide{});
  sum(Lanes<8>{});
  sum(Lanes<4>{});
  sum(Lanes<2>{});
}

/// The same from half of the nodes (`few`).
void interpolate_few(const Problem &p, const Taps &t, float *__restrict q) {
  const int64_t entries = 2 * p.C * p.C, m = nodes(p);
  const float *table = reinterpret_cast<const float *>(p.table) + t.base * entries;
  const bool flat = p.axes != 3;
  const float *cubic = t.cubic[p.axes - 1];
  const float part = t.part[p.axes - 1];
  // The last axis is contiguous: two nodes at once from each run, and from the middle
  // ones the two beside them.
  const float *runs[12], *ends[4];
  float weights[12][2], beside[4];
  int count = 0, whole = 0;
  for (int k = 0; k < (flat ? 4 : 16); ++k) {
    const int i = k >> 2, j = k & 3;
    if (!flat && corner(i, j))
      continue;
    const Run of = run(t, flat, i, j);
    runs[count] = table + ((flat ? j : i * m + j) * m + 1) * entries;
    if ((j == 1 || j == 2) && (flat || i == 1 || i == 2)) {
      ends[whole] = runs[count] - entries;
      beside[whole++] = of.cubics;
    }
    weights[count][0] = of.lines * (1 - part) + of.cubics * cubic[1];
    weights[count++][1] = of.lines * part + of.cubics * cubic[2];
  }
  int64_t e = 0;
  auto sum = [&](auto zero) {
    using V = decltype(zero);
    constexpr int64_t W = sizeof(V) / sizeof(float);
    const auto at = [&](const float *from) {
      V v;
      std::memcpy(&v, from + e, sizeof v);
      return v;
    };
    for (; e + W <= entries; e += W) {
      V s[4] = {};
      for (int r = 0; r < count; ++r) {
        s[0] += weights[r][0] * at(runs[r]);
        s[1] += weights[r][1] * at(runs[r] + entries);
      }
      for (int r = 0; r < whole; ++r) {
        s[2] += beside[r] * at(ends[r]);
        s[3] += beside[r] * at(ends[r] + 3 * entries);
      }
      const V v = s[0] + s[1] + cubic[0] * s[2] + cubic[3] * s[3];
      std::memcpy(q + e, &v, sizeof v);
    }
  };
  sum(Wide{});
  sum(Lanes<8>{});
  sum(Lanes<4>{});
  sum(Lanes<2>{});
}

/// What a thread needs for LANES targets.
struct Bench {
  const Problem &p;
  const int C, D, n;
  std::vector<Z> A, X, S; // (n, n) lower triangle, (n, C), (n, repeats)
  std::vector<float> q;
  float mu;

  explicit Bench(const Problem &p)
      : p(p), C(int(p.C)), D(int(p.D)), n(C * D), A(size_t(n) * n), X(size_t(n) * C),
        S(size_t(n) * p.repeats), q(2 * size_t(C) * C) {
    float trace = 0;
    for (int c = 0; c < C; ++c)
      trace += at_zero(p)[c * C + c].x;
    mu = p.lam * trace / float(C);
  }

  void put(Z *to, int w, float re, float im) {
    lane(to, w)[0] = re;
    lane(to, w)[LANES] = im;
  }

  /// Q(d) into the C x C block of `to` whose rows are `stride` apart.
  void block(const float *d, Z *to, int stride, int w) {
    const Taps t = locate(p, d);
    p.few ? interpolate_few(p, t, q.data()) : interpolate(p, t, q.data());
    const float *v = q.data(), sign = t.turned ? -1.f : 1.f;
    const int down = t.turned ? stride : 1, along = t.turned ? 1 : stride;
    for (int r = 0; r < C; ++r)
      for (int c = 0; c < C; ++c, v += 2)
        put(to + r * along + c * down, w, v[0], sign * v[1]);
  }

  /// The systems of the targets at `off`.  A block for all lanes before the
  /// next: neighbours along a readout read the same part of the table.
  void system(const float (*off)[MAX_SOURCES][3], int count) {
    const cx *zero = at_zero(p);
    for (int r = 0; r < D; ++r) {
      for (int k = 0; k <= r; ++k)
        for (int w = 0; w < LANES; ++w) {
          const float(*o)[3] = off[w < count ? w : 0]; // the first one's in idle lanes
          const float d[3] = {o[r][0] - o[k][0], o[r][1] - o[k][1], o[r][2] - o[k][2]};
          if (k < r)
            block(d, &A[size_t(r * C) * n + k * C], n, w);
          else
            block(o[r], &X[size_t(r * C) * C], C, w);
        }
      for (int c = 0; c < C; ++c)
        for (int e = 0; e <= c; ++e) {
          const cx v = zero[c * C + e];
          A[size_t(r * C + c) * n + r * C + e] = {all<Wide>(v.x + (c == e ? mu : 0.f)),
                                                  all<Wide>(v.y)};
        }
    }
  }

  /// A = L L^H, X = A^-1 X; false where a lane's system is not definite.
  /// The diagonal of L is kept as its inverse.
  bool solve() {
    WideMask bad{};
    for (int j = 0; j < n; ++j) {
      Z *Aj = &A[size_t(j) * n];
      Wide d = Aj[j].x;
      for (int k = 0; k < j; ++k)
        d -= Aj[k].x * Aj[k].x + Aj[k].y * Aj[k].y;
      bad |= ~(d > 0);
      const Wide inv = 1.f / root(select(d > 0, d, all<Wide>(1.f)));
      Aj[j].x = inv;
      for (int i = j + 1; i < n; ++i) {
        Z *Ai = &A[size_t(i) * n];
        Z s = Ai[j];
        for (int k = 0; k < j; ++k) // s -= A[i, k] conj(A[j, k])
          less_conj(s, Aj[k], Ai[k]);
        Ai[j] = inv * s;
      }
    }
    for (int i = 0; i < n; ++i) {
      Z *Xi = &X[size_t(i) * C];
      const Z *Ai = &A[size_t(i) * n];
      for (int c = 0; c < C; ++c) {
        Z s = Xi[c];
        for (int k = 0; k < i; ++k)
          less(s, Ai[k], X[size_t(k) * C + c]);
        Xi[c] = Ai[i].x * s;
      }
    }
    for (int i = n - 1; i >= 0; --i) {
      Z *Xi = &X[size_t(i) * C];
      const Wide inv = A[size_t(i) * n + i].x;
      for (int c = 0; c < C; ++c) {
        Z s = Xi[c];
        for (int k = i + 1; k < n; ++k)
          less_conj(s, A[size_t(k) * n + i], X[size_t(k) * C + c]);
        Xi[c] = inv * s;
      }
    }
    return !any_lane(bad);
  }
};

/// A readout's own arrays: its samples with the coils together, the length
/// along it and the targets that lie on the grid.
struct Readout {
  std::vector<cx> samples; // (repeats, P, C)
  std::vector<double> arc;
  std::vector<int64_t> targets;
};

void prepare(const Problem &p, int64_t s, Readout &r) {
  const int64_t P = p.samples, C = p.C;
  r.samples.resize(size_t(p.repeats * P * C));
  for (int64_t e = 0; e < p.repeats; ++e)
    for (int64_t c = 0; c < C; ++c) {
      const cx *from = p.in + ((c * p.repeats + e) * p.readouts + s) * P;
      cx *to = r.samples.data() + e * P * C + c;
      for (int64_t j = 0; j < P; ++j)
        to[j * C] = from[j];
    }
  const float *k = p.traj + s * P * p.axes;
  if (p.spacing >= 0) {
    r.arc.resize(size_t(P));
    double length = 0;
    r.arc[0] = 0;
    for (int64_t j = 1; j < P; ++j) {
      float step = 0;
      for (int a = 0; a < p.axes; ++a) {
        const float d = k[j * p.axes + a] - k[(j - 1) * p.axes + a];
        step += d * d;
      }
      r.arc[size_t(j)] = length += double(std::sqrt(step));
    }
  }
  r.targets.clear();
  for (int64_t j = 0; j < P; ++j) {
    float to[3];
    const int32_t at = nearest(p, k + j * p.axes, to);
    p.place[s * P + j] = at;
    if (at >= 0) {
      r.targets.push_back(j);
      continue;
    }
    p.noise[s * P + j] = 0.f;
    for (int64_t c = 0; c < C * p.repeats; ++c)
      p.out[(c * p.readouts + s) * P + j] = {0.f, 0.f};
  }
}

void raise(int32_t *status, int value) {
#pragma omp critical(mrlang_igrog_status)
  *status = std::max<int32_t>(*status, value);
}

/// Up to LANES targets of readout s.
void grid(const Problem &p, int64_t s, const Readout &r, Bench &b, const int64_t *targets,
          int count) {
  const int64_t P = p.samples;
  const int C = b.C, D = b.D, n = b.n;
  const float *k = p.traj + s * P * p.axes;
  float off[LANES][MAX_SOURCES][3] = {}, far = 0;
  const float most = limit(p);
  bool near = true;
  auto reach = [&](float d) {
    near = near && std::fabs(d) <= most; // false for what is not a number, too
    far = std::max(far, std::fabs(d));
  };
  for (int w = 0; w < count; ++w) {
    const int64_t j = targets[w];
    int64_t js[MAX_SOURCES];
    float to[3];
    nearest(p, k + j * p.axes, to);
    sources(p, r.arc.data(), j, js);
    for (int i = 0; i < D; ++i) {
      for (int a = 0; a < p.axes; ++a) {
        off[w][i][a] = k[js[i] * p.axes + a] - to[a];
        reach(off[w][i][a]);
        for (int l = 0; l < i; ++l)
          reach(off[w][i][a] - off[w][l][a]);
      }
      for (int64_t e = 0; e < p.repeats; ++e) {
        const cx *v = r.samples.data() + (e * P + js[i]) * C;
        for (int c = 0; c < C; ++c)
          b.put(&b.S[size_t(i * C + c) * p.repeats + e], w, v[c].x, v[c].y);
      }
    }
  }
  if (!near) {
    raise(p.status, TOO_FAR);
    raise(p.status + 1, int(std::min(far, 1e6f) * 1000.f));
    return;
  }
  b.system(off, count);
  if (!b.solve())
    return raise(p.status, NOT_DEFINITE);

  Wide gain{};
  for (const Z &x : b.X)
    gain += square<Wide>(x);
  for (int c = 0; c < C; ++c)
    for (int64_t e = 0; e < p.repeats; ++e) {
      Z v{};
      for (int i = 0; i < n; ++i) {
        const Z &x = b.X[size_t(i) * C + c], &y = b.S[size_t(i) * p.repeats + e];
        v.x += x.x * y.x + x.y * y.y;
        v.y += x.x * y.y - x.y * y.x;
      }
      cx *out = p.out + ((c * p.repeats + e) * p.readouts + s) * P;
      for (int w = 0; w < count; ++w)
        out[targets[w]] = {v.x[w], v.y[w]};
    }
  for (int w = 0; w < count; ++w)
    p.noise[s * P + targets[w]] = gain[w] / float(C);
}

} // namespace

extern "C" MRLANG_EXPORT int64_t mrlang_cpu_igrog(const Problem *given) {
  const Problem p = *given;
  p.status[0] = p.status[1] = 0;
  // A readout to a thread, or the targets of one readout to all of them.
  const bool one_by_one = p.count < 4 * omp_get_max_threads();
  Readout common;
#pragma omp parallel
  {
    // Every thread goes through every loop, also when one has failed.
    auto guarded = [&](auto &&work) {
      int32_t failed;
#pragma omp atomic read
      failed = p.status[0];
      if (failed)
        return;
      try {
        work();
      } catch (const std::bad_alloc &) {
        raise(p.status, NO_MEMORY);
      }
    };
    std::unique_ptr<Bench> bench;
    Readout mine;
    guarded([&] { bench = std::make_unique<Bench>(p); });
#pragma omp barrier
    auto some = [&](int64_t s, const Readout &r, int64_t t) {
      const int64_t left = int64_t(r.targets.size()) - t;
      grid(p, s, r, *bench, r.targets.data() + t, int(std::min<int64_t>(LANES, left)));
    };
    if (one_by_one) {
      for (int64_t i = 0; i < p.count; ++i) {
        const int64_t s = p.rows ? p.rows[i] : i;
#pragma omp single
        guarded([&] { prepare(p, s, common); });
#pragma omp for schedule(dynamic, 8)
        for (int64_t t = 0; t < int64_t(common.targets.size()); t += LANES)
          guarded([&] { some(s, common, t); });
      }
    } else {
#pragma omp for schedule(dynamic)
      for (int64_t i = 0; i < p.count; ++i)
        guarded([&] {
          const int64_t s = p.rows ? p.rows[i] : i;
          prepare(p, s, mine);
          for (int64_t t = 0; t < int64_t(mine.targets.size()); t += LANES)
            some(s, mine, t);
        });
    }
  }
  return p.status[0];
}
