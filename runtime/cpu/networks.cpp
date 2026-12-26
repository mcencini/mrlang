// Steps of a denoising network on the CPU: see ../group_norm.h.
//
// PyTorch runs a norm, its scale and shift and the activation as four or more
// passes, each into a new array.  Here the statistics take one read and the
// rest one read and one write.  Its convolutions with few channels
// (../potential.h) read them one after the other; here a voxel's channels are one
// vector.

#include "../common/lanes.h"
#include "../group_norm.h"
#include "../potential.h"

#include <algorithm>
#include <cstring>
#include <utility>
#include <vector>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

using namespace mrlang;
using namespace mrlang_networks;

namespace {

/// Voxels of a channel, or entries of a group, one thread takes at a time.
constexpr int64_t BLOCK = 16384;

template <class T> T load(const float *p) {
  T v;
  std::memcpy(&v, p, sizeof v);
  return v;
}
template <class T> void store(float *p, T v) { std::memcpy(p, &v, sizeof v); }

/// The upper half of a float.
struct Bfloat16 {
  uint16_t bits;
};
typedef uint16_t WideHalf __attribute__((vector_size(2 * LANES)));
typedef uint32_t WideBits __attribute__((vector_size(4 * LANES)));

template <class T> T load(const Bfloat16 *p) {
  if constexpr (sizeof(T) == sizeof(float)) {
    const uint32_t bits = uint32_t(p->bits) << 16;
    return load<float>(reinterpret_cast<const float *>(&bits));
  } else {
#if defined(__AVX512F__)
    const __m256i half = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
    return reinterpret_cast<Wide>(_mm512_slli_epi32(_mm512_cvtepu16_epi32(half), 16));
#else
    WideHalf half;
    std::memcpy(&half, p, sizeof half);
    return reinterpret_cast<Wide>(__builtin_convertvector(half, WideBits) << 16);
#endif
  }
}

/// To the nearest, and to even in the middle, as PyTorch.
template <class T> void store(Bfloat16 *p, T v) {
  if constexpr (sizeof(T) == sizeof(float)) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof bits);
    p->bits = v != v ? 0x7fc0 : uint16_t((bits + 0x7fff + (bits >> 16 & 1)) >> 16);
  } else {
    const WideBits bits = reinterpret_cast<WideBits>(v);
    const WideBits up = (bits + 0x7fff + (bits >> 16 & 1)) >> 16;
    const WideBits kept = v != v ? up * 0 + 0x7fc0 : up;
#if defined(__AVX512F__) // GCC 12 makes three shuffles of the line below
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(p),
                        _mm512_cvtepi32_epi16(reinterpret_cast<__m512i>(kept)));
#else
    const WideHalf half = __builtin_convertvector(kept, WideHalf);
    std::memcpy(p, &half, sizeof half);
#endif
  }
}

float total(float v) { return v; }
float total(Wide v) {
  float s = 0;
  for (int i = 0; i < LANES; ++i)
    s += v[i];
  return s;
}

MRLANG_HD float power_of_two(float n) {
  const int32_t bits = (static_cast<int32_t>(n) + 127) << 23;
  return load<float>(reinterpret_cast<const float *>(&bits));
}
MRLANG_HD Wide power_of_two(Wide n) {
  const WideMask bits = (__builtin_convertvector(n, WideMask) + 127) << 23;
  return reinterpret_cast<Wide>(bits);
}

/// exp, by the polynomial of Cephes' expf; about 2e-7 relative.
template <class T> MRLANG_HD T exponential(T x) {
  x = select(x > 88.f, all<T>(88.f), select(x < -87.f, all<T>(-87.f), x));
  const float round = 12582912.f; // 1.5 * 2^23: what is added has no fraction left
  const T n = (x * 1.44269504088896341f + round) - round;
  x = x - n * 0.693359375f;
  x = x - n * -2.12194440e-4f;
  T p = all<T>(1.9875691500e-4f);
  p = p * x + 1.3981999507e-3f;
  p = p * x + 8.3334519073e-3f;
  p = p * x + 4.1665795894e-2f;
  p = p * x + 1.6666665459e-1f;
  p = p * x + 5.0000001201e-1f;
  p = p * x * x + x + 1.f;
  return p * power_of_two(n);
}

template <bool Silu, class T> MRLANG_HD T activation(T y) {
  return Silu ? y / (1.f + exponential<T>(-y)) : y;
}
template <bool Silu, class T> MRLANG_HD T slope(T y) {
  if (!Silu)
    return all<T>(1.f);
  const T s = 1.f / (1.f + exponential<T>(-y));
  return s * (1.f + y * (1.f - s));
}

/// f(i, T{}) for the entries [0, n): registers first, then one by one.
template <class F> MRLANG_HD void entries(int64_t n, F f) {
  int64_t i = 0;
  for (; i + LANES <= n; i += LANES)
    f(i, Wide{});
  for (; i < n; ++i)
    f(i, float{});
}

struct Moments {
  double count = 0, mean = 0, m2 = 0;
  void merge(const Moments &o) {
    const double n = count + o.count, delta = o.mean - mean;
    if (n == 0)
      return;
    m2 += o.m2 + delta * delta * count * o.count / n;
    mean += delta * o.count / n;
    count = n;
  }
};

/// About a value near the mean, so that a large offset costs no digits.
template <class E> Moments moments(const E *x, int64_t n) {
  float near = 0;
  const int64_t first = std::min<int64_t>(n, 64);
  for (int64_t i = 0; i < first; ++i)
    near += load<float>(x + i) / first;
  Wide s{}, q{};
  float s1 = 0, q1 = 0;
  int64_t i = 0;
  for (; i + LANES <= n; i += LANES) {
    const Wide v = load<Wide>(x + i) - near;
    s += v;
    q += v * v;
  }
  for (; i < n; ++i) {
    const float v = load<float>(x + i) - near;
    s1 += v;
    q1 += v * v;
  }
  const double sum = double(total(s)) + s1, squares = double(total(q)) + q1;
  return {double(n), near + sum / n, squares - sum * sum / n};
}

struct Shape {
  int64_t items, channels, voxels, groups;
  int64_t rows() const { return items * channels; }
  int64_t per_group() const { return channels / groups; }
  int64_t group(int64_t row) const {
    return row / channels * groups + row % channels / per_group();
  }
};

void finish(const std::vector<Moments> &partial, int64_t groups, int64_t parts, float eps,
            float *stats) {
  for (int64_t g = 0; g < groups; ++g) {
    Moments all;
    for (int64_t p = 0; p < parts; ++p)
      all.merge(partial[g * parts + p]);
    stats[2 * g] = static_cast<float>(all.mean);
    stats[2 * g + 1] = static_cast<float>(1.0 / std::sqrt(all.m2 / all.count + eps));
  }
}

template <class E>
void statistics(const E *x, const Shape &n, const Affine &affine, float eps, float *stats,
                int threads) {
  const int64_t size = n.per_group() * n.voxels, parts = (size + BLOCK - 1) / BLOCK;
  const int64_t groups = n.items * n.groups;
  std::vector<Moments> partial(groups * parts);
#pragma omp parallel for num_threads(threads)
  for (int64_t e = 0; e < groups * parts; ++e) {
    const int64_t from = e % parts * BLOCK, to = std::min(size, from + BLOCK);
    const E *in = x + e / parts * size;
    if (!affine.offset) {
      partial[e] = moments(in + from, to - from);
      continue;
    }
    const int64_t first = e / parts % n.groups * n.per_group();
    for (int64_t i = from; i < to;) { // by channel: each has its own
      const int64_t c = i / n.voxels, end = std::min(to, (c + 1) * n.voxels);
      Moments one = moments(in + i, end - i);
      one.mean += affine.before(first + c);
      partial[e].merge(one);
      i = end;
    }
  }
  finish(partial, groups, parts, eps, stats);
}

template <bool Silu, class E>
void apply(const E *x, E *y, const Shape &n, const Affine &affine, const float *stats,
           int threads) {
  const int64_t parts = (n.voxels + BLOCK - 1) / BLOCK;
#pragma omp parallel for num_threads(threads)
  for (int64_t e = 0; e < n.rows() * parts; ++e) {
    const int64_t row = e / parts, from = e % parts * BLOCK;
    const Channel c = affine.channel(stats, row, row % n.channels, n.group(row));
    const float a = c.a(), d = c.d();
    const E *in = x + row * n.voxels + from;
    E *out = y + row * n.voxels + from;
    entries(std::min(BLOCK, n.voxels - from), [&](int64_t i, auto lane) {
      using T = decltype(lane);
      store<T>(out + i, activation<Silu, T>(load<T>(in + i) * a + d));
    });
  }
}

/// S0 and S1 of every row from its parts, and m0 and m1 of every group.
std::vector<float> gather(const std::vector<float> &partial, int64_t parts, const Shape &n,
                          const Affine &affine, const float *stats, float *sums) {
  std::vector<float> back(2 * n.items * n.groups);
  const double size = double(n.per_group()) * n.voxels;
  for (int64_t row = 0; row < n.rows(); ++row) {
    double s0 = 0, s1 = 0;
    for (int64_t p = 0; p < parts; ++p) {
      s0 += partial[2 * (row * parts + p)];
      s1 += partial[2 * (row * parts + p) + 1];
    }
    sums[2 * row] = static_cast<float>(s0);
    sums[2 * row + 1] = static_cast<float>(s1);
    const int64_t group = n.group(row);
    const Channel c = affine.channel(stats, row, row % n.channels, group);
    back[2 * group] += static_cast<float>(c.w * c.s * s0 / size);
    back[2 * group + 1] += static_cast<float>(c.w * c.s * s1 / size);
  }
  return back;
}

template <bool Silu, class E>
void pull(const E *x, const E *g, E *dx, const Shape &n, const Affine &affine, const float *stats,
          float *sums, int threads) {
  const int64_t parts = (n.voxels + BLOCK - 1) / BLOCK;
  std::vector<float> partial(2 * n.rows() * parts);
#pragma omp parallel for num_threads(threads)
  for (int64_t e = 0; e < n.rows() * parts; ++e) {
    const int64_t row = e / parts, from = e % parts * BLOCK;
    const Channel c = affine.channel(stats, row, row % n.channels, n.group(row));
    const float a = c.a(), d = c.d(), mean = c.mean, rstd = c.rstd;
    const E *in = x + row * n.voxels + from, *by = g + row * n.voxels + from;
    Wide s0{}, s1{};
    float r0 = 0, r1 = 0;
    auto add = [&](int64_t i, auto lane, auto &sum0, auto &sum1) {
      using T = decltype(lane);
      const T v = load<T>(in + i), h = load<T>(by + i) * slope<Silu, T>(v * a + d);
      sum0 += h;
      sum1 += h * ((v - mean) * rstd);
    };
    const int64_t count = std::min(BLOCK, n.voxels - from);
    int64_t i = 0;
    for (; i + LANES <= count; i += LANES)
      add(i, Wide{}, s0, s1);
    for (; i < count; ++i)
      add(i, float{}, r0, r1);
    partial[2 * e] = total(s0) + r0;
    partial[2 * e + 1] = total(s1) + r1;
  }
  const std::vector<float> back = gather(partial, parts, n, affine, stats, sums);
#pragma omp parallel for num_threads(threads)
  for (int64_t e = 0; e < n.rows() * parts; ++e) {
    const int64_t row = e / parts, from = e % parts * BLOCK, group = n.group(row);
    const Channel c = affine.channel(stats, row, row % n.channels, group);
    const float a = c.a(), d = c.d(), mean = c.mean, rstd = c.rstd;
    const float m0 = rstd * back[2 * group], m1 = rstd * back[2 * group + 1];
    const E *in = x + row * n.voxels + from, *by = g + row * n.voxels + from;
    E *out = dx + row * n.voxels + from;
    entries(std::min(BLOCK, n.voxels - from), [&](int64_t i, auto lane) {
      using T = decltype(lane);
      const T v = load<T>(in + i), h = load<T>(by + i) * slope<Silu, T>(v * a + d);
      store<T>(out + i, h * a - m0 - (v - mean) * rstd * m1);
    });
  }
}

// The same for arrays (items, voxels, channels): a register holds neighbouring
// channels of one voxel, and what differs by channel is read from a table.

/// Voxels one thread takes at a time, and how many such parts an item has.
struct Runs {
  int64_t voxels, parts;
  explicit Runs(const Shape &n)
      : voxels(std::max<int64_t>(1, BLOCK / n.channels)), parts((n.voxels + voxels - 1) / voxels) {}
  int64_t from(int64_t part) const { return part * voxels; }
  int64_t to(int64_t part, const Shape &n) const {
    return std::min(n.voxels, (part + 1) * voxels);
  }
};

template <class E>
void statistics_last(const E *x, const Shape &n, const Affine &affine, float eps, float *stats,
                     int threads) {
  const Runs runs(n);
  std::vector<Moments> partial(n.items * n.groups * runs.parts);
#pragma omp parallel for num_threads(threads)
  for (int64_t e = 0; e < n.items * runs.parts; ++e) {
    const int64_t item = e / runs.parts, part = e % runs.parts, C = n.channels;
    const int64_t from = runs.from(part), to = runs.to(part, n);
    const E *in = x + item * n.voxels * C;
    std::vector<float> table(3 * C);
    float *near = &table[0], *s = &table[C], *q = &table[2 * C];
    const int64_t first = std::min<int64_t>(to - from, 8);
    for (int64_t v = from; v < from + first; ++v)
      for (int64_t c = 0; c < C; ++c)
        near[c] += load<float>(in + v * C + c) / first;
    for (int64_t v = from; v < to; ++v)
      entries(C, [&](int64_t c, auto lane) {
        using T = decltype(lane);
        const T value = load<T>(in + v * C + c) - load<T>(near + c);
        store<T>(s + c, load<T>(s + c) + value);
        store<T>(q + c, load<T>(q + c) + value * value);
      });
    const double count = to - from;
    for (int64_t c = 0; c < C; ++c)
      partial[(item * n.groups + c / n.per_group()) * runs.parts + part].merge(
          {count, affine.before(c) + near[c] + s[c] / count, q[c] - double(s[c]) * s[c] / count});
  }
  finish(partial, n.items * n.groups, runs.parts, eps, stats);
}

/// a and d of every row, side by side for the channels of an item.
std::vector<float> multiply_adds(const Shape &n, const Affine &affine, const float *stats) {
  std::vector<float> table(2 * n.rows());
  for (int64_t row = 0; row < n.rows(); ++row) {
    const int64_t item = row / n.channels, c = row % n.channels;
    const Channel k = affine.channel(stats, row, c, n.group(row));
    table[2 * item * n.channels + c] = k.a();
    table[(2 * item + 1) * n.channels + c] = k.d();
  }
  return table;
}

template <bool Silu, class E>
void apply_last(const E *x, E *y, const Shape &n, const Affine &affine, const float *stats,
                int threads) {
  const Runs runs(n);
  const std::vector<float> table = multiply_adds(n, affine, stats);
#pragma omp parallel for num_threads(threads)
  for (int64_t e = 0; e < n.items * runs.parts; ++e) {
    const int64_t item = e / runs.parts, part = e % runs.parts, C = n.channels;
    const float *a = &table[2 * item * C], *d = a + C;
    for (int64_t v = runs.from(part); v < runs.to(part, n); ++v) {
      const E *in = x + (item * n.voxels + v) * C;
      E *out = y + (item * n.voxels + v) * C;
      entries(C, [&](int64_t c, auto lane) {
        using T = decltype(lane);
        store<T>(out + c, activation<Silu, T>(load<T>(in + c) * load<T>(a + c) + load<T>(d + c)));
      });
    }
  }
}

template <bool Silu, class E>
void pull_last(const E *x, const E *g, E *dx, const Shape &n, const Affine &affine,
               const float *stats, float *sums, int threads) {
  const Runs runs(n);
  const int64_t C = n.channels;
  const std::vector<float> table = multiply_adds(n, affine, stats);
  std::vector<float> partial(2 * n.rows() * runs.parts);
#pragma omp parallel for num_threads(threads)
  for (int64_t e = 0; e < n.items * runs.parts; ++e) {
    const int64_t item = e / runs.parts, part = e % runs.parts;
    const float *a = &table[2 * item * C], *d = a + C;
    std::vector<float> both(2 * C); // sums of h and of h x
    float *s0 = &both[0], *s1 = &both[C];
    for (int64_t v = runs.from(part); v < runs.to(part, n); ++v) {
      const E *in = x + (item * n.voxels + v) * C, *by = g + (item * n.voxels + v) * C;
      entries(C, [&](int64_t c, auto lane) {
        using T = decltype(lane);
        const T value = load<T>(in + c);
        const T h = load<T>(by + c) * slope<Silu, T>(value * load<T>(a + c) + load<T>(d + c));
        store<T>(s0 + c, load<T>(s0 + c) + h);
        store<T>(s1 + c, load<T>(s1 + c) + h * value);
      });
    }
    for (int64_t c = 0; c < C; ++c) {
      const int64_t row = item * C + c, group = n.group(row);
      partial[2 * (row * runs.parts + part)] = s0[c];
      partial[2 * (row * runs.parts + part) + 1] =
          (s1[c] - (stats[2 * group] - affine.before(c)) * s0[c]) * stats[2 * group + 1];
    }
  }
  const std::vector<float> back = gather(partial, runs.parts, n, affine, stats, sums);
  // out = h a - (x k + l), with k and l one per group, laid out by channel
  std::vector<float> lines(2 * n.rows());
  for (int64_t row = 0; row < n.rows(); ++row) {
    const int64_t item = row / C, c = row % C, group = n.group(row);
    const float mean = stats[2 * group] - affine.before(c), rstd = stats[2 * group + 1];
    lines[2 * item * C + c] = rstd * rstd * back[2 * group + 1];
    lines[(2 * item + 1) * C + c] = rstd * back[2 * group] - mean * lines[2 * item * C + c];
  }
#pragma omp parallel for num_threads(threads)
  for (int64_t e = 0; e < n.items * runs.parts; ++e) {
    const int64_t item = e / runs.parts, part = e % runs.parts;
    const float *a = &table[2 * item * C], *d = a + C, *k = &lines[2 * item * C], *l = k + C;
    for (int64_t v = runs.from(part); v < runs.to(part, n); ++v) {
      const int64_t at = (item * n.voxels + v) * C;
      entries(C, [&](int64_t c, auto lane) {
        using T = decltype(lane);
        const T value = load<T>(x + at + c), up = load<T>(a + c);
        const T h = load<T>(g + at + c) * slope<Silu, T>(value * up + load<T>(d + c));
        store<T>(dx + at + c, h * up - load<T>(l + c) - value * load<T>(k + c));
      });
    }
  }
}

template <class E>
void norm(const void *in, void *out, const Shape &n, const Affine &affine, float eps, bool silu,
          bool known, float *stats, bool last, int threads) {
  const E *x = static_cast<const E *>(in);
  E *y = static_cast<E *>(out);
  if (!known)
    (last ? statistics_last<E> : statistics<E>)(x, n, affine, eps, stats, threads);
  if (last)
    (silu ? apply_last<true, E> : apply_last<false, E>)(x, y, n, affine, stats, threads);
  else
    (silu ? apply<true, E> : apply<false, E>)(x, y, n, affine, stats, threads);
}

template <class E>
void norm_vjp(const void *in, const void *by, void *out, const Shape &n, const Affine &affine,
              bool silu, const float *stats, float *sums, bool last, int threads) {
  const auto run = last ? (silu ? pull_last<true, E> : pull_last<false, E>)
                        : (silu ? pull<true, E> : pull<false, E>);
  run(static_cast<const E *>(in), static_cast<const E *>(by), static_cast<E *>(out), n, affine,
      stats, sums, threads);
}

/// `C` registers of one channel each, of neighbouring voxels, to those with the
/// channels of a voxel side by side, or back.
template <int C, class V, size_t... K> void zip(V *v, std::index_sequence<K...>) {
  constexpr int W = sizeof...(K);
  for (int stage = 1; stage < C; stage *= 2) {
    V t[C];
    for (int c = 0; c < C / 2; ++c) {
      const V a = v[c], b = v[c + C / 2];
      t[2 * c] = __builtin_shufflevector(a, b, (K / 2 + (K % 2) * W)...);
      t[2 * c + 1] = __builtin_shufflevector(a, b, (W / 2 + K / 2 + (K % 2) * W)...);
    }
    for (int c = 0; c < C; ++c)
      v[c] = t[c];
  }
}

template <int C, class V, size_t... K> void unzip(V *v, std::index_sequence<K...>) {
  for (int stage = 1; stage < C; stage *= 2) {
    V t[C];
    for (int c = 0; c < C / 2; ++c) {
      const V a = v[2 * c], b = v[2 * c + 1];
      t[c] = __builtin_shufflevector(a, b, (2 * K)...);
      t[c + C / 2] = __builtin_shufflevector(a, b, (2 * K + 1)...);
    }
    for (int c = 0; c < C; ++c)
      v[c] = t[c];
  }
}

struct Weights3 {
  const float *in, *back;
  int64_t nz, ny, nx;
  const int32_t *turn;
  float *partial;
  int rows, threads;

  template <int I, int O> void run() const {
    constexpr int G = I < 4 ? I : 4;
    using V = Lanes<O>;
    const int64_t area = ny * nx, lines = nz * ny;
#pragma omp parallel for num_threads(threads)
    for (int row = 0; row < rows; ++row)
      for (int64_t line = lines * row / rows; line < lines * (row + 1) / rows; ++line)
        for (int tap = 0; tap < 27; ++tap) {
          const int64_t dy = tap / 3 % 3 - 1, dx = tap % 3 - 1, y = line % ny + dy;
          if (y < 0 || y >= ny)
            continue;
          const float *a = in + ((tap / 9) * area + (line + dy) * nx + dx) * I;
          const float *b = back + line * nx * O;
          float *to = partial + (int64_t(row) * 27 + turn[tap]) * I * O;
          for (int from = 0; from < I; from += G) {
            V sum[G] = {};
            for (int64_t x = std::max<int64_t>(-dx, 0); x < nx - std::max<int64_t>(dx, 0);
                 ++x) {
              const V v = load<V>(b + x * O);
              for (int i = 0; i < G; ++i)
                sum[i] += a[x * I + from + i] * v;
            }
            for (int i = 0; i < G; ++i) {
              float *t = to + (from + i) * O;
              store<V>(t, load<V>(t) + sum[i]);
            }
          }
        }
  }
};

struct Filter3 {
  const float *in;
  float *out;
  const float *weights;
  int64_t nz, ny, nx;
  const float *settings;
  float *energy, share;
  int add, threads;

  // Inside, a line of the image has one channel after the other, so that a register
  // holds neighbouring voxels, all of it used however few the channels are.  Each
  // thread keeps the nine lines around the one it writes, and turns three a line.
  static constexpr int W = LANES;
  using Each = std::make_index_sequence<W>;

  /// One line of `in`, from place 1 on; `to` has zeros around it.
  template <int I> void enter(const float *from, float *to, int64_t stride) const {
    int64_t x = 0;
    for (; x + W <= nx; x += W) {
      Wide v[I];
      for (int i = 0; i < I; ++i)
        v[i] = load<Wide>(from + x * I + i * W);
      unzip<I>(v, Each{});
      for (int i = 0; i < I; ++i)
        store<Wide>(to + i * stride + 1 + x, v[i]);
    }
    for (; x < nx; ++x)
      for (int i = 0; i < I; ++i)
        to[i * stride + 1 + x] = from[x * I + i];
  }

  template <int O> void leave(const float *from, float *to, int64_t stride) const {
    const float by = share;
    int64_t x = 0;
    for (; x + W <= nx; x += W) {
      Wide v[O];
      for (int o = 0; o < O; ++o)
        v[o] = load<Wide>(from + o * stride + x);
      zip<O>(v, Each{});
      for (int o = 0; o < O; ++o) {
        float *t = to + x * O + o * W;
        store<Wide>(t, add ? load<Wide>(t) + by * v[o] : by * v[o]);
      }
    }
    for (; x < nx; ++x)
      for (int o = 0; o < O; ++o)
        to[x * O + o] = (add ? to[x * O + o] : 0.f) + by * from[o * stride + x];
  }

  /// `respond` for a line; what `share` and `add` ask for concerns the energy only.
  template <int O> void bent(float *r, int64_t stride, float *e) const {
    const float beta = settings[0], weak = settings[1];
    for (int o = 0; o < O; ++o) {
      const float s = settings[2 + o], each = share / (s * s), back = 1.f / s;
      float *u = r + o * stride;
      const bool more = o > 0 || add;
      if (e)
#pragma omp simd
        for (int64_t x = 0; x < nx; ++x) {
          const float g = u[x] * s;
          e[x] = (more ? e[x] : 0.f) + (huber(beta * g) / beta - weak * huber(g)) * each;
        }
      if (out)
#pragma omp simd
        for (int64_t x = 0; x < nx; ++x) {
          const float g = u[x] * s;
          u[x] = (clip(beta * g) - weak * clip(g)) * back;
        }
    }
  }

  template <int I, int O> void run() const {
    constexpr int Q = (O + 3) / 4 * 4;
    constexpr int B = O < 8 ? O : W < 16 ? 8 : O; // channels of a tile
    constexpr int N = B < 8 ? 8 / B : 1;          // and its registers along x
    const int64_t area = ny * nx, wide = (nx + N * W - 1) / (N * W) * (N * W);
    const int64_t stride = wide + 16;
#pragma omp parallel num_threads(threads)
    {
      std::vector<float> held(9 * I * stride, 0.f), made(O * stride);
      int64_t which[9];
      std::fill(which, which + 9, int64_t(-1));
#pragma omp for schedule(static)
      for (int64_t line = 0; line < nz * ny; ++line) {
        const int64_t y = line % ny;
        const float *rows[9], *taps[9];
        int count = 0;
        for (int dz = 0; dz < 3; ++dz)
          for (int dy = -1; dy <= 1; ++dy) {
            if (y + dy < 0 || y + dy >= ny)
              continue; // a line of zeros
            const int64_t from = line + dz * ny + dy;
            const int slot = dz * 3 + int((y + dy) % 3);
            float *to = held.data() + slot * I * stride;
            if (which[slot] != from) {
              enter<I>(in + from * nx * I, to, stride);
              which[slot] = from;
            }
            rows[count] = to;
            taps[count++] = weights + (dz * 3 + dy + 1) * 3 * I * Q;
          }
        for (int first = 0; first < O; first += B)
          for (int64_t x = 0; x < nx; x += N * W) {
            Wide sum[B][N] = {};
            for (int k = 0; k < count; ++k)
              for (int dx = 0; dx < 3; ++dx) {
                const float *w = taps[k] + dx * I * Q + first;
                const float *v = rows[k] + x + dx;
                for (int i = 0; i < I; ++i, w += Q, v += stride) {
                  __builtin_prefetch(v + N * W + 16);
                  Wide a[N];
                  for (int n = 0; n < N; ++n)
                    a[n] = load<Wide>(v + n * W);
#pragma GCC unroll 16
                  for (int o = 0; o < B; ++o)
#pragma GCC unroll 8
                    for (int n = 0; n < N; ++n)
                      sum[o][n] += w[o] * a[n];
                }
              }
            for (int o = 0; o < B; ++o)
              for (int n = 0; n < N; ++n)
                store<Wide>(made.data() + (first + o) * stride + x + n * W, sum[o][n]);
          }
        float *to = out ? out + line * nx * O : nullptr;
        if (settings) {
          bent<O>(made.data(), stride, energy ? energy + line * nx : nullptr);
          if (to)
            Filter3{in, out, weights, nz, ny, nx, settings, energy, 1.f, 0, 1}.template leave<O>(
                made.data(), to, stride);
        } else {
          leave<O>(made.data(), to, stride);
        }
      }
    }
  }
};

} // namespace

#define MRLANG_API extern "C" __attribute__((visibility("default")))

/// y (which may be x), and the mean and reciprocal deviation of every group, unless they
/// are known, for float (dtype 0) or bfloat16 (2).
MRLANG_API void mrlang_cpu_group_norm(const void *x, void *y, const int64_t *shape,
                                      const float *weight, const float *bias, const float *scale,
                                      const float *shift, const float *offset, float eps, int silu,
                                      int known, float *stats, int channels_last, int dtype, int threads) {
  const Shape n{shape[0], shape[1], shape[2], shape[3]};
  (dtype ? norm<Bfloat16> : norm<float>)(x, y, n, {weight, bias, scale, shift, offset}, eps, silu, known, stats,
                                         channels_last, threads);
}

/// The gradient by x (dx may be g), and S0 and S1 of every item and channel.
MRLANG_API void mrlang_cpu_group_norm_vjp(const void *x, const void *g, void *dx,
                                          const int64_t *shape, const float *weight,
                                          const float *bias, const float *scale, const float *shift,
                                          const float *offset, int silu, const float *stats, float *sums,
                                          int channels_last, int dtype, int threads) {
  const Shape n{shape[0], shape[1], shape[2], shape[3]};
  (dtype ? norm_vjp<Bfloat16> : norm_vjp<float>)(x, g, dx, n, {weight, bias, scale, shift, offset}, silu,
                                                 stats, sums, channels_last, threads);
}

/// As mrlang_cuda_filter3; false for other channels than the published network's.
MRLANG_API int mrlang_cpu_filter3(const float *in, float *out, const float *weights,
                                  const int64_t *shape /* channels in, out; z of out, y, x */,
                                  const float *settings, float *energy, float share, int add,
                                  int threads) {
  const Filter3 step{in,       out,    weights, shape[2], shape[3], shape[4],
                     settings, energy, share,   add,      threads};
  return filter_of(shape[0], shape[1], step);
}

/// As mrlang_cuda_weights3; false for other channels than the published network's.
MRLANG_API int mrlang_cpu_weights3(const float *in, const float *back, const int64_t *shape,
                                   const int32_t *turn, float *partial, int rows,
                                   int threads) {
  const Weights3 step{in, back, shape[2], shape[3], shape[4], turn, partial, rows, threads};
  return shape[0] < shape[1] && filter_of(shape[0], shape[1], step);
}

/// As mrlang_cuda_bend_and_sum, for any number of rows.
MRLANG_API int mrlang_cpu_bend_and_sum(float *u, float *v, int64_t count,
                                       const float *settings, float energy, float share,
                                       float *partial, int rows, int threads) {
#pragma omp parallel for num_threads(threads)
  for (int row = 0; row < rows; ++row) {
    float sums[18] = {};
    for (int64_t i = count * row / rows; i < count * (row + 1) / rows; ++i)
      bend<16>(u + i * 16, v ? v + i * 16 : nullptr, settings, energy, share, sums);
    for (int i = 0; i < 18; ++i)
      partial[row * 18 + i] += sums[i];
  }
  return 1;
}

/// As mrlang_cuda_turn_on.
MRLANG_API int mrlang_cpu_turn_on(float *u, float *v, uint32_t *noted, int64_t count,
                                  const float *settings, int threads) {
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int64_t i = 0; i < count; ++i) {
    const uint32_t bits = u ? curved<16>(u + i * 16, settings) : noted[i];
    if (u && noted)
      noted[i] = bits;
    turn_on<16>(v + i * 16, bits, settings);
    if (u)
      std::memcpy(u + i * 16, v + i * 16, 16 * sizeof(float));
  }
  return 1;
}
