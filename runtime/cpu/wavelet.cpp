// Wavelet transforms of any size on the CPU: see ../wavelet.h.

#include <type_traits>

#include "../wavelet.h"

#include <algorithm>
#include <cstring>
#include <vector>

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using namespace mrlang_wavelet;

namespace {

/// Lines done side by side, their complex numbers interleaved in a register.
constexpr int WIDTH = LANES / 2;

/// WIDTH registers of WIDTH numbers, turned over: number w of register i
/// becomes number i of register w.  Each round interleaves the first half of the
/// registers with the second.
inline void turn(Wide *v) {
  typedef double Pairs __attribute__((vector_size(sizeof(Wide))));
  typedef int64_t Places __attribute__((vector_size(sizeof(Wide))));
  Places first{}, second{};
  for (int w = 0; w < WIDTH; ++w) {
    first[w] = w / 2 + w % 2 * WIDTH;
    second[w] = first[w] + WIDTH / 2;
  }
  for (int round = 1; round < WIDTH; round *= 2) {
    Wide from[WIDTH];
    std::copy_n(v, WIDTH, from);
    for (int i = 0; i < WIDTH / 2; ++i) {
      const Pairs a = reinterpret_cast<Pairs>(from[i]);
      const Pairs b = reinterpret_cast<Pairs>(from[i + WIDTH / 2]);
#ifdef __clang__
      Pairs lo, hi;
      for (int w = 0; w < WIDTH; ++w) {
        lo[w] = w % 2 ? b[w / 2] : a[w / 2];
        hi[w] = w % 2 ? b[(w + WIDTH) / 2] : a[(w + WIDTH) / 2];
      }
#else
      const Pairs lo = __builtin_shuffle(a, b, first), hi = __builtin_shuffle(a, b, second);
#endif
      v[2 * i] = reinterpret_cast<Wide>(lo);
      v[2 * i + 1] = reinterpret_cast<Wide>(hi);
    }
  }
}

/// One number of each of up to WIDTH lines, whose places are `at` apart from
/// one another; next to each other in memory when `dense`.
struct Bundle {
  cx *base;
  int64_t at[WIDTH];
  int count;
  bool dense;

  Wide load(int64_t i) const {
    Wide a{};
    if (dense)
      std::memcpy(&a, base + i, sizeof a);
    else
      for (int w = 0; w < count; ++w)
        std::memcpy(reinterpret_cast<cx *>(&a) + w, base + at[w] + i, sizeof(cx));
    return a;
  }
  void store(int64_t i, Wide a) const {
    if (dense)
      std::memcpy(base + i, &a, sizeof a);
    else
      for (int w = 0; w < count; ++w)
        std::memcpy(base + at[w] + i, reinterpret_cast<const cx *>(&a) + w, sizeof(cx));
  }

  /// `n` numbers of each line, `stride` apart from place `from` on.  Those of
  /// a line that lie together are read a register at a time and turned over.
  void read(Wide *to, int64_t n, int64_t from, int64_t stride) const {
    int64_t i = 0;
    if (count == WIDTH && stride == 1 && !dense)
      for (; i + WIDTH <= n; i += WIDTH) {
        for (int w = 0; w < WIDTH; ++w)
          std::memcpy(to + i + w, base + at[w] + from + i, sizeof(Wide));
        turn(to + i);
      }
    for (; i < n; ++i)
      to[i] = load(from + i * stride);
  }
  void write(Wide *v, int64_t n, int64_t to, int64_t stride) const { // changes v
    int64_t i = 0;
    if (count == WIDTH && stride == 1 && !dense)
      for (; i + WIDTH <= n; i += WIDTH) {
        turn(v + i);
        for (int w = 0; w < WIDTH; ++w)
          std::memcpy(base + at[w] + to + i, v + i + w, sizeof(Wide));
      }
    for (; i < n; ++i)
      store(to + i * stride, v[i]);
  }
};

template <int TAPS>
void run(const Bundle &lines, const Step &s, int64_t stride, const Bank &bank, int mode,
         Wide *work) {
  const int n = static_cast<int>(s.n), m = band(n, TAPS, mode);
  Wide *const out = work + s.n + 2 * MAX_TAPS;
  if (mode & SYNTHESIS) {
    Wide *const low = work, *const high = work + m;
    lines.read(low, m, 0, stride);
    lines.read(high, m, s.high * stride, stride);
    synthesis<TAPS>(Alone{}, low, high, n, bank, mode, [&](int i, Wide a) { out[i] = a; });
    lines.write(out, n, 0, stride);
  } else {
    Wide *const x = work + TAPS;
    lines.read(x, n, 0, stride);
    analysis<TAPS>(Alone{}, x, n, bank, mode,
                   [&](int j, Wide a, Wide b) { out[j] = a, out[m + j] = b; });
    lines.write(out, m, 0, stride);
    lines.write(out + m, m, s.high * stride, stride);
    for (int64_t j = m; j < s.high; ++j) // the gap between the bands
      lines.store(j * stride, Wide{});
  }
}

} // namespace

extern "C" MRLANG_EXPORT const char *
mrlang_cpu_wavelet(void *data, int rank, const int64_t *stride, const Step *steps, int64_t count,
                   const float *filters, int taps, int mode, int threads) {
  if (rank > MAX_RANK || taps > MAX_TAPS)
    return "too many axes or filter taps";
  Bank bank;
  std::copy_n(filters, 2 * taps, bank.f);
  cx *const x = static_cast<cx *>(data);
  int64_t longest = 0;
  for (int64_t i = 0; i < count; ++i)
    longest = std::max(longest, steps[i].n);
  const bool known = with_taps(taps, [&](auto TAPS) {
#pragma omp parallel num_threads(threads)
    {
      std::vector<Wide> work(2 * longest + 6 * MAX_TAPS);
      for (int64_t i = 0; i < count; ++i) {
        const Step &s = steps[i];
        const int last = rank - 1;
        // Lines along another axis than the last are neighbours in memory.
        const bool across = s.axis != last;
        const int64_t inner = across ? s.extent[last] : 1;
        const int64_t all_lines = lines(s, rank), outer = all_lines / inner;
        const int64_t bundles = across ? (inner + WIDTH - 1) / WIDTH : 1;
        const int64_t groups = across ? outer : (outer + WIDTH - 1) / WIDTH;
#pragma omp for schedule(static) collapse(2)
        for (int64_t g = 0; g < groups; ++g)
          for (int64_t b = 0; b < bundles; ++b) {
            Bundle now{};
            if (across) {
              now.base = x + line(s, last, stride, g) + b * WIDTH * stride[last];
              now.count = static_cast<int>(std::min<int64_t>(WIDTH, inner - b * WIDTH));
              now.dense = now.count == WIDTH && stride[last] == 1;
              for (int w = 0; w < now.count; ++w)
                now.at[w] = w * stride[last];
            } else {
              now.base = x;
              now.count = static_cast<int>(std::min<int64_t>(WIDTH, outer - g * WIDTH));
              for (int w = 0; w < now.count; ++w)
                now.at[w] = line(s, rank, stride, g * WIDTH + w);
            }
            run<decltype(TAPS)::value>(now, s, stride[s.axis], bank, mode, work.data());
          }
      }
    }
  });
  return known ? nullptr : "no code for this filter length";
}
