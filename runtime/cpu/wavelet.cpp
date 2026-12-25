// Wavelet transforms of any size on the CPU: see ../wavelet.h.
//
// The lines are the compiler's (compiler/lib/Dialect/MRI/LowerWavelet.cpp, in
// kernels_cpu); here is in which order they are taken, and by which thread.

#include "../wavelet.h"

#include <algorithm>
#include <vector>

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using namespace mrlang_wavelet;

namespace {

/// Reals the compiled lines take at once.
constexpr int64_t WIDTH = 16;

/// One line, or WIDTH reals of neighbouring ones: the data, the distance of its
/// entries, how many, where the high band starts; how many reals (`partly`);
/// the filters, their taps, the edges, and working memory.
using Lines = void (*)(float *, int64_t, int64_t, int64_t, int64_t, const float *, int64_t,
                       int64_t, float *);
enum { ACROSS, PARTLY, ALONG };
Lines compiled[2][3]; // splitting, joining

struct Call {
  int rank;
  const int64_t *stride; // in complex numbers
  const float *filters;
  int taps, mode;

  /// Lines, or registers of them, of a step.
  int64_t count(const Step &s) const {
    const int64_t all = lines(s, rank), row = s.extent[rank - 1];
    if (s.axis == rank - 1 || !dense() || row == 0)
      return all;
    return all / row * ((2 * row + WIDTH - 1) / WIDTH);
  }
  bool dense() const { return stride[rank - 1] == 1; }

  void run(cx *x, const Step &s, int64_t from, int64_t to, float *work) const {
    const Lines *const code = compiled[mode & SYNTHESIS ? 1 : 0];
    const int last = rank - 1;
    const int64_t apart = 2 * stride[s.axis], edges = mode & (MIRROR | PERIODIC);
    const auto go = [&](Lines f, int64_t at, int64_t reals) {
      f(reinterpret_cast<float *>(x + at), apart, s.n, s.high, reals, filters, taps, edges, work);
    };
    if (s.axis == last && dense()) {
      for (int64_t i = from; i < to; ++i)
        go(code[ALONG], line(s, rank, stride, i), 0);
    } else if (!dense()) { // a line at a time
      for (int64_t i = from; i < to; ++i)
        go(code[PARTLY], line(s, rank, stride, i), 2);
    } else {
      const int64_t row = 2 * s.extent[last], strips = (row + WIDTH - 1) / WIDTH;
      for (int64_t i = from; i < to; ++i) {
        const int64_t left = row - i % strips * WIDTH;
        go(code[left < WIDTH ? PARTLY : ACROSS],
           line(s, last, stride, i / strips) + i % strips * (WIDTH / 2), left);
      }
    }
  }
};

} // namespace

/// The compiled lines: splitting across, partly, along; then joining.
extern "C" MRLANG_EXPORT void mrlang_cpu_wavelet_lines(void *const *functions) {
  for (int i = 0; i < 6; ++i)
    compiled[i / 3][i % 3] = reinterpret_cast<Lines>(functions[i]);
}

extern "C" MRLANG_EXPORT const char *
mrlang_cpu_wavelet(void *data, int rank, const int64_t *stride, const Step *steps, int64_t count,
                   const float *filters, int taps, int mode, int threads) {
  if (rank > MAX_RANK || taps > MAX_TAPS)
    return "too many axes or filter taps";
  if (taps % 2)
    return "no code for this filter length";
  if (!compiled[0][0])
    return "the compiled lines are missing";
  cx *const x = static_cast<cx *>(data);
  const Call call{rank, stride, filters, taps, mode};
  int64_t longest = 0;
  for (int64_t i = 0; i < count; ++i)
    longest = std::max(longest, steps[i].n);
#pragma omp parallel num_threads(threads)
  {
    std::vector<float> work((longest + 5 * taps + 16) * WIDTH);
    for (int64_t i = 0; i < count;) {
      // Steps along other axes than the first: all of them on one place of it
      // before the next, which stays in the cache, where there are enough places.
      const int64_t places = steps[i].extent[0];
      int64_t end = i;
      while (end < count && rank > 1 && steps[end].axis != 0 && steps[end].extent[0] == places)
        ++end;
      if (end > i && (threads == 1 || places >= 2 * threads)) {
#pragma omp for schedule(static)
        for (int64_t place = 0; place < places; ++place)
          for (int64_t k = i; k < end; ++k) {
            Step part = steps[k];
            part.extent[0] = 1;
            call.run(x + place * stride[0], part, 0, call.count(part), work.data());
          }
        i = end;
        continue;
      }
      const int64_t all = call.count(steps[i]), parts = std::min<int64_t>(all, 16 * threads);
#pragma omp for schedule(static)
      for (int64_t part = 0; part < parts; ++part)
        call.run(x, steps[i], part * all / parts, (part + 1) * all / parts, work.data());
      ++i;
    }
  }
  return nullptr;
}
