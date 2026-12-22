// ../expm.h on the CPU: a matrix per lane of a vector of doubles, and the
// vectors shared among PyTorch's OpenMP threads.

#include "../expm.h"

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using namespace mrlang_expm;

namespace {

constexpr int WIDE = LANES / 2;
using Doubles = double __attribute__((vector_size(8 * WIDE)));

struct Vector {
  int64_t first;
  int held; // matrices in it; the last one fills the other lanes

  static int64_t place(const Problem &p, int64_t matrix, int part, int entry) {
    const int64_t each = int64_t(p.n) * p.n * (1 + p.complex);
    return (part * p.count + matrix) * each + entry;
  }
  Doubles read(const Problem &p, int part, int entry) const {
    double v[WIDE];
    for (int w = 0; w < WIDE; ++w)
      v[w] = p.in[place(p, first + (w < held ? w : held - 1), part, entry)];
    Doubles out;
    std::memcpy(&out, v, sizeof out);
    return out;
  }
  void write(const Problem &p, int part, int entry, const Doubles &x) const {
    double v[WIDE];
    std::memcpy(v, &x, sizeof v);
    for (int w = 0; w < held; ++w)
      p.out[place(p, first + w, part, entry)] = v[w];
  }
  double largest(const Doubles *row, int n) const {
    double most = 0.0;
    for (int w = 0; w < held; ++w) {
      double sum = 0.0;
      for (int j = 0; j < n; ++j)
        sum += std::fabs(row[j][w]);
      most = sum > most ? sum : most;
    }
    return most;
  }
};

template <class N, int n, bool COMPLEX> struct Run {
  static int64_t run(const Problem &p) {
    const int64_t vectors = (p.count + WIDE - 1) / WIDE;
#pragma omp parallel for schedule(static) if (p.count > 256)
    for (int64_t i = 0; i < vectors; ++i) {
      const int64_t left = p.count - i * WIDE;
      one<N, n, COMPLEX>(p, Vector{i * WIDE, static_cast<int>(left < WIDE ? left : WIDE)});
    }
    return 0;
  }
};

} // namespace

extern "C" MRLANG_EXPORT int64_t mrlang_cpu_expm(const Problem *p) {
  return pick<Doubles, Run>(*p);
}
