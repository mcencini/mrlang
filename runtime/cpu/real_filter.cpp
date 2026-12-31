// ../real_filter.h on the CPU.  The transforms are those of the runtime's library, many
// lines at a time in a core's cache, and planes and columns are shared among PyTorch's
// OpenMP threads.

#include "../real_filter.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include <omp.h>

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using namespace mrlang_real_filter;

namespace {

/// mrlang_cpu_fft_strided_f32 of the runtime.
using Transform = void (*)(void *data, int64_t rank, const int64_t *shape, const int64_t *strides,
                           int64_t axes_mask, int64_t forward, double scale, int64_t threads);

/// Columns that are transformed side by side.
constexpr int64_t SIDE = 16;

struct Filter {
  const Problem &p;
  const Transform transform;
  const int64_t nz, ny, nx, half;
  std::vector<float> cosines, sines;
  const float scale; // of the transforms and of `untangle`

  Filter(const Problem &p, Transform transform)
      : p(p), transform(transform), nz(p.n[0]), ny(p.n[1]), nx(p.n[2]), half(nx / 2),
        cosines(half / 2 + 1), sines(half / 2 + 1),
        scale(float(1. / (4. * double(half) * double(p.axes > 1 ? ny : 1) * double(p.axes > 2 ? nz : 1)))) {
    for (int64_t k = 0; k <= half / 2; ++k) {
      const double angle = 2. * 3.14159265358979323846 * double(k) / double(nx);
      cosines[k] = float(std::cos(angle));
      sines[k] = float(std::sin(angle));
    }
  }

  void weigh(const float *from, float *to, int w, int64_t image, int64_t z) const {
    const Weight &by = p.weights[w];
    if (!by.data) {
      if (from != to)
        std::memcpy(to, from, sizeof(float) * ny * nx);
      return;
    }
    for (int64_t y = 0; y < ny; ++y, from += nx, to += nx) {
      const float *const v = by.data + image * by.strides[0] +
                         z * by.strides[1] + y * by.strides[2];
      const int64_t step = by.strides[3];
      if (step == 1 && by.squared)
        for (int64_t x = 0; x < nx; ++x)
          to[x] = from[x] * (v[x] * v[x]);
      else if (step == 1)
        for (int64_t x = 0; x < nx; ++x)
          to[x] = from[x] * v[x];
      else
        for (int64_t x = 0; x < nx; ++x)
          to[x] = from[x] * (by.squared ? v[x * step] * v[x * step] : v[x * step]);
    }
  }

  void untangled(float *row, bool back) const {
    const float a = row[0], b = row[1];
    row[0] = (back ? 1 : 2) * (a + b);
    row[1] = (back ? 1 : 2) * (a - b);
    float *const last = row + 2 * half;
#pragma omp simd
    for (int64_t k = 1; k < (half + 1) / 2; ++k)
      untangle(row[2 * k], row[2 * k + 1], last[-2 * k], last[-2 * k + 1], cosines[k], sines[k],
               back);
    if (half % 2 == 0) { // its own partner
      row[half] *= 2;
      row[half + 1] *= -2;
    }
  }

  /// The rows of a plane to their spectra, or back.
  void rows(float *plane, bool back) const {
    const int64_t shape[] = {ny, half}, strides[] = {half, 1};
    if (back)
      for (int64_t y = 0; y < ny; ++y)
        untangled(plane + y * nx, true);
    transform(plane, 2, shape, strides, 2, !back, 1., 1);
    if (!back)
      for (int64_t y = 0; y < ny; ++y)
        untangled(plane + y * nx, false);
  }

  void columns(float *plane, bool back) const {
    const int64_t shape[] = {ny, half}, strides[] = {half, 1};
    transform(plane, 2, shape, strides, 1, !back, 1., 1);
  }

  /// The frequencies from x on, `count` of them side by side, times the function.
  void times(float *line, const Function &f, int64_t image, int64_t z, int64_t y, int64_t x,
             int64_t count) const {
    if (f.even && !f.complex && f.strides[3] == 1) { // in one piece: x lies below n / 2
      const float *const h = f.data + image * f.strides[0] +
                         place(z, nz, f.centred[0] != 0, false) * f.strides[1] +
                         place(y, ny, f.centred[1] != 0, false) * f.strides[2] +
                         place(x, nx, f.centred[2] != 0, false);
      for (int64_t i = 0; i < count; ++i) {
        const float v = scale * (f.squared ? h[i] * h[i] : h[i]);
        line[2 * i] *= v;
        line[2 * i + 1] *= v;
      }
      return;
    }
    for (int64_t i = 0; i < count; ++i) {
      const Number v = acting(p, f, image, z, y, x + i);
      const float a = scale * line[2 * i], b = scale * line[2 * i + 1];
      line[2 * i] = a * v.x - b * v.y;
      line[2 * i + 1] = a * v.y + b * v.x;
    }
  }

  void first(Number &a, Number &b, bool one, const Function &f, int64_t image, int64_t z,
             int64_t y) const {
    first_column(a, b, one, acting(p, f, image, z, y, 0), acting(p, f, image, z, y, half),
                 scale);
  }

  /// There, times the function and back along an axis of `n` entries `stride` apart, for
  /// the columns from x on (not the first).
  void across(float *data, int64_t n, int64_t stride, const Function &f, int64_t image, int64_t y,
              int64_t x, int64_t count, float *room) const {
    const int64_t shape[] = {n, count}, steps[] = {count, 1};
    for (int64_t k = 0; k < n; ++k)
      std::memcpy(room + 2 * count * k, data + 2 * (k * stride + x), 2 * sizeof(float) * count);
    transform(room, 2, shape, steps, 1, 1, 1., 1);
    for (int64_t k = 0; k < n; ++k)
      times(room + 2 * count * k, f, image, p.axes > 2 ? k : y, p.axes > 2 ? y : k, x, count);
    transform(room, 2, shape, steps, 1, 0, 1., 1);
    for (int64_t k = 0; k < n; ++k)
      std::memcpy(data + 2 * (k * stride + x), room + 2 * count * k, 2 * sizeof(float) * count);
  }

  /// The same for the first column at two frequencies of the axis between, y and -y.
  void across_first(float *data, float *other, int64_t n, int64_t stride, const Function &f, int64_t image,
                    int64_t y, Number *room) const {
    const int count = data == other ? 1 : 2;
    const int64_t shape[] = {n, count}, steps[] = {count, 1};
    for (int64_t k = 0; k < n; ++k) {
      std::memcpy(room + count * k, data + 2 * k * stride, sizeof *room);
      if (count > 1)
        std::memcpy(room + count * k + 1, other + 2 * k * stride, sizeof *room);
    }
    transform(room, 2, shape, steps, 1, 1, 1., 1);
    for (int64_t k = 0; k < n; ++k) {
      const int64_t minus = k ? n - k : 0;
      if (count == 1 && minus < k)
        break;
      const int64_t at_z = p.axes > 2 ? k : y, at_y = p.axes > 2 ? y : k;
      first(room[count * k], room[count * minus + count - 1], count == 1 && minus == k, f, image,
            at_z, at_y);
    }
    transform(room, 2, shape, steps, 1, 0, 1., 1);
    for (int64_t k = 0; k < n; ++k) {
      std::memcpy(data + 2 * k * stride, room + count * k, sizeof *room);
      if (count > 1)
        std::memcpy(other + 2 * k * stride, room + count * k + 1, sizeof *room);
    }
  }

  /// All filters of a plane that is not transformed along z.
  void plane(const float *from, float *to, int64_t image, int64_t z, float *room) const {
    weigh(from, to, 0, image, z);
    mrlang::real_sweeps(p.axes, p.filters, 2, [&](mrlang::RealSweep pass) {
      const int i = pass.index;
      const Function &f = p.functions[i];
      rows(to, false);
      if (p.axes == 1) {
        for (int64_t y = 0; y < ny; ++y) {
          Number a{to[y * nx], to[y * nx + 1]}, b = a;
          first(a, b, true, f, image, z, y);
          to[y * nx] = a.x;
          to[y * nx + 1] = a.y;
          times(to + y * nx + 2, f, image, z, y, 1, half - 1);
        }
      } else {
        across_first(to, to, ny, half, f, image, z, reinterpret_cast<Number *>(room));
        for (int64_t x = 1; x < half; x += SIDE)
          across(to, ny, half, f, image, z, x, std::min(SIDE, half - x), room);
      }
      rows(to, true);
      weigh(to, to, i + 1, image, z);
    });
  }

  void run(const float *from, float *to) const {
    const int64_t size = ny * nx, all = p.images * nz;
    const int64_t blocks = (half - 1 + SIDE - 1) / SIDE;
#pragma omp parallel
    {
      std::vector<float> space(2 * SIDE * std::max(nz, ny));
      float *const room = space.data();
      if (p.axes < 3) {
#pragma omp for schedule(static)
        for (int64_t i = 0; i < all; ++i)
          plane(from + i * size, to + i * size, i / nz, i % nz, room);
      } else {
        mrlang::real_sweeps(p.axes, p.filters, 2, [&](mrlang::RealSweep pass) {
          const int i = pass.index;
          if (pass.kind != mrlang::Sweep::Spectral) {
#pragma omp for schedule(static)
            for (int64_t j = 0; j < all; ++j) {
              float *const here = to + j * size;
              if (i > 0) {
                columns(here, true);
                rows(here, true);
              }
              weigh(i ? here : from + j * size, here, i, j / nz, j % nz);
              if (i < p.filters) {
                rows(here, false);
                columns(here, false);
              }
            }
            return;
          }
          const Function &f = p.functions[i];
#pragma omp for schedule(static) nowait
          for (int64_t j = 0; j < p.images * ny; ++j)
            for (int64_t b = 0; b < blocks; ++b) {
              const int64_t x = 1 + b * SIDE;
              across(to + j / ny * nz * size + j % ny * nx, nz, ny * half, f, j / ny, j % ny, x,
                     std::min(SIDE, half - x), room);
            }
#pragma omp for schedule(static)
          for (int64_t j = 0; j < p.images * (ny / 2 + 1); ++j) {
            const int64_t image = j / (ny / 2 + 1), y = j % (ny / 2 + 1), minus = y ? ny - y : 0;
            float *const volume = to + image * nz * size;
            across_first(volume + y * nx, volume + minus * nx, nz, ny * half, f, image, y,
                         reinterpret_cast<Number *>(room));
          }
        });
      }
    }
  }
};

/// Why the last filter of this thread was not done.
thread_local const char *why = nullptr;

} // namespace

extern "C" {

MRLANG_EXPORT int mrlang_cpu_real_bind(const mrlang::RealFactor *terms, int count, int *slots) {
  return mrlang::bind_real(terms, count, slots, MAX_FILTERS);
}

/// y = filters x, where `from` and `to` may be the same.  Returns 0, or 1 and
/// mrlang_cpu_real_filter_error says why.
MRLANG_EXPORT int64_t mrlang_cpu_real_filter(const void *problem, const void *from, void *to,
                                             void *transform) {
  const Problem &p = *static_cast<const Problem *>(problem);
  if ((why = refusal(p)))
    return 1;
  Filter(p, reinterpret_cast<Transform>(transform))
      .run(static_cast<const float *>(from), static_cast<float *>(to));
  return 0;
}

MRLANG_EXPORT const char *mrlang_cpu_real_filter_error() { return why; }
}
