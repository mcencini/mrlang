// ../voxel_basis.h on the CPU: a voxel after the other, its matrix made and applied in the
// lanes over J, and the voxels shared among PyTorch's OpenMP threads.

#include "../voxel_basis.h"

#include <algorithm>

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using namespace mrlang_voxel_basis;

namespace {

constexpr int64_t TOGETHER = 256; // voxels between an image's rows and a thread's

/// What a thread works in.
struct Room {
  alignas(64) float D[2 * MOST * MOST];
  alignas(64) cx in[MOST * TOGETHER], out[MOST * TOGETHER];
};

/// D of a voxel, laid out as a node.
void matrix(const Problem &p, int64_t place, float *D) {
  const int64_t size = p.entries();
  if (p.field) {
    const Between b = between(p, p.field[place]);
    const float *const n = p.nodes + b.first * size;
#pragma omp simd
    for (int64_t i = 0; i < size; ++i)
      D[i] = b.h[0] * n[i] + b.h[1] * n[size + i] + b.h[2] * n[2 * size + i] +
             b.h[3] * n[3 * size + i];
    return;
  }
  std::fill_n(D, size, 0.f);
  for (int l = 0; l < p.count; ++l) {
    const cx h = p.weights[l * p.places + place];
    for (int k = 0; k < p.K; ++k) {
      const float *const a = p.nodes + l * size + int64_t(2) * k * p.J, *const b = a + p.J;
      float *const c = D + int64_t(2) * k * p.J, *const d = c + p.J;
#pragma omp simd
      for (int j = 0; j < p.J; ++j) {
        c[j] += h.x * a[j] - h.y * b[j];
        d[j] += h.x * b[j] + h.y * a[j];
      }
    }
  }
}

void forth(const Problem &p, const float *D, const cx *x, cx *y) {
  float re[MOST] = {}, im[MOST] = {};
  for (int k = 0; k < p.K; ++k) {
    const float *const a = D + int64_t(2) * k * p.J, *const b = a + p.J;
    const cx v = x[k];
#pragma omp simd
    for (int j = 0; j < p.J; ++j) {
      re[j] += a[j] * v.x - b[j] * v.y;
      im[j] += a[j] * v.y + b[j] * v.x;
    }
  }
  for (int j = 0; j < p.J; ++j)
    y[j] = {re[j], im[j]};
}

void back(const Problem &p, const float *D, const cx *y, cx *x) {
  float re[MOST], im[MOST];
  for (int j = 0; j < p.J; ++j)
    re[j] = y[j].x, im[j] = y[j].y;
  for (int k = 0; k < p.K; ++k) {
    const float *const a = D + int64_t(2) * k * p.J, *const b = a + p.J;
    float u = 0, v = 0;
#pragma omp simd reduction(+ : u, v)
    for (int j = 0; j < p.J; ++j) {
      u += a[j] * re[j] + b[j] * im[j];
      v += a[j] * im[j] - b[j] * re[j];
    }
    x[k] = {u, v};
  }
}

} // namespace

extern "C" MRLANG_EXPORT int64_t mrlang_cpu_voxel_basis(const Problem *given, int32_t threads) {
  const Problem p = *given;
  const int from = p.adjoint ? p.J : p.K, to = p.adjoint ? p.K : p.J;
#pragma omp parallel num_threads(threads)
  {
    Room *const room = new Room;
#pragma omp for schedule(static)
    for (int64_t first = 0; first < p.voxels; first += TOGETHER) {
      const int64_t count = std::min(TOGETHER, p.voxels - first);
      for (int i = 0; i < from; ++i)
        for (int64_t v = 0; v < count; ++v)
          room->in[v * from + i] = p.x[i * p.voxels + first + v];
      for (int64_t v = 0; v < count; ++v) {
        matrix(p, (first + v) % p.places, room->D);
        (p.adjoint ? back : forth)(p, room->D, room->in + v * from, room->out + v * to);
      }
      for (int i = 0; i < to; ++i)
        for (int64_t v = 0; v < count; ++v)
          p.y[i * p.voxels + first + v] = room->out[v * to + i];
    }
    delete room;
  }
  return 0;
}
