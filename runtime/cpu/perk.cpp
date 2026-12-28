// ../perk.h on the CPU: voxels side by side in the lanes of some registers, a feature
// after the other, and the blocks of voxels shared among PyTorch's OpenMP threads.

#include "../perk.h"

#include <algorithm>
#include <cstring>
#include <vector>

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using namespace mrlang_perk;

namespace {

constexpr int SIDE = 4, BLOCK = SIDE * LANES; // voxels at a time

Wide get(const float *from) {
  Wide a;
  std::memcpy(&a, from, sizeof a);
  return a;
}

/// sin(2 pi u) for |u| <= 1/4, by its series.
Wide sine(Wide u) {
  const Wide z = 6.283185307179586f * u, w = z * z;
  Wide s = -2.5052108e-08f + 1.6059044e-10f * w;
  s = 2.7557319e-06f + s * w;
  s = -1.9841270e-04f + s * w;
  s = 8.3333333e-03f + s * w;
  s = -1.6666667e-01f + s * w;
  return z + z * w * s;
}

/// Turns without the whole ones, from -1/2 to 1/2.
Wide part(Wide turns) {
  const Wide half = turns > 0.f ? Wide{} + 0.5f : Wide{} - 0.5f;
  return turns - __builtin_convertvector(__builtin_convertvector(turns + half, WideMask), Wide);
}
Wide cosine(Wide turns) { return sine(0.25f - size(part(turns))); }
Wide sine_of(Wide turns) {
  const Wide t = part(turns), a = 0.25f - size(size(t) - 0.25f);
  return sine(t < 0.f ? -a : a);
}

/// What a thread works in.  Everything has its voxels last, BLOCK of them.
struct Room {
  std::vector<Wide> held;
  Wide *raw, *x, *y, *gx, *gy; // signal, inputs, outputs, and what those are weighted with
  Taken<Wide> taken[SIDE];
  explicit Room(const Problem &q) : held(2 * SIDE * (q.numbers() + q.inputs() + q.outputs())) {
    raw = held.data();
    x = raw + SIDE * q.numbers();
    y = x + SIDE * q.inputs();
    gx = y + SIDE * q.outputs();
    gy = gx + SIDE * (q.numbers() + q.inputs());
  }
};

void block(const Problem &q, int64_t first, Room &room) {
  const int count = static_cast<int>(std::min<int64_t>(BLOCK, q.voxels() - first));
  const int D = q.inputs(), P = q.outputs();
  std::fill(room.held.begin(), room.held.end(), Wide{});
  float *const raw = reinterpret_cast<float *>(room.raw);
  for (int k = 0; k < q.K; ++k)
    for (int v = 0; v < count; ++v)
      for (int c = 0; c < q.parts; ++c)
        raw[(c * q.K + k) * BLOCK + v] = q.image[q.at(first + v, k) + c];
  for (int e = 0; e < q.extra; ++e)
    std::copy_n(q.known + e * q.voxels() + first, count,
                reinterpret_cast<float *>(room.x) + (q.signals + e) * BLOCK);

  for (int s = 0; s < SIDE; ++s) {
    const auto given = [&](int d) { return room.raw[d * SIDE + s]; };
    room.taken[s] = take<Wide>(q, given);
    for (int d = 0; d < q.signals; ++d)
      room.x[d * SIDE + s] = without<Wide>(q, room.taken[s], given, d);
  }

  const auto turns = [&](int f, Wide *angle) {
    const float *const w = q.turns + int64_t(f) * D;
    for (int s = 0; s < SIDE; ++s)
      angle[s] = Wide{} + q.shift[f];
    for (int d = 0; d < D; ++d)
      for (int s = 0; s < SIDE; ++s)
        angle[s] += w[d] * room.x[d * SIDE + s];
  };
  for (int p = 0; p < P; ++p)
    for (int s = 0; s < SIDE; ++s)
      room.y[p * SIDE + s] = Wide{} + q.centre[p];
  for (int f = 0; f < q.features && !q.back; ++f) {
    const float *const w = q.weight + int64_t(f) * P;
    Wide angle[SIDE];
    turns(f, angle);
    for (int s = 0; s < SIDE; ++s)
      angle[s] = cosine(angle[s]);
    for (int p = 0; p < P; ++p)
      for (int s = 0; s < SIDE; ++s)
        room.y[p * SIDE + s] += w[p] * angle[s];
  }

  const auto density = [&](int v) { return q.density + (first + v) * q.parts; };
  if (!q.back) {
    const float *const y = reinterpret_cast<const float *>(room.y);
    for (int p = 0; p < q.parameters; ++p)
      std::copy_n(y + p * BLOCK, count, q.values + p * q.voxels() + first);
    for (int v = 0; v < count; ++v) {
      const Taken<Wide> &t = room.taken[v / LANES];
      const float size = t.n[v % LANES] * y[(P - 1) * BLOCK + v];
      density(v)[0] = size * t.p.x[v % LANES];
      if (q.parts == 2)
        density(v)[1] = size * t.p.y[v % LANES];
    }
    return;
  }

  // Weights of the outputs, and of the length and the phase through the density.
  float *const gy = reinterpret_cast<float *>(room.gy);
  float along[BLOCK] = {}, across[BLOCK] = {};
  for (int p = 0; p < q.parameters; ++p)
    std::copy_n(q.values + p * q.voxels() + first, count, gy + p * BLOCK);
  for (int v = 0; v < count; ++v) {
    const Taken<Wide> &t = room.taken[v / LANES];
    const int i = v % LANES;
    const float a = density(v)[0], b = q.parts == 2 ? density(v)[1] : 0.f;
    along[v] = t.n[i] * (a * t.p.x[i] + b * t.p.y[i]);
    across[v] = t.n[i] * (b * t.p.x[i] - a * t.p.y[i]);
  }
  std::copy_n(along, BLOCK, gy + (P - 1) * BLOCK);
  for (int f = 0; f < q.features; ++f) {
    const float *const w = q.weight + int64_t(f) * P, *const u = q.turns + int64_t(f) * D;
    Wide angle[SIDE], through[SIDE] = {};
    turns(f, angle);
    for (int p = 0; p < P; ++p)
      for (int s = 0; s < SIDE; ++s)
        through[s] += w[p] * room.gy[p * SIDE + s];
    for (int s = 0; s < SIDE; ++s) {
      room.y[(P - 1) * SIDE + s] += w[P - 1] * cosine(angle[s]);
      through[s] *= -6.283185307179586f * sine_of(angle[s]);
    }
    for (int d = 0; d < q.signals; ++d)
      for (int s = 0; s < SIDE; ++s)
        room.gx[d * SIDE + s] += u[d] * through[s];
  }
  for (int s = 0; s < SIDE; ++s) {
    const auto given = [&](int d) { return room.raw[d * SIDE + s]; };
    // The last output is what the length is multiplied by.
    const Wide last = room.y[(P - 1) * SIDE + s];
    give_back<Wide>(
        q, room.taken[s], [&](int d) { return without<Wide>(q, room.taken[s], given, d); },
        [&](int d) { return room.gx[d * SIDE + s]; },
        [&](int d, Wide value) { room.gx[d * SIDE + s] = value; }, last * get(along + s * LANES),
        last * get(across + s * LANES));
  }
  const float *const g = reinterpret_cast<const float *>(room.gx);
  for (int k = 0; k < q.K; ++k)
    for (int v = 0; v < count; ++v)
      for (int c = 0; c < q.parts; ++c)
        q.back[q.at(first + v, k) + c] = g[(c * q.K + k) * BLOCK + v];
}

} // namespace

// Parameters and density of every voxel, or with `back` the adjoint of the derivative for
// the image.
extern "C" MRLANG_EXPORT int64_t mrlang_cpu_perk(const Problem *p, int32_t threads) {
  const Problem q = *p;
#pragma omp parallel num_threads(threads)
  {
    Room room(q);
#pragma omp for schedule(static)
    for (int64_t v = 0; v < q.voxels(); v += BLOCK)
      block(q, v, room);
  }
  return 0;
}
