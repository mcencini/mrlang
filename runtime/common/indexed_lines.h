// Indexed Cartesian whole-readout schedule. The arithmetic is shared by the
// Python interface and the standalone host tests; the transform itself is
// the acquired-line kernel in runtime/cuda/lines/{lined.cuh,acquired.cu}.
#ifndef MRLANG_COMMON_INDEXED_LINES_H
#define MRLANG_COMMON_INDEXED_LINES_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "card.h"

namespace mrlang::indexed {

/// A line list is worthwhile through three quarters of its dense grid.
/// Keep the exact integer boundary even for a batched logical image.
inline bool sparse_enough(int64_t used, int64_t total) {
  return used > 0 && total > 0 && used <= total - total / 4 - (total % 4 != 0);
}

/// An axis-local step may consume a list if every varying weight axis
/// is in the phase prefix of a trailing FFT. Return its phase rank.
/// Sampled supports one or two such axes.
inline int phase_rank(int rank, std::vector<int> fft, std::vector<int> varying) {
  if (fft.size() < 2 || fft.size() > 3 || rank < int(fft.size()) || varying.empty())
    return 0;
  const int first = rank - int(fft.size());
  for (int i = 0; i < int(fft.size()); ++i)
    if (fft[i] != first + i)
      return 0;
  for (int axis : varying)
    if (axis < first || axis >= rank - 1)
      return 0;
  return int(fft.size()) - 1;
}

/// Walk through views on either side of every readout-local factor.
/// A reshape can change which axes batch the rows, never their linear
/// order. Both the row length and the element count must survive the
/// complete chain. Rows describe (kind, input width, output width,
/// input elements, output elements), in product order.
inline std::vector<std::vector<int>> readout_edges(
    const std::vector<std::vector<int64_t>> &rows) {
  constexpr int view = 1, local = 2;
  for (const auto &row : rows)
    if (row.size() != 5)
      return {};
  std::vector<std::vector<int>> result;
  for (int i = 0; i < int(rows.size()); ++i) {
    if (rows[i][0] != local)
      continue;
    for (int way : {-1, 1}) {
      int k = i + way;
      while (k >= 0 && k < int(rows.size()) && rows[k][0] == view)
        k += way;
      if (k < 0 || k >= int(rows.size()))
        continue;
      const int near = way < 0 ? 1 : 2, own = 3 - near;
      if (rows[i][own] > 0 && rows[i][own] == rows[k][near] &&
          rows[i][own + 2] == rows[k][near + 2])
        result.push_back({i, k});
    }
  }
  return result;
}

// A sampled prefix of the phase dimensions leaves 'tail' consecutive phase
// rows at each index. A two-dimensional image has nz=1. Use 32-bit locations
// only where the existing acquired-line kernels can represent the complete grid.
inline bool fits(int64_t nz, int64_t ny, int64_t count, int64_t tail) {
  constexpr int64_t limit = std::numeric_limits<int32_t>::max();
  return nz > 0 && ny > 0 && nz <= limit / ny && tail > 0 &&
         tail <= nz * ny && (nz * ny) % tail == 0 &&
         count > 0 && count <= limit / tail;
}

// The coils that the card's kernel takes at once (LINED_HELD, acquired.cu).
inline int64_t at_once(int64_t coils, long double row) {
  int64_t batch = coils;
  while (batch > 1 && batch * row > 64 * 1024 * 1024)
    batch = batch / 2 + batch % 2;
  return batch;
}

// Whether a card takes less time this way, by the passes over its memory: the whole
// transform of the library takes every coil image through it once an axis, once more
// where it turns the lines, and once for the maps; here a coil's reached rows go through it once, and the sampled readouts once
// more. Small flat images lose: a generated kernel has a price of its own that the bytes
// saved do not pay. A40, 8 coils: 128^3 with 5 % of the lines 1.17 ms for 2.86, but
// 256^2 0.24 for 0.14. The way back costs a launch or two for each coil: 256^2 with 32
// coils A 0.24 for 0.33, A^H 0.51 for 0.38, but 512^2 with 8 coils A^H 0.27 for 0.39.
inline bool pays(int64_t nz, int64_t ny, int64_t nx, int64_t coils, int64_t count,
                 int64_t tail, int64_t reached, bool back, const card::Machine &m) {
  const double points = double(nz) * ny * nx * coils;
  const double bank = double(count) * tail * nx * coils;
  const double rows = std::min<double>(ny, double(reached) * tail) * nz * nx * coils;
  const int axes = nz > 1 ? 3 : 2;
  const double image = points / coils;
  counts::Pass whole;
  whole.moved = 8 * (image + points * (2 + 2 * (axes + 1)) + 2 * bank);
  whole.work = points * std::log2(double(nz) * ny * nx);
  whole.flight = 8 * points;
  whole.calls = 2 + axes;
  whole.library = true;
  counts::Pass phase;
  phase.moved = 8 * (image + points + (nz > 1 ? 2 * rows : 0) + bank);
  phase.work = points * std::log2(double(ny)) + rows * std::log2(double(nz));
  phase.flight = 8 * points;
  const int64_t batch = at_once(coils, 8.L * rows / coils);
  phase.calls = 2 * ((coils - 1) / batch + 1);
  if (back) { // each coil is added to the image after the one before it
    phase.moved += 8 * points;
    phase.calls = 2 * coils;
  }
  counts::Pass readout;
  readout.moved = 8 * 2 * bank;
  readout.work = bank * std::log2(double(nx));
  readout.flight = 8 * bank;
  readout.library = true;
  return card::seconds({phase, readout}, m) + card::GENERATED < card::seconds({whole}, m);
}

// Additional working bytes, excluding the caller's image, maps and final
// output. Conservative bounds for the existing line engines, plus a bank of
// sampled readouts and their FFT workspace. Compare against just ONE full
// intermediate coil grid, rather than assuming two such grids coexist.
// A card batches a coil's reached y rows (acquired.cu); the host tiles
// 16 readout points through all coils (lined.cuh).
inline bool admit(int64_t nz, int64_t ny, int64_t nx, int64_t coils,
                  int64_t count, int64_t tail, int64_t reached, bool card,
                  int64_t threads, int64_t budget) {
  if (!fits(nz, ny, count, tail) || nx <= 0 || coils <= 0 ||
      reached <= 0 || reached > count || threads <= 0 || budget <= 0)
    return false;
  const long double phase = (long double)nz * ny;
  const long double lines = (long double)count * tail;
  if (lines >= phase) // no reduction in the number of readout transforms
    return false;
  const long double rows = std::min<double>(ny, (double)reached * tail);
  const long double grid = 8 * phase * nx * coils;
  const long double bank = 8 * lines * nx * coils;
  // The row tables, duplicated host/device tables and the partition matrix.
  const long double tables = 128 * (lines + rows * nz + ny) +
                             16 * (long double)nz * nz + 1024;
  long double work;
  if (card) {
    const long double row = 8 * rows * nz * nx;
    const int64_t batch = at_once(coils, row);
    if (batch * row / 8 >= 4294967296.L ||
        (long double)batch * lines * nx >= 4294967296.L)
      return false;
    work = batch * row;
  } else {
    const int64_t workers = std::min(threads, (nx - 1) / 16 + 1);
    work = 8 * 16 * (long double)workers *
           (4 * phase + 2 * ny + 2 * nz);
  }
  const long double extra = 2 * bank + tables + work;
  return extra < grid && extra + std::max(bank, 8 * phase * nx) <= budget;
}

struct Weight { float re, im; };
static_assert(sizeof(Weight) == 2 * sizeof(float));

// fftshift(FFT(ifftshift(x)))[k] =
// FFT(x)[(k - floor(n/2)) mod n] * exp(2 pi i floor(n/2) k'/n).
// Apply the phase to the weight rather than to an image. Repeated entries
// remain repeated (the adjoint adds them), padding remains padding. A
// missing weight is one. Python supplies contiguous CPU buffers.
inline bool canonicalize(int64_t nz, int64_t ny, int64_t count, int64_t tail,
                         bool centered, int64_t locations, int64_t weights,
                         int64_t out_locations, int64_t out_weights) {
  if (!fits(nz, ny, count, tail) || !locations ||
      !out_locations || !out_weights)
    return false;
  auto at = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(locations));
  auto w = reinterpret_cast<const Weight *>(static_cast<uintptr_t>(weights));
  auto out = reinterpret_cast<int32_t *>(static_cast<uintptr_t>(out_locations));
  auto by = reinterpret_cast<Weight *>(static_cast<uintptr_t>(out_weights));
  const int64_t phase = nz * ny;
  constexpr double tau = 6.283185307179586476925286766559;
  for (int64_t j = 0; j < count; ++j) {
    if (at[j] < -1 || at[j] >= phase / tail)
      return false;
    const Weight v = w ? w[j] : Weight{1, 0};
    for (int64_t t = 0; t < tail; ++t) {
      const int64_t i = j * tail + t;
      if (at[j] == -1) {
        out[i] = -1;
        by[i] = {0, 0};
        continue;
      }
      const int64_t row = at[j] * tail + t;
      int64_t z = row / ny, y = row % ny;
      double turn = 0;
      if (centered) {
        z = (z + nz - nz / 2) % nz;
        y = (y + ny - ny / 2) % ny;
        turn = tau * (double((z * (nz / 2)) % nz) / nz +
                      double((y * (ny / 2)) % ny) / ny);
      }
      const double c = std::cos(turn), s = std::sin(turn);
      out[i] = static_cast<int32_t>(z * ny + y);
      by[i] = {float(v.re * c - v.im * s), float(v.re * s + v.im * c)};
    }
  }
  return true;
}
} // namespace mrlang::indexed
#endif
