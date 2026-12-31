// CPU development fixture. Share the actual online candidate and rescan loops.
#include "dictionary_timed.cpp"

namespace {
constexpr int K = 32;
enum Format { Half, BFloat, Three, Byte, Full };

float pack(int format, void *table, int i, float value, double largest) {
  if (format == Byte) {
    auto q = int8_t(std::round(127. * value / largest));
    static_cast<int8_t *>(table)[i] = q;
    return q;
  }
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  if (format == Three) {
    bits = (bits + 127 + ((bits >> 8) & 1)) & ~255u;
    auto p = static_cast<uint8_t *>(table) + 3LL * i;
    for (int j = 0; j < 3; ++j)
      p[j] = bits >> (24 - 8 * j);
    return unpack24(table, i);
  }
  auto p = static_cast<uint16_t *>(table) + i;
  if (format == BFloat) {
    *p = (bits + 32767 + ((bits >> 16) & 1)) >> 16;
    return component<true>(p);
  }
  _Float16 half = static_cast<_Float16>(value);
  std::memcpy(p, &half, sizeof(half));
  return component<false>(p);
}

// Interleaved caller tensors, split complex components for the CPU scorer.
int interleaved(int j, int paired) { return paired ? (j % K) * 2 + j / K : j; }

// Keep the reduction order and the FP64 division used to prepare the original
// FP32 directions. Multiplying by the rounded amplitude reciprocal changes ties.
double length(const float *row, int c) {
  double sum = 0;
  for (int j = 0; j < c; ++j)
    sum += double(row[j]) * row[j];
  return std::sqrt(sum);
}
} // namespace

// Calibrate one row at a time. Reuse group scratch for the rounded components.
extern "C" int calibrate(int format, int n, int paired, const float *atoms,
                         void *table, double *norm, float *over,
                         double *limits, float *tmp) {
  const int c = K * (1 + paired);
  double chord = 0;
  for (int row = 0; row < n; ++row) {
    const auto a = atoms + row * c;
    const double size = length(a, c);
    double largest = 0;
    if (format == Byte)
      for (int j = 0; j < c; ++j)
        largest = std::max(largest, std::abs(double(a[j])));
    over[row] = float(1 / size);
    if (!std::isfinite(over[row]) || over[row] <= 0)
      return 0;
    double rounded = 0;
    for (int j = 0; j < c; ++j) {
      const int i = (row / GROUP * c + j) * GROUP + row % GROUP;
      const float v = a[interleaved(j, paired)];
      if (format == Full) {
        static_cast<float *>(table)[i] = float(v / size);
      } else {
        tmp[j] = pack(format, table, i, v, largest);
        rounded += double(tmp[j]) * tmp[j];
      }
    }
    if (format == Full)
      continue;
    norm[row] = std::sqrt(rounded);
    if (!std::isfinite(norm[row]) || norm[row] <= 0)
      return 0;
    double distance = 0;
    for (int j = 0; j < c; ++j) {
      const float direction = float(a[interleaved(j, paired)] / size);
      const double d = double(direction) - float(tmp[j] / norm[row]);
      distance += d * d;
    }
    chord = std::max(chord, std::sqrt(distance));
  }
  // Empirical FP32 allowance, no universal equivalence claim.
  limits[0] = chord + 1.e-6;
  limits[1] = 2.e-5;
  return limits[0] < 1;
}

// All arrays, including shortlist and group decode, belong to the caller.
extern "C" int search(int format, int n, int paired, int batch, const float *x,
                      const void *table, const double *norm, const float *atoms,
                      const float *over, const double *limits, float *split,
                      Candidate *top, float *signals, float *data, double *norms,
                      float *scores, int *index, int *width, int64_t *audit,
                      float *scale, float *projection) {
  static_assert(sizeof(Candidate) == 8 && GROUP == 64);
  const int c = K * (1 + paired);
  for (int i = 0; i < batch; ++i) {
    double largest = 0;
    for (int j = 0; j < c; ++j) {
      float v = x[i*c + interleaved(j, paired)];
      if (!std::isfinite(v))
        return 0;
      largest = std::max(largest, std::abs(double(v)));
      split[i*c+j] = v;
    }
    if (largest < 0x1p-40 || largest > 0x1p40)
      return 0;
  }
  const int cap = format == Full ? 0 : 16;
  // The synchronous caller keeps the source tensor live through this batch.
  // Place just the requested direction in its lane of the reused group.
  auto direction = [&](int row, float *to, int stride) {
    const auto a = atoms + row * c;
    const double size = length(a, c);
    for (int j = 0; j < c; ++j)
      to[j * stride] = float(a[interleaved(j, paired)] / size);
  };
  auto gather = [&](int row, float *to) { direction(row, to, GROUP); };
  if (!adaptive_in(table, norm, gather, split, n, batch, K, paired, format,
                   cap, false, cap != 0, limits[0], limits[1], index, width, audit,
                   top, signals, data, norms, scores))
    return 0;
  for (int i = 0; i < batch; ++i) {
    const int row = index[i];
    if (row < 0 || row >= n)
      return 0;
    if (cap)
      direction(row, data, 1);
    auto u = [&](int j) {
      if (cap)
        return data[j];
      return static_cast<const float *>(table)[(row/GROUP*c+j)*GROUP+row%GROUP];
    };
    float real = 0, imag = 0;
    const auto s = split + i*c;
    for (int j = 0; j < K; ++j) {
      real += u(j) * s[j];
      if (paired) {
        real += u(j+K)*s[j+K];
        imag += u(j)*s[j+K] - u(j+K)*s[j];
      }
    }
    scale[i*(1+paired)] = real * over[row];
    if (paired)
      scale[i*2+1] = imag * over[row];
    for (int j = 0; j < K; ++j) {
      auto y = projection + i*c + j*(1+paired);
      y[0] = real*u(j) - (paired ? imag*u(j+K) : 0.f);
      if (paired)
        y[1] = real*u(j+K) + imag*u(j);
    }
  }
  return 1;
}
