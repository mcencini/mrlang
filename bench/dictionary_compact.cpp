// CPU bench only. Decode one group, score the batch, retain one ID per voxel.
#include "dictionary_score.h"
#include "dictionary_decode.h"

// Three retained bytes of a rounded FP32 component, most significant first.
static float unpack24(const void *packed, int index) {
  const auto *p = static_cast<const uint8_t *>(packed) + 3LL * index;
  const uint32_t bits = uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8;
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

static void scan(const void *packed, const double *norm, int count, int voxels,
                 int K, int paired, int format, int *index, const float *signals,
                 float *data, float *best, float *out) {
  const int components = K * (1 + paired);
  for (int base = 0; base < count; base += GROUP) {
    if (format == 0) {
      const auto *raw = static_cast<const float *>(packed) + base * components;
      for (int j = 0; j < components; ++j)
        for (int k = 0; k < GROUP; ++k)
          data[j * GROUP + k] = float(double(raw[j * GROUP + k]) / norm[base + k]);
    } else if (format == 3) {
      for (int j = 0; j < components; ++j)
        for (int k = 0; k < GROUP; ++k) {
          const int at = j * GROUP + k;
          data[at] = float(double(unpack24(packed, base * components + at)) / norm[base + k]);
        }
    } else {
      const auto *raw = static_cast<const uint16_t *>(packed) + base * components;
      (format == 2 ? decode<true> : decode<false>)(raw, norm + base, data, components);
    }
    for (int i = 0; i < voxels; ++i) {
      evaluate(data, signals + i * components, K, paired, out);
      const float peak = across<float>(largest(out, GROUP));
      if (peak > best[i]) {
        best[i] = peak;
        index[i] = base + int(find(out, peak));
      }
    }
  }
}

extern "C" int compact(const void *packed, const double *norm, const float *x,
                       int count, int voxels, int K, int paired, int format,
                       int *index) {
  if (count < GROUP || count % GROUP || K != 32 || voxels < 1 || voxels > 256)
    return 0;
  const int components = K * (1 + paired);
  std::vector<float> signals(voxels * components), data(components * GROUP), best(voxels, -1.f);
  float out[GROUP];
  for (int i = 0; i < voxels; ++i) {
    const float *v = x + i * components;
    float peak = 0;
    for (int j = 0; j < components; ++j)
      peak = std::max(peak, std::abs(v[j]));
    const float by = near_one(peak);
    for (int j = 0; j < components; ++j)
      signals[i * components + j] = v[j] * by;
  }
  scan(packed, norm, count, voxels, K, paired, format, index, signals.data(),
       data.data(), best.data(), out);
  return 1;
}

// A streamed (voxels, K) batch may reuse x as projection. All scoring
// finishes before projection, and a fit consumes the entire voxel first.
extern "C" int tiled(const void *packed, const double *norm, const float *x,
                     int rows, int voxels, int paired, int format,
                     int *index, float *scale, float *projection, float *room, int floats,
                     int voxel_major) {
  constexpr int K = 32;
  const int parts = paired + 1, components = K * parts;
  const auto offset = [&](int j, int64_t i) {
    return (voxel_major ? i * K + j : j * int64_t(voxels) + i) * parts;
  };
  const int tile = floats / (components + 1) - GROUP;
  if (tile < 1 || rows < 1 || rows > (1 << 24) || voxels < 1)
    return 0;
  const int count = (rows + GROUP - 1) / GROUP * GROUP;
  float *data = room, *out = data + GROUP * components;
  float *best = out + GROUP, *signals = best + tile;
  for (int64_t start = 0; start < voxels; start += tile) {
    const int n = int(std::min<int64_t>(tile, voxels - start));
    for (int i = 0; i < n; ++i) {
      float peak = 0;
      float *s = signals + i * components;
      for (int j = 0; j < components; ++j) {
        s[j] = x[offset(j % K, start + i) + j / K];
        if (!std::isfinite(s[j]))
          return 0;
        peak = std::max(peak, std::abs(s[j]));
      }
      const float by = near_one(peak);
      for (int j = 0; j < components; ++j)
        s[j] *= by;
    }
    std::fill_n(best, n, -1.f);
    scan(packed, norm, count, n, K, paired, format, index + start,
         signals, data, best, out);
    // Reuse group storage for the selected direction and its projection.
    for (int64_t i = start; i < start + n; ++i) {
      const int row = index[i] = std::min(index[i], rows - 1);
      for (int j = 0; j < components; ++j) {
        const int at = (row / GROUP * components + j) * GROUP + row % GROUP;
        const auto *p = static_cast<const uint16_t *>(packed);
        const float raw = !format ? static_cast<const float *>(packed)[at]
                                  : format == 3 ? unpack24(packed, at)
                                  : format == 2 ? component<true>(p + at) : component<false>(p + at);
        data[j] = float(double(raw) / norm[row]);
      }
      float re = 0, im = 0;
      for (int j = 0; j < K; ++j) {
        const float *v = x + offset(j, i);
        re += data[j] * v[0];
        if (paired) {
          re += data[K+j] * v[1];
          im += data[j] * v[1] - data[K+j] * v[0];
        }
      }
      const float inv = float(1. / norm[row]);
      scale[i * parts] = re * inv;
      if (paired)
        scale[i * parts + 1] = im * inv;
      for (int j = 0; j < K; ++j) {
        float *y = projection + offset(j, i);
        y[0] = re * data[j];
        if (paired) {
          y[0] -= im * data[K+j];
          y[1] = im * data[j] + re * data[K+j];
        }
      }
    }
  }
  return 1;
}
