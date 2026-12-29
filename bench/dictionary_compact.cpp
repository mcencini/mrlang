// CPU bench only. Decode one group, score the batch, retain one ID per voxel.
#include "dictionary_score.h"
#include "dictionary_decode.h"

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
  for (int base = 0; base < count; base += GROUP) {
    if (format == 0) {
      const auto *raw = static_cast<const float *>(packed) + base * components;
      for (int j = 0; j < components; ++j)
        for (int k = 0; k < GROUP; ++k)
          data[j * GROUP + k] = float(double(raw[j * GROUP + k]) / norm[base + k]);
    } else {
      const auto *raw = static_cast<const uint16_t *>(packed) + base * components;
      (format == 2 ? decode<true> : decode<false>)(raw, norm + base, data.data(), components);
    }
    for (int i = 0; i < voxels; ++i) {
      evaluate(data.data(), signals.data() + i * components, K, paired, out);
      const float peak = across<float>(largest(out, GROUP));
      if (peak > best[i]) {
        best[i] = peak;
        index[i] = base + int(find(out, peak));
      }
    }
  }
  return 1;
}
