// Link with --wrap to count actual in-place FFT buffer visits at the ABI.
// The count excludes copies, internal FFT stages and cache-line effects.
#include "schedule_cpu_waits.h"

extern "C" void __real_mrlang_cpu_fft_strided_f32(
    void *, int64_t, const int64_t *, const int64_t *, int64_t, int64_t, double, int64_t);

extern "C" void __wrap_mrlang_cpu_fft_strided_f32(
    void *x, int64_t rank, const int64_t *shape, const int64_t *strides,
    int64_t axes, int64_t forward, double scale, int64_t threads) {
  using namespace cpu_waits;
  auto &s = local();
  ++s.value[transforms];
  uint64_t bytes = 2 * 8;
  for (int64_t k = 0; k < rank; ++k)
    bytes *= shape[k];
  s.value[fft_bytes] += bytes;
  __real_mrlang_cpu_fft_strided_f32(x, rank, shape, strides, axes, forward, scale, threads);
}

extern "C" void *__real_mrlang_take(uint64_t);
extern "C" void *__wrap_mrlang_take(uint64_t bytes) {
  cpu_waits::local().value[cpu_waits::scratch_requested] += bytes;
  return __real_mrlang_take(bytes);
}

extern "C" int cpu_waits_read(uint64_t *out, unsigned n) {
  using namespace cpu_waits;
  if (!out || n != keys)
    return -1;
  for (unsigned k = 0; k < keys; ++k) {
    out[k] = 0;
    for (auto &s : slots) {
      if (s.inside)
        return -2;
      out[k] += s.value[k];
      s.value[k] = 0;
    }
  }
  return 0;
}
