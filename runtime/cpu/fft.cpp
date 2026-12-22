// CPU FFT kernels of the mrlang runtime, on pocketfft (BSD-3-Clause, vendored
// in third_party/pocketfft).  pocketfft's own thread pool is never used
// (every call asks for one thread): a transform with batch dimensions is
// split over the host's pool by mrlang_parallel_for.

#define POCKETFFT_CACHE_SIZE 16
#include "pocketfft_hdronly.h"

#include "mrlang_runtime.h"

#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>

namespace {

std::atomic<uint64_t> g_calls{0}, g_unfolded{0};

/// The ranked memref descriptor behind an unranked one.
template <typename T> struct Buffer {
  T *data;
  std::vector<size_t> shape;
  std::vector<ptrdiff_t> strides; // in elements

  Buffer(int64_t rank, void *descriptor) {
    struct Header {
      T *allocated;
      T *aligned;
      int64_t offset;
      int64_t dims[1]; // sizes[rank] then strides[rank]
    };
    auto *h = static_cast<Header *>(descriptor);
    data = h->aligned + h->offset;
    shape.assign(h->dims, h->dims + rank);
    strides.assign(h->dims + rank, h->dims + 2 * rank);
  }
};

/// Multiply by exp(sign * 2 pi i * j * (n/2) / n) along every listed axis,
/// and by `constant`.  With one such pass before and one after a plain FFT
/// the transform is centered, for even and odd sizes alike.
template <typename R>
void modulate(Buffer<std::complex<R>> &buf, const std::vector<size_t> &axes,
              double sign, std::complex<double> constant) {
  size_t rank = buf.shape.size();
  std::vector<std::vector<std::complex<R>>> tables(rank);
  for (size_t axis : axes) {
    size_t n = buf.shape[axis], s = n / 2;
    tables[axis].resize(n);
    for (size_t j = 0; j < n; ++j) {
      double angle = sign * 2.0 * M_PI * double((j * s) % n) / double(n);
      tables[axis][j] = std::complex<R>(R(std::cos(angle)), R(std::sin(angle)));
    }
  }
  size_t total = 1;
  for (size_t n : buf.shape)
    total *= n;
  if (total == 0)
    return;
  std::vector<size_t> index(rank, 0);
  std::complex<R> c(R(constant.real()), R(constant.imag()));
  for (;;) {
    ptrdiff_t offset = 0;
    std::complex<R> factor = c;
    for (size_t d = 0; d < rank; ++d) {
      offset += ptrdiff_t(index[d]) * buf.strides[d];
      if (!tables[d].empty())
        factor *= tables[d][index[d]];
    }
    buf.data[offset] *= factor;
    size_t d = rank;
    while (d > 0 && ++index[d - 1] == buf.shape[d - 1])
      index[--d] = 0;
    if (d == 0)
      break;
  }
}

template <typename R>
void fft(int64_t rank, void *descriptor, int64_t axes_mask, int64_t flags) {
  Buffer<std::complex<R>> buf(rank, descriptor);
  bool inverse = flags & MRLANG_FFT_INVERSE;
  bool centered = flags & MRLANG_FFT_CENTERED;
  bool normalized = flags & MRLANG_FFT_NORMALIZED;
  g_calls.fetch_add(1, std::memory_order_relaxed);
  if (centered || normalized)
    g_unfolded.fetch_add(1, std::memory_order_relaxed);

  std::vector<size_t> axes;
  double count = 1.0, phase = 0.0;
  for (int64_t d = 0; d < rank; ++d)
    if (axes_mask & (int64_t(1) << d)) {
      axes.push_back(size_t(d));
      size_t n = buf.shape[d], s = n / 2;
      count *= double(n);
      phase += double((s * s) % n) / double(n);
    }
  for (size_t n : buf.shape)
    if (n == 0)
      return;

  std::vector<ptrdiff_t> strides(buf.strides);
  for (auto &s : strides)
    s *= ptrdiff_t(sizeof(std::complex<R>));
  R scale = normalized ? R(1.0 / std::sqrt(count)) : R(1);
  // exp(-2 pi i (j-s)(k-s)/n) = exp(-2 pi i s^2/n) exp(2 pi i ks/n)
  //                             exp(2 pi i js/n) exp(-2 pi i jk/n);
  // every sign flips for the inverse.
  double sign = inverse ? -1.0 : 1.0;
  if (centered)
    modulate(buf, axes, sign, 1.0);
  // Split along the first dimension that is not transformed, if any.
  int64_t batch = -1;
  for (int64_t d = 0; d < rank && batch < 0; ++d)
    if (!(axes_mask & (int64_t(1) << d)) && buf.shape[d] > 1)
      batch = d;
  struct Job {
    Buffer<std::complex<R>> *buf;
    const std::vector<ptrdiff_t> *strides;
    const std::vector<size_t> *axes;
    int64_t batch;
    bool inverse;
    R scale;
  } job{&buf, &strides, &axes, batch, inverse, scale};
  auto slab = [](void *context, int64_t begin, int64_t end) {
    auto *j = static_cast<Job *>(context);
    std::vector<size_t> shape(j->buf->shape);
    std::complex<R> *data = j->buf->data;
    if (j->batch >= 0) {
      shape[j->batch] = size_t(end - begin);
      data += begin * j->buf->strides[j->batch];
    }
    pocketfft::c2c(shape, *j->strides, *j->strides, *j->axes, !j->inverse,
                   data, data, j->scale, 1);
  };
  if (batch >= 0)
    mrlang_parallel_for(slab, &job, int64_t(buf.shape[batch]));
  else
    slab(&job, 0, 1);
  if (centered)
    modulate(buf, axes, sign, std::polar(1.0, -sign * 2.0 * M_PI * phase));
}

} // namespace

extern "C" {

void mrlang_cpu_fft_c2c_f32(int64_t rank, void *descriptor, int64_t axes_mask, int64_t flags) {
  fft<float>(rank, descriptor, axes_mask, flags);
}

void mrlang_cpu_fft_c2c_f64(int64_t rank, void *descriptor, int64_t axes_mask, int64_t flags) {
  fft<double>(rank, descriptor, axes_mask, flags);
}

uint64_t mrlang_cpu_fft_call_count(void) { return g_calls.load(); }
uint64_t mrlang_cpu_fft_unfolded_count(void) { return g_unfolded.load(); }

} // extern "C"
