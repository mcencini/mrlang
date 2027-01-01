// GPU replay of the emitted standalone passes in test_gridded.py.
// Use the test's independently binned trajectory without a cuFINUFFT plan.
#include "nufft_points.cuh"
#include "samples.h"

namespace {
using namespace mrlang_points;

static thread_local void *expected;

Points with_row(void *self, const void *row, int64_t each) {
  auto p = *static_cast<const Points *>(self);
  p.row = static_cast<const cx *>(row);
  p.each = each;
  return p;
}

int read_grid(void *self, const void *weights, const void *row, int64_t each,
              const void *grid, void *samples, int add, void *stream) {
  return stream != expected ||
         !gather(with_row(self, row, each), static_cast<const cx *>(weights),
                 static_cast<const cx *>(grid), static_cast<cx *>(samples), add != 0, 1,
                 static_cast<cudaStream_t>(stream));
}

int add_grid(void *self, const void *weights, const void *row, int64_t each,
             const void *samples, void *grid, void *stream) {
  return stream != expected ||
         !spread(with_row(self, row, each), static_cast<const cx *>(weights),
                 static_cast<const cx *>(samples), static_cast<cx *>(grid), 1,
                 static_cast<cudaStream_t>(stream));
}
} // namespace

extern "C" int prepare(MrlangSamples *s, void *stream, unsigned *bits) {
  expected = stream;
  s->gather = read_grid;
  s->spread = add_grid;
  return mrlang_points::touch(*static_cast<const mrlang_points::Points *>(s->self), bits,
                              static_cast<cudaStream_t>(stream));
}
