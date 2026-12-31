// ../real_filter.h on a card.
//
// On the caller's stream, in the CUDA context of the calling thread (PyTorch's).  Nothing
// is allocated: the result's own memory holds the spectra.
//
// A block has some lines in shared memory and transforms them by lines/transform.h, which
// leaves the frequencies of y in an order of its own in the image's memory: the pass along
// z asks `order` which they are, and the way back undoes it.  Along x they lie in their
// natural order, where the first and the last of a row are found together.  Passes for
// three axes:
//
//   rows, y, z there and back, y back, rows back        5, 10 trips through memory
//
// and for each further filter four more: rows back, the weights and rows again are one.

#include <cuda_runtime.h>

#include "../real_filter.h"
#ifdef MRLANG_CARD_ON_HOST // the tests'
#define MRLANG_SYNC() __syncthreads()
#endif
#include "../cuda/lines/transform.h"

using namespace mrlang_real_filter;
using mrlang_lines::cplx;

extern __shared__ unsigned char room[];

namespace {

/// Threads of a block.  The kernels are compiled for four blocks at a time, 64 registers a
/// thread; those for any factor (`Heavy`) for two.
#ifdef MRLANG_CARD_ON_HOST
constexpr int THREADS = 32; // each is a thread of the processor there
#else
constexpr int THREADS = 256;
#endif
/// Bytes of a block's tile at the most: two of them fit every card's shared memory.
constexpr int64_t TILE = 32 << 10;

/// exp(-2 pi i k / P) of a length P, and the length.
struct Line {
  const cplx *turns;
  mrlang_lines::Length length;
};

struct Card {
  Problem p;
  float scale;
  int64_t half;
  Line z, y, x; // x: of n / 2
  const Number *row; // cosine and sine of 2 pi k / n, k <= n / 4
};

__device__ __forceinline__ cplx *tile() { return reinterpret_cast<cplx *>(room); }
__device__ __forceinline__ mrlang_lines::Row side_by_side(unsigned T) {
  return mrlang_lines::Row(T, T < 16 ? (T > 1 ? T / 2 : 1) : 0);
}

__device__ __forceinline__ float weighed(const Weight &w, int64_t start, int64_t x, float v) {
  if (!w.data)
    return v;
  const float by = w.data[start + x * w.strides[3]];
  return v * (w.squared ? by * by : by);
}

/// The transforms of T rows.
template <class L> struct Rows {
  const Card &q;
  const L l;
  const unsigned T, half = l.P, tid = threadIdx.x, threads = blockDim.x;
  const mrlang_lines::Row Q;
  const int64_t first = int64_t(blockIdx.x) * T, count = q.p.images * q.p.n[0] * q.p.n[1];

  __device__ Rows(const Card &q, L l, unsigned T) : q(q), l(l), T(T), Q(side_by_side(T)) {}

  __device__ bool inside(unsigned c) const { return first + c < count; }
  __device__ cplx &at(unsigned e, unsigned c) const { return tile()[e * Q + c]; }

  __device__ int64_t start(const int64_t *strides, unsigned c) const {
    const int64_t row = first + c, plane = row / q.p.n[1];
    return row % q.p.n[1] * strides[2] + plane % q.p.n[0] * strides[1] +
           plane / q.p.n[0] * strides[0];
  }

  /// Weights in front of the transform; `from` null: the rows are in the tile.
  __device__ void weigh(const float *from, int w) const {
    const Weight &by = q.p.weights[w];
    if (!from && !by.data)
      return;
    for (unsigned c = 0; c < T; ++c) {
      if (!inside(c))
        continue;
      const float *const row = from + (first + c) * q.p.n[2];
      const int64_t begin = start(by.strides, c);
      for (unsigned j = tid; j < half; j += threads) {
        cplx v;
        if (from)
          v.x = row[2 * j], v.y = row[2 * j + 1];
        else
          v = at(j, c);
        v.x = weighed(by, begin, 2 * j, v.x);
        v.y = weighed(by, begin, 2 * j + 1, v.y);
        at(j, c) = v;
      }
    }
    __syncthreads();
  }

  __device__ void forward() const { mrlang_lines::forward(tile(), Q, T, l, q.x.turns, half, tid, threads); }
  __device__ void inverse() const { mrlang_lines::inverse(tile(), Q, T, l, q.x.turns, half, tid, threads); }

  /// From the transforms of the pairs in the tile to the spectra in `to`.
  __device__ void spectra(cplx *to) const {
    for (unsigned c = 0; c < T; ++c) {
      if (!inside(c))
        continue;
      cplx *const row = to + (first + c) * half;
      for (unsigned k = tid; k <= half / 2; k += threads) {
        cplx a = at(mrlang_lines::spot(l, k), c);
        if (k == 0) {
          row[0].x = 2 * (a.x + a.y);
          row[0].y = 2 * (a.x - a.y);
          continue;
        }
        cplx b = at(mrlang_lines::spot(l, half - k), c);
        untangle(a.x, a.y, b.x, b.y, q.row[k].x, q.row[k].y, false);
        row[half - k] = b;
        row[k] = a;
      }
    }
  }

  __device__ void pairs(const cplx *from) const {
    for (unsigned c = 0; c < T; ++c)
      for (unsigned k = tid; k <= half / 2; k += threads) {
        cplx a = mrlang_lines::czero(), b = a;
        if (inside(c)) {
          const cplx *const row = from + (first + c) * half;
          a = row[k];
          if (k)
            b = row[half - k];
        }
        if (k == 0) {
          b.x = a.x + a.y;
          b.y = a.x - a.y;
          at(mrlang_lines::spot(l, 0), c) = b;
          continue;
        }
        untangle(a.x, a.y, b.x, b.y, q.row[k].x, q.row[k].y, true);
        at(mrlang_lines::spot(l, half - k), c) = b;
        at(mrlang_lines::spot(l, k), c) = a;
      }
    __syncthreads();
  }

  __device__ void give(float *to) const {
    for (unsigned c = 0; c < T; ++c) {
      if (!inside(c))
        continue;
      float *const row = to + (first + c) * q.p.n[2];
      for (unsigned j = tid; j < half; j += threads) {
        const cplx v = at(j, c);
        row[2 * j] = v.x;
        row[2 * j + 1] = v.y;
      }
    }
  }

  /// A filter along x alone: the rows' own spectra times the function, in the tile.
  __device__ void times(const Function &f) const {
    for (unsigned c = 0; c < T; ++c) {
      if (!inside(c))
        continue;
      const int64_t row = first + c, plane = row / q.p.n[1], y = row % q.p.n[1];
      const int64_t z = plane % q.p.n[0], image = plane / q.p.n[0];
      const auto by = [&](cplx v, int64_t k) {
        const Number h = acting(q.p, f, image, z, y, k);
        cplx o;
        o.x = q.scale * (v.x * h.x - v.y * h.y);
        o.y = q.scale * (v.x * h.y + v.y * h.x);
        return o;
      };
      for (unsigned k = tid; k <= half / 2; k += threads) {
        cplx &one = at(mrlang_lines::spot(l, k), c);
        cplx a = one;
        if (k == 0) {
          const float u = 2 * q.scale * (a.x + a.y) * acting(q.p, f, image, z, y, 0).x;
          const float v = 2 * q.scale * (a.x - a.y) * acting(q.p, f, image, z, y, half).x;
          a.x = u + v;
          a.y = u - v;
          one = a;
          continue;
        }
        cplx &other = at(mrlang_lines::spot(l, half - k), c);
        cplx b = other;
        untangle(a.x, a.y, b.x, b.y, q.row[k].x, q.row[k].y, false);
        a = by(a, k);
        b = by(b, half - k);
        untangle(a.x, a.y, b.x, b.y, q.row[k].x, q.row[k].y, true);
        other = b;
        one = a;
      }
    }
    __syncthreads();
  }
};

enum Way { START, END, BETWEEN, ALONE };

template <class L, int WAY>
__global__ __launch_bounds__(THREADS, std::is_same<L, mrlang_lines::Heavy>::value ? 2 : 4)
void k_rows(Card q, L l, unsigned T, int filter, const float *from, float *to) {
  const Rows<L> r(q, l, T);
  if constexpr (WAY == END || WAY == BETWEEN) {
    r.pairs(reinterpret_cast<const cplx *>(from));
    r.inverse();
    r.weigh(nullptr, filter);
  } else {
    r.weigh(from, filter);
  }
  if constexpr (WAY == START || WAY == BETWEEN) {
    r.forward();
    r.spectra(reinterpret_cast<cplx *>(to));
  }
  if constexpr (WAY == ALONE) {
    r.forward();
    r.times(q.p.functions[filter]);
    r.inverse();
    r.weigh(nullptr, filter + 1);
  }
  if constexpr (WAY == END || WAY == ALONE)
    r.give(to);
}

/// T columns of a plane along y; `back` takes what the way there left.
template <class L>
__global__ __launch_bounds__(THREADS, std::is_same<L, mrlang_lines::Heavy>::value ? 2 : 4)
void k_columns(Card q, L l, unsigned T, int back, cplx *data) {
  const mrlang_lines::Row Q = side_by_side(T);
  const unsigned tid = threadIdx.x, threads = blockDim.x, P = l.P;
  const int64_t x = int64_t(blockIdx.x) * T;
  data += blockIdx.y * q.half * P + x;
  const unsigned live = q.half - x < T ? unsigned(q.half - x) : T;
  for (unsigned k = tid; k < P * T; k += threads)
    tile()[k / T * Q + k % T] = k % T < live ? data[k / T * q.half + k % T] : mrlang_lines::czero();
  __syncthreads();
  if (back)
    mrlang_lines::inverse(tile(), Q, T, l, q.y.turns, P, tid, threads);
  else
    mrlang_lines::forward(tile(), Q, T, l, q.y.turns, P, tid, threads);
  for (unsigned k = tid; k < P * T; k += threads)
    if (k % T < live)
      data[k / T * q.half + k % T] = tile()[k / T * Q + k % T];
}

/// The filter's axis farthest out: z of three axes, y of two.
struct Across {
  const Card &q;
  const int64_t many, stride, image, other; // lines side by side; what is their place
  int64_t base;

  __device__ Across(const Card &q)
      : q(q), many(q.p.axes > 2 ? q.p.n[1] : q.p.n[0]), stride(q.p.axes > 2 ? q.p.n[1] * q.half : q.half),
        image(blockIdx.y / many), other(blockIdx.y % many),
        base(q.p.axes > 2 ? image * q.p.n[0] * stride : (image * many + other) * q.p.n[1] * stride) {}

  /// Where line `place` of the other axis starts.
  __device__ int64_t line(int64_t place) const { return base + (q.p.axes > 2 ? place * q.half : 0); }

  __device__ Number at(const Function &f, int64_t frequency, int64_t beside, int64_t x) const {
    return q.p.axes > 2 ? acting(q.p, f, image, frequency, beside, x)
                        : acting(q.p, f, image, beside, frequency, x);
  }
};

struct Times {
  const Across &a;
  const Function &f;
  int64_t beside, x;

  __device__ cplx mid(unsigned at, cplx v) const {
    const Number h = a.at(f, at & 0xffffu, beside, x + (at >> 16));
    cplx o;
    o.x = a.q.scale * (v.x * h.x - v.y * h.y);
    o.y = a.q.scale * (v.x * h.y + v.y * h.x);
    return o;
  }
};

/// There, times the function and back, for all columns but the first.
template <class L>
__global__ __launch_bounds__(THREADS, std::is_same<L, mrlang_lines::Heavy>::value ? 2 : 4)
void k_across(Card q, L l, unsigned T, int filter, cplx *data) {
  const mrlang_lines::Row Q = side_by_side(T);
  const unsigned tid = threadIdx.x, threads = blockDim.x, P = l.P;
  const Across a(q);
  const int64_t x = int64_t(blockIdx.x) * T;
  data += a.line(a.other) + x;
  const unsigned live = q.half - x < T ? unsigned(q.half - x) : T;
  const auto mine = [&](unsigned c) { return c < live && x + c > 0; };
  for (unsigned k = tid; k < P * T; k += threads)
    tile()[k / T * Q + k % T] = mine(k % T) ? data[k / T * a.stride + k % T] : mrlang_lines::czero();
  __syncthreads();
  const Times op = {a, q.p.functions[filter],
                    q.p.axes > 2 ? int64_t(mrlang_lines::order(q.y.length, unsigned(a.other))) : a.other, x};
  const cplx *const turns = q.p.axes > 2 ? q.z.turns : q.y.turns;
  mrlang_lines::there_and_back(tile(), Q, T, l, turns, P, 0, live, tid, threads,
                               [](unsigned c) { return c << 16; }, op);
  for (unsigned k = tid; k < P * T; k += threads)
    if (mine(k % T))
      data[k / T * a.stride + k % T] = tile()[k / T * Q + k % T];
}

/// The same for the first column: a block has the lines at y and -y.
template <class L>
__global__ __launch_bounds__(THREADS, std::is_same<L, mrlang_lines::Heavy>::value ? 2 : 4)
void k_first(Card q, L l, int filter, cplx *data) {
  const mrlang_lines::Row Q = side_by_side(2);
  const unsigned tid = threadIdx.x, threads = blockDim.x, P = l.P;
  Across a(q);
  const bool deep = q.p.axes > 2;
  const int64_t y = deep ? blockIdx.x : a.other, minus = deep && y ? q.p.n[1] - y : y;
  if (deep)
    a.base = int64_t(blockIdx.y) * q.p.n[0] * a.stride;
  const auto place = [&](int64_t k) { return deep ? int64_t(mrlang_lines::spot(q.y.length, unsigned(k))) : 0; };
  cplx *const line[2] = {data + a.line(place(y)), data + a.line(place(minus))};
  for (unsigned k = tid; k < 2 * P; k += threads)
    tile()[k / 2 * Q + k % 2] = line[k % 2][k / 2 * a.stride];
  __syncthreads();
  const cplx *const turns = deep ? q.z.turns : q.y.turns;
  mrlang_lines::forward(tile(), Q, 2, l, turns, P, tid, threads);
  const Function &f = q.p.functions[filter];
  const int64_t image = deep ? blockIdx.y : a.image;
  for (unsigned k = tid; k < P; k += threads) {
    cplx &one = tile()[mrlang_lines::spot(l, k) * Q];
    cplx &other = tile()[mrlang_lines::spot(l, k ? P - k : 0) * Q + 1];
    Number u{one.x, one.y}, v{other.x, other.y};
    const auto h = [&](int64_t x) {
      return deep ? acting(q.p, f, image, k, y, x) : acting(q.p, f, image, y, k, x);
    };
    first_column(u, v, false, h(0), h(q.half), q.scale);
    one.x = u.x, one.y = u.y;
    other.x = v.x, other.y = v.y;
  }
  __syncthreads();
  mrlang_lines::inverse(tile(), Q, 2, l, turns, P, tid, threads);
  for (unsigned k = tid; k < 2 * P; k += threads)
    if (k % 2 == 0 || minus != y) // else both are the same line
      line[k % 2][k / 2 * a.stride] = tile()[k / 2 * Q + k % 2];
}

/// Lines of P that a block takes, 16 or fewer.
unsigned lines_of(unsigned P) {
  unsigned T = 16;
  while (T > 1 && int64_t(sizeof(cplx)) * T * P * 3 / 2 > TILE)
    T /= 2;
  return T;
}
/// Bytes of T lines of P as `side_by_side` lays them.
size_t shared(unsigned P, unsigned T) {
  const unsigned jump = T < 16 ? (T > 1 ? T / 2 : 1) : 0;
  return sizeof(cplx) * (size_t(P) * T + size_t(P / 8) * jump + T);
}
unsigned blocks(int64_t of, unsigned each) { return unsigned((of + each - 1) / each); }

/// `run` with the length as the kind that has kernels of its own.
template <class Run> void by_length(const mrlang_lines::Length &l, Run run) {
  if (is_light(l))
    run(mrlang_lines::Light{l});
  else if (is_wide(l))
    run(mrlang_lines::Wide{l});
  else
    run(mrlang_lines::Heavy{l});
}

template <int WAY>
void rows(const Card &q, int filter, const float *from, float *to, cudaStream_t stream) {
  by_length(q.x.length, [&](auto l) {
    const unsigned T = lines_of(l.P);
    const unsigned grid = blocks(q.p.images * q.p.n[0] * q.p.n[1], T);
    k_rows<decltype(l), WAY><<<grid, THREADS, shared(l.P, T), stream>>>(q, l, T, filter, from, to);
  });
}

void columns(const Card &q, bool back, cplx *data, cudaStream_t stream) {
  by_length(q.y.length, [&](auto l) {
    const unsigned T = lines_of(l.P);
    const dim3 grid(blocks(q.half, T), unsigned(q.p.images * q.p.n[0]));
    k_columns<decltype(l)><<<grid, THREADS, shared(l.P, T), stream>>>(q, l, T, back, data);
  });
}

void across(const Card &q, int filter, cplx *data, cudaStream_t stream) {
  const bool deep = q.p.axes > 2;
  by_length(deep ? q.z.length : q.y.length, [&](auto l) {
    const unsigned T = lines_of(l.P), beside = unsigned(q.p.images * (deep ? q.p.n[1] : q.p.n[0]));
    const dim3 grid(blocks(q.half, T), beside);
    k_across<decltype(l)><<<grid, THREADS, shared(l.P, T), stream>>>(q, l, T, filter, data);
    const dim3 few = deep ? dim3(unsigned(q.p.n[1] / 2 + 1), unsigned(q.p.images)) : dim3(1, beside);
    k_first<decltype(l)><<<few, THREADS, shared(l.P, 2), stream>>>(q, l, filter, data);
  });
}

thread_local const char *why = nullptr;

/// The lengths of `p` as its kernels take them, or false and `why`.
bool lengths(const Problem &p, Card &q) {
  if ((why = refusal(p)))
    return false;
  Line *const line[3] = {&q.z, &q.y, &q.x};
  for (int a = 3 - int(p.axes); a < 3; ++a) {
    const int64_t length = a == 2 ? p.n[2] / 2 : p.n[a];
    if (length > 65535 || !mrlang_lines::length_of(unsigned(length), &line[a]->length) ||
        shared(unsigned(length), 2) > (48 << 10)) {
      why = "a length that a card's lines do not take";
      return false;
    }
  }
  if (p.images * p.n[0] > 65535 || p.images * p.n[1] > 65535) {
    why = "too many images";
    return false;
  }
  return true;
}

} // namespace

extern "C" {

__attribute__((visibility("default"))) int mrlang_cuda_real_bind(const mrlang::RealFactor *terms, int count, int *slots) {
  return mrlang::bind_real(terms, count, slots, MAX_FILTERS);
}

/// y = filters x, where `from` and `to` may be the same.  `tables`: exp(-2 pi i k / P) for
/// the lengths of z and y and for half of x, and the cosine and sine of 2 pi k / n of x;
/// those of an axis that is not transformed are not read.
__attribute__((visibility("default"))) int64_t
mrlang_cuda_real_filter(const void *problem, const void *from, void *to, const void *const *tables,
                        void *queue) {
  Card q;
  q.p = *static_cast<const Problem *>(problem);
  const Problem &p = q.p;
  if (!lengths(p, q))
    return 1;
  q.half = p.n[2] / 2;
  const double size = 4. * double(q.half) * double(p.axes > 1 ? p.n[1] : 1) * double(p.axes > 2 ? p.n[0] : 1);
  q.z.turns = static_cast<const cplx *>(tables[0]);
  q.y.turns = static_cast<const cplx *>(tables[1]);
  q.x.turns = static_cast<const cplx *>(tables[2]);
  q.scale = float(1. / size);
  q.row = static_cast<const Number *>(tables[3]);
  const auto stream = static_cast<cudaStream_t>(queue);
  const float *const in = static_cast<const float *>(from);
  float *const out = static_cast<float *>(to);
  cplx *const data = static_cast<cplx *>(to);
  using mrlang::Sweep;
  mrlang::real_sweeps(p.axes, p.filters, 1, [&](mrlang::RealSweep pass) {
    const int i = pass.index;
    switch (pass.kind) {
    case Sweep::Local:
      // Weights between filters belong to the preceding inverse.
      if (i)
        q.p.weights[i].data = nullptr;
      rows<ALONE>(q, i, i ? out : in, out, stream);
      break;
    case Sweep::Enter:
      rows<START>(q, i, in, out, stream);
      break;
    case Sweep::Forward:
    case Sweep::Inverse:
      columns(q, pass.kind == Sweep::Inverse, data, stream);
      break;
    case Sweep::Spectral:
      across(q, i, data, stream);
      break;
    case Sweep::Cross:
      rows<BETWEEN>(q, i, out, out, stream);
      break;
    case Sweep::Leave:
      rows<END>(q, i, out, out, stream);
      break;
    }
  });
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

/// Whether there are kernels for these lengths.
__attribute__((visibility("default"))) int32_t mrlang_cuda_real_filter_takes(const void *problem) {
  Card q;
  return lengths(*static_cast<const Problem *>(problem), q);
}

__attribute__((visibility("default"))) const char *mrlang_cuda_real_filter_error() {
  return why ? why : "a launch failed";
}
}
