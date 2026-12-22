// The vector passes of ../solvers.h on NVIDIA cards, in the CUDA context of
// the calling thread (PyTorch's) and on the caller's stream.
//
// A scalar lives on the card as the partial sums of at most PARTS thread
// blocks.  The pass that needs it adds them up, so a scalar costs neither a
// launch nor a transfer of its own, and the split of a sum is fixed by the
// size alone: the same input gives the same bits.

#include <cuda_runtime.h>

#include "../solvers.h"

using namespace mrlang_solvers;

namespace {

constexpr int WIDTH = 256; // threads per block
constexpr int PARTS = 256; // thread blocks, at most

int grid(int64_t n) {
  int64_t g = (n + WIDTH - 1) / WIDTH;
  return g < 1 ? 1 : g < PARTS ? static_cast<int>(g) : PARTS;
}

__device__ __forceinline__ float ratio(double a, double b) {
  return b > 0 ? static_cast<float>(a / b) : 0.0f;
}

/// The value of a scalar, for every thread of the block.
__device__ double value(const double *parts, double *shared, int count) {
  shared[threadIdx.x] = threadIdx.x < count ? parts[threadIdx.x] : 0.0;
  for (int half = WIDTH / 2; half > 0; half /= 2) {
    __syncthreads();
    if (threadIdx.x < half)
      shared[threadIdx.x] += shared[threadIdx.x + half];
  }
  __syncthreads();
  double v = shared[0];
  __syncthreads();
  return v;
}

/// The block's part of a sum.
__device__ void keep(double *parts, double *shared, double mine) {
  shared[threadIdx.x] = mine;
  for (int half = WIDTH / 2; half > 0; half /= 2) {
    __syncthreads();
    if (threadIdx.x < half)
      shared[threadIdx.x] += shared[threadIdx.x + half];
  }
  if (threadIdx.x == 0)
    parts[blockIdx.x] = shared[0];
}

#define EACH(i, n)                                                                                 \
  for (int64_t i = threadIdx.x + int64_t(WIDTH) * blockIdx.x; i < n;                                \
       i += int64_t(WIDTH) * gridDim.x)

__device__ __forceinline__ double square(float2 a) {
  return double(a.x) * a.x + double(a.y) * a.y;
}

__global__ void k_combine(bool add, float f, const float2 *in, float2 *out, int64_t n) {
  EACH(i, n) {
    float2 a = in[i], b = add ? out[i] : make_float2(0, 0);
    out[i] = make_float2(b.x + f * a.x, b.y + f * a.y);
  }
}

__global__ void k_residual(const float2 *x, float2 *r, const float2 *q, const float2 *t, float rho,
                           float lam, double *size, int64_t n) {
  __shared__ double shared[WIDTH];
  double s = 0;
  EACH(i, n) {
    float2 a = x[i], b = q[i], c = r[i];
    s += square(c);
    if (t) {
      float2 e = t[i];
      b.x += rho * e.x;
      b.y += rho * e.y;
    }
    r[i] = make_float2(c.x - b.x - lam * a.x, c.y - b.y - lam * a.y);
  }
  keep(size, shared, s);
}

__global__ void k_start(const float2 *r, float2 *p, double *rs, int64_t n) {
  __shared__ double shared[WIDTH];
  double s = 0;
  EACH(i, n) {
    float2 a = r[i];
    p[i] = a;
    s += square(a);
  }
  keep(rs, shared, s);
}

__global__ void k_curvature(const float2 *p, float2 *q, const float2 *t, double *pq, float rho,
                            float lam, int64_t n) {
  __shared__ double shared[WIDTH];
  double s = 0;
  EACH(i, n) {
    float2 a = p[i], b = q[i];
    b.x += lam * a.x;
    b.y += lam * a.y;
    if (t) {
      float2 e = t[i];
      b.x += rho * e.x;
      b.y += rho * e.y;
    }
    if (lam != 0 || t)
      q[i] = b;
    s += double(a.x) * b.x + double(a.y) * b.y;
  }
  keep(pq, shared, s);
}

__global__ void k_reduce(float2 *r, const float2 *q, const double *rs, const double *pq,
                         double *next, int64_t n) {
  __shared__ double shared[WIDTH];
  double top = value(rs, shared, gridDim.x);
  float a = ratio(top, value(pq, shared, gridDim.x));
  double s = 0;
  EACH(i, n) {
    float2 e = q[i], v = r[i];
    v.x -= a * e.x;
    v.y -= a * e.y;
    r[i] = v;
    s += square(v);
  }
  keep(next, shared, s);
}

__global__ void k_turn(float2 *x, const float2 *r, float2 *p, const double *rs, const double *pq,
                       const double *next, bool last, int64_t n) {
  __shared__ double shared[WIDTH];
  double old = value(rs, shared, gridDim.x);
  float a = ratio(old, value(pq, shared, gridDim.x));
  float b = last ? 0.0f : ratio(value(next, shared, gridDim.x), old);
  EACH(i, n) {
    float2 d = p[i], u = x[i];
    x[i] = make_float2(u.x + a * d.x, u.y + a * d.y);
    if (!last) {
      float2 v = r[i];
      p[i] = make_float2(v.x + b * d.x, v.y + b * d.y);
    }
  }
}

__global__ void k_norm(const float2 *x, const float2 *y, double *out, int64_t n) {
  __shared__ double shared[WIDTH];
  double s = 0;
  EACH(i, n) {
    float2 a = x[i];
    if (y)
      a = make_float2(a.x - y[i].x, a.y - y[i].y);
    s += square(a);
  }
  keep(out, shared, s);
}

__global__ void k_normalize(const float2 *x, float2 *y, const double *norm2, int64_t n) {
  __shared__ double shared[WIDTH];
  double s = value(norm2, shared, gridDim.x);
  float f = s > 0 ? static_cast<float>(1.0 / sqrt(s)) : 0.0f;
  EACH(i, n) {
    float2 a = x[i];
    y[i] = make_float2(f * a.x, f * a.y);
  }
}

/// sum = |fresh - old|^2;  old = fresh
__global__ void k_replace(const float2 *fresh, float2 *old, double *out, int64_t n) {
  __shared__ double shared[WIDTH];
  double s = 0;
  EACH(i, n) {
    float2 a = fresh[i], b = old[i];
    s += square(make_float2(a.x - b.x, a.y - b.y));
    old[i] = a;
  }
  keep(out, shared, s);
}

/// Adds |g - z|^2, |g|^2 and |z|^2 to three scalars.
__global__ void k_measure(const float2 *g, const float2 *z, double *out, int64_t n) {
  __shared__ double shared[WIDTH];
  double s[3] = {0, 0, 0};
  EACH(i, n) {
    float2 a = g[i], b = z[i];
    s[0] += square(make_float2(a.x - b.x, a.y - b.y));
    s[1] += square(a);
    s[2] += square(b);
  }
  for (int k = 0; k < 3; ++k) {
    double before = threadIdx.x == 0 ? out[k * PARTS + blockIdx.x] : 0.0;
    __syncthreads();
    keep(out + k * PARTS, shared, s[k] + before);
    __syncthreads();
  }
}

__global__ void k_descend(float2 *z, const float2 *g, const float2 *b, float step, int64_t n) {
  EACH(i, n) {
    float2 c = z[i], d = g[i], e = b[i];
    z[i] = make_float2(c.x - step * (d.x - e.x), c.y - step * (d.y - e.y));
  }
}

__global__ void k_mix(float2 *x, const float2 *y, float c, float d, int64_t n) {
  EACH(i, n) {
    float2 a = x[i], b = y[i];
    x[i] = make_float2(c * a.x + d * b.x, c * a.y + d * b.y);
  }
}

__global__ void k_gap(const float2 *b, const float2 *p, const float2 *q, float rho, float2 *r,
                      int64_t n) {
  EACH(i, n) {
    float2 a = b[i], c = p[i];
    if (q)
      c = make_float2(c.x - q[i].x, c.y - q[i].y);
    r[i] = make_float2(a.x + rho * c.x, a.y + rho * c.y);
  }
}

__global__ void k_absorb(float2 *u, float2 *z, const float2 *g, float a, float old, int64_t n) {
  EACH(i, n) {
    float2 w = u[i], e = g[i];
    w.x += a * e.x;
    w.y += a * e.y;
    if (old != 0) {
      float2 c = z[i];
      w.x += old * c.x;
      w.y += old * c.y;
    }
    u[i] = z[i] = w;
  }
}

__global__ void k_clamp(float2 *z, int64_t n) {
  EACH(i, n) {
    float2 a = z[i];
    z[i] = make_float2(fmaxf(a.x, 0), fmaxf(a.y, 0));
  }
}

#define JOINT(o, l)                                                                                \
  for (int64_t a_ = 0; a_ < (l).joint[0]; ++a_)                                                    \
    for (int64_t b_ = 0, o; b_ < (l).joint[1] &&                                                   \
                            (o = a_ * (l).joint_stride[0] + b_ * (l).joint_stride[1], true);       \
         ++b_)

__device__ __forceinline__ int64_t place(const Layout &l, int64_t i) {
  return i / l.kept[1] * l.kept_stride[0] + i % l.kept[1] * l.kept_stride[1];
}

/// See Cpu::shrink.
__global__ void k_shrink(float2 *u, float2 *z, const float2 *g, float a, float old, float t,
                         Layout l) {
  const int64_t n = l.kept[0] * l.kept[1];
  EACH(i, n) {
    const int64_t at = place(l, i);
    float m = 0;
    JOINT(o, l) {
      float2 w;
      if (u) {
        float2 e = g[at + o];
        w = u[at + o];
        w.x += a * e.x;
        w.y += a * e.y;
        if (old != 0) {
          float2 c = z[at + o];
          w.x += old * c.x;
          w.y += old * c.y;
        }
        u[at + o] = w;
      } else {
        w = z[at + o];
      }
      m += w.x * w.x + w.y * w.y;
    }
    const float c = t / fmaxf(sqrtf(m), t);
    JOINT(o, l) {
      float2 w = u ? u[at + o] : z[at + o];
      z[at + o] = make_float2((1 - c) * w.x, (1 - c) * w.y);
      if (u)
        u[at + o] = make_float2(c * w.x, c * w.y);
    }
  }
}

/// See Cpu::tangent.
__global__ void k_tangent(float2 *z, const float2 *p, float t, Layout l) {
  const int64_t n = l.kept[0] * l.kept[1];
  EACH(i, n) {
    const int64_t at = place(l, i);
    float m = 0, d = 0;
    JOINT(o, l) {
      float2 a = p[at + o], b = z[at + o];
      m += a.x * a.x + a.y * a.y;
      d += a.x * b.x + a.y * b.y;
    }
    const float size = sqrtf(m);
    d = size > t ? t / size * d / m : 0.0f;
    m = size > t ? 1 - t / size : 0.0f;
    JOINT(o, l) {
      float2 a = p[at + o], b = z[at + o];
      z[at + o] = make_float2(m * b.x + d * a.x, m * b.y + d * a.y);
    }
  }
}

struct Turn {
  int rank;
  int64_t shape[MAX_RANK], shift[MAX_RANK]; // shifts within 0 .. shape - 1
};

/// out[i] = in[(i - shift) mod shape]
__global__ void k_roll(const float2 *in, float2 *out, Turn r, int64_t n) {
  EACH(i, n) {
    int64_t rest = i, from = 0, stride = 1;
    for (int k = r.rank - 1; k >= 0; --k) {
      int64_t j = rest % r.shape[k] - r.shift[k];
      rest /= r.shape[k];
      from += (j < 0 ? j + r.shape[k] : j) * stride;
      stride *= r.shape[k];
    }
    out[i] = in[from];
  }
}

/// Transfers of scalars to the host so far: each one makes the card wait.
int64_t reads = 0;

struct Cuda {
  enum { RS, NEXT, PQ, SIZE, S0, S1, S2, S3, S4, SLOTS }; // PARTS doubles each
  double *scalars;
  cudaStream_t stream;
  int rs = RS, next = NEXT;

  dim3 blocks(int64_t n) const { return dim3(static_cast<unsigned>(grid(n))); }
  static float2 *c(void *p) { return static_cast<float2 *>(p); }
  double *at(int slot) const { return scalars + slot * PARTS; }

  Cuda(void *s, void *q) : scalars(static_cast<double *>(s)), stream(static_cast<cudaStream_t>(q)) {
    // Sums over different sizes fill different numbers of parts.
    cudaMemsetAsync(scalars, 0, SLOTS * PARTS * sizeof(double), stream);
  }

  void combine(bool add, double f, void *in, void *out, int64_t n) {
    if (!add && f == 0)
      cudaMemsetAsync(out, 0, n * sizeof(float2), stream);
    else if (add || f != 1 || in != out)
      k_combine<<<blocks(n), WIDTH, 0, stream>>>(add, float(f), c(in), c(out), n);
  }
  void residual(void *x, void *r, void *q, void *t, double rho, double lam, int64_t n) {
    k_residual<<<blocks(n), WIDTH, 0, stream>>>(c(x), c(r), c(q), c(t), float(rho), float(lam),
                                                at(SIZE), n);
  }
  void start(void *r, void *p, bool started, int64_t n) {
    k_start<<<blocks(n), WIDTH, 0, stream>>>(c(r), c(p), at(rs), n);
    if (!started)
      cudaMemcpyAsync(at(SIZE), at(rs), PARTS * sizeof(double), cudaMemcpyDeviceToDevice, stream);
  }
  void curvature(void *p, void *q, void *t, double rho, double lam, int64_t n) {
    k_curvature<<<blocks(n), WIDTH, 0, stream>>>(c(p), c(q), c(t), at(PQ), float(rho), float(lam),
                                                 n);
  }
  void reduce(void *r, void *q, int64_t n) {
    k_reduce<<<blocks(n), WIDTH, 0, stream>>>(c(r), c(q), at(rs), at(PQ), at(next), n);
  }
  void turn(void *x, void *r, void *p, bool last, int64_t n) {
    k_turn<<<blocks(n), WIDTH, 0, stream>>>(c(x), c(r), c(p), at(rs), at(PQ), at(next), last, n);
    int t = rs;
    rs = next;
    next = t;
  }

  /// The scalars from `slot` on.  Waits for the card.
  void read(int slot, int count, double *out) {
    double host[SLOTS * PARTS];
    ++reads;
    cudaMemcpyAsync(host, at(slot), count * PARTS * sizeof(double), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    for (int k = 0; k < count; ++k) {
      out[k] = 0;
      for (int i = 0; i < PARTS; ++i)
        out[k] += host[k * PARTS + i];
    }
  }
  bool converged(double tol) {
    double s[4];
    read(RS, 4, s);
    return s[next] <= tol * tol * s[SIZE];
  }
  void clear() { cudaMemsetAsync(at(S0), 0, 3 * PARTS * sizeof(double), stream); }

  void norm(void *x, int slot, int64_t n) {
    k_norm<<<blocks(n), WIDTH, 0, stream>>>(c(x), nullptr, at(slot), n);
  }
  void distance(void *a, void *b, int slot, int64_t n) {
    k_norm<<<blocks(n), WIDTH, 0, stream>>>(c(a), c(b), at(slot), n);
  }
  void normalize(void *x, void *y, int slot, int64_t n) {
    k_normalize<<<blocks(n), WIDTH, 0, stream>>>(c(x), c(y), at(slot), n);
  }
  void replace(void *fresh, void *old, int slot, int64_t n) {
    k_replace<<<blocks(n), WIDTH, 0, stream>>>(c(fresh), c(old), at(slot), n);
  }
  void measure(void *gx, void *z, int64_t n) {
    k_measure<<<blocks(n), WIDTH, 0, stream>>>(c(gx), c(z), at(S0), n);
  }
  void descend(void *z, void *g, void *b, double step, int64_t n) {
    k_descend<<<blocks(n), WIDTH, 0, stream>>>(c(z), c(g), c(b), float(step), n);
  }
  void mix(void *x, void *y, double a, double b, int64_t n) {
    k_mix<<<blocks(n), WIDTH, 0, stream>>>(c(x), c(y), float(a), float(b), n);
  }
  void gap(void *b, void *p, void *q, double rho, void *r, int64_t n) {
    k_gap<<<blocks(n), WIDTH, 0, stream>>>(c(b), c(p), c(q), float(rho), c(r), n);
  }
  void absorb(void *u, void *z, void *g, double a, double old, int64_t n) {
    k_absorb<<<blocks(n), WIDTH, 0, stream>>>(c(u), c(z), c(g), float(a), float(old), n);
  }
  void clamp(void *z, int64_t n) { k_clamp<<<blocks(n), WIDTH, 0, stream>>>(c(z), n); }
  void shrink(void *u, void *z, void *g, double a, double old, double t, const Layout &l) {
    k_shrink<<<blocks(l.kept[0] * l.kept[1]), WIDTH, 0, stream>>>(c(u), c(z), c(g), float(a),
                                                                  float(old), float(t), l);
  }
  void tangent(void *z, void *point, double t, const Layout &l) {
    k_tangent<<<blocks(l.kept[0] * l.kept[1]), WIDTH, 0, stream>>>(c(z), c(point), float(t), l);
  }
  int low_rank(void *f, void *z, int rank, const int64_t *table, int block, double t) {
    using Fn = const char *(*)(void *, int, const int64_t *, int, float, void *);
    return reinterpret_cast<Fn>(f)(z, rank, table, block, float(t), stream) != nullptr;
  }
  void roll(void *in, void *out, int rank, const int64_t *shape, const int64_t *shift, int sign) {
    Turn r;
    r.rank = rank;
    int64_t n = 1;
    for (int k = 0; k < rank; ++k) {
      r.shape[k] = shape[k];
      r.shift[k] = ((sign * shift[k]) % shape[k] + shape[k]) % shape[k];
      n *= shape[k];
    }
    k_roll<<<blocks(n), WIDTH, 0, stream>>>(c(in), c(out), r, n);
  }
};

template <class T> T checked(T done) { return cudaGetLastError() == cudaSuccess ? done : T(-2); }

} // namespace

// `scalars`: room for mrlang_cuda_solver_scalars() doubles on the card.
#define EXPORT extern "C" __attribute__((visibility("default")))

EXPORT int64_t mrlang_cuda_cg(const System *K, int64_t n, int started, double tol, int64_t iters,
                              int64_t check, void *scalars, void *stream) {
  Cuda v(scalars, stream);
  return checked(cg(v, *K, n, started, tol, iters, check));
}

EXPORT double mrlang_cuda_power(const Program *A, int64_t n, int64_t iters, void *scalars,
                                void *stream) {
  Cuda v(scalars, stream);
  return checked(power(v, *A, n, iters));
}

EXPORT int64_t mrlang_cuda_fista(Fista *f, void *scalars, void *stream) {
  Cuda v(scalars, stream);
  return checked(fista(v, *f));
}

EXPORT int64_t mrlang_cuda_admm(Admm *f, void *scalars, void *stream) {
  Cuda v(scalars, stream);
  return checked(admm(v, *f));
}

EXPORT int64_t mrlang_cuda_solver_scalars(void) { return Cuda::SLOTS * PARTS; }

EXPORT int64_t mrlang_cuda_solver_reads(void) { return reads; }
