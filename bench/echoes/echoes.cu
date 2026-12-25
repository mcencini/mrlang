// A^H A of echo-planar imaging with a field map, whole in one launch: a trial of the
// shape that the compiler is to make (bench/echoes).
//
// A line's phase goes on evenly from echo to echo, so a thread takes a run of 2 D lines
// of one shot for K coils, turned about the run's centre: the lines d before and d
// after it share their four products.  The sums stay in its registers, are weighted,
// and go the same way back.  Tiles of the data and the coils' maps, and what the
// threads give for the image, are in shared memory.
#include <cuda_runtime.h>
#include <cstdint>

struct Echoes {
  const float2 *image, *maps;
  const float *field;
  const float *runs;   // (run, 3): time, twice the ky and twice the kz of its centre
  const float *weight; // (run, 2 D): of the samples, squared
  float2 *out;
  int coils, nz, ny, nx, folds, many;
  float half, ky, kz; // from line to line: half the time, the steps of ky and kz
};

extern __shared__ __align__(8) char room[];

__forceinline__ __device__ float whole_turns_gone(float y, float k, float n) {
  const float v = y * k; // exact, below 2^24
  return fmaf(-n, rintf(v / n), v) / n;
}
__forceinline__ __device__ float2 by(float2 a, float2 b) {
  return {fmaf(a.x, b.x, -a.y * b.y), fmaf(a.x, b.y, a.y * b.x)};
}
__forceinline__ __device__ float2 turned(float turns) {
  float2 e;
  sincospif(2 * turns, &e.y, &e.x);
  return e;
}

// Threads of a block with 12 coils and 12 runs, and as many blocks a processor.
constexpr int blocks_there(int k, int d, int x) { return x == 4 && k == 4 ? 4 : x == 8 && k > 2 && d == 4 ? 2 : 1; }
constexpr int threads_there(int k, int d, int x) { return x * (12 / k) * (d == 2 ? 21 : d == 7 ? 6 : 12); }
template <int K, int D, int X>
__global__ __launch_bounds__(threads_there(K, D, X), blocks_there(K, D, X)) void k_echoes(Echoes p) {
  constexpr int T = 16, P = 8;
  const int alike = p.nz / p.folds, r = blockIdx.x % alike, x0 = blockIdx.x / alike * X;
  const int me = threadIdx.x, threads = blockDim.x, x = me % X, u = me / X;
  const int groups = (p.coils + K - 1) / K, coils = groups * K, units = groups * p.many;
  const int run = u % p.many, mine = u / p.many * K;
  float2 *data = (float2 *)room;                  // (T, coils, X)
  float2 *parts = data + T * coils * X;           // (P, units, X)
  float *field = (float *)(parts + P * units * X); // (T, X)
  const float t0 = p.runs[3 * run], ky0 = p.runs[3 * run + 1], kz0 = p.runs[3 * run + 2];

  // The tile of `y0`: the maps, times the image on the way there.
  auto fill = [&](int z, int y0, bool there) {
    const size_t plane = size_t(p.nx) * p.ny;
    for (int i = me; i < T * coils * X; i += threads) {
      const int at = i % X, c = i / X % coils, y = y0 + i / (X * coils);
      float2 v = {0, 0};
      if (c < p.coils && y < p.ny && x0 + at < p.nx) {
        const size_t from = z * plane + size_t(y) * p.nx + x0 + at;
        v = p.maps[size_t(c) * p.nz * plane + from];
        if (there)
          v = by(v, p.image[from]);
      }
      data[i] = v;
    }
    for (int i = me; i < T * X; i += threads) {
      const int at = i % X, y = y0 + i / X;
      field[i] = y < p.ny && x0 + at < p.nx ? p.field[z * plane + size_t(y) * p.nx + x0 + at] : 0;
    }
    __syncthreads();
  };
  // The phase at the centre of the run, and half of that from line to line.
  auto phases = [&](int z, int y, float f, float2 &centre, float2 &half) {
    const float a = y - p.ny / 2, b = z - p.nz / 2, n = 2 * p.ny, m = 2 * p.nz;
    centre = turned(f * t0 - whole_turns_gone(a, ky0, n) - whole_turns_gone(b, kz0, m));
    half = turned(f * p.half - whole_turns_gone(a, p.ky, n) - whole_turns_gone(b, p.kz, m));
  };

  float s[K][D][4] = {};
  for (int q = 0; q < p.folds; ++q) {
    const int z = q * alike + r;
    for (int y0 = 0; y0 < p.ny; y0 += T) {
      fill(z, y0, true);
      for (int t = 0; t < T; ++t) {
        float2 centre, h;
        phases(z, y0 + t, field[t * X + x], centre, h);
        float2 g[K];
        for (int k = 0; k < K; ++k)
          g[k] = by(data[(t * coils + mine + k) * X + x], centre);
        const float2 step = by(h, h);
        for (int d = 0; d < D; ++d) {
          for (int k = 0; k < K; ++k) {
            s[k][d][0] = fmaf(g[k].x, h.x, s[k][d][0]);
            s[k][d][1] = fmaf(g[k].y, h.y, s[k][d][1]);
            s[k][d][2] = fmaf(g[k].x, h.y, s[k][d][2]);
            s[k][d][3] = fmaf(g[k].y, h.x, s[k][d][3]);
          }
          if (d + 1 < D)
            h = by(h, step);
        }
      }
      __syncthreads();
    }
  }
  for (int d = 0; d < D; ++d) {
    const float after = p.weight[2 * D * run + D + d], before = p.weight[2 * D * run + D - 1 - d];
    for (int k = 0; k < K; ++k) {
      float *v = s[k][d];
      const float2 a = {after * (v[0] - v[1]), after * (v[2] + v[3])};
      const float2 b = {before * (v[0] + v[1]), before * (v[3] - v[2])};
      v[0] = a.x + b.x, v[1] = a.y + b.y, v[2] = a.y - b.y, v[3] = a.x - b.x;
    }
  }
  for (int q = 0; q < p.folds; ++q) {
    const int z = q * alike + r;
    for (int y0 = 0; y0 < p.ny; y0 += T) {
      fill(z, y0, false);
      for (int t0_ = 0; t0_ < T; t0_ += P) {
        for (int t = 0; t < P; ++t) {
          float2 centre, h;
          phases(z, y0 + t0_ + t, field[(t0_ + t) * X + x], centre, h);
          float2 g[K] = {};
          const float2 step = by(h, h);
          for (int d = 0; d < D; ++d) {
            for (int k = 0; k < K; ++k) {
              g[k].x = fmaf(s[k][d][0], h.x, fmaf(s[k][d][2], h.y, g[k].x));
              g[k].y = fmaf(s[k][d][1], h.x, fmaf(-s[k][d][3], h.y, g[k].y));
            }
            if (d + 1 < D)
              h = by(h, step);
          }
          float2 one = {0, 0};
          for (int k = 0; k < K; ++k) {
            const float2 m = data[((t0_ + t) * coils + mine + k) * X + x];
            one.x = fmaf(m.x, g[k].x, fmaf(m.y, g[k].y, one.x));
            one.y = fmaf(m.x, g[k].y, fmaf(-m.y, g[k].x, one.y));
          }
          centre.y = -centre.y;
          parts[(t * units + u) * X + x] = by(one, centre);
        }
        __syncthreads();
        for (int i = me; i < P * X; i += threads) {
          const int at = i % X, t = i / X, y = y0 + t0_ + t;
          float2 all = {0, 0};
          for (int k = 0; k < units; ++k) {
            const float2 v = parts[(t * units + k) * X + at];
            all.x += v.x, all.y += v.y;
          }
          if (y < p.ny && x0 + at < p.nx)
            p.out[(size_t(z) * p.ny + y) * p.nx + x0 + at] = all;
        }
        __syncthreads();
      }
    }
  }
}

template <int K, int D, int X> int start(const Echoes &p, cudaStream_t stream) {
  const int groups = (p.coils + K - 1) / K, units = groups * p.many, threads = units * X;
  const int shared = 8 * X * (16 * groups * K + 8 * units) + 4 * 16 * X;
  const unsigned blocks = p.nz / p.folds * ((p.nx + X - 1) / X);
  k_echoes<K, D, X><<<blocks, threads, shared, stream>>>(p);
  return int(cudaGetLastError());
}

extern "C" __attribute__((visibility("default"))) int echoes(int way, const Echoes *p,
                                                             void *stream) {
  auto s = (cudaStream_t)stream;
  switch (way) {
  case 448: return start<4, 4, 8>(*p, s);
  case 428: return start<4, 2, 8>(*p, s);
  case 248: return start<2, 4, 8>(*p, s);
  case 348: return start<3, 4, 8>(*p, s);
  case 278: return start<2, 7, 8>(*p, s);
  case 4416: return start<4, 4, 16>(*p, s);
  case 444: return start<4, 4, 4>(*p, s);
  }
  return -1;
}
