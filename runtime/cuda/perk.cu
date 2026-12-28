// ../perk.h on NVIDIA cards: BlochSim's kernels (src/blochsim/_perk_kernels.hpp).  A block
// has the signals of its voxels, already without length and phase, and some features in
// shared memory, so that a number read from there feeds several products; angles and sums
// stay in registers.

#include <cuda_runtime.h>

#include "../perk.h"

using namespace mrlang_perk;

namespace {

constexpr int WIDTH = 64; // threads of a block
constexpr int VOXELS = 2; // of a thread
constexpr int BLOCK = WIDTH * VOXELS;
constexpr int INPUTS = 32;           // in shared memory at once
constexpr int OUTPUTS = 8;           // summed at once
constexpr int FORTH = 32, BACK = 16; // features at once
constexpr int PAD = 4;               // keeps rows aligned, and on different banks
constexpr float TURN = 6.283185307179586f;

__device__ __forceinline__ int upto(int64_t left, int most) {
  return left < most ? int(left) : most;
}

/// sum += by * the row's numbers, read four at a time.
template <int COUNT>
__device__ __forceinline__ void add(float (&sum)[COUNT], float by, const float *row) {
#pragma unroll
  for (int j = 0; j < COUNT; j += 4) {
    const float4 w = *reinterpret_cast<const float4 *>(row + j);
    sum[j] += by * w.x;
    sum[j + 1] += by * w.y;
    sum[j + 2] += by * w.z;
    sum[j + 3] += by * w.w;
  }
}

/// The voxels of a block, and of this thread of it.
struct Mine {
  const Problem &p;
  Taken<float> (&taken)[BLOCK];
  float (&x)[INPUTS][BLOCK + 1];
  int64_t first;

  __device__ __forceinline__ int64_t voxel(int v) const { return first + v; }
  __device__ __forceinline__ bool in(int v) const { return voxel(v) < p.voxels(); }
  __device__ __forceinline__ int lane(int r) const { return threadIdx.x + r * WIDTH; }

  __device__ __forceinline__ auto signal(int v) const {
    const float *const at = p.image + p.at(voxel(v), 0);
    const int64_t step = p.inner * p.parts;
    return [=, K = p.K](int d) { return d < K ? at[d * step] : at[(d - K) * step + 1]; };
  }
  /// Input d, as the regression has it.
  __device__ __forceinline__ float input(int v, int d) const {
    return d < p.signals ? without(p, taken[v], signal(v), d)
                         : p.known[(d - p.signals) * p.voxels() + voxel(v)];
  }
  __device__ __forceinline__ void stage(int from) const {
    const int held = upto(p.inputs() - from, INPUTS);
#pragma unroll
    for (int r = 0; r < VOXELS; ++r)
      for (int d = 0; d < held; ++d)
        x[d][lane(r)] = in(lane(r)) ? input(lane(r), from + d) : 0.f;
  }
  /// Lengths and phases, and the first inputs, which are all where they fit.
  __device__ __forceinline__ void begin() const {
#pragma unroll
    for (int r = 0; r < VOXELS; ++r)
      if (in(lane(r)))
        taken[lane(r)] = take<float>(p, signal(lane(r)));
    if (p.inputs() <= INPUTS)
      stage(0);
    __syncthreads();
  }
};

/// The angles of this thread's voxels at the features from f0 on.
template <int COUNT>
__device__ __forceinline__ void angles(const Mine &m, int f0, int held,
                                       float (&turns)[INPUTS][COUNT + PAD], float (&shift)[COUNT],
                                       float (&angle)[VOXELS][COUNT]) {
  const Problem &p = m.p;
  const int D = p.inputs();
  for (int j = threadIdx.x; j < COUNT; j += WIDTH)
    shift[j] = j < held ? p.shift[f0 + j] : 0.f;
  for (int from = 0; from < D; from += INPUTS) {
    const int some = upto(D - from, INPUTS);
    if (from)
      __syncthreads();
    if (D > INPUTS)
      m.stage(from);
    for (int i = threadIdx.x; i < COUNT * some; i += WIDTH) {
      const int j = i / some, d = i - j * some;
      turns[d][j] = j < held ? p.turns[int64_t(f0 + j) * D + from + d] : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < VOXELS; ++r)
#pragma unroll
      for (int j = 0; j < COUNT; ++j)
        angle[r][j] = from ? angle[r][j] : shift[j];
    for (int d = 0; d < some; ++d)
#pragma unroll
      for (int r = 0; r < VOXELS; ++r)
        add(angle[r], m.x[d][m.lane(r)], turns[d]);
  }
}

__global__ void __launch_bounds__(WIDTH) k_forth(Problem p) {
  __shared__ Taken<float> taken[BLOCK];
  __shared__ float x[INPUTS][BLOCK + 1], shift[FORTH];
  __shared__ __align__(16) float turns[INPUTS][FORTH + PAD], weight[FORTH][OUTPUTS];
  const Mine m{p, taken, x, int64_t(blockIdx.x) * BLOCK};
  m.begin();
  const int P = p.outputs();
  for (int p0 = 0; p0 < P; p0 += OUTPUTS) {
    const int some = upto(P - p0, OUTPUTS);
    float sum[VOXELS][OUTPUTS] = {};
    for (int f0 = 0; f0 < p.features; f0 += FORTH) {
      const int held = upto(p.features - f0, FORTH);
      __syncthreads();
      for (int i = threadIdx.x; i < FORTH * OUTPUTS; i += WIDTH) {
        const int j = i / OUTPUTS, k = i % OUTPUTS;
        weight[j][k] = j < held && k < some ? p.weight[int64_t(f0 + j) * P + p0 + k] : 0.f;
      }
      float angle[VOXELS][FORTH];
      angles(m, f0, held, turns, shift, angle);
#pragma unroll
      for (int j = 0; j < FORTH; ++j)
#pragma unroll
        for (int r = 0; r < VOXELS; ++r)
          add(sum[r], cospif(2.f * angle[r][j]), weight[j]);
    }
#pragma unroll
    for (int r = 0; r < VOXELS; ++r) {
      const int v = m.lane(r);
      if (!m.in(v))
        continue;
#pragma unroll
      for (int k = 0; k < OUTPUTS; ++k) {
        if (k >= some)
          continue;
        const float y = sum[r][k] + p.centre[p0 + k];
        if (p0 + k < p.parameters) {
          p.values[(p0 + k) * p.voxels() + m.voxel(v)] = y;
          continue;
        }
        const float size = taken[v].n * y;
        p.density[m.voxel(v) * p.parts] = size * taken[v].p.x;
        if (p.parts == 2)
          p.density[m.voxel(v) * 2 + 1] = size * taken[v].p.y;
      }
    }
  }
}

__global__ void __launch_bounds__(WIDTH) k_back(Problem p) {
  __shared__ Taken<float> taken[BLOCK];
  __shared__ float x[INPUTS][BLOCK + 1], shift[BACK];
  __shared__ __align__(16) float turns[INPUTS][BACK + PAD], again[BACK][INPUTS + PAD],
      weight[OUTPUTS][BACK];
  const Mine m{p, taken, x, int64_t(blockIdx.x) * BLOCK};
  m.begin();
  const int P = p.outputs(), D = p.inputs();
  // Weights of the density along the signal's phase, and across it.
  float along[VOXELS], across[VOXELS], last[VOXELS];
#pragma unroll
  for (int r = 0; r < VOXELS; ++r) {
    along[r] = across[r] = 0.f, last[r] = p.centre[P - 1];
    if (!m.in(m.lane(r)))
      continue;
    const Taken<float> &t = taken[m.lane(r)];
    const float *const g = p.density + m.voxel(m.lane(r)) * p.parts;
    const float a = g[0], b = p.parts == 2 ? g[1] : 0.f;
    along[r] = t.n * (a * t.p.x + b * t.p.y);
    across[r] = t.n * (b * t.p.x - a * t.p.y);
  }
  // Where p.back has number d of the voxel's signal.
  const auto place = [&](int v, int d) -> float & {
    return p.back[p.at(m.voxel(v), d < p.K ? d : d - p.K) + (d < p.K ? 0 : 1)];
  };
  for (int from = 0; from < p.signals; from += INPUTS) {
    const int some = upto(p.signals - from, INPUTS);
    float sum[VOXELS][INPUTS] = {};
    for (int f0 = 0; f0 < p.features; f0 += BACK) {
      const int held = upto(p.features - f0, BACK);
      __syncthreads();
      for (int i = threadIdx.x; i < BACK * INPUTS; i += WIDTH) {
        const int j = i / INPUTS, d = i % INPUTS;
        again[j][d] = j < held && d < some ? p.turns[int64_t(f0 + j) * D + from + d] : 0.f;
      }
      float angle[VOXELS][BACK], through[VOXELS][BACK] = {};
      angles(m, f0, held, turns, shift, angle);
      for (int p0 = 0; p0 < P; p0 += OUTPUTS) {
        const int count = upto(P - p0, OUTPUTS);
        __syncthreads();
        for (int i = threadIdx.x; i < OUTPUTS * BACK; i += WIDTH) {
          const int k = i / BACK, j = i % BACK;
          weight[k][j] = k < count && j < held ? p.weight[int64_t(f0 + j) * P + p0 + k] : 0.f;
        }
        __syncthreads();
        for (int k = 0; k < count; ++k)
#pragma unroll
          for (int r = 0; r < VOXELS; ++r) {
            const int64_t voxel = m.voxel(m.lane(r));
            const float by = p0 + k == P - 1      ? along[r]
                             : voxel < p.voxels() ? p.values[(p0 + k) * p.voxels() + voxel]
                                                  : 0.f;
            add(through[r], by, weight[k]);
          }
        // The last output is what the density's length is multiplied by.
        if (from == 0 && p0 + count == P)
#pragma unroll
          for (int j = 0; j < BACK; ++j)
#pragma unroll
            for (int r = 0; r < VOXELS; ++r)
              last[r] += weight[count - 1][j] * cospif(2.f * angle[r][j]);
      }
#pragma unroll
      for (int j = 0; j < BACK; ++j)
#pragma unroll
        for (int r = 0; r < VOXELS; ++r)
          add(sum[r], -TURN * sinpif(2.f * angle[r][j]) * through[r][j], again[j]);
    }
#pragma unroll
    for (int r = 0; r < VOXELS; ++r)
      if (m.in(m.lane(r)))
#pragma unroll
        for (int d = 0; d < INPUTS; ++d)
          if (d < some)
            place(m.lane(r), from + d) = sum[r][d];
  }
  // Each thread reads back only what it wrote.
#pragma unroll
  for (int r = 0; r < VOXELS; ++r) {
    const int v = m.lane(r);
    if (m.in(v))
      give_back<float>(
          p, taken[v], [&](int d) { return without(p, taken[v], m.signal(v), d); },
          [&](int d) { return place(v, d); }, [&](int d, float value) { place(v, d) = value; },
          last[r] * along[r], last[r] * across[r]);
  }
}

} // namespace

extern "C" __attribute__((visibility("default"))) int64_t mrlang_cuda_perk(const Problem *given,
                                                                           void *queue) {
  const auto stream = static_cast<cudaStream_t>(queue);
  const Problem p = *given;
  const dim3 grid(unsigned((p.voxels() + BLOCK - 1) / BLOCK));
  if (p.back)
    k_back<<<grid, WIDTH, 0, stream>>>(p);
  else
    k_forth<<<grid, WIDTH, 0, stream>>>(p);
  return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
