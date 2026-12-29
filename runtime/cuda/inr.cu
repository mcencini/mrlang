// The image of a small network, and its gradient, on a card: see ../inr.h.
//
// A block takes a tile of 8 x 8 x 4 voxels, a thread a voxel.  It reads the nodes around
// its tile once into shared memory, and a thread interpolates its own from there, so the
// tables cost some 20 bytes a voxel.  The layers' values stay in a thread's registers and
// the weights are in constant memory, where a multiply-add takes one without a load: the
// loops over units are written out for that.  For the gradient of the weights, which sums
// over voxels, a layer's inputs and slopes go through shared memory, and each thread sums
// a few of its weights over the tile.
//
// The weights of one network at a time are in constant memory.  Who puts others there
// waits, on the card, for the kernels that read the last.

#include <cuda_runtime.h>

#include "../inr.h"

#include <mutex>
#include <vector>

using namespace mrlang_inr;

namespace {

constexpr int TX = 8, TY = 8, TZ = 4, TILE = TX * TY * TZ;
constexpr int WIDTH = 32, MOST_IN = 32, MOST_OUT = 8, DEEPEST = 3;
constexpr int64_t SHARED = 99 * 1024;

/// By layer (in, out) and biases after them, the layers of the largest network.
constexpr int WEIGHTS =
    (MOST_IN + 1) * WIDTH + (DEEPEST - 1) * (WIDTH + 1) * WIDTH + (WIDTH + 1) * MOST_OUT;
__constant__ float NET[WEIGHTS];

/// Where layer k of a network of I inputs, L hidden layers and O values begins, there.
template <int I, int L, int O> struct Net {
  __host__ __device__ static constexpr int in(int k) { return k == 0 ? I : WIDTH; }
  __host__ __device__ static constexpr int out(int k) { return k == L ? O : WIDTH; }
  __host__ __device__ static constexpr int at(int k) {
    return k == 0 ? 0 : at(k - 1) + (in(k - 1) + 1) * out(k - 1);
  }
};

/// The nodes of a level around a tile, and how many levels before it have.
struct Box {
  int first[3], count[3], before;
};

/// What does not change over the image.
struct Card {
  Problem p;
  int64_t table[LEVELS];  // where a level begins in theta
  int64_t weights;        // and the layers
  float cells[LEVELS][3]; // of a voxel
};

__host__ __device__ inline Box around(const Problem &p, int l, const int64_t *tile) {
  const int size[3] = {TZ, TY, TX};
  Box b{};
  for (int a = 0; a < 3; ++a) {
    const int64_t n = p.shape[a], from = tile[a] * size[a], cells = p.grid[l][a];
    const int64_t to = (from + size[a] < n ? from + size[a] : n) - 1;
    b.first[a] = int((2 * from + 1) * cells / (2 * n));
    b.count[a] = int((2 * to + 1) * cells / (2 * n)) + 2 - b.first[a];
  }
  return b;
}
__host__ __device__ inline int nodes(const Box &b) { return b.count[0] * b.count[1] * b.count[2]; }

/// Where voxel i lies among the nodes, and what node k counts there.  It is the same on
/// either side of a node, so a rounding that puts a voxel there does no harm.
__device__ __forceinline__ float place_of(int64_t i, float cells) {
  return (float(i) + 0.5f) * cells;
}
__device__ __forceinline__ float tent(float at, int64_t k) {
  return fmaxf(1 - fabsf(at - float(k)), 0.f);
}

/// Calls f(node in shared memory, number in the table) for this thread's nodes.
template <class F> __device__ __forceinline__ void each_node(const Card &c, const Box *box, F f) {
  const Problem &p = c.p;
  for (int l = 0; l < p.levels; ++l) {
    const Box b = box[l];
    const int all = nodes(b);
    for (int e = threadIdx.x; e < all; e += TILE) {
      const int64_t x = b.first[2] + e % b.count[2], y = b.first[1] + e / b.count[2] % b.count[1];
      const int64_t z = b.first[0] + e / (b.count[2] * b.count[1]);
      const int64_t line = slot(p, l, z, y, x / TOGETHER);
      f(l, z, y, x, b.before + e, c.table[l] + line * p.features * TOGETHER + x % TOGETHER);
    }
  }
}

/// out = in W + bias, for this thread's voxel.
template <int AT, int I, int O>
__device__ __forceinline__ void layer(const float (&in)[I], float (&out)[O]) {
#pragma unroll
  for (int o = 0; o < O; ++o) {
    float s = NET[AT + I * O + o];
#pragma unroll
    for (int i = 0; i < I; ++i)
      s = fmaf(in[i], NET[AT + i * O + o], s);
    out[o] = s;
  }
}

/// The other way: slope of the inputs, and what the weights' gradient is, summed over the
/// tile, added to `grad`.
template <int AT, int I, int O>
__device__ __forceinline__ void back(const float (&in)[I], const float (&slope)[O],
                                     float (&before)[I], float *shared, float *grad, int inputs) {
#pragma unroll
  for (int i = 0; i < I; ++i)
    shared[i * TILE + threadIdx.x] = in[i];
#pragma unroll
  for (int o = 0; o < O; ++o)
    shared[(I + o) * TILE + threadIdx.x] = slope[o];
  __syncthreads();
  // Two inputs by two outputs a thread: four loads for four products.  The biases are the
  // weights of an input that is one.
  constexpr int PAIRS = I / 2, ACROSS = O / 2;
  for (int e = threadIdx.x; e < PAIRS * ACROSS; e += TILE) {
    const int i = 2 * (e / ACROSS), o = 2 * (e % ACROSS);
    const float *a = shared + i * TILE, *s = shared + (I + o) * TILE;
    float g00 = 0, g01 = 0, g10 = 0, g11 = 0;
    for (int v = 0; v < TILE; ++v) {
      const float a0 = a[v], a1 = a[TILE + v], s0 = s[v], s1 = s[TILE + v];
      g00 = fmaf(a0, s0, g00), g01 = fmaf(a0, s1, g01);
      g10 = fmaf(a1, s0, g10), g11 = fmaf(a1, s1, g11);
    }
    if (i < inputs) {
      atomicAdd(grad + i * O + o, g00);
      atomicAdd(grad + i * O + o + 1, g01);
    }
    if (i + 1 < inputs) {
      atomicAdd(grad + (i + 1) * O + o, g10);
      atomicAdd(grad + (i + 1) * O + o + 1, g11);
    }
  }
  for (int o = threadIdx.x; o < O; o += TILE) {
    float g = 0;
    for (int v = 0; v < TILE; ++v)
      g += shared[(I + o) * TILE + v];
    atomicAdd(grad + inputs * O + o, g);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < I; ++i) {
    float s = 0;
#pragma unroll
    for (int o = 0; o < O; ++o)
      s = fmaf(slope[o], NET[AT + i * O + o], s);
    before[i] = s;
  }
}

template <int N> __device__ __forceinline__ void rectified(float (&v)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i)
    v[i] = fmaxf(v[i], 0.f);
}
template <int N>
__device__ __forceinline__ void rectified(float (&slope)[N], const float (&value)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i)
    slope[i] = value[i] > 0 ? slope[i] : 0;
}

/// The hidden layers from the K-th on, and back.  `at` is this thread's voxel.
template <int I, int L, int O, int K, bool Back> struct Rest {
  static constexpr int AT = Net<I, L, O>::at(K), IN = Net<I, L, O>::in(K);
  __device__ __forceinline__ static void run(const float (&in)[IN], float (&before)[IN], cx *at,
                                             int64_t volume, float *shared, float *grad,
                                             int inputs) {
    const int here = K == 0 ? inputs : IN; // rows of theta
    if constexpr (K < L) {
      float value[WIDTH], slope[WIDTH];
      layer<AT, IN, WIDTH>(in, value);
      rectified(value);
      Rest<I, L, O, K + 1, Back>::run(value, slope, at, volume, shared, grad + (here + 1) * WIDTH,
                                      inputs);
      if constexpr (Back) {
        rectified(slope, value);
        back<AT, IN, WIDTH>(in, slope, before, shared, grad, here);
      }
    } else if constexpr (Back) {
      float slope[O];
#pragma unroll
      for (int c = 0; c < O / 2; ++c) {
        const cx s = at ? at[c * volume] : cx{0.f, 0.f};
        slope[2 * c] = s.x, slope[2 * c + 1] = s.y;
      }
      back<AT, IN, O>(in, slope, before, shared, grad, here);
    } else {
      float value[O];
      layer<AT, IN, O>(in, value);
#pragma unroll
      for (int c = 0; c < O / 2; ++c)
        if (at)
          at[c * volume] = {value[2 * c], value[2 * c + 1]};
    }
  }
};

} // namespace

template <int I, int L, int O, bool Back> __launch_bounds__(TILE, 1) __global__ void k_inr(Card c) {
  extern __shared__ char bytes[];
  const Problem &p = c.p;
  const int F = int(p.features), levels = int(p.levels);
  const int64_t across = (p.shape[2] + TX - 1) / TX, down = (p.shape[1] + TY - 1) / TY;
  const int64_t block = blockIdx.x;
  const int64_t tile[3] = {block / (across * down), block / across % down, block % across};
  const int64_t x = tile[2] * TX + threadIdx.x % TX, y = tile[1] * TY + threadIdx.x / TX % TY;
  const int64_t z = tile[0] * TZ + threadIdx.x / (TX * TY);
  const bool inside = x < p.shape[2] && y < p.shape[1] && z < p.shape[0];
  Box *const box = reinterpret_cast<Box *>(bytes);
  for (int l = threadIdx.x; l < levels; l += TILE)
    box[l] = around(p, l, tile);
  __syncthreads();
  if (threadIdx.x == 0)
    for (int l = 1; l < levels; ++l)
      box[l].before = box[l - 1].before + nodes(box[l - 1]);
  __syncthreads();
  float *const work = reinterpret_cast<float *>(box + LEVELS);
  float *const node = Back ? work + TILE * ((I > WIDTH ? I : WIDTH) + WIDTH) : work;

  each_node(c, box, [&](int, int64_t, int64_t, int64_t, int at, int64_t from) {
    for (int f = 0; f < F; ++f)
      node[at * F + f] = p.theta[from + f * TOGETHER];
  });
  __syncthreads();

  float feature[I], slope[I];
#pragma unroll
  for (int i = 0; i < I; ++i)
    feature[i] = slope[i] = 0;
  if (inside) {
    // A feature's place among the inputs is known only here: every register is asked.
    for (int l = 0; l < levels; ++l) {
      const Box b = box[l];
      const int64_t voxel[3] = {z, y, x};
      int cell[3];
      float w[3]; // of the first of two nodes
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        const float to = place_of(voxel[a], c.cells[l][a]);
        const int from = int(to) - b.first[a];
        cell[a] = from < 0 ? 0 : from > b.count[a] - 2 ? b.count[a] - 2 : from;
        w[a] = 1 - (to - float(cell[a] + b.first[a]));
      }
      const int right = F, up = b.count[2] * F, deep = b.count[1] * up;
      const float *n = node + b.before * F + cell[0] * deep + cell[1] * up + cell[2] * right;
      for (int f = 0; f < F; ++f, ++n) {
        auto line = [&](const float *a) { return w[2] * a[0] + (1 - w[2]) * a[right]; };
        auto plane = [&](const float *a) { return w[1] * line(a) + (1 - w[1]) * line(a + up); };
        const float v = w[0] * plane(n) + (1 - w[0]) * plane(n + deep);
        const int to = l * F + f;
#pragma unroll
        for (int i = 0; i < I; ++i)
          feature[i] = i == to ? v : feature[i];
      }
    }
  }
  cx *const at = inside ? p.x + (z * p.shape[1] + y) * p.shape[2] + x : nullptr;
  const int64_t volume = p.shape[0] * p.shape[1] * p.shape[2];
  const int inputs = levels * F;
  Rest<I, L, O, 0, Back>::run(feature, slope, at, volume, work, p.grad + c.weights, inputs);
  if constexpr (Back) {
#pragma unroll
    for (int i = 0; i < I; ++i)
      work[i * TILE + threadIdx.x] = inside ? slope[i] : 0;
    __syncthreads();
    // A node's slope is summed by one thread over the voxels it reaches.
    each_node(c, box, [&](int l, int64_t kz, int64_t ky, int64_t kx, int, int64_t to) {
      const float *g = c.cells[l];
      for (int f = 0; f < F; ++f) {
        const float *s = work + (l * F + f) * TILE;
        float sum = 0;
        for (int vz = 0; vz < TZ; ++vz) {
          const float wz = tent(place_of(tile[0] * TZ + vz, g[0]), kz);
          for (int vy = 0; wz > 0 && vy < TY; ++vy) {
            const float wy = wz * tent(place_of(tile[1] * TY + vy, g[1]), ky);
            for (int vx = 0; wy > 0 && vx < TX; ++vx)
              sum += wy * tent(place_of(tile[2] * TX + vx, g[2]), kx) * s[(vz * TY + vy) * TX + vx];
          }
        }
        atomicAdd(p.grad + to + f * TOGETHER, sum);
      }
    });
  }
}

namespace {

/// Whose weights are in constant memory is over when this has happened, by card.
std::mutex writing;
std::vector<cudaEvent_t> read;

/// Puts the layers of theta there, the first one's inputs filled up to I.
template <int I, int L, int O> cudaError_t place(const Card &c, cudaStream_t stream) {
  const float *from = c.p.theta + c.weights;
  const int inputs = int(c.p.levels * c.p.features);
  auto copy = [&](int to, int many) {
    const cudaError_t e =
        cudaMemcpyToSymbolAsync(NET, from, size_t(many) * sizeof(float), size_t(to) * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream);
    from += many;
    return e;
  };
  // Inputs that are not there are zero, whatever their weights are.
  cudaError_t e = copy(0, inputs * WIDTH);
  if (e == cudaSuccess)
    e = copy(I * WIDTH, Net<I, L, O>::at(L + 1) - I * WIDTH);
  return e;
}

template <int I, int L, int O> int64_t launch_it(const Card &c, cudaStream_t stream) {
  const Problem &p = c.p;
  int64_t tiles[3], most = 0;
  const int size[3] = {TZ, TY, TX};
  for (int l = 0; l < p.levels; ++l) {
    int64_t all = 1;
    for (int a = 0; a < 3; ++a) {
      tiles[a] = (p.shape[a] + size[a] - 1) / size[a];
      int64_t many = 0;
      for (int64_t t = 0; t < tiles[a]; ++t) {
        int64_t tile[3] = {0, 0, 0};
        tile[a] = t;
        const Box b = around(p, l, tile);
        many = b.count[a] > many ? b.count[a] : many;
      }
      all *= many;
    }
    most += all * p.features;
  }
  if (p.grad)
    most += TILE * ((I > WIDTH ? I : WIDTH) + WIDTH);
  const size_t shared = size_t(most) * sizeof(float) + LEVELS * sizeof(Box);
  if (int64_t(shared) > SHARED)
    return 2;
  int card = 0;
  cudaGetDevice(&card);
  std::lock_guard<std::mutex> lock(writing);
  while (int(read.size()) <= card)
    read.push_back(nullptr);
  if (!read[card])
    cudaEventCreateWithFlags(&read[card], cudaEventDisableTiming);
  else
    cudaStreamWaitEvent(stream, read[card], 0);
  if (place<I, L, O>(c, stream) != cudaSuccess)
    return 1;
  const unsigned blocks = unsigned(tiles[0] * tiles[1] * tiles[2]);
  if (p.grad) {
    cudaFuncSetAttribute(k_inr<I, L, O, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         int(shared));
    k_inr<I, L, O, true><<<blocks, TILE, shared, stream>>>(c);
  } else {
    k_inr<I, L, O, false><<<blocks, TILE, shared, stream>>>(c);
  }
  const cudaError_t e = cudaGetLastError();
  cudaEventRecord(read[card], stream);
  return e == cudaSuccess ? 0 : 1;
}

template <int I, int L> int64_t by_values(const Card &c, cudaStream_t s) {
  switch (c.p.channels) {
  case 1:
    return launch_it<I, L, 2>(c, s);
  case 2:
    return launch_it<I, L, 4>(c, s);
  case 3:
    return launch_it<I, L, 6>(c, s);
  case 4:
    return launch_it<I, L, 8>(c, s);
  }
  return 2;
}
template <int I> int64_t by_layers(const Card &c, cudaStream_t s) {
  switch (c.p.layers) {
  case 1:
    return by_values<I, 1>(c, s);
  case 2:
    return by_values<I, 2>(c, s);
  }
  return 2;
}

} // namespace

/// 0;  1: the card refused;  2: there is no kernel for such a network.
extern "C" __attribute__((visibility("default"))) int64_t mrlang_cuda_inr(const Problem *p,
                                                                          void *stream) {
  const int64_t inputs = p->levels * p->features;
  if (p->width != WIDTH || inputs > MOST_IN)
    return 2;
  Card c{*p, {}, 0};
  for (int l = 0; l < p->levels; ++l) {
    c.table[l] = c.weights;
    c.weights += held(*p, l) * p->features * TOGETHER;
    for (int a = 0; a < 3; ++a)
      c.cells[l][a] = float(double(p->grid[l][a]) / double(p->shape[a]));
  }
  auto s = static_cast<cudaStream_t>(stream);
  return inputs <= 16 ? by_layers<16>(c, s) : by_layers<32>(c, s);
}
