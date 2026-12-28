// ../formula.h on a card: a thread has a voxel and does all steps of it.  All threads do
// the same step at the same time, so finding out what it is costs an instruction or two
// each.  The registers of a program lie in the block's shared memory: a number of a
// register that is known only when the kernel runs would keep them on the thread's stack,
// in the card's memory.

#include <cuda_runtime.h>

#include "../formula.h"

#include <vector>

using namespace mrlang_formula;

namespace {

/// Where the voxels of a port lie.
struct Place {
  float *data;
  int64_t strides[4], adds;
};
static_assert(sizeof(Place) == 48);

/// A step as one load.
struct alignas(16) Words {
  unsigned op_to, a_b, c, k;
};

struct Card {
  const Words *steps;
  const Place *places;
  int64_t n[4], voxels;
  int count;
};

/// Bytes of shared memory a block may ask for.
constexpr int TILE = 48 << 10;

float __device__ __forceinline__ as_float(unsigned bits) {
  float k;
  memcpy(&k, &bits, sizeof k);
  return k;
}

#ifdef MRLANG_CARD_ON_HOST
static float room[TILE / 4];
#else
extern __shared__ float room[];
#endif

template <int T> __global__ void k_formula(Card q) {
  const int64_t voxel = int64_t(blockIdx.x) * T + threadIdx.x;
  if (voxel >= q.voxels)
    return;
  int64_t at[4], rest = voxel;
  at[3] = rest % q.n[3], rest /= q.n[3];
  at[2] = rest % q.n[2], rest /= q.n[2];
  at[1] = rest % q.n[1], at[0] = rest / q.n[1];
  float *const mine = room + threadIdx.x;
  for (int s = 0; s < q.count; ++s) {
    const Words w = q.steps[s];
    const unsigned to = w.op_to >> 16, ia = w.a_b & 0xffff, ib = w.a_b >> 16, ic = w.c & 0xffff;
    const float k = as_float(w.k);
    const unsigned op = w.op_to & 0xffff;
    if (op == LOAD || op == STORE) {
      const Place &p = q.places[op == LOAD ? ia : ib];
      float *const there = p.data + at[0] * p.strides[0] + at[1] * p.strides[1] +
                           at[2] * p.strides[2] + at[3] * p.strides[3];
      if (op == LOAD)
        mine[to * T] = *there;
      else
        *there = p.adds ? *there + mine[ia * T] : mine[ia * T];
      continue;
    }
    // What a step does not have is register 0, which is there.
    const float a = mine[ia * T], b = mine[ib * T], c = mine[ic * T];
    float r;
    switch (op) {
    case CONST: r = k; break;
    case ADD: r = a + b; break;
    case SUB: r = a - b; break;
    case MUL: r = a * b; break;
    case DIV: r = a / b; break;
    case MAX: r = a > b ? a : b; break;
    case MIN: r = a < b ? a : b; break;
    case LESS: r = a < b; break;
    case EQUAL: r = a == b; break;
    case SELECT: r = c != 0.f ? a : b; break;
    case MULK: r = a * k; break;
    case ADDK: r = a + k; break;
    case KSUB: r = k - a; break;
    case KDIV: r = k / a; break;
    case FMA: r = fmaf(a, b, c); break;
    case FMAK: r = fmaf(a, k, c); break;
    case EXP: r = expf(a); break;
    case LOG: r = logf(a); break;
    case SQRT: r = sqrtf(a); break;
    case ABS: r = fabsf(a); break;
    case FLOOR: r = floorf(a); break;
    case TANH: r = tanhf(a); break;
    case ERF: r = erff(a); break;
    case ATAN2: r = atan2f(a, b); break;
    case POW: r = powf(a, b); break;
    default: { // SIN, COS, SINCOS
      float cosine;
      sincosf(a, &r, &cosine);
      if (op == SINCOS)
        mine[ic * T] = cosine;
      else if (op == COS)
        r = cosine;
    }
    }
    mine[to * T] = r;
  }
}

template <int T> void launch_with(const Card &q, int registers, cudaStream_t stream) {
  const unsigned blocks = unsigned((q.voxels + T - 1) / T);
  k_formula<T><<<blocks, T, sizeof(float) * T * registers, stream>>>(q);
}

} // namespace

extern "C" {

/// Registers of the longest program that a card takes.
__attribute__((visibility("default"))) int64_t mrlang_cuda_formula_most() { return TILE / 4 / 32; }

/// Runs `sizes[0]` steps with `sizes[1]` ports and `sizes[2]` registers; `held` is memory of
/// the card for the steps (16 bytes each) and the ports (48).
__attribute__((visibility("default"))) int64_t
mrlang_cuda_formula(const void *steps, const void *ports, const int64_t *sizes, const void *task,
                    void *held, void *queue) {
  const Task &t = *static_cast<const Task *>(task);
  const Port *const port = static_cast<const Port *>(ports);
  const auto stream = static_cast<cudaStream_t>(queue);
  const size_t first = sizeof(Step) * sizes[0], all = first + sizeof(Place) * sizes[1];
  // Memory of the host that is not pinned is read before the copy returns.
  std::vector<char> table(all);
  std::memcpy(table.data(), steps, first);
  Place *const places = reinterpret_cast<Place *>(table.data() + first);
  for (int64_t i = 0; i < sizes[1]; ++i) {
    const Array &a =
        port[i].array < KNOWN ? t.arrays[port[i].array] : t.known[port[i].array - KNOWN];
    Place &p = places[i];
    p.data = a.data + port[i].item * a.item + port[i].part * a.part;
    for (int k = 0; k < 4; ++k)
      p.strides[k] = a.strides[k];
    p.adds = a.adds;
  }
  cudaMemcpyAsync(held, table.data(), all, cudaMemcpyHostToDevice, stream);
  Card q;
  q.steps = static_cast<const Words *>(held);
  q.places = reinterpret_cast<const Place *>(static_cast<const char *>(held) + first);
  q.voxels = 1, q.count = int(sizes[0]);
  for (int k = 0; k < 4; ++k)
    q.voxels *= q.n[k] = t.n[k];
  const int registers = int(sizes[2]) > 0 ? int(sizes[2]) : 1;
  const int fit = TILE / 4 / registers;
  if (fit >= 128)
    launch_with<128>(q, registers, stream);
  else if (fit >= 64)
    launch_with<64>(q, registers, stream);
  else if (fit >= 32)
    launch_with<32>(q, registers, stream);
  else
    return 1;
  return cudaGetLastError() == cudaSuccess ? 0 : 2;
}
}
