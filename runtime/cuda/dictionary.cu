// ../dictionary.h on NVIDIA cards: a thread for a voxel, which keeps its numbers and
// its best atom in registers.
//
// k_search walks the cones: a turn scores the GROUP signals of one node, which are the
// middles of cones or atoms, so threads that are at different places of the tree still
// do the same.  k_every scores all atoms, and is BlochSim's kernel
// (src/blochsim/_match.cu): some voxels a thread, and atoms from shared memory, where a
// block's threads all read the same one.

#include <cuda_runtime.h>

#include "../dictionary.h"

using namespace mrlang_dictionary;

namespace {

constexpr int WIDTH = 128;  // threads of a block
constexpr int VOXELS = 4;   // of a thread that scores all atoms
constexpr int TILE = 256;   // atoms in shared memory
constexpr int WRITTEN = 12; // numbers a signal may have to be kept in registers

/// A voxel brought near one: K numbers in registers, or with K 0 read again each time.
template <class T, int K, bool PAIRED> struct Voxel {
  static constexpr int HELD = K ? K : 1;
  T re[HELD], im[PAIRED ? HELD : 1];
  const T *from;
  int64_t step;
  int numbers;
  T by, norm2;

  /// Written out where K is known when this is compiled: an entry asked for by a number
  /// that is not keeps the arrays on the thread's stack, in the card's memory.
  __device__ __forceinline__ int count() const { return K ? K : numbers; }

  __device__ __forceinline__ T raw(int k, int part) const { return from[k * step + part]; }
  __device__ __forceinline__ T x(int k) const { return K ? re[k] : by * raw(k, 0); }
  __device__ __forceinline__ T y(int k) const { return K ? im[k] : by * raw(k, 1); }

  /// Whether it is neither zero nor without a number.
  __device__ __forceinline__ bool read(const Problem<T> &p, int64_t voxel) {
    const int64_t o = voxel / p.inner, i = voxel % p.inner;
    from = p.image + (PAIRED ? 2 : 1) * (o * p.K * p.inner + i);
    step = (PAIRED ? 2 : 1) * p.inner;
    numbers = p.K;
    T size = 0;
#pragma unroll
    for (int k = 0; k < count(); ++k)
#pragma unroll
      for (int c = 0; c < (PAIRED ? 2 : 1); ++c) {
        const T v = std::fabs(raw(k, c));
        size = v > size ? v : size;
      }
    by = near_one(size);
    norm2 = 0;
#pragma unroll
    for (int k = 0; k < count(); ++k) {
      const T a = by * raw(k, 0), b = PAIRED ? by * raw(k, 1) : T(0);
      norm2 += a * a + b * b;
      if (K) {
        re[k] = a;
        if (PAIRED)
          im[k] = b;
      }
    }
    return something(norm2);
  }

  /// |<d, s>|^2
  template <int PARTS> __device__ __forceinline__ T score(const T *d) const {
    T a = 0, b = 0;
#pragma unroll
    for (int k = 0; k < count(); ++k) {
      const T u = d[k];
      a += u * x(k);
      if (PAIRED)
        b += u * y(k);
      if (PARTS == 2) {
        const T v = d[count() + k];
        a += v * y(k);
        b -= v * x(k);
      }
    }
    return PAIRED ? a * a + b * b : a * a;
  }
};

template <class T, int K, int PARTS, bool PAIRED> struct Search {
  const Problem<T> &p;
  const Voxel<T, K, PAIRED> &s;
  int n;
  T best = -1, error;
  int32_t place = 0;

  __device__ __forceinline__ Search(const Problem<T> &p, const Voxel<T, K, PAIRED> &s)
      : p(p), s(s), n((K ? K : p.K) * PARTS), error(slack<T>(n)) {}

  /// The signal of GROUP from `d` on that is nearest.
  __device__ __forceinline__ int nearest(const T *d, int64_t count) const {
    T most = -1;
    int at = 0;
    for (int a = 0; a < count; ++a, d += n) {
      const T v = s.template score<PARTS>(d);
      if (v > most)
        most = v, at = a;
    }
    return at;
  }

  /// Node `node`: atoms, whose best is kept, or the middles of cones, of which those
  /// whose atoms may win are bits of what is returned.
  __device__ __forceinline__ uint64_t look(bool atoms, const T *d, const T *cosine, const T *sine,
                                           int64_t node, int count) {
    const Needed<T> needed(best > T(0) ? std::sqrt(best) : T(0), s.norm2, error);
    uint64_t in = 0;
    d += node * GROUP * n;
    const int64_t from = node * GROUP;
    for (int a = 0; a < count; ++a, d += n) {
      const T v = s.template score<PARTS>(d);
      if (atoms) {
        if (v > best || (v == best && p.order[from + a] < p.order[place]))
          best = v, place = int32_t(from + a);
      } else {
        const T least = needed(cosine[from + a], sine[from + a]);
        in |= uint64_t(least <= T(0) || v >= least * least) << a;
      }
    }
    return in;
  }

  __device__ __forceinline__ void operator()() {
    if (p.whole > 0) {
      for (int64_t g = 0; g < p.groups; ++g)
        look(true, p.atoms, nullptr, nullptr, g, GROUP);
      return;
    }
    const int64_t panels = (p.groups + GROUP - 1) / GROUP, wide = (panels + GROUP - 1) / GROUP;
    const auto held = [&](int64_t all, int64_t node) {
      const int64_t rest = all - node * GROUP;
      return int(rest < GROUP ? rest : GROUP);
    };
    // The group whose middle is nearest, of the panel whose middle is.
    int64_t panel = 0;
    T most = -1;
    for (int64_t q = 0; q < panels; ++q) {
      const T v = s.template score<PARTS>(p.tops + q * n);
      if (v > most)
        most = v, panel = q;
    }
    const int64_t begun =
        panel * GROUP + nearest(p.centres + panel * GROUP * n, held(p.groups, panel));
    look(true, p.atoms, nullptr, nullptr, begun, GROUP);

    for (int64_t w = 0; w < wide; ++w) {
      uint64_t some = look(false, p.tops, p.spans, p.spans + wide * GROUP, w, held(panels, w));
      uint64_t groups = 0;
      int64_t from = 0;
      while (some | groups) {
        // One turn of the loop is one node, whichever kind it is of.
        const bool atoms = groups != 0;
        const uint64_t todo = atoms ? groups : some;
        const int bit = __ffsll(todo) - 1;
        groups = atoms ? todo & (todo - 1) : groups;
        some = atoms ? some : todo & (todo - 1);
        const int64_t node = atoms ? from + bit : w * GROUP + bit;
        if (atoms && node == begun)
          continue;
        const uint64_t in =
            look(atoms, atoms ? p.atoms : p.centres, p.reach, p.reach + panels * GROUP, node,
                 atoms ? GROUP : held(p.groups, node));
        if (!atoms)
          groups = in, from = node * GROUP;
      }
    }
  }
};

template <class T, int K, int PARTS, bool PAIRED>
__global__ void __launch_bounds__(WIDTH) k_search(Problem<T> p) {
  const int64_t voxel = int64_t(blockIdx.x) * WIDTH + threadIdx.x;
  if (voxel >= p.outer * p.inner)
    return;
  int32_t place;
  if (p.known) {
    place = p.place[voxel];
  } else {
    Voxel<T, K, PAIRED> s;
    if (s.read(p, voxel)) {
      Search<T, K, PARTS, PAIRED> search(p, s);
      search();
      place = search.place;
    } else {
      place = int32_t(p.first);
    }
  }
  const T *const d = p.atoms + int64_t(place) * p.K * PARTS;
  finish(p, voxel, place, [&](int k) { return d[k]; });
}

template <class T, int K, int PARTS, bool PAIRED>
__global__ void __launch_bounds__(WIDTH) k_every(Problem<T> p) {
  __shared__ T tile[TILE * K * PARTS];
  const int64_t begin = int64_t(blockIdx.x) * WIDTH * VOXELS + threadIdx.x;
  const int64_t voxels = p.outer * p.inner, count = p.groups * GROUP;
  Voxel<T, K, PAIRED> s[VOXELS];
  T best[VOXELS];
  int32_t place[VOXELS];
  bool live[VOXELS];
#pragma unroll
  for (int v = 0; v < VOXELS; ++v) {
    const int64_t voxel = begin + int64_t(v) * WIDTH;
    live[v] = s[v].read(p, voxel < voxels ? voxel : voxels - 1);
    best[v] = -1, place[v] = 0;
  }
  for (int64_t start = 0; start < count; start += TILE) {
    const int here = int(count - start < TILE ? count - start : TILE);
    __syncthreads();
    for (int i = threadIdx.x; i < here * K * PARTS; i += WIDTH)
      tile[i] = p.atoms[start * K * PARTS + i];
    __syncthreads();
    for (int a = 0; a < here; ++a)
#pragma unroll
      for (int v = 0; v < VOXELS; ++v) {
        const T value = s[v].template score<PARTS>(tile + a * K * PARTS);
        const int32_t at = int32_t(start + a);
        if (value > best[v] || (value == best[v] && p.order[at] < p.order[place[v]]))
          best[v] = value, place[v] = at;
      }
  }
#pragma unroll
  for (int v = 0; v < VOXELS; ++v) {
    const int64_t voxel = begin + int64_t(v) * WIDTH;
    if (voxel >= voxels)
      continue;
    const int32_t at = live[v] ? place[v] : int32_t(p.first);
    const T *const d = p.atoms + int64_t(at) * K * PARTS;
    finish(p, voxel, at, [&](int k) { return d[k]; });
  }
}

unsigned blocks(int64_t voxels, int64_t each) { return unsigned((voxels + each - 1) / each); }

/// Whether scoring all atoms is faster than the search, which looks at few of them but
/// waits for the card's memory.  A40, 256^3: level at 37,000 real atoms of 5 numbers, by
/// 1.7 times faster at 10 numbers and 1.2 at complex ones, whose searches grow as the
/// number of atoms to the power 0.43.
template <class T> bool all_of_them(const Problem<T> &p) {
  if (p.whole)
    return p.whole > 0;
  return p.groups * GROUP <= int64_t(p.parts == 2 ? 10000 : 7500) * p.K;
}

template <class T, int K, int PARTS, bool PAIRED>
void launch(const Problem<T> &p, cudaStream_t stream) {
  const int64_t voxels = p.outer * p.inner;
  if constexpr (K > 0) {
    if (!p.known && all_of_them(p)) {
      const dim3 grid(blocks(voxels, int64_t(WIDTH) * VOXELS));
      k_every<T, K, PARTS, PAIRED><<<grid, WIDTH, 0, stream>>>(p);
      return;
    }
  }
  const dim3 grid(blocks(voxels, WIDTH));
  k_search<T, K, PARTS, PAIRED><<<grid, WIDTH, 0, stream>>>(p);
}

template <class T, int K> void sorted(const Problem<T> &p, cudaStream_t stream) {
  if (p.parts == 2)
    launch<T, K, 2, true>(p, stream);
  else
    p.paired ? launch<T, K, 1, true>(p, stream) : launch<T, K, 1, false>(p, stream);
}

template <int K> void written(const Problem<float> &p, cudaStream_t stream) {
  if constexpr (K > WRITTEN)
    sorted<float, 0>(p, stream);
  else
    p.K == K ? sorted<float, K>(p, stream) : written<K + 1>(p, stream);
}

} // namespace

extern "C" __attribute__((visibility("default"))) int64_t
mrlang_cuda_dictionary(const void *given, int32_t twice, void *queue) {
  const auto stream = static_cast<cudaStream_t>(queue);
  if (twice)
    sorted<double, 0>(*static_cast<const Problem<double> *>(given), stream);
  else
    written<1>(*static_cast<const Problem<float> *>(given), stream);
  return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
