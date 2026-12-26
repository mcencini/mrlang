// The threads that work on one piece of a problem together, in code written
// once for the CPU and for cards.
//
// The code is a sequence of phases.  each(n, f) shares n independent items
// among the threads, sync() ends a phase, first() is true on one of them.  On
// a card the team is a thread block, and what it shares is in shared memory;
// on the CPU it is one thread, and the phases are plain loops.

#ifndef MRLANG_COMMON_TEAM_H
#define MRLANG_COMMON_TEAM_H

#if defined(__CUDACC__) || defined(MRLANG_CARD_ON_HOST) // the tests'

#define MRLANG_TEAM __device__

namespace mrlang {

struct Threads {
  template <class F> __device__ __forceinline__ void each(int n, F f) const {
    for (int i = threadIdx.x; i < n; i += blockDim.x)
      f(i);
  }
  template <class F> __device__ __forceinline__ void each(int n, int m, F f) const {
    for (int e = threadIdx.x; e < n * m; e += blockDim.x)
      f(e / m, e % m);
  }
  __device__ __forceinline__ void sync() const { __syncthreads(); }
  __device__ __forceinline__ bool first() const { return threadIdx.x == 0; }
};

/// A loop over a small matrix, written out where its size is known when compiled: an
/// entry asked for by a number that is not keeps the matrix on the thread's stack, in
/// the card's memory.
#define MRLANG_EACH _Pragma("unroll")

/// One thread of a card with a problem of its own, as `Alone` is on the CPU.
struct Single {
  template <class F> __device__ __forceinline__ void each(int n, F f) const {
    MRLANG_EACH for (int i = 0; i < n; ++i)
      f(i);
  }
  template <class F> __device__ __forceinline__ void each(int n, int m, F f) const {
    MRLANG_EACH for (int i = 0; i < n; ++i)
      MRLANG_EACH for (int j = 0; j < m; ++j)
        f(i, j);
  }
  __device__ __forceinline__ void sync() const {}
  __device__ __forceinline__ bool first() const { return true; }
};

} // namespace mrlang

#else

#define MRLANG_TEAM static
#define MRLANG_EACH

namespace mrlang {

struct Alone {
  template <class F> void each(int n, F f) const {
    for (int i = 0; i < n; ++i)
      f(i);
  }
  template <class F> void each(int n, int m, F f) const {
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < m; ++j)
        f(i, j);
  }
  void sync() const {}
  bool first() const { return true; }
};

} // namespace mrlang

#endif

#endif
