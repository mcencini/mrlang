// Singular-value shrinkage of image blocks on the CPU: see ../low_rank.h.
//
// Blocks are shared among PyTorch's OpenMP threads (the library is linked
// without an OpenMP runtime, as the NUFFT module is).

#define DEVICE
#define BODY
#define PARALLEL(i, n) for (int64_t i = 0; i < static_cast<int64_t>(n); ++i)
#define SYNC
#define ALONE true
#include "../low_rank.h"

#include <vector>

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using namespace mrlang_low_rank;

extern "C" MRLANG_EXPORT const char *
mrlang_cpu_low_rank(void *data, int rank, const int64_t *axes, int block, float t, int threads) {
  Problem p;
  if (const char *why = describe(p, data, rank, axes, block, t))
    return why;
#pragma omp parallel num_threads(threads)
  {
    alignas(64) cx G[MAX_K * MAX_K], V[MAX_K * MAX_K];
    Rotation R[MAX_K / 2];
    int64_t at[MAX_K];
    float trace[2];
    int flag;
    std::vector<int64_t> to(p.by_joint ? p.voxels : p.joint);
    Work w{G, V, R, at, trace, &flag, to.data()};
#pragma omp for schedule(static)
    for (int64_t b = 0; b < p.blocks; ++b) {
      int64_t start[MAX_AXES];
      corner(p, b, start);
      for (size_t v = 0; v < to.size(); ++v)
        to[v] = far(p, start, v);
      shrink_block(p, b, w);
    }
  }
  return nullptr;
}
