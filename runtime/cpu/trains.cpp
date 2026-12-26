// ../trains.h on the CPU: the trains of a batch dealt in contiguous shares
// among PyTorch's OpenMP threads, as BlochSim deals them to its own pool
// (src/blochsim/_trains_cpu.cpp, run).

#include "../trains.h"

#include <omp.h>

// Windows exports what says so; elsewhere, what is visible.
#ifdef _WIN32
#define MRLANG_EXPORT __declspec(dllexport)
#else
#define MRLANG_EXPORT __attribute__((visibility("default")))
#endif

using namespace mrlang_trains;

namespace {

/// What Python describes a call with: the batch, the buffers a kernel reads
/// and writes (null where it has none), and the threads asked for.
struct Call {
  int64_t count, echoes, directions;
  const int64_t *lengths;
  double e1_first, e2_first, e1, e2;
  const double *target, *first_flip, *maximum, *d_target, *d_first_flip;
  const double *flip_in, *d_flip_in;
  double *flip, *achieved, *d_flip, *d_achieved, *echo, *d_echo;
  int32_t threads;
};

Batch batch(const Call &c) {
  return Batch{c.count, c.echoes, c.lengths, c.e1_first, c.e2_first, c.e1, c.e2};
}

// A batch whose shape does not describe its buffers must not be walked.
bool described(const Call &c) {
  if (c.count < 0 || c.echoes < 1 || c.lengths == nullptr)
    return false;
  for (int64_t train = 0; train < c.count; ++train)
    if (c.lengths[train] < 1 || c.lengths[train] > c.echoes)
      return false;
  return true;
}

/// Deal the trains in contiguous shares: a thread to every TRAINS_PER_WORKER
/// of them unless a number of threads is asked for.
template <class Problem, class Kernel>
void run(const Problem &problem, const int32_t requested, const Kernel kernel) {
  const int64_t count = problem.batch.count;
  const int64_t worth = (count + TRAINS_PER_WORKER - 1) / TRAINS_PER_WORKER;
  const int64_t most = requested > 0 ? requested : omp_get_max_threads();
  const int slots = static_cast<int>(
      std::max<int64_t>(1, std::min(most, requested > 0 ? count : worth)));
  const int64_t share = (count + slots - 1) / slots;
#pragma omp parallel for schedule(static) num_threads(slots) if (slots > 1)
  for (int slot = 0; slot < slots; ++slot) {
    const int64_t begin = static_cast<int64_t>(slot) * share;
    const int64_t end = std::min(count, begin + share);
    if (begin < end)
      kernel(problem, begin, end);
  }
}

} // namespace

/// `what`: 0 the echoes of flip angles, 1 the flip angles of echoes, 2 and 3
/// the same with tangents.  Returns nonzero for a batch that is not one.
extern "C" MRLANG_EXPORT int64_t mrlang_cpu_trains(const void *p, int32_t what) {
  const Call &c = *static_cast<const Call *>(p);
  if (!described(c) || what < 0 || what > 3 || (what > 1 && c.directions < 1))
    return 1;
  switch (what) {
  case 0:
    run(Forward{batch(c), c.flip_in, c.echo}, c.threads, forward_range);
    break;
  case 1:
    run(Inverse{batch(c), c.target, c.first_flip, c.maximum, c.flip, c.achieved},
        c.threads, inverse_range);
    break;
  case 2:
    run(ForwardTangents{batch(c), Tangents{c.directions}, c.flip_in, c.d_flip_in,
                        c.echo, c.d_echo},
        c.threads, forward_tangents_range);
    break;
  default:
    run(InverseTangents{batch(c), Tangents{c.directions}, c.target, c.first_flip,
                        c.maximum, c.d_target, c.d_first_flip, c.flip, c.achieved,
                        c.d_flip, c.d_achieved},
        c.threads, inverse_tangents_range);
  }
  return 0;
}
