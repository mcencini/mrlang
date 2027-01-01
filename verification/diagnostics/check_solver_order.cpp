// CPU instrumentation for solver_order.cuh. Uppercase succeeds. Lowercase fails.
#include <cassert>
#include <cctype>
#include <iostream>
#include <string>

using cudaStream_t = void *;
using cudaEvent_t = int;
constexpr int cudaSuccess = 0, cudaEventDisableTiming = 2;
static std::string trace;
static int mask;

static int action(char c) {
  const bool fails = mask & (1 << std::string("CPWDFSGX").find(c));
  trace += fails ? std::tolower(c) : c;
  return fails;
}

int cudaEventCreateWithFlags(int *event, int flags) {
  assert(flags == cudaEventDisableTiming);
  *event = 7;
  return action('C');
}
int cudaEventRecord(int event, void *s) {
  assert(event == 7);
  return action(s ? 'P' : 'D');
}
int cudaStreamWaitEvent(void *s, int event, int flags) {
  assert(event == 7 && flags == 0);
  return action(s ? 'F' : 'W');
}
int cudaStreamSynchronize(void *s) { assert(!s); return action('S'); }
int cudaDeviceSynchronize() { return action('G'); }
int cudaEventDestroy(int event) { assert(event == 7); return action('X'); }

#include "../../runtime/cuda/solver_order.cuh"

int main() {
  using mrlang_order::submit;
  void *side = &mask;
  for (int mode = 0; mode < 3; ++mode) {
    auto kernel = [&](void *s) {
      trace += s ? 'B' : 'K';
      if (mode == 2)
        throw 42;
      return mode;
    };
    for (mask = 0; mask < 256; ++mask) {
      trace.clear();
      int result;
      try {
        result = submit(side, true, kernel);
      } catch (int error) {
        assert(error == 42);
        result = 2;
      }
      std::cout << mode << ' ' << mask << ' ' << result << ' ' << trace << '\n';
    }
    if (mode == 0) {
      trace.clear();
      assert(submit(nullptr, true, kernel) == 0 && trace == "K");
      trace.clear();
      assert(submit(side, false, kernel) == 0 && trace == "B");
    }
  }
}
