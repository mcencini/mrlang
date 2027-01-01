// Generated driver kernels and cuFFT workspace share the default stream.
// A solver can reach them from a different stream, also as a line fallback.
#pragma once

#include <cuda_runtime.h>

namespace mrlang_order {

struct Handoff {
  cudaStream_t caller;
  cudaEvent_t event;
  bool submitted = false;
  bool closed = false;

  // A wait observes the record at enqueue. Only after the first wait is
  // enqueued may the same handle be recorded for the opposite direction.
  int finish(int answer) {
    closed = true;
    if (submitted && (cudaEventRecord(event, nullptr) != cudaSuccess ||
                      cudaStreamWaitEvent(caller, event, 0) != cudaSuccess)) {
      // No successful return without a handoff. Drain queued accesses
      // before unwinding. If both drains fail, the device is untrusted.
      if (cudaStreamSynchronize(nullptr) != cudaSuccess)
        cudaDeviceSynchronize();
      answer = -2;
    }
    return cudaEventDestroy(event) == cudaSuccess ? answer : -2;
  }
  ~Handoff() {
    if (!closed)
      finish(-2); // exception after a possibly partial submission
  }
};

template <class Run> int submit(cudaStream_t caller, bool driver, Run run) {
  if (!caller || !driver)
    return run(caller);
  cudaEvent_t event;
  if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess)
    return -2;
  Handoff handoff{caller, event};
  if (cudaEventRecord(event, caller) != cudaSuccess ||
      cudaStreamWaitEvent(nullptr, event, 0) != cudaSuccess)
    return handoff.finish(-2);
  handoff.submitted = true;
  return handoff.finish(run(nullptr));
}

} // namespace mrlang_order
