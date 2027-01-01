// Generated driver kernels and cuFFT workspace share the default stream.
// A solver can reach them from a different stream, also as a line fallback.
#pragma once

#include <cuda_runtime.h>

namespace mrlang_order {

template <class Run> int submit(cudaStream_t caller, bool driver, Run run) {
  if (!caller || !driver)
    return run(caller);
  cudaEvent_t event;
  if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess)
    return -2;
  int answer = -2;
  if (cudaEventRecord(event, caller) == cudaSuccess &&
      cudaStreamWaitEvent(nullptr, event, 0) == cudaSuccess) {
    answer = run(nullptr);
    // Wait even on a partial launch. A wait observes the most recent record
    // when it is enqueued, so one event suffices for both directions.
    if (cudaEventRecord(event, nullptr) != cudaSuccess ||
        cudaStreamWaitEvent(caller, event, 0) != cudaSuccess) {
      cudaStreamSynchronize(nullptr); // do not recycle scratch on the error path
      answer = -2;
    }
  }
  return cudaEventDestroy(event) == cudaSuccess ? answer : -2;
}

} // namespace mrlang_order
