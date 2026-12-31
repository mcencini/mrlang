#pragma once
// CPU bench only. Reuse the native FP32 dot product and original-index tie rule.
#include "cpu/nearest.h"
#include <vector>

using namespace mrlang_formula;

// Use the very same compiled function on both sides of selection.
static __attribute__((noinline)) void evaluate(const float *rows, const float *s, int K,
                                               int paired, float *out) {
  if (paired)
    scores<true, true>(rows, s, K, out);
  else
    scores<false, false>(rows, s, K, out);
}
