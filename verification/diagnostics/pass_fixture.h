// Keep the factors and their weight storage alive while visiting each plan.
#pragma once
#include "common/compose.h"
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace pass_fixture {
using namespace mrlang::compose;

inline Factor factor(int kind, int images, Triple in, Triple out) {
  Factor f{};
  f.kind = kind;
  f.in_rank = f.out_rank = 4;
  f.in[0] = f.out[0] = images;
  std::copy(in.begin(), in.end(), f.in + 1);
  std::copy(out.begin(), out.end(), f.out + 1);
  return f;
}

template <class Visit> void eachPlan(unsigned type, bool resize, int coils, Visit visit) {
  const Triple small{5, 6, 8}, large{8, 10, 12};
  std::vector<uint32_t> weights(2 * 3 * 8 * 10 * 12);
  std::vector<Factor> factors;
  Triple shape = small;
  // Alternate one image and a coil stack to force multiple
  // intermediates. Repeating the expansion allows scratch reuse.
  for (int i = 0; i < 5; ++i) {
    const int images = i % 2 ? coils : 1;
    auto fft = factor(Factor::TRANSFORM, images, shape, shape);
    fft.axes[1] = fft.axes[2] = fft.axes[3] = 1;
    fft.adjoint = i % 2;
    factors.push_back(fft);
    if (i == 4)
      break;
    if (resize && i < 2) {
      const auto next = i == 0 ? large : small;
      factors.push_back(factor(Factor::RESIZE, images, shape, next));
      shape = next;
    }
    auto w = factor(Factor::WEIGHTS, 1, shape, shape);
    w.out[0] = coils;
    w.adjoint = i % 2;
    w.type = type;
    w.data = reinterpret_cast<const char *>(weights.data());
    w.strides[0] = shape[0] * shape[1] * shape[2];
    w.strides[1] = shape[1] * shape[2];
    w.strides[2] = shape[2];
    w.strides[3] = 1;
    factors.push_back(w);
  }
  Limits limits{};
  limits.orders = true;
  auto candidates = plans(factors.data(), int64_t(factors.size()), limits, false);
  if (candidates.empty())
    throw std::runtime_error("expected a direct CPU plan");
  for (const auto &candidate : candidates) {
    visit(candidate.plan);
  }
}
} // namespace pass_fixture
