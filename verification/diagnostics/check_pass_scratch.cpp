// Emit kernel-checked Lean examples from actual compose::plans. No kernel runs.
#include "common/compose.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace mrlang::compose;

namespace {
void require(bool ok) {
  if (!ok)
    throw std::runtime_error("unexpected scratch layout or unsupported pass");
}

struct Stats {
  int parts = 0, arrays = 0, sides = 0, reused = 0, shifted = 0;
} stats;

void emit(const Part &part, int64_t work) {
  const auto &arrays = part.arrays;
  if (arrays.empty())
    return;
  const auto id = stats.parts++;
  const int64_t count = int64_t(part.passes.size());
  std::vector<int64_t> first(arrays.size(), count), last(arrays.size(), -1);
  // Reconstruct inclusive lifetimes from the lowered consumers and producers,
  // independently of the allocator's lives and index tables.
  for (int64_t i = 0; i < count; ++i) {
    const auto &p = part.passes[i];
    require(p.kind == Pass::LINE || p.kind == Pass::INNER ||
            p.kind == Pass::ROUND || p.kind == Pass::COPY);
    for (const auto *at : {&p.load, &p.store}) {
      if (at->array < 0)
        continue;
      require(size_t(at->array) < arrays.size() && at->row.many == 0 &&
              at->table.many == 0 && at->step >= 0);
      first[at->array] = std::min(first[at->array], i);
      last[at->array] = i;
    }
  }
  std::cout << "def slots" << id << " : List Slot := [";
  for (size_t j = 0; j < arrays.size(); ++j) {
    const auto &a = arrays[j];
    require(a.size() > 0 && a.offset >= 0 && last[j] >= first[j]);
    ++stats.arrays;
    for (size_t k = 0; k < j; ++k)
      if (a.offset == arrays[k].offset) ++stats.reused;
    std::cout << (j ? ", " : "") << "⟨" << a.offset << ", " << a.size()
              << ", " << first[j] << ", " << last[j] << "⟩";
  }
  std::cout << "]\nexample : valid " << work << " slots" << id << " := by decide\n";
  // Check a counterexample without changing any native address. Put two
  // simultaneously live slots at zero in the Lean copy only.
  if (arrays.size() >= 2 && first[1] <= last[0] && first[0] <= last[1]) {
    std::cout << "example : ¬ valid " << work << " [(⟨0, " << arrays[0].size()
              << ", " << first[0] << ", " << last[0] << "⟩), ⟨0, " << arrays[1].size()
              << ", " << first[1] << ", " << last[1] << "⟩] := by decide\n";
  }
  for (int64_t i = 0; i < count; ++i) {
    const auto &p = part.passes[i];
    for (bool store : {false, true}) {
      const auto &at = store ? p.store : p.load;
      if (at.array < 0)
        continue;
      const auto &box = arrays[at.array].box;
      const auto &lo = store ? p.then : p.first;
      const auto &n = store ? p.out : p.in;
      // The unstripped side of any.cu::sides, without lending input or output.
      require(at.image >= 0 && p.count > 0 && at.image + (p.count - 1) * at.step < arrays[at.array].images);
      for (int d = 0; d < 3; ++d)
        require(lo[d] >= 0 && n[d] > 0 && lo[d] + n[d] <= box[d]);
      int64_t start = at.image;
      for (int d = 0; d < 3; ++d) start = start * box[d] + lo[d];
      if (start) ++stats.shifted;
      ++stats.sides;
      std::cout << "example : fitsSide slots" << id << "[" << at.array << "] " << i
                << " ⟨0, " << start * 8 << ", 8, [(" << p.count << ", " << at.step * box[0] * box[1] * box[2]
                << "), (" << n[0] << ", " << box[1] * box[2] << "), (" << n[1] << ", " << box[2]
                << "), (" << n[2] << ", 1)]⟩ := by decide\n";
    }
  }
}

Factor factor(int kind, int images, Triple in, Triple out) {
  Factor f{};
  f.kind = kind;
  f.in_rank = f.out_rank = 4;
  f.in[0] = f.out[0] = images;
  std::copy(in.begin(), in.end(), f.in + 1);
  std::copy(out.begin(), out.end(), f.out + 1);
  return f;
}

void exercise(unsigned type, bool resize) {
  const Triple small{5, 6, 8}, large{8, 10, 12};
  std::vector<uint32_t> weights(2 * 3 * 8 * 10 * 12);
  std::vector<Factor> factors;
  Triple shape = small;
  // Alternate a single image and three coil images to force multiple
  // intermediates. Repeating the expansion allows scratch reuse.
  for (int i = 0; i < 5; ++i) {
    const int images = i % 2 ? 3 : 1;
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
    w.out[0] = 3;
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
  require(!candidates.empty());
  for (const auto &candidate : candidates) {
    const auto &p = candidate.plan;
    require(p.good && p.work > 0);
    for (const auto &part : p.parts) emit(part, p.work);
  }
}
} // namespace

int main() {
  std::cout << "import MriVerification.PassScratch\nopen MriVerification.PassScratch\n";
  for (auto type : {COMPLEX, PAIRS})
    for (bool resize : {false, true})
      exercise(type, resize);
  std::cerr << stats.parts << " parts, " << stats.arrays << " arrays, " << stats.sides
            << " sides, " << stats.reused << " reused offsets, " << stats.shifted << " shifted sides\n";
  require(stats.parts && stats.reused && stats.shifted);
}
