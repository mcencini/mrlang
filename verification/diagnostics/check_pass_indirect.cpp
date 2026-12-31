// Host descriptor diagnostic only. This does not enable indirect CPU launches.
#include "cuda/lines/any.cu"
#include "pass_fixture.h"
#include <iostream>
#include <stdexcept>

namespace {
using namespace mrlang::compose;

void require(bool ok) {
  if (!ok)
    throw std::runtime_error("unexpected indirect image descriptor");
}

struct Stats {
  int tables = 0, sides = 0, missing = 0;
} stats;

uintptr_t address(const void *p) { return reinterpret_cast<uintptr_t>(p); }

// All addresses of a pair are in one backing allocation so native pointer
// subtraction is defined. The caller owns that allocation through the run.
void check(Any &a, bool pair, int mask) {
  const Plan &plan = a.plan;
  require(plan.parts.size() == 1 && plan.inputs == plan.outputs && plan.inputs == (pair ? 2 : 1));
  const auto &part = plan.parts.front();
  require(part.arrays.size() == 1 && part.arrays.front().images == plan.inputs);
  const int count = int(plan.inputs);
  const int64_t entries = part.arrays.front().size() / count;
  const int64_t stride = entries + 8;
  std::vector<cplx> bank(3 * count * stride);
  // Supply an unrelated valid dense base. Ignoring the indirect table
  // would then produce a different address even for input image zero.
  std::vector<cplx> dense(bank.size());
  std::vector<void *> table;
  for (int i = 0; i < 3 * count; ++i)
    table.push_back(mask & (1 << (i % count)) ? nullptr : bank.data() + i * stride);
  auto **start = table.data();
  require(mrlang_lines_any_images(&a, start, start + count, start + 2 * count, count, nullptr));
  require(a.holds() && a.held() == 0);
  // Binding copies the address table. The images must still be retained.
  const int id = stats.tables++;
  std::cout << "def images" << id << " : List Image := [";
  for (int i = 0; i < 3 * count; ++i)
    std::cout << (i ? ", " : "") << "⟨" << address(table[i]) << ", " << stride << ", "
              << (i < count ? "false" : "true") << "⟩";
  std::cout << "]\nexample : valid 0 " << part.passes.size() - 1 << " [⟨" << address(bank.data())
            << ", " << bank.size() * sizeof(cplx) << ", 0, " << part.passes.size()
            << "⟩] images" << id << " := by decide\n";
  std::fill(table.begin(), table.end(), nullptr);
  for (const Pass &pass : part.passes) {
    Side sides[2]{};
    require(a.sides(pass, part, dense.data(), dense.data(), false, dense.data(), {}, sides));
    for (int k = 0; k < 2; ++k) {
      const auto &at = k ? pass.store : pass.load;
      const bool own = at.array >= 0;
      const int role = own ? 2 : k;
      const auto &box = own ? part.arrays.at(at.array).box : k ? plan.output : plan.input;
      const auto &lo = k ? pass.then : pass.first;
      const auto &n = k ? pass.out : pass.in;
      int64_t offset = own ? 0 : k ? plan.writes : plan.reads;
      int64_t stop = offset;
      for (int d = 0; d < 3; ++d) {
        require(lo[d] >= 0 && n[d] > 0 && lo[d] + n[d] <= box[d]);
        const int64_t s = d == 0 ? box[1] * box[2] : d == 1 ? box[2] : 1;
        offset += lo[d] * s;
        stop += (lo[d] + n[d] - 1) * s;
      }
      require(stop < stride && at.image >= 0 && at.step >= 0 && at.image + at.step < count);
      const int64_t i = role * count + at.image, j = i + at.step;
      const auto &side = sides[k];
      std::cout << "example : select images" << id << " " << i << " " << j << " " << offset
                << " = some (" << address(side.p) << ", " << side.lacks << ") := by decide\n";
      require(side.image == (side.lacks ? 0 : size_t(at.step * stride)));
      ++stats.sides;
      stats.missing += side.lacks != 0;
    }
  }
  require(mrlang_lines_any_images(&a, nullptr, nullptr, nullptr, 0, nullptr));
  require(a.from.empty() && a.onto.empty() && a.hold.empty());
}

void pairs() {
  // Hand-formed descriptor for missing pair members and nonzero prefixes.
  // Never run this plan. Inspect only the two sides reconstructed from it.
  Any a;
  auto &plan = a.plan;
  plan.inputs = plan.outputs = 2;
  plan.input = plan.output = {1, 2, 4};
  plan.reads = 2;
  plan.writes = 4;
  auto &part = plan.parts.emplace_back();
  part.arrays.push_back({plan.input, 2, 0});
  Pass pass{};
  pass.in = pass.out = {1, 2, 3};
  pass.first = pass.then = {0, 0, 1};
  pass.load.step = pass.store.step = 1;
  pass.count = 2;
  pass.store.array = 0;
  part.passes.push_back(pass);
  pass.load.array = 0;
  pass.store.array = Place::OUTPUT;
  part.passes.push_back(pass);
  for (int mask = 0; mask < 4; ++mask)
    check(a, true, mask);
  void *one[] = {nullptr};
  require(!mrlang_lines_any_images(&a, nullptr, nullptr, one, 1, nullptr));
  require(mrlang_lines_any_images(&a, nullptr, nullptr, nullptr, 0, nullptr));
}
} // namespace

int main() {
  std::cout << "import MriVerification.PassIndirect\nopen MriVerification.PassIndirect\n";
  for (auto type : {COMPLEX, PAIRS})
    for (bool resized : {false, true})
      pass_fixture::eachPlan(type, resized, 1, [](const Plan &plan) {
        Any a;
        a.plan = plan;
        check(a, false, 0);
      });
  pairs();
  require(stats.tables > 4 && stats.missing > 0);
  std::cerr << stats.tables << " bindings, " << stats.sides << " sides, "
            << stats.missing << " with absent images\n";
}
