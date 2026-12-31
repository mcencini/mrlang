// CPU only. Exercise the real Any placement guards and side pointers.
// Link with section GC so unused entry points need no runtime library.
#include "cuda/lines/any.cu"
#include "pass_fixture.h"
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace mrlang::compose;

void require(bool ok) {
  if (!ok)
    throw std::runtime_error("unexpected borrowed image layout");
}

struct Stats {
  int choices = 0, inputs = 0, outputs = 0, sides = 0, saved = 0;
} stats;

std::string indexOf(int i) {
  return i < 0 ? "none" : "some " + std::to_string(i);
}

void check(mrlang_lines::Any &a, bool adds) {
  const Plan &p = a.plan;
  const int input = a.lent(adds), output = a.lodged(adds);
  require(input < 0 || output < 0);
  const int selected = std::max(input, output);
  ++stats.choices;
  std::cout << "example : choose ⟨" << indexOf(p.lent) << ", " << indexOf(p.lodged)
            << ", " << a.spends << ", " << adds << ", " << a.strip.any() << "⟩ = ";
  if (selected < 0)
    std::cout << "none";
  else
    std::cout << "some (" << selected << ", ." << (input >= 0 ? "input" : "output") << ")";
  std::cout << " := by decide\n";
  if (a.strip.any())
    return; // Check the prohibition only. Stripped work has a different layout.
  const Part &part = p.parts.front();
  const auto held = a.held(adds);
  require(held == (selected < 0 ? p.work : p.beside));
  require(p.inputs == 1 && p.outputs == 1 && p.reads == 0 && p.writes == 0);
  require(p.input == p.output && held >= 0 && held <= p.work);
  const int64_t entries = p.input[0] * p.input[1] * p.input[2];
  std::vector<cplx> x(entries), y(entries), scratch(p.work + 1);
  stats.inputs += input >= 0;
  stats.outputs += output >= 0;
  stats.saved += held < p.work;
  for (size_t j = 0; j < part.arrays.size(); ++j) {
    const auto &array = part.arrays[j];
    const bool borrowed = int(j) == selected;
    const auto offset = borrowed ? 0 : array.offset;
    const auto capacity = borrowed ? entries : held;
    require(offset >= 0 && array.size() > 0 && offset + array.size() <= capacity);
    std::cout << "example : fits " << offset << " " << array.size() << " "
              << capacity << " := by decide\n";
  }

  // First/last boundary uses are determined independently from lowered passes.
  const int end = int(part.passes.size());
  int read = -1, write = end, first = end, last = -1;
  for (int i = 0; i < end; ++i) {
    const auto &pass = part.passes[i];
    Side sides[2]{};
    require(a.sides(pass, part, x.data(), y.data(), adds, scratch.data(), {}, sides));
    if (pass.load.array == Place::INPUT) read = i;
    if (pass.store.array == Place::OUTPUT) write = std::min(write, i);
    if (selected >= 0 && pass.store.array == selected) first = std::min(first, i);
    if (selected >= 0 && pass.load.array == selected) last = i;
    for (int k = 0; k < 2; ++k) {
      const auto &at = k ? pass.store : pass.load;
      if (at.array < 0)
        continue;
      const auto &array = part.arrays.at(at.array);
      const auto &box = array.box;
      const auto &lo = k ? pass.then : pass.first;
      const auto &n = k ? pass.out : pass.in;
      require(pass.count == 1 && at.image >= 0 && at.image < array.images);
      int64_t start = at.image;
      for (int d = 0; d < 3; ++d) {
        require(lo[d] >= 0 && n[d] > 0 && lo[d] + n[d] <= box[d]);
        start = start * box[d] + lo[d];
      }
      const cplx *base = at.array == input ? x.data() : at.array == output ? y.data()
                                                                       : scratch.data() + array.offset;
      require(sides[k].p == base + start);
      ++stats.sides;
    }
  }
  if (selected < 0) return;
  require(read >= 0 && write < end && first <= last);
  const int finish = input >= 0 ? read : last, start = input >= 0 ? first : write;
  const auto &pass = part.passes.at(finish);
  const bool inPlace = (pass.kind == Pass::LINE || pass.kind == Pass::ROUND || pass.kind == Pass::COPY) &&
                       pass.load.image == 0 && pass.store.image == 0 && pass.count == 1 &&
                       pass.first == pass.then && pass.in == pass.out && pass.in == p.input;
  std::cout << "example : ordered " << finish << " " << start << " " << inPlace << " := by decide\n";
}

void exercise(unsigned type, bool resize, int coils) {
  pass_fixture::eachPlan(type, resize, coils, [&](const Plan &p) {
    Any a;
    a.plan = p;
    require(a.plan.good && a.plan.parts.size() == 1);
    for (bool strip : {false, true}) {
      a.strip.n[0] = strip ? 1 : 0;
      a.strip.of[0] = p.input[0];
      for (bool spends : {false, true}) {
        a.spends = spends;
        for (bool adds : {false, true})
          check(a, adds);
      }
    }
  });
}
} // namespace

int main() {
  std::cout << std::boolalpha << "import MriVerification.PassBorrow\nopen MriVerification.PassBorrow\n";
  for (auto type : {COMPLEX, PAIRS})
    for (int coils : {1, 3})
      for (bool resize : {false, true})
        exercise(type, resize, coils);
  require(stats.inputs && stats.outputs && stats.saved);
  std::cerr << stats.choices << " guard decisions, " << stats.inputs << " input and "
            << stats.outputs << " output loans, " << stats.saved << " reductions, "
            << stats.sides << " working side pointers\n";
}
