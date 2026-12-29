// Host adapter for check_schedule_reductions.py. Only the production header
// decides which groups to emit. No planner logic is copied into the adapter.
#include "runtime/common/compose.h"
#include <iostream>

namespace {
using namespace mrlang::compose;
constexpr int fixture_planes = 32;
constexpr int bytes = 8 * 8 * 8;
alignas(8) char before[fixture_planes * bytes]{}, after[fixture_planes * bytes]{};

void emit(const std::vector<Group> &groups) {
  for (const auto &g : groups)
    std::cout << ' ' << g.first << ' ' << g.items << ' ' << g.times;
}
} // namespace

int main() {
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);
  int axis, cap, count;
  while (std::cin >> axis >> cap >> count) {
    if (axis < 0 || axis > 1 || cap <= 0 || count <= 0 || count > fixture_planes)
      return 2;
    Plan p;
    p.good = true;
    p.axes = 3 - axis;
    p.input = p.output = axis ? Triple{1, 8, 8} : Triple{8, 1, 8};
    p.inputs = p.outputs = fixture_planes;
    for (int j = 0; j < count; ++j) {
      int x, u, v, y, adds;
      if (!(std::cin >> x >> u >> v >> y >> adds) ||
          std::min({x, u, v, y}) < 0 || std::max({x, u, v, y}) >= fixture_planes ||
          (adds != 0 && adds != 1))
        return 2;
      Pass a;
      a.kind = Pass::LINE;
      a.axis = axis;
      a.length = 8;
      a.in = a.out = p.input;
      a.load.image = x;
      a.store.array = Place::OUTPUT;
      a.store.image = y;
      a.store.adds = adds != 0;
      Weight w;
      w.s = axis ? Triple{0, 8, 1} : Triple{8, 0, 1};
      w.data = before + u * bytes;
      a.load.weights.push_back(w);
      w.data = after + v * bytes;
      a.store.weights.push_back(w);
      p.parts.emplace_back();
      p.parts.back().passes.push_back(a);
    }
    const auto base = groups(p, cap);
    emit(base);
    std::cout << " |";
    emit(beside(p, base, cap));
    std::cout << '\n';
  }
  return std::cin.eof() ? 0 : 2;
}
