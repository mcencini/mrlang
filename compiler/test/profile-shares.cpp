// Exercise both routes through the actual CPU static initializer on one
// OS thread. Each simulated participant keeps its own cursor across turns.
#include "cpu/threads.cpp"

#include <cassert>
#include <utility>

namespace {
int team, participant;
using Range = std::pair<uint64_t, uint64_t>;

Range request(uint64_t count, Turn *turn) {
  int32_t last = 0;
  uint64_t lower = 0, upper = count - 1;
  int64_t stride = 0;
  t_turn = turn;
  mrlang_kmpc_for_static_init_8u(nullptr, 0, 34, &last, &lower, &upper, &stride, 1, 0);
  t_turn = nullptr;
  assert(stride == int64_t(count));
  assert(upper + 1 >= lower && upper < count);
  assert(bool(last) == (upper >= lower && upper + 1 == count));
  if (turn)
    assert(turn->more == (upper >= lower));
  return {lower, upper + 1};
}

void check(uint64_t count) {
  uint64_t n = team, small = count / n, extra = count % n;
  std::vector<Range> expected;
  for (participant = 0; participant < team; ++participant) {
    uint64_t k = participant;
    uint64_t from = k * small + std::min(k, extra), size = small + (k < extra);
    auto [begin, end] = request(count, nullptr);
    assert(begin == from && end == from + size);
    uint64_t step = (size + 7) / 8;
    for (uint64_t ticket = 0; ticket * step < size; ++ticket)
      expected.emplace_back(from + ticket * step, from + std::min((ticket + 1) * step, size));
  }
  for (bool steal : {false, true}) {
    Shares shares(team);
    std::vector<Turn> cursors(team, Turn{&shares, {}, true});
    std::vector<Range> seen;
    bool again = true;
    while (again) {
      again = false;
      for (participant = team - 1; participant >= 0; --participant) {
        auto &turn = cursors[participant];
        while (turn.more) {
          auto interval = request(count, &turn);
          if (!turn.more)
            break;
          seen.push_back(interval);
          assert(seen.size() <= expected.size());
          again = true;
          if (!steal)
            break;
        }
      }
    }
    std::sort(seen.begin(), seen.end());
    assert(seen == expected);
  }
}
} // namespace

int main() {
  g_num_threads = [] { return team; };
  g_thread_num = [] { return participant; };
  for (team = 1; team <= 16; ++team) {
    for (uint64_t count = 1; count <= 257; ++count)
      check(count);
    check(uint64_t(1) << 60);
  }
}
