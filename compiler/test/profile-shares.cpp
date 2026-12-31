// Exercise both routes through the CPU static initializer with simulated
// participants, then call the runtime fork with a concurrent host team.
#include "cpu/threads.cpp"

#include <cassert>
#include <thread>
#include <utility>

namespace {
int team, reported;
thread_local int participant;
thread_local bool inTeam = false;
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

// Race the actual per-share cursors. Synchronized start and atomic visits
// keep the probe defined even if two workers claim the same group.
void parallel(Region fn, void *data, unsigned, unsigned) {
  std::atomic<int> ready{0};
  std::vector<std::thread> threads;
  for (int id = 0; id < team; ++id) {
    threads.emplace_back([&, id] {
      participant = id;
      inTeam = true;
      Turn previous{nullptr, {}, false};
      t_turn = &previous;
      ready.fetch_add(1);
      while (ready.load() != team)
        std::this_thread::yield();
      fn(data);
      assert(t_turn == &previous);
      t_turn = nullptr;
    });
  }
  for (auto &t : threads)
    t.join();
}

using Hits = std::vector<std::atomic<int>>;

void visit(int32_t *id, int32_t *, void *data) {
  auto &hits = *static_cast<Hits *>(data);
  assert(*id == participant && inTeam);
  assert(bool(t_turn) == (team == reported));
  uint64_t lower = 0, upper = hits.size() - 1;
  int64_t stride = 0;
  int32_t last = 0;
  mrlang_kmpc_for_static_init_8u(nullptr, 0, 34, &last, &lower, &upper, &stride, 1, 0);
  assert(upper < hits.size() && lower <= upper + 1);
  assert(stride == int64_t(hits.size()));
  for (uint64_t i = lower; i <= upper; ++i)
    hits[i].fetch_add(1, std::memory_order_relaxed);
}

void concurrent() {
  g_parallel = parallel;
  g_num_threads = [] { return inTeam ? team : 1; };
  g_max_threads = [] { return reported; };
  for (int n : {2, 4, 7}) {
    team = n;
    // Fewer workers than requested must fall back to contiguous ownership.
    for (int extra : {0, 1}) {
      reported = n + extra;
      for (int count : {1, n - 1, n, n + 1, 8 * n + 1, 4099}) {
        Hits hits(count);
        for (auto &v : hits)
          v.store(0);
        mrlang_kmpc_fork_call(nullptr, 1, reinterpret_cast<void *>(visit),
                              static_cast<void *>(&hits));
        for (auto &v : hits)
          assert(v.load() == 1);
      }
    }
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
  concurrent();
}
