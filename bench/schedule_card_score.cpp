// Host-only adapter for the development score replay. No kernel execution.
#include <string>

#include "common/machines.h"
#include "common/score.h"
#include "cuda/lines/fits.h"

using namespace mrlang;
namespace {
int64_t tile(int64_t length, int axis) {
  return axis == 2 ? mrlang_lines::row_tile_of(length) : mrlang_lines::tile_of(length);
}
bool length_ok(int64_t length, int axis) {
  mrlang_lines::Length l;
  return length < (1 << 15) && mrlang_lines::length_of(length, &l, 0) && tile(length, axis);
}
bool group_ok(int64_t length, int64_t count, int) {
  return count <= MRLANG_LINES_MOST &&
         mrlang_lines::shared_of(length, count) <= MRLANG_LINES_SHARED;
}
std::array<int64_t, 2> cut(const compose::Triple &n) {
  for (int d = 0; d < 3; ++d) {
    mrlang_lines::Length length;
    if (!mrlang_lines::length_of(n[d], &length) ||
        (d != 1 && !mrlang_lines::is_light(length)))
      return {};
  }
  auto c = planes::cut_of(n[0], n[1], n[2], planes::OPT_IN);
  return {c.W, c.S};
}
} // namespace

using Emit = void (*)(const char *, int, int64_t, int64_t, int64_t, int64_t, double, double);

extern "C" double generated_seconds() { return card::GENERATED; }

extern "C" const char *card_name() { return machines::CARDS.at(0).name; }

extern "C" void scores(const compose::Factor *f, int64_t n, int cpu_passes, Emit emit) {
  // For the transfer control, enable processor phase and row plans within the card limits.
  const compose::Limits limits{64, 4, length_ok, group_ok, cpu_passes ? nullptr : cut,
                               bool(cpu_passes), bool(cpu_passes), !cpu_passes};
  const auto machine = machines::scaled(machines::CARDS.at(0).raw, machines::CARD_REACHED);
  const score::Room room{machine.processors, 1024, tile};
  for (auto &candidate : compose::plans(f, n, limits)) {
    if (candidate.state != compose::Candidate::ELIGIBLE)
      continue;
    const auto &p = candidate.plan;
    auto items = std::clamp<int64_t>(planes::LAUNCH / std::max<int64_t>(1, p.work), 1, 1 << 15);
    if (cpu_passes)
      items = p.work ? 1 : p.parts.size();
    auto groups = compose::groups(p, items);
    int64_t launches = 0;
    for (const auto &g : groups)
      launches += p.parts[g.first].passes.size();
    auto costs = score::launches(p, groups, room);
    auto plane = score::in_planes(p, compose::planes(p), room);
    emit(candidate.name.c_str(), candidate.chosen, p.parts.size(), compose::detail::passes_of(p),
         launches, compose::moved(p), card::seconds(costs, machine),
         plane ? card::seconds(*plane, machine) : 0);
  }
}
