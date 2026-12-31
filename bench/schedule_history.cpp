// Host-only observation of the general pass planner on Python's factor records.
#include "common/compose.h"

using namespace mrlang::compose;

extern "C" int inspect_plan(const void *words, int64_t n, int64_t *out, int64_t size,
                            char *name, int64_t capacity) {
  // Trusted in-process Factor records only. Some contain live tensor addresses.
  if (!words || !out || !name || n < 1 || size != 15 || capacity < 1)
    return 3;
  std::fill_n(out, size, 0);
  try {
    std::vector<Factor> factors(n);
    std::memcpy(factors.data(), words, n * sizeof(Factor));
    Limits limits;
    limits.tables = true;
    const auto p = detail::planned(factors.data(), n, limits, 3);
    if (!p.good)
      return 1;
    out[0] = p.parts.size();
    out[1] = planes(p).size();
    for (const auto &part : p.parts) {
      for (const auto &pass : part.passes) {
        ++out[2];
        for (const auto &w : pass.middle) {
          out[3] += w.number == SQUARES;
          out[4] += w.number == REALS;
        }
        out[5] += pass.kind == Pass::ROUND;
        out[6] += pass.load.table.many != 0;
      }
    }
    out[7] = moved(p);
    for (const auto &group : groups(p, 1024))
      out[8] = std::max(out[8], group.items);
    // A reference can be constructible without being enumerated. Compare
    // the actual pass layouts, not just their printed names or counts.
    const std::string id = name_of(p);
    if (id.size() >= size_t(capacity))
      return 4;
    std::memcpy(name, id.c_str(), id.size() + 1);
    for (int tables : {0, 1}) {
      limits.tables = tables != 0;
      auto *result = out + 9 + 3 * tables;
      for (const auto &candidate : plans(factors.data(), n, limits)) {
        if (!detail::same(p, candidate.plan))
          continue;
        if (candidate.state == Candidate::ELIGIBLE)
          ++result[0];
        else if (candidate.state == Candidate::NOT_COMPILED)
          ++result[1];
      }
      const auto restored = plan(factors.data(), n, limits, id);
      result[2] = restored.good && detail::same(p, restored);
    }
    return 0;
  } catch (...) {
    return 2;
  }
}
