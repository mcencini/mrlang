// The caches of the processor this runs on, asked of the system once.
//
// Used where a choice depends on them and was seen to: a tile of lines may have
// any size from 64 KiB to 1.5 MiB (Xeon with 2 MiB a core, 128^3 and 256^2, within
// the noise), so those stay fixed.

#ifndef MRLANG_COMMON_CACHES_H
#define MRLANG_COMMON_CACHES_H

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOGDI // of drawing: PLANES is a number there, and a name here
#define NOGDI
#endif
#include <windows.h>
#undef near // of 16-bit days, and names here
#undef far
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace mrlang {

/// The last cache before the memory, or the last up to level `most`, and how many
/// threads share it; zero bytes where the system does not say.
struct LastCache {
  int64_t bytes = 0, sharers = 1;
};

#if defined(_WIN32)
inline LastCache read_last_cache(int most = 8) {
  DWORD size = 0;
  GetLogicalProcessorInformation(nullptr, &size);
  std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> all(size / sizeof(all[0]));
  LastCache out;
  if (all.empty() || !GetLogicalProcessorInformation(all.data(), &size))
    return out;
  int level = 0;
  for (const auto &one : all)
    if (one.Relationship == RelationCache && one.Cache.Type != CacheInstruction &&
        one.Cache.Level > level && one.Cache.Level <= most) {
      level = one.Cache.Level;
      out.bytes = one.Cache.Size;
      out.sharers = 0;
      for (ULONG_PTR mask = one.ProcessorMask; mask; mask &= mask - 1)
        ++out.sharers;
    }
  return out;
}
#elif defined(__APPLE__)
/// Apple's cores share their second cache, by kind of core: that of the fast ones.
inline LastCache read_last_cache(int = 8) {
  auto ask = [](const char *name) {
    int64_t value = 0;
    std::size_t size = sizeof value;
    return sysctlbyname(name, &value, &size, nullptr, 0) == 0 ? value : 0;
  };
  LastCache out;
  out.bytes = ask("hw.perflevel0.l2cachesize");
  out.sharers = std::max<int64_t>(ask("hw.perflevel0.cpusperl2"), 1);
  return out;
}
#else
/// From /sys, which ARM has as well; glibc's sysconf knows x86 alone.
inline LastCache read_last_cache(int most = 8) {
  LastCache out;
  for (int k = 0, highest = 0; k < 8; ++k) {
    const std::string at = "/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(k) + "/";
    auto read = [&](const char *name) {
      char line[256] = "";
      if (std::FILE *f = std::fopen((at + name).c_str(), "r")) {
        if (!std::fgets(line, sizeof line, f))
          line[0] = 0;
        std::fclose(f);
      }
      return std::string(line);
    };
    int level = 0;
    long long size = 0;
    char unit = 0;
    if (std::sscanf(read("level").c_str(), "%d", &level) != 1 || level <= highest || level > most ||
        read("type").rfind("Instruction", 0) == 0 ||
        std::sscanf(read("size").c_str(), "%lld%c", &size, &unit) < 1)
      continue;
    highest = level;
    out.bytes = size << (unit == 'M' ? 20 : unit == 'K' ? 10 : 0);
    // As in "0-23,48-71".
    out.sharers = 0;
    const std::string list = read("shared_cpu_list");
    for (std::size_t from = 0; from < list.size();) {
      const std::size_t end = std::min(list.find(',', from), list.size());
      int first = 0, last = 0;
      const int found = std::sscanf(list.substr(from, end - from).c_str(), "%d-%d", &first, &last);
      out.sharers += found == 2 ? last - first + 1 : found == 1;
      from = end + 1;
    }
    out.sharers = std::max<int64_t>(out.sharers, 1);
  }
  return out;
}
#endif

inline const LastCache &last_cache() {
  static const LastCache known = read_last_cache();
  return known;
}

/// What a core has of the second cache, in bytes: all of one that it shares with
/// nobody but its own second thread.  2 MiB where the system does not say.
/// MRLANG_CORE_CACHE, in KiB, is taken for it: what is cut to fit a core's cache can so
/// be tried with other cuts.
inline int64_t core_cache(const LastCache &second) {
  if (second.bytes <= 0)
    return int64_t(2) << 20;
  return second.sharers <= 2 ? second.bytes : second.bytes / second.sharers;
}
inline int64_t core_cache() {
  static const int64_t known = [] {
    const char *asked = std::getenv("MRLANG_CORE_CACHE");
    const long long kib = asked ? std::atoll(asked) : 0;
    return kib > 0 ? int64_t(kib) << 10 : core_cache(read_last_cache(2));
  }();
  return known;
}

/// The largest volume between the passes over a flat image that each of `threads`
/// keeps for itself (lines.cuh, `side_by_side`), in bytes: what a core's own cache
/// holds.  With several coefficients (`many`), whose lines are read together where
/// they are mixed, its share of the last cache.
///
/// 4 cores, 266 MiB of last cache, 8 coils, ms, with the threads inside one volume
/// against a volume for each: 4 coefficients, 256^2 (4 MiB each) 13.4 and 5.8, 512^2
/// (16 MiB) 84 and 39, 1024^2 (64 MiB) 542 and 336, 1536^2 (144 MiB, more than there
/// is) 1157 and 1194; 1 coefficient, 768^2 (9 MiB) 20 and 22, 1536^2 132 and 154.
inline int64_t own_volume(int64_t threads, int64_t many, const LastCache &last) {
  constexpr int64_t LEAST = 5 * 512 * 1024;
  if (many < 2)
    return LEAST;
  return std::max(LEAST, last.bytes / std::max<int64_t>(std::min(threads, last.sharers), 1));
}
inline int64_t own_volume(int64_t threads, int64_t many) {
  return own_volume(threads, many, last_cache());
}

} // namespace mrlang

#endif
