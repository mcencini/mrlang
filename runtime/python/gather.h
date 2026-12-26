// Lines of frames in host memory, one behind the other: what mr.series reads before a
// card takes it, and the images it writes (src/mrlang/_files.py).

#ifndef MRLANG_PYTHON_GATHER_H
#define MRLANG_PYTHON_GATHER_H

#include <cstring>

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace {

/// `bytes` from `from` to `to`, past the caches: nothing on the processor reads them
/// next, and a store through the cache would first read what it overwrites.
inline void past_the_cache(char *to, const char *from, std::size_t bytes) {
#if defined(__SSE2__)
  const std::size_t head = std::min(bytes, std::size_t(-reinterpret_cast<uintptr_t>(to) & 15));
  std::memcpy(to, from, head);
  std::size_t i = head;
  for (; i + 64 <= bytes; i += 64)
    for (int k = 0; k < 64; k += 16)
      _mm_stream_si128(reinterpret_cast<__m128i *>(to + i + k),
                       _mm_loadu_si128(reinterpret_cast<const __m128i *>(from + i + k)));
  std::memcpy(to + i, from + i, bytes - i);
#else
  std::memcpy(to, from, bytes);
#endif
}

/// gather(sources, rows, count, bytes, to, threads, past): of each source the `count`
/// rows of `bytes` that `rows` names, or the first ones if it is None, behind one another
/// at `to`.  The threads are named, as a team of all cores takes longer to come together
/// than such a copy.
PyObject *gather(std::vector<Address> sources, Address rows, int64_t count, int64_t bytes,
                 Address to, int threads, bool past) {
  if (PyErr_Occurred())
    return nullptr;
  const auto *row = static_cast<const int64_t *>(rows.at);
  const int64_t all = int64_t(sources.size()) * count;
  Py_BEGIN_ALLOW_THREADS;
#pragma omp parallel num_threads(threads) if (threads > 1)
  {
#pragma omp for schedule(static)
    for (int64_t i = 0; i < all; ++i) {
      const int64_t k = i % count;
      const char *from = static_cast<const char *>(sources[std::size_t(i / count)].at);
      from += (row ? row[k] : k) * bytes;
      char *there = static_cast<char *>(to.at) + i * bytes;
      if (past)
        past_the_cache(there, from, std::size_t(bytes));
      else
        std::memcpy(there, from, std::size_t(bytes));
    }
#if defined(__SSE2__)
    _mm_sfence();
#endif
  }
  Py_END_ALLOW_THREADS;
  return none();
}

} // namespace

#endif
