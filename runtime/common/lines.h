// A generated kernel of a card (cuda/lines), as its callers start it: Python for one
// product (_runtime._line_kernel) and the solvers for each step of a loop.
//
// A form may be in several libraries: with cuFFTDx, with our own transform, inside
// cuFFT.  Each has a stream and requests of its own.  In which order they are tried,
// and what a kernel's answer means, is written here and nowhere else.

#ifndef MRLANG_COMMON_LINES_H
#define MRLANG_COMMON_LINES_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace mrlang_lines_call {

constexpr int MAX_ARGS = 160;

template <std::size_t> using Word = int64_t;

template <std::size_t... I>
int call(void *fn, const int64_t *a, bool answers, std::index_sequence<I...>) {
  if (answers)
    return reinterpret_cast<int (*)(Word<I>...)>(fn)(a[I]...);
  reinterpret_cast<void (*)(Word<I>...)>(fn)(a[I]...);
  return 0;
}

template <std::size_t N> int callN(void *fn, const int64_t *a, bool answers) {
  return call(fn, a, answers, std::make_index_sequence<N>{});
}

using Caller = int (*)(void *, const int64_t *, bool);

template <std::size_t... N> Caller pick(int count, std::index_sequence<N...>) {
  static const Caller table[] = {callN<N>...};
  return table[count];
}

/// What calls a kernel of `count` arguments, all pointers and 64-bit integers.
inline Caller caller(int count) { return pick(count, std::make_index_sequence<MAX_ARGS + 1>{}); }

/// What a generated kernel answers (cuda/lines/lines.cuh).  After 1, 2 and 4 nothing
/// but scratch was written.
enum Answer : int {
  DONE = 0,
  LENGTH = 1,  // a length, or a number of coefficients, it was not compiled for
  ROOM = 2,    // no memory for its scratch volumes
  REFUSED = 4, // the card did not take a launch
  HALFWAY = 5, // nor this one, with a part of the image written over: an error
};

/// Another kernel has to run.
constexpr bool passed_on(int answer) { return answer == LENGTH || answer == REFUSED; }

/// The kernel in one library, with that library's settings.  Mirrors _runtime._Way.
struct Way {
  void *fn;
  void (*stream)(void *);
  void (*ends)(void *);
  int (*tune)(int, int);
  // Null, or what the library has to say of its blocks (cuda/lines/support.cu).
  int (*news)(unsigned long long *, int *, double *);
};

/// Mirrors _runtime._Lines.
struct Lines {
  const Way *ways; // the one tried first in front
  int64_t count;
  void (*const *forget)(); // of every library there is, also of those not among `ways`
  int64_t libraries;
  void *plain;        // null, or the kernel that takes everything
  const Lines *other; // in its place: null, or another with a `plain` of its own
  // Null, or tells the library how the next product runs.
  void (*prepare)(int);
  int64_t prepared;
  int (*give_back)();                                             // idle memory, to the card
  void (*heard)(int, int, uint64_t, const int *, const double *); // way, then its news
  int64_t *ran;                                                   // by a line kernel; plain
};

/// Runs the kernel on `stream`, or what stands in for it.  `ends`: null, or what its
/// last store does besides (`Ends`, solvers.h).  Without `instead` nothing stands in,
/// and the answer to a product that is not taken is -1.  Positive: it failed.
inline int run(const Lines &l, const int64_t *args, int count, void *stream, void *ends = nullptr,
               bool instead = true) {
  const Caller go = caller(count);
  if (l.prepare)
    l.prepare(static_cast<int>(l.prepared));
  int answer = LENGTH;
  int64_t i = 0;
  for (; i < l.count; ++i) {
    const Way &w = l.ways[i];
    const auto start = [&] {
      w.stream(stream);
      if (ends)
        w.ends(ends);
      return go(w.fn, args, true);
    };
    answer = start();
    if (answer == ROOM && l.give_back) {
      l.give_back();
      answer = start();
    }
    if (!passed_on(answer))
      break;
  }
  // Every library was told what the next kernel waits for, and one ran.  The others
  // must not wait for it in a later kernel, when the event may be gone.
  for (int64_t k = 0; k < l.libraries; ++k)
    l.forget[k]();
  if (passed_on(answer) && !instead)
    return -1;
  if (passed_on(answer) && (l.other || l.plain)) {
    ++l.ran[1];
    if (l.other)
      return run(*l.other, args, count, stream, ends);
    go(l.plain, args, false);
    return DONE;
  }
  ++l.ran[0];
  if (answer == DONE && l.ways[i].news) {
    // Launches met for the first time on this card, and blocks found to suit them.
    unsigned long long launch;
    int what[8];
    double us[2];
    while (const int said = l.ways[i].news(&launch, what, us))
      l.heard(static_cast<int>(i), said, launch, what, us);
  }
  return answer;
}

/// What the kernel that would run can do beside filling an array nobody reads (`Able`,
/// lines.cuh), 0 where none takes the product.  Nothing runs.
inline int able(const Lines &l, const int64_t *args, int count) {
  const Caller go = caller(count);
  for (int64_t i = 0; i < l.count; ++i) {
    const Way &w = l.ways[i];
    if (w.tune(9, 0) < 0) // does not know the question, and would run
      return 0;
    w.tune(9, 1);
    const int said = go(w.fn, args, true);
    w.tune(9, 0);
    if (!passed_on(said))
      return said & 16 ? said & ~16 : 0;
  }
  return 0;
}

} // namespace mrlang_lines_call

#endif
