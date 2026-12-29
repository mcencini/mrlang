// Numbers that change places among registers.

#pragma once

#include "../common/lanes.h"

#include <algorithm>
#include <cstring>
#include <utility>

namespace {

using mrlang::LANES;
using mrlang::Wide;

/// Of two registers in a row the numbers that `Which` names.
template <class Which, int... I> Wide pick(Wide a, Wide b, std::integer_sequence<int, I...>) {
  return __builtin_shufflevector(a, b, Which::at(I)...);
}
template <class Which> Wide pick(Wide a, Wide b) {
  return pick<Which>(a, b, std::make_integer_sequence<int, LANES>{});
}
template <int ODD> struct Every { // second one: the real or the imaginary parts
  static constexpr int at(int i) { return 2 * i + ODD; }
};
/// One of each in turn, from there on; in every N numbers by themselves.
template <int FROM, int N = LANES> struct Zip {
  static constexpr int at(int i) { return i / N * N + FROM + i % N / 2 + (i % 2) * LANES; }
};

/// Half a register from each of two places.  By way of memory a register would wait for both
/// to be written.
template <int... I>
Wide joined(const void *a, const void *b, std::integer_sequence<int, I...>) {
  mrlang::Lanes<LANES / 2> x, y;
  std::memcpy(&x, a, sizeof x), std::memcpy(&y, b, sizeof y);
  return __builtin_shufflevector(x, y, I...);
}
inline Wide joined(const void *a, const void *b) {
  return joined(a, b, std::make_integer_sequence<int, LANES>{});
}

/// Its first or second half.
template <int... I>
void part(Wide a, int which, void *to, std::integer_sequence<int, I...>) {
  const mrlang::Lanes<LANES / 2> half = which ? __builtin_shufflevector(a, a, LANES / 2 + I...)
                                              : __builtin_shufflevector(a, a, I...);
  std::memcpy(to, &half, sizeof half);
}
inline void part(Wide a, int which, void *to) {
  part(a, which, to, std::make_integer_sequence<int, LANES / 2>{});
}

/// Rows become columns, in every N numbers of the registers.
template <int N> void turned(Wide (&a)[N]) {
  for (int n = 1; n < N; n *= 2) {
    Wide b[N];
    for (int i = 0; i < N / 2; ++i) {
      b[2 * i] = pick<Zip<0, N>>(a[i], a[i + N / 2]);
      b[2 * i + 1] = pick<Zip<N / 2, N>>(a[i], a[i + N / 2]);
    }
    std::copy(b, b + N, a);
  }
}

} // namespace
