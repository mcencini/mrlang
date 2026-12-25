// Arrays of complex numbers in half precision, for what a solver keeps from one
// iteration to the next but does no arithmetic in: they cost half the memory and
// half the traffic, and every pass that reads one computes in the precision of
// the others.
//
// The numbers are IEEE's, 5 bits of exponent and 11 of mantissa, in units of the
// array's own, so that its range is spent on the values that occur; what is
// below the smallest normal one is zero.  They are converted with integer
// operations, which compilers turn into vector code at every level: GCC 12 to 13
// make one scalar conversion an entry of _Float16.

#ifndef MRLANG_COMMON_HALVES_H
#define MRLANG_COMMON_HALVES_H

#include <cstdint>
#include <cstring>

#include "passes.h"

namespace mrlang_solvers {

struct Half {
  uint16_t x, y;
};

MRLANG_HD float widen(uint16_t h) {
  const uint32_t bits = (uint32_t(h) & 0x7fff) << 13;
  float f;
  memcpy(&f, &bits, 4);
  f *= 0x1p112f;
  uint32_t out;
  memcpy(&out, &f, 4);
  out |= (uint32_t(h) & 0x8000) << 16;
  memcpy(&f, &out, 4);
  return f;
}

/// The nearest half, the largest one for all that is larger still.
MRLANG_HD uint16_t narrow(float f) {
  uint32_t bits;
  memcpy(&bits, &f, 4);
  const uint32_t sign = (bits >> 16) & 0x8000;
  bits &= 0x7fffffff;
  const uint32_t least = 0x38800000, most = 0x477fe000; // 2^-14 and 65504
  bits = bits > most ? most : bits;
  // The exponent moves by 112; and the last of 13 bits that go rounds.
  const uint32_t small = (bits - (112u << 23) + 0x1000) >> 13;
  return uint16_t((bits < least ? 0 : small) | sign);
}

/// How a pass reads and writes an array: as it is, or in halves of a unit.
struct Whole {
  cx *p;
  MRLANG_HD cx operator[](int64_t i) const { return p[i]; }
  MRLANG_HD void put(int64_t i, cx a) const { p[i] = a; }
  MRLANG_HD Whole operator+(int64_t n) const { return {p + n}; }
};

struct Halved {
  Half *p;
  float unit, per; // per = 1 / unit
  MRLANG_HD cx operator[](int64_t i) const {
    const Half h = p[i];
    return {real(unit * widen(h.x)), real(unit * widen(h.y))};
  }
  MRLANG_HD void put(int64_t i, cx a) const {
    p[i] = {narrow(per * float(a.x)), narrow(per * float(a.y))};
  }
  MRLANG_HD Halved operator+(int64_t n) const { return {p + n, unit, per}; }
};

/// out = x
template <class W> struct Store {
  static constexpr int In = 0, Out = 0;
  const cx *x;
  W out;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const { out.put(i, x[i]); }
};

/// x = in
struct Load {
  static constexpr int In = 0, Out = 0;
  Halved in;
  cx *x;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const { x[i] = in[i]; }
};

/// The n entries of x in halves, in units of a quarter of their mean size: the
/// largest of 2^27 still fits if all others are zero.  Returns the unit.
template <class V> double halve(V &v, const cx *x, Half *out, int64_t n) {
  double size = 0;
  v.norm(const_cast<cx *>(x), S0, n);
  v.read(S0, 1, &size);
  const double unit = size > 0 ? std::sqrt(size / double(n)) / 4 : 1.0;
  v.run(Store<Halved>{x, {out, float(unit), float(1 / unit)}}, n, {}, {}, false);
  return unit;
}

} // namespace mrlang_solvers

#endif
