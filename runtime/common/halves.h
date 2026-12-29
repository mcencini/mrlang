// Arrays of complex numbers in half precision, for what a solver keeps from one
// iteration to the next but does no arithmetic in: they cost half the memory and
// half the traffic, and every pass that reads one computes in the precision of
// the others.
//
// The numbers are IEEE's, 5 bits of exponent and 11 of mantissa, in units of the
// array's own, so that its range is spent on the values that occur; what is
// below the smallest normal one is zero.  They are converted with integer
// operations, which compilers turn into vector code at every level: GCC 12 to 13
// make one scalar conversion an entry of _Float16.  An NVIDIA card has
// instructions for them, which keep numbers below the smallest normal one too.

#ifndef MRLANG_COMMON_HALVES_H
#define MRLANG_COMMON_HALVES_H

#include <cstdint>
#include <cstring>

#include "passes.h"

namespace mrlang_solvers {

struct alignas(4) Half {
  uint16_t x, y;
};

#if defined(__CUDA_ARCH__) && !defined(MRLANG_CARD_ON_HOST)
#define MRLANG_CARDS_HALVES
#endif

/// Both numbers in one access to memory, which a card's compiler does not make of two.
MRLANG_HD Half fetched(const Half *p) {
#ifdef MRLANG_CARDS_HALVES
  const uint32_t both = *reinterpret_cast<const uint32_t *>(p);
  return {uint16_t(both), uint16_t(both >> 16)};
#else
  return *p;
#endif
}
MRLANG_HD void stored(Half *p, Half h) {
#ifdef MRLANG_CARDS_HALVES
  *reinterpret_cast<uint32_t *>(p) = uint32_t(h.x) | uint32_t(h.y) << 16;
#else
  *p = h;
#endif
}

MRLANG_HD float widen(uint16_t h) {
#ifdef MRLANG_CARDS_HALVES
  float wide;
  asm("cvt.f32.f16 %0, %1;" : "=f"(wide) : "h"(h));
  return wide;
#endif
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
#ifdef MRLANG_CARDS_HALVES
  uint16_t h;
  asm("cvt.f16.f32.rn %0, %1;" : "=h"(h) : "f"(fminf(fmaxf(f, -65504.0f), 65504.0f)));
  return h;
#endif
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
  using Held = cx; // an entry as it lies in memory
  cx *p;
  MRLANG_HD cx operator[](int64_t i) const { return p[i]; }
  MRLANG_HD Held held(cx a) const { return a; }
  MRLANG_HD cx read(Held a) const { return a; }
  MRLANG_HD void keep(int64_t i, Held a) const { p[i] = a; }
  MRLANG_HD void put(int64_t i, cx a) const { p[i] = a; }
  MRLANG_HD Whole operator+(int64_t n) const { return {p + n}; }
};

struct Halved {
  using Held = Half;
  Half *p;
  float unit, per; // per = 1 / unit
  MRLANG_HD cx operator[](int64_t i) const {
    return read(fetched(p + i));
  }
  MRLANG_HD cx read(Held h) const {
    return {real(unit * widen(h.x)), real(unit * widen(h.y))};
  }
  MRLANG_HD Held held(cx a) const { return {narrow(per * float(a.x)), narrow(per * float(a.y))}; }
  MRLANG_HD void keep(int64_t i, Held a) const { stored(p + i, a); }
  MRLANG_HD void put(int64_t i, cx a) const { keep(i, held(a)); }
  MRLANG_HD Halved operator+(int64_t n) const { return {p + n, unit, per}; }
};

/// out = x
template <class W> struct Store {
  static constexpr int In = 0, Out = 0;
  const cx *x;
  W out;
  template <class S> MRLANG_HD void operator()(int64_t i, S *) const { out.put(i, x[i]); }
};

/// An array put away in halves, every RUN entries with a unit of their own, so
/// that the largest of them fits exactly: neither a pass over all of it before,
/// nor a number that the host has to read.  The units follow the entries.
struct Stored {
  static constexpr int64_t RUN = 256;
  static constexpr float MOST = 65504;
  Half *p;
  float *units;
  Stored(void *at, int64_t n)
      : p(static_cast<Half *>(at)), units(reinterpret_cast<float *>(p + n)) {}
  static MRLANG_HD int64_t runs(int64_t n) { return (n + RUN - 1) / RUN; }
};

/// One that is read where it lies, from entry `first` on.
struct Packed {
  const Half *p;
  const float *units;
  int64_t first;
  /// Of an array of `n` entries.
  Packed(void *at, int64_t n, int64_t first) : first(first) {
    const Stored all(at, n);
    p = all.p, units = all.units;
  }
  MRLANG_HD cx operator[](int64_t i) const {
    const Half h = fetched(p + first + i);
    const float unit = units[(first + i) / Stored::RUN];
    return {real(unit * widen(h.x)), real(unit * widen(h.y))};
  }
};

/// The size of a number as an integer in the same order: a maximum of integers is
/// vector code without leave to reorder those of floats.
MRLANG_HD int32_t size_of(float a) {
  int32_t x;
  memcpy(&x, &a, 4);
  return x & 0x7fffffff;
}
/// That of the larger part.
MRLANG_HD int32_t size_of(Complex<float> a) {
  const int32_t x = size_of(a.x), y = size_of(a.y);
  return x > y ? x : y;
}
MRLANG_HD float unit_of(int32_t size) {
  float f;
  memcpy(&f, &size, 4);
  return size > 0x00ffffff ? f / Stored::MOST : 1.0f; // tiny ones are zero
}

} // namespace mrlang_solvers

#endif
