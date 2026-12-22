// Numbers too small for a normal float count as zero while a Flush lives, on
// the thread that made it.  States and cotangents decay without end, and a CPU
// takes a hundred cycles for each operation on what is left of them.

#ifndef MRLANG_COMMON_FLUSH_H
#define MRLANG_COMMON_FLUSH_H

#include <cstdint>

#if defined(__SSE__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

namespace mrlang {

class Flush {
#if defined(__SSE__) || defined(_M_X64)
  unsigned int before = _mm_getcsr();

public:
  Flush() { _mm_setcsr(before | 0x8040); } // results and operands
  ~Flush() { _mm_setcsr(before); }
#elif defined(__aarch64__)
  uint64_t before;

public:
  Flush() {
    asm volatile("mrs %0, fpcr" : "=r"(before));
    asm volatile("msr fpcr, %0" : : "r"(before | uint64_t(1) << 24));
  }
  ~Flush() { asm volatile("msr fpcr, %0" : : "r"(before)); }
#else
public:
  Flush() {}
#endif
  Flush(const Flush &) = delete;
  Flush &operator=(const Flush &) = delete;
};

} // namespace mrlang

#endif
