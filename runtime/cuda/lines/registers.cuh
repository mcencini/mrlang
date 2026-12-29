/* A processor's registers: numbers side by side, and complex ones taken apart, put together
 * and turned. */
#ifndef MRLANG_REGISTERS_CUH
#define MRLANG_REGISTERS_CUH

#include "lines.cuh"

#include <cstring>
#include <utility>

#if !defined(__CUDACC__) && defined(MRLANG_LINES_LIBRARY)

namespace mrlang_lines MRLANG_LOCAL {

/* W numbers in registers.  Sums over a run-time number of arrays: with a loop over the
 * lanes instead GCC checks at run time whether they overlap, and takes them one by
 * one, which was four times slower. */
template <size_t W>
struct Lanes {

	typedef float all __attribute__((vector_size(4 * W)));

	__attribute__((always_inline)) static all of(const float* p)
	{
		all v;

		memcpy(&v, p, sizeof(v));
		return v;
	}

	__attribute__((always_inline)) static void to(float* p, all v) { memcpy(p, &v, sizeof(v)); }
};

#if defined(__has_builtin)
#if __has_builtin(__builtin_shufflevector)
#define MRLANG_SHUFFLES
#endif
#endif

#if defined(MRLANG_SHUFFLES) && defined(__AVX512F__)

typedef Lanes<16> Register;

inline Register::all evens(Register::all a, Register::all b)
{
	return __builtin_shufflevector(a, b, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
}

inline Register::all odds(Register::all a, Register::all b)
{
	return __builtin_shufflevector(a, b, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
}

inline Register::all first_pairs(Register::all a, Register::all b)
{
	return __builtin_shufflevector(a, b, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
}

inline Register::all last_pairs(Register::all a, Register::all b)
{
	return __builtin_shufflevector(a, b, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
}

#elif defined(MRLANG_SHUFFLES)

typedef Lanes<8> Register;

inline Register::all evens(Register::all a, Register::all b) { return __builtin_shufflevector(a, b, 0, 2, 4, 6, 8, 10, 12, 14); }
inline Register::all odds(Register::all a, Register::all b) { return __builtin_shufflevector(a, b, 1, 3, 5, 7, 9, 11, 13, 15); }
inline Register::all first_pairs(Register::all a, Register::all b) { return __builtin_shufflevector(a, b, 0, 8, 1, 9, 2, 10, 3, 11); }
inline Register::all last_pairs(Register::all a, Register::all b) { return __builtin_shufflevector(a, b, 4, 12, 5, 13, 6, 14, 7, 15); }

#endif

#ifdef MRLANG_SHUFFLES
/* What a sum of products with complex numbers takes, in registers of values as they lie: the
 * real part of an entry twice, its imaginary part twice, and a value with its parts swapped. */
struct Turned {

	static constexpr size_t W = sizeof(Register::all) / sizeof(float);

	template <size_t... I>
	static Register::all real(Register::all e, std::index_sequence<I...>) { return __builtin_shufflevector(e, e, (int)(I / 2 * 2)...); }
	template <size_t... I>
	static Register::all imag(Register::all e, std::index_sequence<I...>) { return __builtin_shufflevector(e, e, (int)(I / 2 * 2 + 1)...); }
	template <size_t... I>
	static Register::all swap(Register::all e, std::index_sequence<I...>) { return __builtin_shufflevector(e, e, (int)(I ^ 1)...); }
	template <size_t... I>
	static Register::all signs(std::index_sequence<I...>) { return Register::all{ ((0 == I % 2) ? -1.f : 1.f)... }; }
};
#endif

} // namespace mrlang_lines

#endif
#endif
