/* A packed Hermitian matrix across the coefficients of a temporal basis at one frequency,
 * for the kernels that have all coefficients of their places at hand (columns.cuh,
 * series.cuh). */
#pragma once

#include "fold.cuh"

#include <type_traits>

namespace mrlang_lines MRLANG_LOCAL {

#if !defined(__CUDACC__) && defined(MRLANG_LINES_LIBRARY)

inline void added(cplx* __restrict sum, const cplx* __restrict v, float w, size_t n)
{
	MRLANG_APART
	for (size_t x = 0; x < n; x++)
		put(sum, x, cadd(at(sum, x), cscale(at(v, x), w)));
}

inline void added(cplx* __restrict sum, const cplx* __restrict v, cplx w, size_t n)
{
	MRLANG_APART
	for (size_t x = 0; x < n; x++)
		put(sum, x, cadd(at(sum, x), cmul(at(v, x), w)));
}

inline float other_half(float w) { return w; }

inline cplx other_half(cplx w)
{
	w.y = -w.y;
	return w;
}

/* The matrix of one frequency on the coefficients of T places, `apart` from each other;
 * `sums` holds T places a coefficient. */
template <class W>
void across(cplx* line, size_t apart, const W* w, size_t entry, size_t R, size_t T, size_t n, cplx* sums)
{
	memset((void*)sums, 0, sizeof(cplx) * R * T);

	for (size_t j = 0; j < R; j++)
		for (size_t i = 0; i < R; i++) {

			const W by = (i <= j) ? w[(i + j * (j + 1) / 2) * entry] : other_half(w[(j + i * (i + 1) / 2) * entry]);

			added(sums + i * T, line + j * apart, by, n);
		}

	for (size_t i = 0; i < R; i++)
		memcpy((void*)(line + i * apart), sums + i * T, sizeof(cplx) * n);
}

#else

/* The entries of the matrix at one frequency on its R coefficients. */
template <unsigned R, class W>
MRLANG_DEVICE void across(cplx* v, const W* w, size_t entry, float scale)
{
	cplx o[R];

	MRLANG_UNROLL
	for (unsigned c = 0; c < R; c++)
		o[c] = czero();

	MRLANG_UNROLL
	for (unsigned hi = 0; hi < R; hi++)
		MRLANG_UNROLL
		for (unsigned lo = 0; lo <= hi; lo++) {

			const W m = w[(lo + hi * (hi + 1) / 2) * entry];

			if constexpr (std::is_same<W, cplx>::value) {

				o[lo] = cadd(o[lo], cmul(v[hi], m));

				if (lo != hi)
					o[hi] = cadd(o[hi], cmulc(v[lo], m));
			} else {

				o[lo] = cadd(o[lo], cscale(v[hi], m));

				if (lo != hi)
					o[hi] = cadd(o[hi], cscale(v[lo], m));
			}
		}

	MRLANG_UNROLL
	for (unsigned c = 0; c < R; c++)
		v[c] = cscale(o[c], scale);
}

/* `run` with the number of coefficients known to the compiler. */
template <class Run>
bool by_rank(size_t rank, const Run& run)
{
	switch (rank) {
	case 1: return run(std::integral_constant<unsigned, 1>());
	case 2: return run(std::integral_constant<unsigned, 2>());
	case 3: return run(std::integral_constant<unsigned, 3>());
	case 4: return run(std::integral_constant<unsigned, 4>());
	case 5: return run(std::integral_constant<unsigned, 5>());
	case 6: return run(std::integral_constant<unsigned, 6>());
	case 7: return run(std::integral_constant<unsigned, 7>());
	case 8: return run(std::integral_constant<unsigned, 8>());
	default: return false;
	}
}

#endif

} // namespace mrlang_lines
