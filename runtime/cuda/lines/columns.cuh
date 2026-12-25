/* The normal operator of an encoding that is alike along the readout, a few places
 * of it at a time: all coils of these before the next ones.  What
 * `mri-emit-lines` writes for maps, a transform along the two outer axes, weights,
 * and the way back (compiler/lib/Dialect/MRI/EmitLines.cpp, `emitColumns`).  With a
 * temporal basis the image is a volume a coefficient, and the weights are the upper
 * triangle of a matrix across them.
 *
 * No coil's image is an array anywhere: the image is read once and written once,
 * and the rest is in a core's cache.  `folded_piece` (fold.cuh) does this for
 * regular patterns; here the transforms are whole ones.
 */
#ifndef MRLANG_COLUMNS_CUH
#define MRLANG_COLUMNS_CUH

#include "fold.cuh"

namespace mrlang_lines {

struct Columned {

	size_t n[3], coils;
	const cplx* src;
	cplx* dst;
	const float* weights;	/* of the frequencies, as the transform leaves them */
	size_t apart[3];
	size_t rank;		/* coefficients, with a matrix across them; else 0 */
	const float* matrix;	/* its real entries, or */
	const cplx* turned;	/* its complex ones */
	size_t entry;		/* from an entry of the matrix to the next */
	size_t between[2];	/* from a coefficient to the next: of src, of dst */
	bool adds;
};

#if !defined(__CUDACC__) && defined(MRLANG_LINES_LIBRARY)

/* Bytes of a piece, which a thread holds three times, a coefficient. */
#ifndef MRLANG_COLUMNS_CACHE
#define MRLANG_COLUMNS_CACHE (1024 * 1024)
#endif

/* Places along the readout in a piece. */
inline size_t columns_of(const Columned& f, size_t threads)
{
	const size_t row = sizeof(cplx) * f.n[0] * f.n[1];
	size_t T = 32;

	while ((T > 8) && ((T * row > MRLANG_COLUMNS_CACHE) || (4 * threads * T > f.n[2])))
		T /= 2;

	return T;
}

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

/* What `columned_piece` works in, in entries. */
inline size_t columned_room(const Columned& f, size_t T)
{
	const size_t R = f.rank ? f.rank : 1;

	return 3 * R * f.n[0] * f.n[1] * T + f.rank * T;
}

template <class Map>
void columned_piece(const Columned& f, const Map& map, size_t x0, size_t n, size_t T, cplx* room)
{
	const size_t rows = f.n[0] * f.n[1], nx = f.n[2], R = f.rank ? f.rank : 1, one = rows * T;
	cplx *const in = room, *const tiles = in + R * one, *const out = tiles + R * one, *const sums = out + R * one;
	const int64_t shape[3] = { (int64_t)f.n[0], (int64_t)f.n[1], (int64_t)T };
	const int64_t strides[3] = { (int64_t)(f.n[1] * T), (int64_t)T, 1 };

	/* What is beyond the last place stays zero. */
	memset((void*)room, 0, sizeof(cplx) * 3 * R * one);

	for (size_t c = 0; c < R; c++)
		for (size_t r = 0; r < rows; r++)
			memcpy((void*)(in + c * one + r * T), f.src + c * f.between[0] + r * nx + x0, sizeof(cplx) * n);

	for (size_t coil = 0; coil < f.coils; coil++) {

		if (0 < coil)
			memset((void*)tiles, 0, sizeof(cplx) * R * one);

		for (size_t c = 0; c < R; c++) {

			cplx* const tile = tiles + c * one;

			for (size_t r = 0; r < rows; r++)
				onto(tile + r * T, in + c * one + r * T, map, coil, r * nx + x0, n);

			mrlang_cpu_fft_strided_f32(tile, 3, shape, strides, 1, 1, 1., 1);
			mrlang_cpu_fft_strided_f32(tile, 3, shape, strides, 2, 1, 1., 1);
		}

		for (size_t r = 0; r < rows; r++) {

			const size_t w = r / f.n[1] * f.apart[0] + r % f.n[1] * f.apart[1];

			if (nullptr != f.matrix)
				across(tiles + r * T, one, f.matrix + w, f.entry, R, T, n, sums);
			else if (nullptr != f.turned)
				across(tiles + r * T, one, f.turned + w, f.entry, R, T, n, sums);
			else
				weighted(tiles + r * T, f.weights + w + x0 * f.apart[2], f.apart[2], n);
		}

		for (size_t c = 0; c < R; c++) {

			cplx* const tile = tiles + c * one;

			mrlang_cpu_fft_strided_f32(tile, 3, shape, strides, 2, 0, 1., 1);
			mrlang_cpu_fft_strided_f32(tile, 3, shape, strides, 1, 0, 1. / (double)rows, 1);

			for (size_t r = 0; r < rows; r++)
				back_from(out + c * one + r * T, tile + r * T, map, coil, r * nx + x0, n);
		}
	}

	for (size_t c = 0; c < R; c++)
		for (size_t r = 0; r < rows; r++) {

			cplx* const to = f.dst + c * f.between[1] + r * nx + x0;
			const cplx* const from = out + c * one + r * T;

			if (!f.adds)
				memcpy((void*)to, from, sizeof(cplx) * n);
			else
				for (size_t x = 0; x < n; x++)
					put(to, x, cadd(at(to, x), at(from, x)));
		}
}

/* A piece is read before it is written, so the image may be written over. */
template <class Map>
int columned(const Columned& f, const Map& map)
{
	const size_t nx = f.n[2], T = columns_of(f, (size_t)mrlang_max_threads());

	over_threads((nx + T - 1) / T, [&](size_t begin, size_t end) {

		std::vector<cplx> room(columned_room(f, T));

		for (size_t at = begin; at < end; at++) {

			const size_t x0 = at * T;

			columned_piece(f, map, x0, (nx - x0 < T) ? nx - x0 : T, T, room.data());
		}
	});

	return 0;
}

#else

/* A processor's kernel only: a card has the whole transforms. */
template <class Map>
int columned(const Columned&, const Map&) { return 1; }

#endif

} // namespace mrlang_lines

#endif
