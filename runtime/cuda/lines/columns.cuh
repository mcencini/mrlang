/* The normal operator of an encoding that is alike along the readout, a few places
 * of it at a time: all coils of these before the next ones.  What
 * `mri-emit-lines` writes for maps, a transform along the two outer axes, weights,
 * and the way back (compiler/lib/Dialect/MRI/EmitLines.cpp, `emitColumns`).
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
	bool adds;
};

#if !defined(__CUDACC__) && defined(MRLANG_LINES_LIBRARY)

/* Bytes of a piece, which a thread holds three times. */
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

template <class Map>
void columned_piece(const Columned& f, const Map& map, size_t x0, size_t n, size_t T, cplx* room)
{
	const size_t rows = f.n[0] * f.n[1], nx = f.n[2];
	cplx *const in = room, *const tile = in + rows * T, *const out = tile + rows * T;
	const int64_t shape[3] = { (int64_t)f.n[0], (int64_t)f.n[1], (int64_t)T };
	const int64_t strides[3] = { (int64_t)(f.n[1] * T), (int64_t)T, 1 };

	/* What is beyond the last place stays zero. */
	memset((void*)room, 0, sizeof(cplx) * 3 * rows * T);

	for (size_t r = 0; r < rows; r++)
		memcpy((void*)(in + r * T), f.src + r * nx + x0, sizeof(cplx) * n);

	for (size_t coil = 0; coil < f.coils; coil++) {

		if (0 < coil)
			memset((void*)tile, 0, sizeof(cplx) * rows * T);

		for (size_t r = 0; r < rows; r++)
			onto(tile + r * T, in + r * T, map, coil, r * nx + x0, n);

		mrlang_cpu_fft_strided_f32(tile, 3, shape, strides, 1, 1, 1., 1);
		mrlang_cpu_fft_strided_f32(tile, 3, shape, strides, 2, 1, 1., 1);

		for (size_t r = 0; r < rows; r++)
			weighted(tile + r * T, f.weights + r / f.n[1] * f.apart[0] + r % f.n[1] * f.apart[1] + x0 * f.apart[2], f.apart[2], n);

		mrlang_cpu_fft_strided_f32(tile, 3, shape, strides, 2, 0, 1., 1);
		mrlang_cpu_fft_strided_f32(tile, 3, shape, strides, 1, 0, 1. / (double)rows, 1);

		for (size_t r = 0; r < rows; r++)
			back_from(out + r * T, tile + r * T, map, coil, r * nx + x0, n);
	}

	for (size_t r = 0; r < rows; r++) {

		cplx* const to = f.dst + r * nx + x0;

		if (!f.adds)
			memcpy((void*)to, out + r * T, sizeof(cplx) * n);
		else
			for (size_t x = 0; x < n; x++)
				put(to, x, cadd(at(to, x), at(out + r * T, x)));
	}
}

/* A piece is read before it is written, so the image may be written over. */
template <class Map>
int columned(const Columned& f, const Map& map)
{
	const size_t nx = f.n[2], T = columns_of(f, (size_t)mrlang_max_threads());

	over_threads((nx + T - 1) / T, [&](size_t begin, size_t end) {

		std::vector<cplx> room(3 * f.n[0] * f.n[1] * T);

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
