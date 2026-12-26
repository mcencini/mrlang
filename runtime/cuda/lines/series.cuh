/* The normal operator of flat images, one behind the other, whose patterns are alike
 * along the readout: the frames of a cine, or slices with maps of their own.  The
 * transform along the readout and the one back undo each other there, so what is left is
 * maps, a transform along the lines, weights, and the way back.  What `mri-emit-lines`
 * writes for that (compiler/lib/Dialect/MRI/EmitLines.cpp, `emitSeries`).
 *
 * One pass over the image: a block has a few places of the readout of one image, and all
 * coils of them in turn.  Their sum is in shared memory, so no coil's image is an
 * array anywhere, and nothing is held.  Blocks of the same places are launched side by
 * side, one for each image: maps that all images share are read from memory once and
 * come from the card's cache for the others.  `columned_block` (columns.cuh) does the
 * same middle for one coil of a volume.
 */
#ifndef MRLANG_SERIES_CUH
#define MRLANG_SERIES_CUH

#include "fold.cuh"

namespace mrlang_lines MRLANG_LOCAL {

struct Series {

	size_t n[3], coils;	/* images, lines, places of the readout */
	const cplx* src;
	cplx* dst;
	const float* weights;	/* of the frequencies, as the transform leaves them */
	size_t apart[2];	/* from an image's weights to the next one's, from line to line */
	size_t between;		/* from an image's maps to the next one's: 0 where they share them */
	bool adds;
};

#if !defined(__CUDACC__) && defined(MRLANG_LINES_LIBRARY)

/* Bytes of a piece, which a thread holds three times. */
#ifndef MRLANG_SERIES_CACHE
#define MRLANG_SERIES_CACHE (128 * 1024)
#endif

template <class Map>
void series_piece(const Series& f, const Map& map, size_t image, size_t x0, size_t n, size_t T, cplx* room)
{
	const size_t P = f.n[1], nx = f.n[2], one = P * T, at = image * P * nx + x0, maps = image * f.between + x0;
	cplx *const tile = room, *const in = tile + one, *const out = in + one;
	const int64_t shape[2] = { (int64_t)P, (int64_t)T }, strides[2] = { (int64_t)T, 1 };

	/* What is beyond the last place stays zero. */
	memset((void*)room, 0, sizeof(cplx) * 3 * one);

	for (size_t j = 0; j < P; j++)
		memcpy((void*)(in + j * T), f.src + at + j * nx, sizeof(cplx) * n);

	for (size_t coil = 0; coil < f.coils; coil++) {

		if (0 < coil)
			memset((void*)tile, 0, sizeof(cplx) * one);

		for (size_t j = 0; j < P; j++)
			onto(tile + j * T, in + j * T, map, coil, maps + j * nx, n);

		mrlang_cpu_fft_strided_f32(tile, 2, shape, strides, 1, 1, 1., 1);

		for (size_t j = 0; j < P; j++)
			weighted(tile + j * T, f.weights + image * f.apart[0] + j * f.apart[1], 0, n);

		mrlang_cpu_fft_strided_f32(tile, 2, shape, strides, 1, 0, 1. / (double)P, 1);

		for (size_t j = 0; j < P; j++)
			back_from(out + j * T, tile + j * T, map, coil, maps + j * nx, n);
	}

	for (size_t j = 0; j < P; j++) {

		cplx* const to = f.dst + at + j * nx;

		if (!f.adds)
			memcpy((void*)to, out + j * T, sizeof(cplx) * n);
		else
			for (size_t x = 0; x < n; x++)
				put(to, x, cadd(mrlang_lines::at(to, x), mrlang_lines::at(out + j * T, x)));
	}
}

/* A piece is read before it is written, so the image may be written over. */
template <class Map>
int series(const Series& f, const Map& map)
{
	const size_t nx = f.n[2];
	size_t T = 64;

	while ((T > 8) && (T * f.n[1] * sizeof(cplx) > MRLANG_SERIES_CACHE))
		T /= 2;

	/* The same places of all images one after another: their maps are still in the cache. */
	over_threads((nx + T - 1) / T * f.n[0], [&](size_t begin, size_t end) {

		std::vector<cplx> room(3 * f.n[1] * T);

		for (size_t i = begin; i < end; i++) {

			const size_t x0 = i / f.n[0] * T;

			series_piece(f, map, i % f.n[0], x0, (nx - x0 < T) ? nx - x0 : T, T, room.data());
		}
	});

	return 0;
}

#else

/* Arrays of a tile's size beside the tile: the sum over the coils, then the image, which
 * is else read again for every coil. */
inline size_t series_shared(unsigned P, unsigned T, unsigned arrays)
{
	return shared_of(P, T) + arrays * sizeof(cplx) * P * T;
}

template <class L, class Map>
MRLANG_DEVICE void series_block(const Series& f, const Map& map, L l, const cplx* table, unsigned T, bool keep, cplx* smem,
		size_t beside, size_t image, size_t bx, unsigned tid, unsigned nthreads)
{
	const unsigned P = l.P;
	const Row Q = row_across(T);
	const Roots turns{ smem };
	const size_t nx = f.n[2], x0 = bx * T, at = image * P * nx + x0, maps = image * f.between + x0;
	cplx* const tile = staged(smem, table, l, tid, nthreads);
	cplx* const sums = smem + beside;	/* behind the tile */
	cplx* const kept = keep ? sums + P * T : nullptr;
	const float* const row = f.weights + image * f.apart[0];
	const float scale = 1.f / (float)P;

	for (unsigned k = tid; k < P * T; k += nthreads) {

		unsigned c, j;
		split(k, T, &c, &j);
		sums[k] = czero();

		if (nullptr != kept)
			kept[k] = (x0 + c < nx) ? f.src[at + j * nx + c] : czero();
	}

	for (size_t coil = 0; coil < f.coils; coil++) {

		/* A thread's own places, there and back: no meeting between two coils. */
		for (unsigned k = tid; k < P * T; k += nthreads) {

			unsigned c, j;
			split(k, T, &c, &j);

			tile[(size_t)j * Q + c] = (x0 + c < nx)
				? cmul(map(coil, maps + j * nx + c), (nullptr != kept) ? kept[k] : f.src[at + j * nx + c]) : czero();
		}

		MRLANG_SYNC();
		forward(tile, Q, T, l, turns, P, tid, nthreads);

		for (unsigned k = tid; k < P * T; k += nthreads) {

			unsigned c, e;
			split(k, T, &c, &e);
			tile[(size_t)e * Q + c] = cscale(tile[(size_t)e * Q + c], scale * row[order(l, e) * f.apart[1]]);
		}

		MRLANG_SYNC();
		inverse(tile, Q, T, l, turns, P, tid, nthreads);

		for (unsigned k = tid; k < P * T; k += nthreads) {

			unsigned c, j;
			split(k, T, &c, &j);

			if (x0 + c < nx)
				sums[k] = cadd(sums[k], cmulc(tile[(size_t)j * Q + c], map(coil, maps + j * nx + c)));
		}
	}

	for (unsigned k = tid; k < P * T; k += nthreads) {

		unsigned c, j;
		split(k, T, &c, &j);

		if (x0 + c >= nx)
			continue;

		cplx* const to = f.dst + at + j * nx + c;

		*to = f.adds ? cadd(*to, sums[k]) : sums[k];
	}
}

/* Places of the readout a block has: whole runs of the cache, of 32 bytes, as far as its
 * shared memory goes with so many arrays; 0 where not one fits. */
inline unsigned series_places(unsigned P, unsigned arrays)
{
	unsigned T = 16;

	while ((T > 0) && (series_shared(P, T, arrays) > MRLANG_LINES_SHARED))
		T /= 2;

	return T;
}

#ifdef __CUDACC__

template <class L, class Map>
__global__ void series_kernel(Series f, Map map, L l, const cplx* table, unsigned T, bool keep, size_t beside)
{
	extern __shared__ __align__(16) unsigned char smem[];
	series_block(f, map, l, table, T, keep, reinterpret_cast<cplx*>(smem), beside, blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

template <class Map>
bool series_pass(const Series& f, const Map& map, Length length, unsigned T, unsigned arrays)
{
	return by_length(length, [&](auto l) {

		using L = decltype(l);
		static const Room room = room_of(series_kernel<L, Map>);
		unsigned threads = std::min((0 != tune().threads) ? tune().threads : 256u, room.most);
#ifdef MRLANG_SERIES_TRIAL
		if (const char* s = getenv("SERIES_T"))
			T = atoi(s);
		if (const char* s = getenv("SERIES_ARRAYS"))
			arrays = atoi(s);
		if (const char* s = getenv("SERIES_THREADS"))
			threads = atoi(s);
#endif
		const dim3 grid((unsigned)f.n[0], (unsigned)((f.n[2] + T - 1) / T));

		series_kernel<L, Map><<<grid, threads, series_shared(l.P, T, arrays), stream()>>>(f, map, l, twiddles(l.P), T, 1 < arrays, shared_of(l.P, T) / sizeof(cplx));
		return cudaSuccess == cudaGetLastError();
	});
}

#else

#ifndef MRLANG_FOLD_BLOCK
#define MRLANG_FOLD_BLOCK(places, run) run(0u, 1u)
#endif

template <class Map>
bool series_pass(const Series& f, const Map& map, Length l, unsigned T, unsigned arrays)
{
	std::vector<cplx> smem(series_shared(l.P, T, arrays) / sizeof(cplx));

	for (size_t bx = 0; bx < (f.n[2] + T - 1) / T; bx++)
		for (size_t image = 0; image < f.n[0]; image++) {

			const auto run = [&](unsigned tid, unsigned nthreads) {

				series_block(f, map, l, twiddles(l.P), T, 1 < arrays, smem.data(), shared_of(l.P, T) / sizeof(cplx), image, bx, tid, nthreads);
			};

			MRLANG_FOLD_BLOCK(l.P * T, run);
		}

	return true;
}

#endif

/* 1: lines whose transform is not one of these, or are too long for a block; nothing is
 * written then.  A block reads its places before it writes them, and no others, so the
 * image may be written over. */
template <class Map>
int series(const Series& f, const Map& map)
{
	Length l;

	if (!length_of((unsigned)f.n[1], &l))
		return 1;

	const unsigned arrays = 2, T = series_places(l.P, arrays);

	if ((0 == T) || (nullptr == twiddles(l.P)) || (f.n[0] > 65535))
		return 1;

	return series_pass(f, map, l, T, arrays) ? 0 : 4;
}

#endif

} // namespace mrlang_lines

#endif
