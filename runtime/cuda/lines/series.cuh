/* The normal operator of flat images, one behind the other, whose patterns are alike
 * along the readout: the frames of a cine, or slices with maps of their own.  The
 * transform along the readout and the one back undo each other there, so what is left is
 * maps, a transform along the lines, weights, and the way back.  What `mri-emit-lines`
 * writes for that (compiler/lib/Dialect/MRI/EmitLines.cpp, `emitSeries`).
 *
 * One pass over the image: a block has a few places of the readout of one image, and all
 * coils of them in turn.  Their sum is in its registers, so no coil's image is an array
 * anywhere, and nothing is held.  Blocks of the same places are launched side by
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

/* The most threads of a block, and the most places each has: what a thread keeps of them, map,
 * image and sum, is in its registers. */
#define MRLANG_SERIES_THREADS 256
#define MRLANG_SERIES_HELD 16

/* T places of the readout of one image side by side, all coils in turn: the image is read once,
 * and the maps once a coil.  A40, 8 coils, ms, against the sum in shared memory, with image
 * and maps read again where they are used and strips half as wide: 20 frames that share their
 * maps 256^2 0.37 to 0.26, 512^2 1.58 to 1.20; slices with maps of their own 256 x 256^2 8.0
 * to 3.0, 96 x 384^2 13.8 to 3.6.
 * `Full`: every thread has N places.  Asking at each place instead was 1.4 to 1.7 times as
 * slow, with the same registers and the same loads, but 190 more branches between them. */
template <unsigned N, bool Full, class L, class Map>
MRLANG_DEVICE void series_block(const Series& f, const Map& map, L l, const cplx* table, unsigned T, cplx* smem,
		size_t image, size_t bx, unsigned tid, unsigned nthreads)
{
	const unsigned P = l.P;
	const Row Q = row_across(T);
	const Roots turns{ smem };
	const size_t nx = f.n[2], x0 = bx * T, at = image * P * nx + x0, maps = image * f.between + x0;
	cplx* const tile = staged(smem, table, l, tid, nthreads);
	const float* const row = f.weights + image * f.apart[0];
	const float scale = 1.f / (float)P;
	cplx in[N], own[N], sum[N];

	MRLANG_UNROLL
	for (unsigned i = 0; i < N; i++) {

		const unsigned k = tid + i * nthreads;

		if constexpr (!Full)
			if (k >= P * T)
				break;

		unsigned c, j;
		split(k, T, &c, &j);
		in[i] = (x0 + c < nx) ? f.src[at + j * nx + c] : czero();
		sum[i] = czero();
	}

	for (size_t coil = 0; coil < f.coils; coil++) {

		/* A thread's own places, there and back: no meeting between two coils. */
		MRLANG_UNROLL
		for (unsigned i = 0; i < N; i++) {

			const unsigned k = tid + i * nthreads;

			if constexpr (!Full)
				if (k >= P * T)
					break;

			unsigned c, j;
			split(k, T, &c, &j);
			own[i] = (x0 + c < nx) ? map(coil, maps + j * nx + c) : czero();
			tile[(size_t)j * Q + c] = cmul(own[i], in[i]);
		}

		MRLANG_SYNC();
		forward(tile, Q, T, l, turns, P, tid, nthreads);

		MRLANG_UNROLL
		for (unsigned i = 0; i < N; i++) {

			const unsigned k = tid + i * nthreads;

			if constexpr (!Full)
				if (k >= P * T)
					break;

			unsigned c, e;
			split(k, T, &c, &e);
			tile[(size_t)e * Q + c] = cscale(tile[(size_t)e * Q + c], scale * row[order(l, e) * f.apart[1]]);
		}

		MRLANG_SYNC();
		inverse(tile, Q, T, l, turns, P, tid, nthreads);

		MRLANG_UNROLL
		for (unsigned i = 0; i < N; i++) {

			const unsigned k = tid + i * nthreads;

			if constexpr (!Full)
				if (k >= P * T)
					break;

			unsigned c, j;
			split(k, T, &c, &j);
			sum[i] = cadd(sum[i], cmulc(tile[(size_t)j * Q + c], own[i]));
		}
	}

	MRLANG_UNROLL
	for (unsigned i = 0; i < N; i++) {

		const unsigned k = tid + i * nthreads;

		if constexpr (!Full)
			if (k >= P * T)
				break;

		unsigned c, j;
		split(k, T, &c, &j);

		if (x0 + c >= nx)
			continue;

		cplx* const to = f.dst + at + j * nx + c;

		*to = f.adds ? cadd(*to, sum[i]) : sum[i];
	}
}

/* Places each thread of a block has, of as many threads as there may be; 0 where the block's
 * do not come out even. */
inline unsigned series_each(unsigned P, unsigned T)
{
	for (unsigned N : { 6, 8, 10, 12, MRLANG_SERIES_HELD })
		if ((0 == P * T % N) && (P * T / N <= MRLANG_SERIES_THREADS))
			return N;

	return 0;
}

/* Places of the readout a block has: as many as its threads hold and its shared memory
 * does; 0 where not one fits. */
inline unsigned series_places(unsigned P)
{
	unsigned T = 16;

	while ((T > 0) && ((0 == series_each(P, T)) || (shared_of(P, T) > MRLANG_LINES_SHARED)))
		T /= 2;

	return T;
}

#ifdef __CUDACC__

template <unsigned N, class L, class Map>
__global__ void series_kernel(Series f, Map map, L l, const cplx* table, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	series_block<N, true>(f, map, l, table, T, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

/* A kernel each: a unit may be compiled in parts (MRLANG_SERIES below). */
template <unsigned N, class L, class Map>
bool launch_series(const Series& f, const Map& map, L l, unsigned T)
{
	const dim3 grid((unsigned)f.n[0], (unsigned)((f.n[2] + T - 1) / T));

	series_kernel<N, L, Map><<<grid, l.P * T / N, shared_of(l.P, T), stream()>>>(f, map, l, twiddles(l.P), T);
	return cudaSuccess == cudaGetLastError();
}

template <unsigned N, class Map>
bool series_held(const Series& f, const Map& map, Length length, unsigned T)
{
	return by_length(length, [&](auto l) { return launch_series<N, decltype(l), Map>(f, map, l, T); });
}

template <class Map>
bool series_pass(const Series& f, const Map& map, Length l, unsigned T)
{
	switch (series_each(l.P, T)) {
	case 6: return series_held<6>(f, map, l, T);
	case 8: return series_held<8>(f, map, l, T);
	case 10: return series_held<10>(f, map, l, T);
	case 12: return series_held<12>(f, map, l, T);
	case MRLANG_SERIES_HELD: return series_held<MRLANG_SERIES_HELD>(f, map, l, T);
	default: return false;
	}
}

#else

#ifndef MRLANG_FOLD_BLOCK
#define MRLANG_FOLD_BLOCK(places, run) run(0u, 1u)
#endif

/* A block may be one thread here, which has all places. */
template <class Map>
bool series_pass(const Series& f, const Map& map, Length l, unsigned T)
{
	std::vector<cplx> smem(shared_of(l.P, T) / sizeof(cplx));

	for (size_t bx = 0; bx < (f.n[2] + T - 1) / T; bx++)
		for (size_t image = 0; image < f.n[0]; image++) {

			const auto run = [&](unsigned tid, unsigned nthreads) {

				series_block<MRLANG_SERIES_THREADS * MRLANG_SERIES_HELD, false>(f, map, l, twiddles(l.P), T, smem.data(), image, bx, tid, nthreads);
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

	const unsigned T = series_places(l.P);

	if ((0 == T) || (nullptr == twiddles(l.P)) || (f.n[0] > 65535))
		return 1;

	return series_pass(f, map, l, T) ? 0 : 4;
}

#endif

} // namespace mrlang_lines

/* The parts of a unit with such a kernel (MRLANG_FIRST, lines.cuh), before the first use:
 * part 0 says that its launches are elsewhere, parts 1 to 15 hold one each. */
#ifdef __CUDACC__
#define MRLANG_SERIES_ONE(N, L, MAP) template bool mrlang_lines::launch_series<N, L, mrlang_lines::MAP>(const mrlang_lines::Series&, const mrlang_lines::MAP&, L, unsigned);
#define MRLANG_SERIES_ALL(N, MAP) \
	extern MRLANG_SERIES_ONE(N, mrlang_lines::Light, MAP) extern MRLANG_SERIES_ONE(N, mrlang_lines::Wide, MAP) \
	extern MRLANG_SERIES_ONE(N, mrlang_lines::Heavy, MAP)

#ifndef MRLANG_PART
#define MRLANG_SERIES(MAP)
#elif 0 == MRLANG_PART
#define MRLANG_SERIES(MAP) \
	MRLANG_SERIES_ALL(6, MAP) MRLANG_SERIES_ALL(8, MAP) MRLANG_SERIES_ALL(10, MAP) MRLANG_SERIES_ALL(12, MAP) \
	MRLANG_SERIES_ALL(MRLANG_SERIES_HELD, MAP)
#else

namespace mrlang_lines MRLANG_LOCAL {

constexpr unsigned SERIES_EACH[] = { 6, 8, 10, 12, MRLANG_SERIES_HELD };
constexpr unsigned SERIES_N = SERIES_EACH[(MRLANG_PART - 1) / 3];
using SeriesL = std::conditional_t<(1 == MRLANG_PART % 3), Light, std::conditional_t<(2 == MRLANG_PART % 3), Wide, Heavy>>;

} // namespace mrlang_lines

#define MRLANG_SERIES(MAP) MRLANG_SERIES_ONE(mrlang_lines::SERIES_N, mrlang_lines::SeriesL, MAP)
#endif
#else
#define MRLANG_SERIES(MAP)
#endif

#endif
