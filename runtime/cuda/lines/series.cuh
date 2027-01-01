/* The normal operator of flat images, one behind the other, whose patterns are alike
 * along the readout: the frames of a cine, or slices with maps of their own.  The
 * transform along the readout and the one back undo each other there, so what is left is
 * maps, a transform along the lines, weights, and the way back.  What `mri-emit-lines`
 * writes for that (compiler/lib/Dialect/MRI/EmitLines.cpp, `emitSeries`).
 *
 * One pass over the image: a block has a few places of the readout of one image, and all
 * coils of them in turn.  Their sum is in its registers, so no coil's image is an array
 * anywhere, and nothing is held.  Maps that all images share come from the card's cache
 * for most of them.  `columned_block` (columns.cuh) does the same middle for one coil of a
 * volume.
 *
 * With a temporal basis an image is its coefficients, `between_ranks` apart.  They share
 * maps, and a packed matrix across them, one for each line, stands where the weights do:
 * a block has the same places of all of them.
 *
 * Slices excited together are coefficients too, each with maps of its own (`sets`): what
 * tells them apart is a phase on every line, so the matrix across them is not diagonal.
 * With a basis beside them every slice has as many coefficients, which share its map.
 */
#ifndef MRLANG_SERIES_CUH
#define MRLANG_SERIES_CUH

#include "across.cuh"

namespace mrlang_lines MRLANG_LOCAL {

struct Series {

	size_t n[3], coils;	/* images, lines, places of the readout */
	const cplx* src;
	cplx* dst;
	const float* weights;	/* of the frequencies, as the transform leaves them */
	size_t apart[2];	/* from an image's weights to the next one's, from line to line */
	size_t next;		/* from an image to the next one, in and out */
	size_t between;		/* from an image's maps to the next one's: 0 where they share them */
	bool adds;
	size_t rank;		/* coefficients with a matrix across them; 1 without */
	const cplx* turned;	/* its entries where they are complex; else they are `weights` */
	size_t entry;		/* from an entry of the matrix to the next */
	size_t between_ranks[2];	/* from a coefficient to the next, in and out */
	size_t sets;		/* maps, each of `rank / sets` coefficients behind each other */
	size_t between_sets;	/* from the maps of one set to the next one's */
	Descent down;		/* a solver's step in the last store, or none */
	Last last;		/* or its sum */
};

/* What the lines of an image are weighted with: `W` is the type of a matrix's entries, void
 * without one. */
template <class W>
MRLANG_BOTH auto series_row(const Series& f, size_t image)
{
	if constexpr (std::is_same<W, cplx>::value)
		return f.turned + image * f.apart[0];
	else
		return f.weights + image * f.apart[0];
}

/* `run` with the number of coefficients and of sets of maps as constants; false where the
 * sets do not have as many each, or there are too many. */
template <class Run>
bool by_sets(const Series& f, const Run& run)
{
	return by_rank(f.rank, [&](auto count) {

		constexpr unsigned R = decltype(count)::value;

		return by_rank(f.sets, [&](auto sets) {

			constexpr unsigned S = decltype(sets)::value;

			if constexpr ((1 < S) && (0 == R % S))
				return run(std::integral_constant<unsigned, R>(), sets);
			else
				return false;
		});
	});
}

#if !defined(__CUDACC__) && defined(MRLANG_LINES_LIBRARY)

/* Bytes of a piece, which a thread holds three times. */
#ifndef MRLANG_SERIES_CACHE
#define MRLANG_SERIES_CACHE (128 * 1024)
#endif

template <class W, class Map>
void series_piece(const Series& f, const Map& map, size_t image, size_t x0, size_t n, size_t T, cplx* room)
{
	const size_t P = f.n[1], nx = f.n[2], R = f.rank, one = P * T, at = image * f.next + x0, maps = image * f.between + x0;
	cplx *const tiles = room, *const in = tiles + R * one, *const out = in + R * one, *const sums = out + R * one;
	const int64_t shape[2] = { (int64_t)P, (int64_t)T }, strides[2] = { (int64_t)T, 1 };
	const auto row = series_row<W>(f, image);
	const auto of = [&](size_t c) { return maps + c * f.sets / R * f.between_sets; };

	/* What is beyond the last place stays zero. */
	memset((void*)room, 0, sizeof(cplx) * 3 * R * one);

	for (size_t c = 0; c < R; c++)
		for (size_t j = 0; j < P; j++)
			memcpy((void*)(in + c * one + j * T), f.src + c * f.between_ranks[0] + at + j * nx, sizeof(cplx) * n);

	for (size_t coil = 0; coil < f.coils; coil++) {

		if (0 < coil)
			memset((void*)tiles, 0, sizeof(cplx) * R * one);

		for (size_t c = 0; c < R; c++) {

			for (size_t j = 0; j < P; j++)
				onto(tiles + c * one + j * T, in + c * one + j * T, map, coil, of(c) + j * nx, n);

			mrlang_cpu_fft_strided_f32(tiles + c * one, 2, shape, strides, 1, 1, 1., 1);
		}

		for (size_t j = 0; j < P; j++) {

			if constexpr (std::is_void<W>::value)
				weighted(tiles + j * T, row + j * f.apart[1], 0, n);
			else
				across(tiles + j * T, one, row + j * f.apart[1], f.entry, R, T, n, sums);
		}

		for (size_t c = 0; c < R; c++) {

			mrlang_cpu_fft_strided_f32(tiles + c * one, 2, shape, strides, 1, 0, 1. / (double)P, 1);

			for (size_t j = 0; j < P; j++)
				back_from(out + c * one + j * T, tiles + c * one + j * T, map, coil, of(c) + j * nx, n);
		}
	}

	for (size_t c = 0; c < R; c++)
		for (size_t j = 0; j < P; j++) {

			cplx* const to = f.dst + c * f.between_ranks[1] + at + j * nx;
			const cplx* const from = out + c * one + j * T;

			if (!f.adds)
				memcpy((void*)to, from, sizeof(cplx) * n);
			else
				for (size_t x = 0; x < n; x++)
					put(to, x, cadd(mrlang_lines::at(to, x), mrlang_lines::at(from, x)));
		}
}

/* A piece is read before it is written, so the image may be written over. */
template <class W, bool Sets = false, class Map>
int series(const Series& f, const Map& map)
{
	const size_t nx = f.n[2];
	size_t T = 64;

	while ((T > 8) && (T * f.rank * f.n[1] * sizeof(cplx) > MRLANG_SERIES_CACHE))
		T /= 2;

	/* The same places of all images one after another: their maps are still in the cache. */
	over_threads((nx + T - 1) / T * f.n[0], [&](size_t begin, size_t end) {

		std::vector<cplx> room((3 * f.n[1] + 1) * f.rank * T);

		for (size_t i = begin; i < end; i++) {

			const size_t x0 = i / f.n[0] * T;

			series_piece<W>(f, map, i % f.n[0], x0, (nx - x0 < T) ? nx - x0 : T, T, room.data());
		}
	});

	return 0;
}

#else

/* T places of the readout of one image side by side, all coils in turn: the image is read once,
 * and the maps once a coil, for all coefficients.  A40, 8 coils, ms, against the sum in shared
 * memory, with image and maps read again where they are used and strips half as wide: 20 frames
 * that share their maps 256^2 0.37 to 0.26, 512^2 1.58 to 1.20; slices with maps of their own
 * 256 x 256^2 8.0 to 3.0, 96 x 384^2 13.8 to 3.6.
 * `Ends`: with a solver's step or sum in the last store, for which a thread runs out of
 * registers: a kernel of its own, so that the product alone stays as it was.
 * A thread has N places of each of R coefficients, whose tiles lie side by side.  `Full`:
 * every thread has as many.  Asking at each place instead was 1.4 to 1.7 times as slow, with
 * the same registers and the same loads, but 190 more branches between them.  `S`: the sets
 * of maps. */
template <unsigned R, unsigned S, unsigned N, bool Full, bool Ends, class W, class L, class Map>
MRLANG_DEVICE void series_block(const Series& f, const Map& map, L l, const cplx* table, unsigned T, unsigned pitch, cplx* smem,
		size_t image, size_t bx, unsigned tid, unsigned nthreads)
{
	const unsigned P = l.P;
	const Row Q = (1 == R) ? row_across(T) : Row(pitch);
	const Roots turns{ smem };
	const size_t nx = f.n[2], x0 = bx * T, at = image * f.next + x0, maps = image * f.between + x0;
	cplx* const tile = staged(smem, table, l, tid, nthreads);
	const auto row = series_row<W>(f, image);
	const float scale = 1.f / (float)P;
	cplx in[N][R], own[N][S], sum[N][R];

	/* Thread `tid`'s places: `c` along the readout, `j` along the lines. */
	const auto each = [&](const auto& run) {

		MRLANG_UNROLL
		for (unsigned i = 0; i < N; i++) {

			const unsigned k = tid + i * nthreads;

			if constexpr (!Full)
				if (k >= P * T)
					break;

			unsigned c, j;
			split(k, T, &c, &j);
			run(i, c, j);
		}
	};

	each([&](unsigned i, unsigned c, unsigned j) {

		MRLANG_UNROLL
		for (unsigned r = 0; r < R; r++) {

			in[i][r] = (x0 + c < nx) ? f.src[r * f.between_ranks[0] + at + j * nx + c] : czero();
			sum[i][r] = czero();
		}
	});

	for (size_t coil = 0; coil < f.coils; coil++) {

		/* A thread's own places, there and back: no meeting between two coils. */
		each([&](unsigned i, unsigned c, unsigned j) {

			MRLANG_UNROLL
			for (unsigned s = 0; s < S; s++)
				own[i][s] = (x0 + c < nx) ? map(coil, maps + s * f.between_sets + j * nx + c) : czero();

			MRLANG_UNROLL
			for (unsigned r = 0; r < R; r++)
				tile[(size_t)j * Q + r * T + c] = cmul(own[i][r / (R / S)], in[i][r]);
		});

		MRLANG_SYNC();
		forward(tile, Q, R * T, l, turns, P, tid, nthreads);

		each([&](unsigned, unsigned c, unsigned e) {

			cplx* const line = tile + (size_t)e * Q + c;
			const auto by = row + order(l, e) * f.apart[1];

			if constexpr (std::is_void<W>::value) {

				*line = cscale(*line, scale * *by);

			} else {

				cplx v[R];

				MRLANG_UNROLL
				for (unsigned r = 0; r < R; r++)
					v[r] = line[r * T];

				across<R>(v, by, f.entry, scale);

				MRLANG_UNROLL
				for (unsigned r = 0; r < R; r++)
					line[r * T] = v[r];
			}
		});

		MRLANG_SYNC();
		inverse(tile, Q, R * T, l, turns, P, tid, nthreads);

		each([&](unsigned i, unsigned c, unsigned j) {

			MRLANG_UNROLL
			for (unsigned r = 0; r < R; r++)
				sum[i][r] = cadd(sum[i][r], cmulc(tile[(size_t)j * Q + r * T + c], own[i][r / (R / S)]));
		});
	}

	double total = 0.;

	/* A thread's entries: `g` of the images, `to` of the answers.  It reads for all of them
	 * before it writes one: a compiler keeps the order of a write and a read through another
	 * pointer, so one entry after another would wait for the memory once for each. */
	const auto entries = [&](const auto& run) {

		each([&](unsigned i, unsigned c, unsigned j) {

			if (x0 + c >= nx)
				return;

			MRLANG_UNROLL
			for (unsigned r = 0; r < R; r++)
				run(i, r, r * f.between_ranks[0] + at + j * nx + c, r * f.between_ranks[1] + at + j * nx + c);
		});
	};

	if (Ends && (nullptr != f.down.b)) {

		const Descent& down = f.down;

		entries([&](unsigned i, unsigned r, size_t g, size_t) {

			sum[i][r] = down.sum(g, in[i][r], sum[i][r]);
		});

		if (mrlang_point::NONE != down.then.kind)
			entries([&](unsigned i, unsigned r, size_t, size_t) { sum[i][r] = down.then(sum[i][r]); });

		entries([&](unsigned i, unsigned r, size_t g, size_t) { down.z[g] = sum[i][r]; });
		return;
	}

	if (Ends && (nullptr != f.last.p)) {

		/* All of a thread's places at once.  A load beside the sum in double precision made it
		 * wait for the memory once a place: 32 frames of 256^2, A40, 0.77 ms in conjugate
		 * gradients and 0.45 with a gradient step, which reads as much.  p is the image, but
		 * places kept over the transforms would cost every other step their registers. */
		entries([&](unsigned i, unsigned r, size_t g, size_t) { in[i][r] = f.last.p[g]; });

		entries([&](unsigned i, unsigned r, size_t, size_t) { sum[i][r] = cadd(sum[i][r], cscale(in[i][r], f.last.lam)); });

		/* The places along the readout and along a line are known: no divisions for them. */
		const unsigned plane = (unsigned)nx * P, begin = (unsigned)(f.last.p - f.last.whole + image * f.next);
		const bool planes = (0 == begin % plane) && (0 == (unsigned)f.between_ranks[0] % plane);

		f.last.each_axis([&](auto axis) {

			constexpr unsigned K = decltype(axis)::value;
			cplx ahead[N][R], behind[N][R];
			const unsigned k = K;
			const bool along = planes && (1 == f.last.stride[k]) && (nx == f.last.size[k]);
			const bool across = planes && (nx == f.last.stride[k]) && (P == f.last.size[k]);

			entries([&](unsigned i, unsigned r, size_t g, size_t) {

				unsigned c, j;
				split(tid + i * nthreads, T, &c, &j);

				const unsigned place = along ? (unsigned)x0 + c : across ? j : f.last.template place<K>(g);

				f.last.template beside<K>(g, place, &ahead[i][r], &behind[i][r]);
			});
			entries([&](unsigned i, unsigned r, size_t, size_t) {

				sum[i][r] = f.last.template bent<K>(in[i][r], ahead[i][r], behind[i][r], sum[i][r]);
			});
		});
		entries([&](unsigned i, unsigned r, size_t, size_t) {

			total += (double)(in[i][r].x * sum[i][r].x + in[i][r].y * sum[i][r].y);
		});
	}

	if (f.adds)
		entries([&](unsigned i, unsigned r, size_t, size_t to) { sum[i][r] = cadd(f.dst[to], sum[i][r]); });

	entries([&](unsigned i, unsigned r, size_t, size_t to) { f.dst[to] = sum[i][r]; });

	if (Ends)
		f.last.total(total, reinterpret_cast<double*>(smem), image * ((nx + T - 1) / T) + bx, tid, nthreads);
}

#ifdef __CUDACC__

template <unsigned R, unsigned S, unsigned N, bool Ends, class W, class L, class Map>
__global__ void series_kernel(Series f, Map map, L l, const cplx* table, unsigned T, unsigned pitch)
{
	extern __shared__ __align__(16) unsigned char smem[];
	series_block<R, S, N, true, Ends, W>(f, map, l, table, T, pitch, reinterpret_cast<cplx*>(smem), blockIdx.y, blockIdx.x, threadIdx.x, blockDim.x);
}

/* A kernel each: a unit may be compiled in parts (MRLANG_SERIES below), whose first says
 * nothing of what the others launch. */
template <unsigned R, unsigned S, unsigned N, bool Ends, class W, class L, class Map>
bool launch_series(const Series& f, const Map& map, L l, const Strip& s)
#if defined(MRLANG_PART) && (0 == MRLANG_PART)
	;
#else
{
	/* Strips next to each other run at the same time, and share what the memory hands
	 * out at once: strips of 2 places, 32 slices of 256^2 with 4 coefficients and 8
	 * coils, A40: 2.84 ms with the images side by side, 1.48 so. */
	const dim3 grid((unsigned)((f.n[2] + s.T - 1) / s.T), (unsigned)f.n[0]);

	series_kernel<R, S, N, Ends, W, L, Map><<<grid, l.P * s.T / N, s.shared, stream()>>>(f, map, l, twiddles(l.P), s.T, s.pitch);
	return cudaSuccess == cudaGetLastError();
}
#endif

template <unsigned R, unsigned S, unsigned N, bool Ends, class W, class Map>
bool series_held(const Series& f, const Map& map, Length length, const Strip& s)
{
	return by_length(length, [&](auto l) { return launch_series<R, S, N, Ends, W, decltype(l), Map>(f, map, l, s); });
}

template <bool Ends, class W, class Map>
bool series_pass(const Series& f, const Map& map, Length l, const Strip& s)
{
	if constexpr (!std::is_void<W>::value)
		return by_rank(f.rank, [&](auto count) {

			constexpr unsigned R = decltype(count)::value;

			if constexpr (1 == R)
				return false;
			else
				return series_held<R, 1, series_each_of(R), Ends, W>(f, map, l, s);
		});
	else
		switch (s.each) {
		case 6: return series_held<1, 1, 6, Ends, W>(f, map, l, s);
		case 8: return series_held<1, 1, 8, Ends, W>(f, map, l, s);
		case 10: return series_held<1, 1, 10, Ends, W>(f, map, l, s);
		case 12: return series_held<1, 1, 12, Ends, W>(f, map, l, s);
		case MRLANG_SERIES_HELD: return series_held<1, 1, MRLANG_SERIES_HELD, Ends, W>(f, map, l, s);
		default: return false;
		}
}

/* The same for several sets of maps. */
template <class W, class Map>
bool series_sets(const Series& f, const Map& map, Length l, const Strip& s)
{
	return by_sets(f, [&](auto count, auto sets) {

		constexpr unsigned R = decltype(count)::value;
		return series_held<R, decltype(sets)::value, series_each_of(R), false, W>(f, map, l, s);
	});
}

#else

/* A block may be one thread here, which has all places. */
template <unsigned R, unsigned S, bool Ends, class W, class Map>
bool series_on_host(const Series& f, const Map& map, Length l, const Strip& s)
{
	std::vector<cplx> smem(s.shared / sizeof(cplx));

	for (size_t bx = 0; bx < (f.n[2] + s.T - 1) / s.T; bx++)
		for (size_t image = 0; image < f.n[0]; image++) {

			const auto run = [&](unsigned tid, unsigned nthreads) {

				series_block<R, S, MRLANG_SERIES_THREADS * MRLANG_SERIES_HELD, false, Ends, W>(
						f, map, l, twiddles(l.P), s.T, s.pitch, smem.data(), image, bx, tid, nthreads);
			};

			MRLANG_FOLD_BLOCK(l.P * s.T, run);
		}

	return true;
}

template <bool Ends, class W, class Map>
bool series_pass(const Series& f, const Map& map, Length l, const Strip& s)
{
	return by_rank(f.rank, [&](auto count) { return series_on_host<decltype(count)::value, 1, Ends, W>(f, map, l, s); });
}

template <class W, class Map>
bool series_sets(const Series& f, const Map& map, Length l, const Strip& s)
{
	return by_sets(f, [&](auto count, auto sets) {

		return series_on_host<decltype(count)::value, decltype(sets)::value, false, W>(f, map, l, s);
	});
}

#endif

/* 1: lines whose transform is not one of these, or are too long for a block, or too many
 * coefficients; nothing is written then.  A block reads its places before it writes them, and
 * no others, so the image may be written over. */
template <class W, bool Sets = false, class Map>
int series(const Series& f, const Map& map)
{
	Length l;

	/* A matrix of one coefficient is left to the other kernels. */
	if ((MRLANG_COLUMNS_MOST < f.rank) || ((1 < f.rank) == std::is_void<W>::value) || !length_of((unsigned)f.n[1], &l))
		return 1;

	const Strip s = series_strip(l.P, (unsigned)f.rank);

	if ((0 == s.T) || (nullptr == twiddles(l.P)) || (f.n[0] > 65535))
		return 1;

	/* Several sets of maps leave a solver's step to its own launch. */
	if constexpr (Sets) {

		return series_sets<W>(f, map, l, s) ? 0 : 1;

	} else {

		const size_t image = f.n[0] * f.n[1] * f.n[2];
		const bool alone = !f.adds && ((1 == f.rank) || (f.between_ranks[0] == image));
		Ends* const step = alone ? descent_for(f.src, f.rank * image) : nullptr;
		Ends* const ends = (nullptr != step) ? step : alone ? ends_for(f.rank * image) : nullptr;
		Series g = f;

		g.down = descent_of(step);
		g.last = last_of((nullptr == step) ? ends : nullptr, true, 0);

		if (!((nullptr != ends) ? series_pass<true, W>(g, map, l, s) : series_pass<false, W>(g, map, l, s)))
			return 4;

		if (nullptr != ends)
			ends->done = 1;

		return 0;
	}
}

#endif

} // namespace mrlang_lines

/* The parts of a unit with such a kernel (MRLANG_FIRST, lines.cuh): part 0 is the host's
 * side, each of the others has one launch, for a number of coefficients, of sets, of places
 * a thread, and a kind of length, without and with a solver's step.  The compiler says how many there are (`emitSeries`). */
#if defined(__CUDACC__) && defined(MRLANG_PART)

namespace mrlang_lines MRLANG_LOCAL {

struct SeriesPart {

	unsigned R, S, N;	/* R is 0 beyond the last */
};

template <class W, bool Sets>
constexpr SeriesPart series_part(unsigned at)
{
	if (std::is_void<W>::value) {

		constexpr unsigned each[] = { 6, 8, 10, 12, MRLANG_SERIES_HELD };
		return (at < 5) ? SeriesPart{ 1, 1, each[at] } : SeriesPart{ 0, 0, 0 };
	}

	for (unsigned R = 2; R <= MRLANG_COLUMNS_MOST; R++)
		for (unsigned S = Sets ? 2 : 1; S <= (Sets ? R : 1); S++)
			if ((0 == R % S) && (0 == at--))
				return SeriesPart{ R, S, series_each_of(R) };

	return SeriesPart{ 0, 0, 0 };
}

constexpr unsigned SERIES_AT = (0 < MRLANG_PART) ? (MRLANG_PART - 1) / 3 : 0;
using SeriesL = std::conditional_t<(1 == MRLANG_PART % 3), Light, std::conditional_t<(2 == MRLANG_PART % 3), Wide, Heavy>>;

} // namespace mrlang_lines

#define MRLANG_SERIES_AT(W, SETS) mrlang_lines::series_part<W, SETS>(mrlang_lines::SERIES_AT)
#if 0 == MRLANG_PART
#define MRLANG_SERIES(MAP, W, SETS, PARTS) \
	static_assert((1 == PARTS % 3) && (0 != mrlang_lines::series_part<W, SETS>(PARTS / 3 - 1).R) \
			&& (0 == mrlang_lines::series_part<W, SETS>(PARTS / 3).R), "a kernel without a part");
#else
#define MRLANG_SERIES_ONE(MAP, W, SETS, ENDS) \
	template bool mrlang_lines::launch_series<MRLANG_SERIES_AT(W, SETS).R, MRLANG_SERIES_AT(W, SETS).S, MRLANG_SERIES_AT(W, SETS).N, ENDS, \
			W, mrlang_lines::SeriesL, mrlang_lines::MAP>(const mrlang_lines::Series&, const mrlang_lines::MAP&, mrlang_lines::SeriesL, const mrlang_lines::Strip&);
#define MRLANG_SERIES(MAP, W, SETS, PARTS) MRLANG_SERIES_ONE(MAP, W, SETS, false) MRLANG_SERIES_ENDS_##SETS(MAP, W)
#define MRLANG_SERIES_ENDS_true(MAP, W)
#define MRLANG_SERIES_ENDS_false(MAP, W) MRLANG_SERIES_ONE(MAP, W, false, true)
#endif
#else
#define MRLANG_SERIES(MAP, W, SETS, PARTS)
#endif

#endif
