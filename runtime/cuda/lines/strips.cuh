/* The normal operator of a volume whose pattern is alike along the readout, all coils of a
 * few places of it together: the passes of columns.cuh with the coils inside a block.
 *
 * A block has T places of the readout and one whole line along the first axis, of every
 * coefficient.  On the way there it reads the image once for all coils, on the way back it
 * adds up in registers and writes once, as series.cuh does for flat images.  With a coil at
 * a time the image was read, and the answer read and written, for each: for 8 coils and 4
 * coefficients 544 bytes a voxel and coefficient, and 304 so.  What waits between the
 * passes are all coils of a piece of the readout, no more than one coil's whole volume.
 */
#ifndef MRLANG_STRIPS_CUH
#define MRLANG_STRIPS_CUH

namespace mrlang_lines MRLANG_LOCAL {

/* A piece of the readout and some of the coils. */
struct Piece {

	size_t x, places;	/* the first of them, and how many */
	size_t coil, coils;
	size_t rank;		/* coefficients */
	bool adds;
	cplx* work;		/* (coils, coefficients, first axis, second, places) */
};

/* Places in a piece of so many coils that together they are no more than a coil's volume,
 * in whole pieces of memory. */
inline size_t piece_places(size_t nx, size_t coils)
{
#ifdef MRLANG_PIECE /* a test names one */
	return std::min<size_t>(MRLANG_PIECE, nx);
#else
	return std::min(nx, std::max<size_t>(8, nx / coils / 8 * 8));
#endif
}

/* Thread `tid`'s places of a tile: `c` along the readout, `j` along the line.  `Full`: every
 * thread has as many (series.cuh). */
template <unsigned N, bool Full, class Run>
MRLANG_DEVICE void strip_each(unsigned P, unsigned T, unsigned tid, unsigned nthreads, const Run& run)
{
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
}

/* Line `y` along the first axis at the places of strip `bx`, of all coils and coefficients:
 * there from the image, or back onto it. */
template <unsigned R, unsigned N, bool Full, bool Fwd, class L, class Map>
MRLANG_DEVICE void strip_block(const Columned& f, const Piece& p, const Map& map, L l, const cplx* table, unsigned T, unsigned pitch,
		cplx* smem, size_t bx, size_t y, unsigned tid, unsigned nthreads)
{
	const unsigned P = l.P;
	const Row Q = (1 == R) ? row_across(T) : Row(pitch);
	const Roots turns{ smem };
	const size_t nx = f.n[2], rows = f.n[1] * nx, x0 = bx * T, from = y * nx + p.x + x0;
	const size_t lines = f.n[1] * p.places, volume = P * lines;
	cplx* const tile = staged(smem, table, l, tid, nthreads);
	cplx held[N][R];	/* the image, or the sum over the coils */

	const auto each = [&](const auto& run) { strip_each<N, Full>(P, T, tid, nthreads, run); };

	each([&](unsigned i, unsigned c, unsigned j) {

		MRLANG_UNROLL
		for (unsigned r = 0; r < R; r++)
			held[i][r] = (Fwd && (x0 + c < p.places)) ? f.src[r * f.between[0] + j * rows + from + c] : czero();
	});

	for (size_t coil = 0; coil < p.coils; coil++) {

		cplx* const work = p.work + coil * R * volume + y * p.places + x0;

		/* Between two coils a thread leaves and takes its own places of the tile: no meeting. */
		if constexpr (Fwd) {

			each([&](unsigned i, unsigned c, unsigned j) {

				const cplx own = (x0 + c < p.places) ? map(p.coil + coil, j * rows + from + c) : czero();

				MRLANG_UNROLL
				for (unsigned r = 0; r < R; r++)
					tile[(size_t)j * Q + r * T + c] = cmul(own, held[i][r]);
			});

			MRLANG_SYNC();
			forward(tile, Q, R * T, l, turns, P, tid, nthreads);

			each([&](unsigned, unsigned c, unsigned e) {

				if (x0 + c < p.places)
					MRLANG_UNROLL
					for (unsigned r = 0; r < R; r++)
						work[r * volume + e * lines + c] = tile[(size_t)e * Q + r * T + c];
			});

		} else {

			each([&](unsigned, unsigned c, unsigned e) {

				MRLANG_UNROLL
				for (unsigned r = 0; r < R; r++)
					tile[(size_t)e * Q + r * T + c] = (x0 + c < p.places) ? work[r * volume + e * lines + c] : czero();
			});

			MRLANG_SYNC();
			inverse(tile, Q, R * T, l, turns, P, tid, nthreads);

			each([&](unsigned i, unsigned c, unsigned j) {

				const cplx own = (x0 + c < p.places) ? map(p.coil + coil, j * rows + from + c) : czero();

				MRLANG_UNROLL
				for (unsigned r = 0; r < R; r++)
					held[i][r] = cadd(held[i][r], cmulc(tile[(size_t)j * Q + r * T + c], own));
			});
		}
	}

	if constexpr (!Fwd)
		each([&](unsigned i, unsigned c, unsigned j) {

			if (x0 + c >= p.places)
				return;

			MRLANG_UNROLL
			for (unsigned r = 0; r < R; r++) {

				cplx* const to = f.dst + r * f.between[1] + j * rows + from + c;

				*to = p.adds ? cadd(*to, held[i][r]) : held[i][r];
			}
		});
}

#ifdef __CUDACC__

template <unsigned R, unsigned N, bool Fwd, class L, class Map>
__global__ void strip_kernel(Columned f, Piece p, Map map, L l, const cplx* table, unsigned T, unsigned pitch)
{
	extern __shared__ __align__(16) unsigned char smem[];
	strip_block<R, N, true, Fwd>(f, p, map, l, table, T, pitch, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

template <unsigned R, unsigned N, bool Fwd, class Map>
bool strips_held(const Columned& f, const Piece& p, const Map& map, Length length, const Strip& s)
{
	return by_length(length, [&](auto l) {

		const dim3 grid((unsigned)((p.places + s.T - 1) / s.T), (unsigned)f.n[1]);

		strip_kernel<R, N, Fwd, decltype(l), Map><<<grid, l.P * s.T / N, s.shared, stream()>>>(f, p, map, l, twiddles(l.P), s.T, s.pitch);
		return cudaSuccess == cudaGetLastError();
	});
}

/* `Many`: with a matrix across coefficients, so more than one of them. */
template <bool Fwd, bool Many, class Map>
bool strips_pass(const Columned& f, const Piece& p, const Map& map, Length l, const Strip& s)
{
	if constexpr (Many)
		return by_rank(p.rank, [&](auto count) {

			constexpr unsigned R = decltype(count)::value;

			if constexpr (1 == R)
				return false;
			else
				return strips_held<R, series_each_of(R), Fwd>(f, p, map, l, s);
		});
	else
		switch (s.each) {
		case 6: return strips_held<1, 6, Fwd>(f, p, map, l, s);
		case 8: return strips_held<1, 8, Fwd>(f, p, map, l, s);
		case 10: return strips_held<1, 10, Fwd>(f, p, map, l, s);
		case 12: return strips_held<1, 12, Fwd>(f, p, map, l, s);
		case MRLANG_SERIES_HELD: return strips_held<1, MRLANG_SERIES_HELD, Fwd>(f, p, map, l, s);
		default: return false;
		}
}

#else

/* A block may be one thread here, which has all places. */
template <bool Fwd, bool, class Map>
bool strips_pass(const Columned& f, const Piece& p, const Map& map, Length l, const Strip& s)
{
	std::vector<cplx> smem(s.shared / sizeof(cplx));

	return by_rank(p.rank, [&](auto count) {

		for (size_t y = 0; y < f.n[1]; y++)
			for (size_t bx = 0; bx < (p.places + s.T - 1) / s.T; bx++) {

				const auto run = [&](unsigned tid, unsigned nthreads) {

					strip_block<decltype(count)::value, MRLANG_SERIES_THREADS * MRLANG_SERIES_HELD, false, Fwd>(
							f, p, map, l, twiddles(l.P), s.T, s.pitch, smem.data(), bx, y, tid, nthreads);
				};

				MRLANG_FOLD_BLOCK(l.P * s.T, run);
			}

		return true;
	});
}

#endif

/* 0: done; 1: not for this, and nothing was written; 4: a launch was refused.  `middle`: the
 * second axis there and back with the weights between, of a volume of `f.n` for each of so
 * many coils. */
template <bool Many, class Map, class Middle>
int columned_strips(const Columned& f, const Map& map, Length z, const Middle& middle)
{
	const size_t rank = f.rank ? f.rank : 1, nx = f.n[2];
	const size_t places = piece_places(nx, f.coils), some = std::max<size_t>(1, std::min(f.coils, nx / places));
	const Strip s = series_strip(z.P, (unsigned)rank);

	if ((0 == s.T) || (Many != (1 < rank)) || (some > 65535))
		return 1;

	cplx* const work = (cplx*)scratch(0, some * rank * f.n[0] * f.n[1] * places * sizeof(cplx));

	if (nullptr == work)
		return 1;

	for (size_t x = 0; x < nx; x += places)
		for (size_t coil = 0; coil < f.coils; coil += some) {

			const Piece p = { x, std::min(places, nx - x), coil, std::min(some, f.coils - coil), rank, f.adds || (0 < coil), work };
			Columned g = f;

			g.n[2] = p.places;
			g.weights = (nullptr == f.weights) ? nullptr : f.weights + x * f.apart[2];

			if (!strips_pass<true, Many>(f, p, map, z, s) || !middle(g, work, p.coils) || !strips_pass<false, Many>(f, p, map, z, s))
				return 4;
		}

	return 0;
}

} // namespace mrlang_lines

#endif
