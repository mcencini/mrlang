/* The normal operator of a volume whose pattern is alike along the readout, all coils of a
 * few places of it together: the passes of columns.cuh with the coils inside a block.
 *
 * A block has T places of the readout and one whole line along the first axis, of every
 * coefficient.  On the way there it reads the image once for all coils, on the way back it
 * adds up in registers and writes once, as series.cuh does for flat images.  With a coil at
 * a time the image was read, and the answer read and written, for each: for 8 coils and 4
 * coefficients 568 bytes a voxel and coefficient, and 304 so.  What waits between the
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

inline size_t piece_places(size_t nx, size_t coils)
{
#ifdef MRLANG_PIECE /* a test names one */
	return std::min<size_t>(MRLANG_PIECE, nx);
#else
	return mrlang::planes::piece(nx, coils);
#endif
}

/* Maps that are made in a block (`Made`, made.cuh), of a piece: `half` is taken onto the
 * grid along two axes already and still in k-space along the first, m values a line and
 * coil, which a block reads into its shared memory, all coils of the piece at once.  The
 * places' values are polynomials in a root of one each, the transform of so few samples. */
struct Strung {

	const cplx* half;	/* (coils of the piece, m, second axis, places) */
	const cplx* by;		/* the first axis' matrix, (n, m) */
	unsigned m;
	size_t behind;		/* where they lie in shared memory: behind a tile and its table */
};

/* What a block needs beside its tile, in entries. */
template <class Map>
size_t strip_beside(const Map&, unsigned, size_t) { return 0; }
inline size_t strip_beside(const Strung& s, unsigned T, size_t coils) { return coils * s.m * T; }
inline size_t strip_beside(const Made& m, unsigned T, size_t coils) { return coils * m.m[0] * T; }

template <class Map>
MRLANG_DEVICE size_t strip_behind(const Map&) { return 0; }
MRLANG_DEVICE size_t strip_behind(const Strung& s) { return s.behind; }

template <class Map>
MRLANG_DEVICE void strip_ready(const Map&, const Piece&, size_t, size_t, unsigned, size_t, cplx*, unsigned, unsigned) {}

MRLANG_DEVICE void strip_ready(const Strung& s, const Piece& p, size_t ny, size_t y, unsigned T, size_t x0, cplx* beside,
		unsigned tid, unsigned nthreads)
{
	for (unsigned k = tid; k < p.coils * s.m * T; k += nthreads) {

		unsigned c, line;
		split(k, T, &c, &line);
		beside[k] = (x0 + c < p.places) ? s.half[(line * ny + y) * p.places + x0 + c] : czero();
	}

	MRLANG_SYNC();
}

/* A thread's roots: of the maps that lie in memory none. */
template <unsigned N, class Map, class Each>
MRLANG_DEVICE void strip_roots(const Map&, const Each&, cplx (&)[N], cplx (&)[N]) {}

template <unsigned N, class Each>
MRLANG_DEVICE void strip_roots(const Strung& s, const Each& each, cplx (&root)[N], cplx (&first)[N])
{
	each([&](unsigned i, unsigned, unsigned j) {

		const cplx *const row = s.by + (size_t)j * s.m, back = row[s.m / 2 - 1];

		first[i] = row[0];
		root[i] = cscale(cplx{ back.x, -back.y }, 1.f / row[s.m / 2].x);
	});
}

/* The maps of a coil of the piece at a thread's places. */
template <unsigned N, class Map, class Each>
MRLANG_DEVICE void strip_maps(const Map& map, const Piece& p, size_t coil, size_t rows, size_t from, size_t x0, unsigned, const cplx*,
		const Each& each, const cplx (&)[N], const cplx (&)[N], cplx (&own)[N])
{
	each([&](unsigned i, unsigned c, unsigned j) {

		own[i] = (x0 + c < p.places) ? map(p.coil + coil, j * rows + from + c) : czero();
	});
}

template <unsigned N, class Each>
MRLANG_DEVICE void strip_maps(const Strung& s, const Piece&, size_t coil, size_t, size_t, size_t, unsigned T, const cplx* beside,
		const Each& each, const cplx (&root)[N], const cplx (&first)[N], cplx (&own)[N])
{
	const cplx* const line = beside + coil * s.m * T;

	each([&](unsigned i, unsigned c, unsigned) { own[i] = line[(s.m - 1) * T + c]; });

	for (unsigned k = s.m - 1; k-- > 0;)
		each([&](unsigned i, unsigned c, unsigned) { own[i] = cadd(cmul(own[i], root[i]), line[k * T + c]); });

	each([&](unsigned i, unsigned, unsigned) { own[i] = cmul(own[i], first[i]); });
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
	cplx* const beside = smem + strip_behind(map);
	cplx held[N][R];	/* the image, or the sum over the coils */
	cplx own[N], root[N], first[N];

	const auto each = [&](const auto& run) { strip_each<N, Full>(P, T, tid, nthreads, run); };

	strip_ready(map, p, f.n[1], y, T, x0, beside, tid, nthreads);
	strip_roots<N>(map, each, root, first);

	each([&](unsigned i, unsigned c, unsigned j) {

		const bool there = Fwd && (x0 + c < p.places);
		const float scale = (there && (nullptr != f.scale)) ? f.scale[j * rows + from + c] : 1.f;

		MRLANG_UNROLL
		for (unsigned r = 0; r < R; r++)
			held[i][r] = there ? cscale(f.src[r * f.between[0] + j * rows + from + c], scale) : czero();
	});

	for (size_t coil = 0; coil < p.coils; coil++) {

		cplx* const work = p.work + coil * R * volume + y * p.places + x0;

		/* Between two coils a thread leaves and takes its own places of the tile: no meeting. */
		if constexpr (Fwd) {

			strip_maps<N>(map, p, coil, rows, from, x0, T, beside, each, root, first, own);

			each([&](unsigned i, unsigned c, unsigned j) {

				MRLANG_UNROLL
				for (unsigned r = 0; r < R; r++)
					tile[(size_t)j * Q + r * T + c] = cmul(own[i], held[i][r]);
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

			strip_maps<N>(map, p, coil, rows, from, x0, T, beside, each, root, first, own);

			each([&](unsigned i, unsigned c, unsigned j) {

				MRLANG_UNROLL
				for (unsigned r = 0; r < R; r++)
					held[i][r] = cadd(held[i][r], cmulc(tile[(size_t)j * Q + r * T + c], own[i]));
			});
		}
	}

	if constexpr (!Fwd) {

		double sum = 0.;

		if (nullptr != f.scale)
			each([&](unsigned i, unsigned c, unsigned j) {

				const float scale = (x0 + c < p.places) ? f.scale[j * rows + from + c] : 1.f;

				MRLANG_UNROLL
				for (unsigned r = 0; r < R; r++)
					held[i][r] = cscale(held[i][r], scale);
			});

		/* A thread's entries: `g` of the image, `to` of the answer. */
		const auto entries = [&](const auto& run) {

			each([&](unsigned i, unsigned c, unsigned j) {

				if (x0 + c >= p.places)
					return;

				MRLANG_UNROLL
				for (unsigned r = 0; r < R; r++)
					run(i, r, r * f.between[0] + j * rows + from + c, r * f.between[1] + j * rows + from + c);
			});
		};

		if (nullptr != f.down.b) {

			stepped(f.down, held, entries);

		} else {

			if (p.adds)
				entries([&](unsigned i, unsigned r, size_t, size_t to) { held[i][r] = cadd(f.dst[to], held[i][r]); });

			if (nullptr != f.last.p)
				entries([&](unsigned i, unsigned r, size_t g, size_t) { sum += f.last(g, held[i][r]); });

			entries([&](unsigned i, unsigned r, size_t, size_t to) { f.dst[to] = held[i][r]; });
		}

		f.last.total(sum, reinterpret_cast<double*>(smem), y * ((p.places + T - 1) / T) + bx, tid, nthreads);
	}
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

		strip_kernel<R, N, Fwd, decltype(l), Map><<<grid, l.P * s.T / N, s.shared + sizeof(cplx) * strip_beside(map, s.T, p.coils), stream()>>>(f, p, map, l, twiddles(l.P), s.T, s.pitch);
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
	std::vector<cplx> smem(s.shared / sizeof(cplx) + strip_beside(map, s.T, p.coils));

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

/* Maps that a block makes: (coil, m[0]) by (m[1], m[2]) onto (second axis, places) with a
 * matrix along each, `Strung::half` of a piece.  A block has W places of one of the
 * first. */
#define MRLANG_STRUNG_PLACES 16

MRLANG_DEVICE void strung_block(const Made& made, const Piece& p, size_t ny, cplx* half, cplx* smem, size_t bx, size_t line,
		unsigned tid, unsigned nthreads)
{
	const unsigned W = MRLANG_STRUNG_PLACES;
	const size_t x0 = bx * W, m1 = made.m[1], m2 = made.m[2];
	const cplx* const core = made.core + (p.coil * made.m[0] + line) * m1 * m2;

	for (size_t k = tid; k < m1 * W; k += nthreads) {

		const size_t a = k / W, x = x0 + k % W;
		cplx sum = czero();

		for (size_t b = 0; (x < p.places) && (b < m2); b++)
			sum = cadd(sum, cmul(made.by[2][(p.x + x) * m2 + b], core[a * m2 + b]));

		smem[k] = sum;
	}

	MRLANG_SYNC();

	for (size_t k = tid; k < ny * W; k += nthreads) {

		const size_t y = k / W, c = k % W;
		cplx sum = czero();

		if (x0 + c >= p.places)
			continue;

		for (size_t a = 0; a < m1; a++)
			sum = cadd(sum, cmul(made.by[1][y * m1 + a], smem[a * W + c]));

		half[(line * ny + y) * p.places + x0 + c] = sum;
	}
}

#ifdef __CUDACC__

/* A template, as the parts of a unit all have it. */
template <class M>
__global__ void strung_kernel(M made, Piece p, size_t ny, cplx* half)
{
	extern __shared__ __align__(16) unsigned char smem[];
	strung_block(made, p, ny, half, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

#endif

/* The maps of a piece: as they lie, or taken onto the grid along two axes first.  A launch
 * that is refused here is seen after the next one. */
template <class Map>
const Map& strips_maps(const Columned&, const Piece&, const Strip&, const Map& map) { return map; }

inline Strung strips_maps(const Columned& f, const Piece& p, const Strip& s, const Made& made)
{
	const size_t ny = f.n[1], lines = p.coils * made.m[0], room = made.m[1] * MRLANG_STRUNG_PLACES;
	const size_t across = (p.places + MRLANG_STRUNG_PLACES - 1) / MRLANG_STRUNG_PLACES;
	cplx* const half = (cplx*)scratch(1, lines * ny * p.places * sizeof(cplx));

	if (nullptr != half) {
#ifdef __CUDACC__
		strung_kernel<<<dim3((unsigned)across, (unsigned)lines), 128, room * sizeof(cplx), stream()>>>(made, p, ny, half);
#else
		std::vector<cplx> smem(room);

		for (size_t line = 0; line < lines; line++)
			for (size_t bx = 0; bx < across; bx++) {

				const auto run = [&](unsigned tid, unsigned nthreads) {

					strung_block(made, p, ny, half, smem.data(), bx, line, tid, nthreads);
				};

				MRLANG_FOLD_BLOCK((unsigned)(ny * MRLANG_STRUNG_PLACES), run);
			}
#endif
	}

	return Strung{ half, made.by[0], (unsigned)made.m[0], (s.shared + sizeof(cplx) - 1) / sizeof(cplx) };
}

/* 0: done; 1: not for this, and nothing was written; 4: a launch was refused.  `middle`: the
 * second axis there and back with the weights between, of a volume of `f.n` for each of so
 * many coils.  A solver's step goes into the last store where all coils are one group: the
 * image of a piece is read before it is written over, and never again. */
template <bool Many, class Map, class Middle>
int columned_strips(const Columned& whole, const Map& map, Length z, const Middle& middle)
{
	Columned f = whole;
	const size_t rank = f.rank ? f.rank : 1, nx = f.n[2];
	const size_t places = piece_places(nx, f.coils);
	size_t some = std::max<size_t>(1, std::min(f.coils, nx / places));
	const Strip s = series_strip(z.P, (unsigned)rank);

	if ((0 == s.T) || (Many != (1 < rank)))
		return 1;

	while ((0 < some) && (s.shared + sizeof(cplx) * strip_beside(map, s.T, some) > MRLANG_LINES_SHARED))
		some--;

	if ((0 == some) || (some > 65535))
		return 1;

	cplx* const work = (cplx*)scratch(0, some * rank * f.n[0] * f.n[1] * places * sizeof(cplx));

	if (nullptr == work)
		return 1;

	const size_t volume = f.n[0] * f.n[1] * nx;
	const bool alone = !f.adds && ((1 == rank) || (f.between[0] == volume));
	Ends* const step = (alone && (some >= f.coils)) ? descent_for(f.src, rank * volume) : nullptr;
	Ends* const ends = (nullptr != step) ? step : alone ? ends_for(rank * volume) : nullptr;

	f.down = descent_of(step);

	for (size_t x = 0; x < nx; x += places)
		for (size_t coil = 0; coil < f.coils; coil += some) {

			const Piece p = { x, std::min(places, nx - x), coil, std::min(some, f.coils - coil), rank, f.adds || (0 < coil), work };
			Columned g = f;

			g.n[2] = p.places;
			f.last = last_of((nullptr == step) ? ends : nullptr, coil + some >= f.coils, 0);
			g.weights = (nullptr == f.weights) ? nullptr : f.weights + x * f.apart[2];

			const auto maps = strips_maps(f, p, s, map);

			if (!strips_pass<true, Many>(f, p, maps, z, s) || !middle(g, work, p.coils) ||
					!strips_pass<false, Many>(f, p, maps, z, s))
				return ((nullptr != step) && (0 < x)) ? MRLANG_HALFWAY : 4;
		}

	if (nullptr != ends)
		ends->done = 1;

	return 0;
}

} // namespace mrlang_lines

#endif
