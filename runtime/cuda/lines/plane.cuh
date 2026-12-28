/*
 * A flat image kept in the card's cache: load, transform along both axes, the
 * middle, the way back and the sum over the coils, in one launch that goes over the
 * card's memory once.
 *
 * An A40 copies in its last cache six times as fast as in its memory, up to 6 MiB
 * (docs/design/limits.md).  A pass of its own for every coil and axis goes through
 * the memory each time.  Here some blocks share a slice for good.  Each has its columns
 * of it and keeps their sum over the coils in shared memory; between the blocks goes
 * nothing but the half-done transform of one coil, 512 KiB at 256 x 256, which stays in
 * the cache.  The coils follow one another, and the blocks of a slice wait for each other
 * twice a coil, at a counter.  That needs all of them on the card at once: a
 * cooperative launch promises it, or is refused.
 *
 * A40, 8 coils, by hand (bench/plane_in_cache): 256 x 256^2 9.7 ms for 32.8 in passes,
 * 192 x 192^2 3.4 for 14.0.
 *
 * What is done at a place is what the compiler wrote for the passes: `Many::at(i)` is
 * image i of the coefficients, items and coils, in that order, `In` its loads, `Mid`
 * its middle, `Out::part` what a coil adds and `Out::whole` the last store.
 */
#pragma once

#if defined(__CUDACC__) && defined(MRLANG_LINES_MANY)

namespace mrlang_lines MRLANG_LOCAL {

/* The lengths, of both axes, that have a kernel of their own, whose lines go straight
 * between the plane and a thread's registers (straight.h).  Either without the other
 * gains nothing.  A40, 8 coils, ms, before / length in the code / straight / both:
 *
 *     256 x 128^2   2.64    2.57    3.79    2.06
 *     192 x 192^2   4.41    4.29    6.50    4.16    not worth a kernel in every library
 *     256 x 256^2  10.80   10.68   17.34   11.20
 *     128 x 320^2   9.86    9.81   10.07    8.02
 *     96 x 384^2   14.65   14.48   16.47   12.61
 *
 * With a matrix across coefficients there are none: planes hardly ever fit then. */
#ifndef MRLANG_PLANE_LENGTHS
#define MRLANG_PLANE_LENGTHS(X) X(128) X(320) X(384)
#endif

/* MRLANG_PLANES: 0 never, 1 wherever they fit; else where they pay as well (support.cu). */
bool planes_wanted(void);
bool planes_asked(void);

struct Planes {

	unsigned n0, n1;	/* the image */
	unsigned items, coils;
	unsigned count;		/* coefficients, with a matrix across them in the middle */
	unsigned K, T0, T1;	/* blocks to a slice; columns, and rows of k-space, to a block */
	unsigned turns;		/* its rows one part after the other */
	unsigned centred;
	cplx* work;		/* P0 x n1 for each coefficient of a slice under way */
	unsigned* met;		/* a counter for each, 32 apart */
	const cplx *t0, *t1;	/* the tables */
	unsigned kept;		/* rows whose maps stay in shared memory, behind the sum */
	unsigned held;		/* the image stays in the threads' registers */
	unsigned room;		/* values of shared memory for the lines of either axis */

	/* Shared memory: the tables, a tile for either axis, the sum. */
	MRLANG_BOTH_MEMBER static size_t table(unsigned P) { return Roots::place(P - 1) + 1; }
};

/* `slot`: where the map of a place stays in shared memory from the way there to the way
 * back, in the rows that there is room for (Planes::kept), if the compiler wrote how. */
template <class In>
MRLANG_DEVICE auto load_keeping(const In& in, size_t g, unsigned line, unsigned row, unsigned col, cplx* slot, int) -> decltype(in.load_kept(in.image(g), g, line, row, col, slot))
{
	return in.load_kept(in.image(g), g, line, row, col, slot);
}

template <class In>
MRLANG_DEVICE cplx load_keeping(const In& in, size_t g, unsigned line, unsigned row, unsigned col, cplx*, long)
{
	return load_at(in, g, line, row, col, 0);
}

template <class Out>
MRLANG_DEVICE auto part_keeping(const Out& out, size_t g, cplx v, unsigned line, unsigned row, unsigned col, const cplx* slot, int) -> decltype(out.part_kept(g, v, line, row, col, slot))
{
	return out.part_kept(g, v, line, row, col, slot);
}

template <class Out>
MRLANG_DEVICE cplx part_keeping(const Out& out, size_t g, cplx v, unsigned line, unsigned row, unsigned col, const cplx*, long)
{
	return out.part(g, v, line, row, col);
}

template <class In>
struct ToPlane {

	In in;
	cplx* W;
	cplx* maps;	/* of the block's columns in shared memory */
	unsigned kept, x0, T;

	MRLANG_DEVICE cplx load(size_t g, unsigned line, unsigned row, unsigned col) const
	{
		return (line < kept) ? load_keeping(in, g, line, row, col, maps + line * T + (col - x0), 0) : load_at(in, g, line, row, col, 0);
	}
	MRLANG_DEVICE void store(size_t g, cplx v) const { W[g] = v; }
};

template <class Out>
struct FromPlane {

	Out out;
	const cplx* W;
	cplx* sum;
	const cplx* maps;
	unsigned kept, x0, T;

	MRLANG_DEVICE cplx load(size_t g) const { return W[g]; }

	/* What a value adds to the sum. */
	MRLANG_DEVICE cplx part(size_t g, cplx v, unsigned line, unsigned row, unsigned col) const
	{
		return (line < kept) ? part_keeping(out, g, v, line, row, col, maps + line * T + (col - x0), 0) : out.part(g, v, line, row, col);
	}

	MRLANG_DEVICE void store(size_t g, cplx v, unsigned line, unsigned row, unsigned col) const
	{
		const unsigned i = line * T + (col - x0);

		sum[i] = cadd(sum[i], part(g, v, line, row, col));
	}
};

/* A coil's columns back from the plane and into the sum, `strided_tile` for lines that are
 * read whole.  The maps are asked for ahead here too: one after the other, a thread waits for
 * the memory once for each. */
template <class Out, class L>
MRLANG_DEVICE void summed_tile(const FromPlane<Out>& op, L l, unsigned rows, unsigned n1, cplx* tile, Roots turns, unsigned tid, unsigned n)
{
	const Row Q = row_across(op.T);

	ahead(l.P, op.T, tid, n,
		[&](unsigned j, unsigned c) { return (op.x0 + c < n1) ? op.load((size_t)j * n1 + op.x0 + c) : czero(); },
		[&](unsigned j, unsigned c, cplx v) { tile[(size_t)j * Q + c] = v; });

	MRLANG_SYNC();
	inverse(tile, Q, op.T, l, turns, rows, tid, n);

	ahead(rows, op.T, tid, n,
		[&](unsigned j, unsigned c) {

			const unsigned x = op.x0 + c;

			return (x < n1) ? op.part((size_t)j * n1 + x, tile[(size_t)j * Q + c], j, 0, x) : czero();
		},
		[&](unsigned j, unsigned c, cplx v) { op.sum[j * op.T + c] = cadd(op.sum[j * op.T + c], v); });
}

/* Values of the image that a thread keeps in registers from one coil to the next.  Without
 * them it is read again for every coil, 64 of 144 bytes a voxel at 256^2 with 8 coils. */
#ifndef MRLANG_PLANE_HELD /* a test, whose blocks have few threads, names more */
#define MRLANG_PLANE_HELD 8
#endif

/* Whether the loads take a value of the image that was read before, one that all coils share. */
template <class In, class = void>
struct TakesImage : std::false_type {};

template <class In>
struct TakesImage<In, std::enable_if_t<In::HOLDS>> : std::true_type {};

/* The image of a block's columns into its threads' registers, in the order of `held_tile`. */
template <class In>
MRLANG_DEVICE void hold(const In& in, unsigned rows, unsigned n1, unsigned x0, unsigned T, cplx (&held)[MRLANG_PLANE_HELD], unsigned tid, unsigned n)
{
	Walk w(T, tid, n);

	MRLANG_UNROLL
	for (unsigned i = 0; i < MRLANG_PLANE_HELD; i++) {

		held[i] = ((w.row < rows) && (x0 + w.col < n1)) ? in.image((size_t)w.row * n1 + x0 + w.col) : czero();
		w.next();
	}
}

/* A coil's tile from it, some maps asked for ahead (`ahead`, lines.cuh). */
template <class In>
MRLANG_DEVICE void held_tile(const In& in, unsigned rows, unsigned n1, unsigned x0, unsigned T, unsigned kept,
		const cplx (&held)[MRLANG_PLANE_HELD], cplx* maps, cplx* tile, unsigned tid, unsigned n)
{
	const Row Q = row_across(T);
	Walk w(T, tid, n);

	MRLANG_UNROLL
	for (unsigned i = 0; i < MRLANG_PLANE_HELD; i += MRLANG_AHEAD) {

		cplx v[MRLANG_AHEAD];
		Walk back = w;

		MRLANG_UNROLL
		for (unsigned k = 0; k < MRLANG_AHEAD; k++) {

			const size_t g = (size_t)w.row * n1 + x0 + w.col;

			v[k] = ((w.row >= rows) || (x0 + w.col >= n1)) ? czero()
				: (w.row < kept) ? in.load_kept(held[i + k], g, w.row, 0, x0 + w.col, maps + w.row * T + w.col)
				: in.load_held(held[i + k], g, w.row, 0, x0 + w.col);
			w.next();
		}

		MRLANG_UNROLL
		for (unsigned k = 0; k < MRLANG_AHEAD; k++) {

			if (back.row < rows)
				tile[(size_t)back.row * Q + back.col] = v[k];

			back.next();
		}
	}
}

#ifndef MRLANG_LINES_ON_HOST	/* the tests have a card of their own (card_on_host) */

#define MRLANG_OWN(smem) reinterpret_cast<cplx*>(smem)
#define MRLANG_WAITED() ((void)0)
#define MRLANG_PLANE_THREADS 256

template <class Kernel, class... Args>
cudaError_t launched_together(Kernel kernel, unsigned blocks, size_t room, cudaStream_t stream, Args... given)
{
	void* args[] = { &given... };

	return cudaLaunchCooperativeKernel((const void*)kernel, dim3(blocks), dim3(MRLANG_PLANE_THREADS), args, room, stream);
}

#endif

/* The same number, though the compiler does not know: what follows from it is worked
 * out again for each step of a coil, where a thread would otherwise hold all the
 * pointers of an image through the transforms, and run out of registers. */
__device__ __forceinline__ size_t anew(unsigned i)
{
#if defined(__NVCC__) && defined(__CUDA_ARCH__)
	asm volatile("mov.u32 %0, %1;" : "=r"(i) : "r"(i));
#endif
	return i;
}

/* All blocks of a slice have written what the others read next. */
__device__ __forceinline__ void meet(unsigned* met, unsigned K)
{
	__threadfence();
	__syncthreads();

	if (0 == threadIdx.x) {

		const unsigned all = (atomicAdd(met, 1u) / K + 1) * K;

		while ((int)(*(volatile unsigned*)met - all) < 0)
			MRLANG_WAITED();
	}

	__syncthreads();
	__threadfence();	/* nothing of the plane as the first cache had it */
}

/* A length that the compiler knows: its passes, its places and the turns' steps are
 * numbers in the code. */
template <unsigned P>
__device__ __forceinline__ Light length_known(void)
{
	Light l;

	length_of(P, &l);
	return l;
}

/* `ends`: the runs of the last coil, whose stores do a solver's work.  FIXED: the
 * length of both axes, 0 where it is read at run time. */
template <class Many, class L, unsigned FIXED>
__global__ __launch_bounds__(MRLANG_PLANE_THREADS, 2) void plane_kernel(Planes a, L l0, L l1, Many m, Many ends)
{
	if constexpr (0 != FIXED)
		l0 = l1 = length_known<FIXED>();

	extern __shared__ __align__(16) unsigned char smem[];
	cplx* const all = MRLANG_OWN(smem);
	const unsigned tid = threadIdx.x, n = blockDim.x;
	const unsigned slice = blockIdx.x / a.K, b = blockIdx.x % a.K, slices = gridDim.x / a.K;
	/* The blocks of the first coefficient's columns, those of the second, ... */
	const unsigned across = a.K / a.count, own = b / across, bx = b % across;
	const unsigned x0 = bx * a.T0, T0 = a.T0, T1 = a.T1;

	/* One table where the axes are as long as each other. */
	/* An offset and not one of two pointers: ptxas would no longer know that they are
	 * in shared memory, and load through the slower generic way. */
	const unsigned further = (a.t0 == a.t1) ? 0 : (unsigned)Planes::table(l0.P);
	cplx* const second = all + further;
	cplx* const tile = second + Planes::table(l1.P);
	cplx* const sum = tile + a.room;
	cplx* const maps = sum + a.n0 * T0;
	const Roots r0{ all }, r1{ second };

	for (unsigned k = tid; k < l0.P; k += n)
		all[Roots::place(k)] = a.t0[k];

	if (0 != further)
		for (unsigned k = tid; k < l1.P; k += n)
			second[Roots::place(k)] = a.t1[k];

	const size_t apart = (size_t)l0.P * a.n1;
	cplx* const W = a.work + slice * apart * a.count;
	cplx* const mine = W + own * apart;
	unsigned* const met = a.met + 32 * slice;
	const Geom fwd = { a.n1, a.n1, a.n1, a.n1, a.n1, a.n0, l0.P };
	const Geom back = { a.n1, a.n1, a.n1, a.n1, a.n1, l0.P, a.n0 };
	const Outer outer = { { l0, l1 }, 1, a.centred, 0 };
	double total = 0.;

	/* Where the lines go straight, a thread's places are others; the transforms of `Wide` and
	 * `Heavy` leave no registers. */
	using Loads = decltype(m.in(m.at(0)));
	constexpr bool HOLDS = (0 == FIXED) && std::is_same<L, Light>::value && TakesImage<Loads>::value;
	cplx held[MRLANG_PLANE_HELD];

	for (unsigned f = slice; f < a.items; f += slices) {

		if constexpr (HOLDS)
			if (a.held && (x0 < a.n1))
				hold(m.in(m.at(anew(f * a.count + own))), a.n0, a.n1, x0, T0, held, tid, n);

		for (unsigned k = tid; k < a.n0 * T0; k += n)
			sum[k] = czero();

		for (unsigned c = 0; c < a.coils; c++) {

			const unsigned image = (c * a.items + f) * a.count;

			MRLANG_SYNC();

			if (x0 < a.n1) {

				const auto in = m.in(m.at(anew(image + own)));
				const ToPlane<decltype(in)> to{ in, mine, maps, a.kept, x0, T0 };
				bool filled = false;

				if constexpr (HOLDS)
					if (a.held) {

						held_tile(in, a.n0, a.n1, x0, T0, a.kept, held, maps, tile, tid, n);
						strided_filled(fwd, l0, to, true, T0, tile, r0, bx, 0, tid, n);
						filled = true;
					}

				if (!filled)
					strided_tile<(0 != FIXED)>(fwd, l0, to, true, T0, tile, r0, bx, 0, tid, n);
			}

			meet(met, a.K);

			for (unsigned t = b * a.turns; (t < (b + 1) * a.turns) && (t * T1 < l0.P); t++) {

				if constexpr (Many::rows)
					mixed_tile(W, l0.P, a.n1, a.count, apart, l1, outer, m.mid(m.at(anew(image))), T1, tile, r1, t, tid, n);
				else
					inner_tile<(0 != FIXED)>(W, l0.P, a.n1, l1, outer, m.mid(m.at(anew(image))), T1, tile, r1, t, tid, n);

				MRLANG_SYNC();
			}

			meet(met, a.K);

			if (x0 < a.n1) {

				const auto out = m.out(m.at(anew(image + own)));
				const FromPlane<decltype(out)> from{ out, mine, sum, maps, a.kept, x0, T0 };

				if constexpr (0 != FIXED)
					strided_tile<true>(back, l0, from, false, T0, tile, r0, bx, 0, tid, n);
				else
					summed_tile(from, l0, a.n0, a.n1, tile, r0, tid, n);
			}
		}

		const auto out = m.out(ends.at(anew(f * a.count + own)));

		MRLANG_SYNC();

		ahead(a.n0, T0, tid, n,
			[&](unsigned j, unsigned c) {

				return (x0 + c < a.n1) ? out.whole((size_t)j * a.n1 + x0 + c, sum[j * T0 + c], total) : czero();
			},
			[&](unsigned j, unsigned c, cplx v) {

				if (x0 + c < a.n1)
					out.put((size_t)j * a.n1 + x0 + c, v);
			});

		MRLANG_SYNC();
	}

	m.out(ends.at(0)).last().total(total, reinterpret_cast<double*>(all), blockIdx.x, tid, n);
}

/* Whether the compiler wrote loads that keep the maps. */
template <class Many>
constexpr auto keeps(int) -> decltype(Many::in(std::declval<const Many&>().at(0)).load_kept(cplx{}, 0, 0, 0, 0, nullptr), true) { return true; }

template <class Many>
constexpr bool keeps(long) { return false; }

/* Whether the card can promise that all blocks of a launch run at once (not with every
 * driver on Windows). */
inline bool launches_together(void)
{
	int device = 0, able = 0;

	if ((cudaSuccess == cudaGetDevice(&device)) && (cudaSuccess == cudaDeviceGetAttribute(&able, cudaDevAttrCooperativeLaunch, device)))
		return 0 != able;

	cudaGetLastError();
	return false;
}

/* The launch of one of the kernels above, a function of its own for the parts of a unit. */
template <class Many, class L, unsigned FIXED>
bool plane_launch(Planes a, const mrlang::planes::Slices& slices, L one, L two, const Many& m, const Many& ends, cudaStream_t stream)
{
	const auto kernel = plane_kernel<Many, L, FIXED>;

	const auto way = mrlang::planes::best(slices, processors(), [&](size_t room) {

		int each = 0;

		/* More than 48 KiB a block has to be asked for. */
		if (   (cudaSuccess != cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)room))
		    || (cudaSuccess != cudaOccupancyMaxActiveBlocksPerMultiprocessor(&each, kernel, MRLANG_PLANE_THREADS, room))) {

			cudaGetLastError();
			return 0;
		}

		return each;
	});

	if (!way)
		return false;

	a.K = way.K;
	a.T0 = way.T0;
	a.T1 = way.T1;
	a.turns = way.turns;
	a.room = (unsigned)way.tile;

	a.kept = keeps<Many>(0) ? (unsigned)way.kept : 0;

	/* So many eighths of the rows at most, for comparisons. */
	if (const char* most = getenv("MRLANG_PLANES_KEPT"))
		a.kept = std::min(a.kept, (unsigned)atoi(most) * a.n0 / 8);

	/* 0: read for every coil, for comparisons. */
	const char* const holds = getenv("MRLANG_PLANES_HELD");

	a.held = (a.n0 * a.T0 <= MRLANG_PLANE_HELD * MRLANG_PLANE_THREADS) && ((nullptr == holds) || ('0' != holds[0]));

	const size_t room = way.room + mrlang::planes::maps(a.kept, way.T0);

	if (cudaSuccess != cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)room)) {

		cudaGetLastError();
		return false;
	}

	const size_t held = sizeof(cplx) * one.P * a.n1 * a.count * way.slices;
	unsigned char* work = (unsigned char*)scratch(0, held + 128 * way.slices);

	if (nullptr == work)
		return false;

	a.work = (cplx*)work;
	a.met = (unsigned*)(work + held);

	if (cudaSuccess != cudaMemsetAsync(a.met, 0, 128 * way.slices, stream))
		return false;

	if (cudaSuccess == launched_together(kernel, (unsigned)way.slices * a.K, room, stream, a, one, two, m, ends))
		return true;

	cudaGetLastError();
	return false;
}

/* Whether the slices went this way; 0: they do not fit or need not, and nothing was
 * done.  `m`: the runs from the first coil on, `ends` those of the last alone. */
template <class Many>
bool pass_planes_cached(const Many& m, const Many& ends, size_t n0, size_t n1, Length l0, Length l1, unsigned centred,
		size_t count, size_t items, size_t coils, cudaStream_t stream)
{
	if (!planes_wanted() || !launches_together() || (0 != tune().upto) || (items * coils < 2))
		return false;

	Planes a;

	a.n0 = (unsigned)n0;
	a.n1 = (unsigned)n1;
	a.items = (unsigned)items;
	a.coils = (unsigned)coils;
	a.count = (unsigned)count;
	a.centred = centred;
	a.t0 = twiddles(l0.P);
	a.t1 = twiddles(l1.P);

	if ((nullptr == a.t0) || (nullptr == a.t1))
		return false;

	l0.bare = l1.bare = tune().bare;

	const mrlang::planes::Slices slices{ n0, n1, l0.P, l1.P, count, items };

	before_middle(stream);

	const auto general = [&](void) {

		if (is_light(l0) && is_light(l1))
			return plane_launch<Many, Light, 0>(a, slices, { l0 }, { l1 }, m, ends, stream);

		if (is_wide(l0) && is_wide(l1))
			return plane_launch<Many, Wide, 0>(a, slices, { l0 }, { l1 }, m, ends, stream);

		return plane_launch<Many, Heavy, 0>(a, slices, { l0 }, { l1 }, m, ends, stream);
	};

	bool gone = false;

	if constexpr (!Many::rows) {

		switch (((l0.P == l1.P) && !l0.bare) ? l0.P : 0) {
#define MRLANG_PLANE_CASE(N) case N: gone = plane_launch<Many, Light, N>(a, slices, { l0 }, { l1 }, m, ends, stream); break;
		MRLANG_PLANE_LENGTHS(MRLANG_PLANE_CASE)
#undef MRLANG_PLANE_CASE
		default: gone = general();
		}

	} else {

		gone = general();
	}

	if (gone)
		after_middle(stream);

	return gone;
}

} // namespace mrlang_lines

/* The parts of a unit whose runs are `MANY` (MRLANG_FIRST, lines.cuh): part 0 says that the
 * launches are elsewhere, each other part holds one, with its kernel.  LINES or ROWS: with
 * or without the lengths that the compiler knows.  tools/build_lines.py counts them. */
#define MRLANG_PLANE_LAUNCH(MANY, L, N) template bool mrlang_lines::plane_launch<MANY, mrlang_lines::L, N>(mrlang_lines::Planes, const mrlang::planes::Slices&, mrlang_lines::L, mrlang_lines::L, const MANY&, const MANY&, cudaStream_t);

#ifndef MRLANG_PART
#define MRLANG_PLANES_OF(MANY, KIND)
#elif 0 == MRLANG_PART
#define MRLANG_PLANES_OF_ROWS(MANY) extern MRLANG_PLANE_LAUNCH(MANY, Light, 0) extern MRLANG_PLANE_LAUNCH(MANY, Wide, 0) extern MRLANG_PLANE_LAUNCH(MANY, Heavy, 0)
#define MRLANG_PLANES_OF_LINES(MANY) MRLANG_PLANES_OF_ROWS(MANY) extern MRLANG_PLANE_LAUNCH(MANY, Light, 128) extern MRLANG_PLANE_LAUNCH(MANY, Light, 320) extern MRLANG_PLANE_LAUNCH(MANY, Light, 384)
#define MRLANG_PLANES_OF(MANY, KIND) MRLANG_PLANES_OF_##KIND(MANY)
#elif 4 == MRLANG_PART
#define MRLANG_PLANES_OF(MANY, KIND) MRLANG_PLANE_LAUNCH(MANY, Light, 0)
#elif 5 == MRLANG_PART
#define MRLANG_PLANES_OF(MANY, KIND) MRLANG_PLANE_LAUNCH(MANY, Wide, 0)
#elif 6 == MRLANG_PART
#define MRLANG_PLANES_OF(MANY, KIND) MRLANG_PLANE_LAUNCH(MANY, Heavy, 0)
#elif 7 == MRLANG_PART
#define MRLANG_PLANES_OF(MANY, KIND) MRLANG_PLANE_LAUNCH(MANY, Light, 128)
#elif 8 == MRLANG_PART
#define MRLANG_PLANES_OF(MANY, KIND) MRLANG_PLANE_LAUNCH(MANY, Light, 320)
#elif 9 == MRLANG_PART
#define MRLANG_PLANES_OF(MANY, KIND) MRLANG_PLANE_LAUNCH(MANY, Light, 384)
#else
#define MRLANG_PLANES_OF(MANY, KIND)
#endif

#endif
