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

/* MRLANG_PLANES: 0 never, 1 where they fit (support.cu). */
bool planes_wanted(void);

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
	unsigned room;		/* values of shared memory for the lines of either axis */

	/* Shared memory: the tables, a tile for either axis, the sum. */
	MRLANG_BOTH_MEMBER static size_t table(unsigned P) { return Roots::place(P - 1) + 1; }
};

/* What a tile of lines takes behind its table. */
inline size_t lines_of(unsigned P, unsigned T)
{
	return shared_of(P, T) / sizeof(cplx) - (P + P / 16);
}

template <class In>
struct ToPlane {

	In in;
	cplx* W;

	MRLANG_DEVICE cplx load(size_t g, unsigned line, unsigned row, unsigned col) const { return load_at(in, g, line, row, col, 0); }
	MRLANG_DEVICE void store(size_t g, cplx v) const { W[g] = v; }
};

template <class Out>
struct FromPlane {

	Out out;
	const cplx* W;
	cplx* sum;
	unsigned x0, T;

	MRLANG_DEVICE cplx load(size_t g) const { return W[g]; }

	MRLANG_DEVICE void store(size_t g, cplx v, unsigned line, unsigned row, unsigned col) const
	{
		cplx* const at = sum + line * T + (col - x0);

		*at = cadd(*at, out.part(g, v, line, row, col));
	}
};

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

/* `ends`: the runs of the last coil, whose stores do a solver's work. */
template <class Many, class L>
__global__ __launch_bounds__(MRLANG_PLANE_THREADS, 2) void plane_kernel(Planes a, L l0, L l1, Many m, Many ends)
{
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

	for (unsigned f = slice; f < a.items; f += slices) {

		for (unsigned k = tid; k < a.n0 * T0; k += n)
			sum[k] = czero();

		for (unsigned c = 0; c < a.coils; c++) {

			const unsigned image = (c * a.items + f) * a.count;

			MRLANG_SYNC();

			if (x0 < a.n1) {

				const auto in = m.in(m.at(anew(image + own)));
				strided_tile(fwd, l0, ToPlane<decltype(in)>{ in, mine }, true, T0, tile, r0, bx, 0, tid, n);
			}

			meet(met, a.K);

			for (unsigned t = b * a.turns; (t < (b + 1) * a.turns) && (t * T1 < l0.P); t++) {

				if constexpr (Many::rows)
					mixed_tile(W, l0.P, a.n1, a.count, apart, l1, outer, m.mid(m.at(anew(image))), T1, tile, r1, t, tid, n);
				else
					inner_tile(W, l0.P, a.n1, l1, outer, m.mid(m.at(anew(image))), T1, tile, r1, t, tid, n);

				MRLANG_SYNC();
			}

			meet(met, a.K);

			if (x0 < a.n1) {

				const auto out = m.out(m.at(anew(image + own)));
				strided_tile(back, l0, FromPlane<decltype(out)>{ out, mine, sum, x0, T0 }, false, T0, tile, r0, bx, 0, tid, n);
			}
		}

		const auto out = m.out(ends.at(anew(f * a.count + own)));

		MRLANG_SYNC();

		for (Walk w(T0, tid, n); w.row < a.n0; w.next())
			if (x0 + w.col < a.n1)
				total += out.whole((size_t)w.row * a.n1 + x0 + w.col, sum[w.row * T0 + w.col]);

		MRLANG_SYNC();
	}

	m.out(ends.at(0)).last().total(total, reinterpret_cast<double*>(all), blockIdx.x, tid, n);
}

/* Whether the slices went this way; 0: they do not fit or need not, and nothing was
 * done.  `m`: the runs from the first coil on, `ends` those of the last alone. */
template <class Many>
bool pass_planes_cached(const Many& m, const Many& ends, size_t n0, size_t n1, Length l0, Length l1, unsigned centred,
		size_t count, size_t items, size_t coils, cudaStream_t stream)
{
	int device = 0, able = 0;

	if (!planes_wanted() || (0 != tune().upto) || (count * n0 * n1 > ((size_t)1 << 19)) || (items * coils < 2))
		return false;

	if ((cudaSuccess != cudaGetDevice(&device)) || (cudaSuccess != cudaDeviceGetAttribute(&able, cudaDevAttrCooperativeLaunch, device)) || (0 == able)) {

		cudaGetLastError();
		return false;
	}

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

	auto launch = [&](auto one, auto two) {

		using L = decltype(one);
		const auto kernel = plane_kernel<Many, L>;

		for (unsigned T = 8; T >= 4; T--) {

			a.T0 = T;
			a.K = (a.n1 + T - 1) / T * a.count;
			a.T1 = (l0.P + a.K - 1) / a.K;
			a.turns = 1;

			/* As many lines at a time as of the other axis, or one row's. */
			while ((a.T1 > 1) && (a.T1 * a.count > 8)) {

				a.T1 = (a.T1 + 1) / 2;
				a.turns *= 2;
			}

			if (a.T1 > l1.P)
				continue;

			const size_t here = lines_of(l0.P, a.T0), there = lines_of(l1.P, a.T1 * a.count);

			a.room = (unsigned)((here > there) ? here : there);

			const size_t room = sizeof(cplx) * (Planes::table(l0.P) + Planes::table(l1.P) + a.room + n0 * T);
			int each = 0;

			/* More than 48 KiB a block has to be asked for. */
			if (   (cudaSuccess != cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)room))
			    || (cudaSuccess != cudaOccupancyMaxActiveBlocksPerMultiprocessor(&each, kernel, MRLANG_PLANE_THREADS, room))) {

				cudaGetLastError();
				continue;
			}

			const size_t most = (size_t)each * processors() / a.K;
			const size_t slices = (most < items) ? most : items;

			if (0 == slices)
				continue;

			/* Processors without a slice wait: with more than half of the time
			 * lost so, passes over all of the card are the faster way. */
			if (2 * items < most * ((items + slices - 1) / slices))
				return false;

			const size_t held = sizeof(cplx) * l0.P * n1 * count * slices;
			unsigned char* work = (unsigned char*)scratch(0, held + 128 * slices);

			if (nullptr == work)
				return false;

			a.work = (cplx*)work;
			a.met = (unsigned*)(work + held);

			if (cudaSuccess != cudaMemsetAsync(a.met, 0, 128 * slices, stream))
				return false;

			if (cudaSuccess == launched_together(kernel, (unsigned)slices * a.K, room, stream, a, one, two, m, ends))
				return true;

			cudaGetLastError();
		}

		return false;
	};

	before_middle(stream);

	const bool gone = (is_light(l0) && is_light(l1)) ? launch(Light{ l0 }, Light{ l1 }) : launch(Heavy{ l0 }, Heavy{ l1 });

	if (gone)
		after_middle(stream);

	return gone;
}

} // namespace mrlang_lines

#endif
