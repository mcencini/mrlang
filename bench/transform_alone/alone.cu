/*
 * The transform of a tile by itself, on a card: a block fills its tile, takes it
 * forward and back `rounds` times in shared memory and says how far it is from
 * what it was.  Two counts of rounds and their difference leave the filling out.
 * What a round is made of, on the same tile with the same threads (`way`):
 *
 *   FULL      the transform of the line kernels (transform.h)
 *   REGISTERS its butterflies and turns, on values that stay in registers
 *   EXCHANGE  its loads and stores of shared memory, values and table, no butterfly
 *   WAITS     its synchronisations and nothing else
 *
 * With -DNO_WAITS the synchronisations are left out of all of them: the numbers
 * are wrong then and the work is the same.  -DWITH_DX adds cuFFTDx's transform.
 *
 * `meet` is the meeting of a slice's blocks at a counter, by itself.
 *
 * `row` is one pass over rows that lie in the card's cache, forward only, as
 * cuFFT does it: for a comparison with a launch of cuFFT on the same data.  It goes
 * through a tile as the line kernels do, or straight between cache and registers.
 */
#if defined(__CUDACC__) && defined(NO_WAITS)
#include <cuda_runtime.h>
#define __syncthreads() ((void)0)
#endif

#include "transform.h"
#include "twiddles.h"

using namespace mrlang_lines;

enum { FULL = 0, REGISTERS = 1, EXCHANGE = 2, WAITS = 3 };

/* The rows of a block, as the innermost pass lays them (lines.cuh, row_along). */
MRLANG_DEVICE Row laid(unsigned P, unsigned T)
{
	return (T >= 16) ? Row(T + 1) : Row(T, ((P - 1) / 16 + (P - 1) / 8 * 3 + T <= P) ? 3 : 0);
}

MRLANG_BOTH size_t values_of(unsigned P, unsigned T)
{
	return P + P / 16 + 1 + (size_t)P * (T + 1) + (P / 8) * 3 + T;
}

/* Small enough that a dozen rounds, each times P, stay finite. */
MRLANG_DEVICE cplx given(unsigned j, unsigned c, unsigned block)
{
	const float tiny = 1.f / (float)(1ull << 60);
	const unsigned a = (j * 73 + c * 151 + block * 31) % 1021, b = (j * 197 + c * 89 + block * 7) % 1013;
	cplx v;
	v.x = ((float)a / 1021.f - .5f) * tiny;
	v.y = ((float)b / 1013.f - .5f) * tiny;
	return v;
}

/* A table whose entries are in a register already. */
struct MRLANG_LOCAL Known {
	cplx w;
	MRLANG_DEVICE cplx operator[](size_t) const { return w; }
};

/* One pass of S steps with only its arithmetic (`r` stays), or only its traffic. */
template <unsigned S, bool ARITHMETIC>
MRLANG_DEVICE void part_pass(cplx* tile, Row Q, unsigned T, unsigned P, unsigned lq, Roots tw, cplx (&held)[16], bool fwd, unsigned tid, unsigned nthreads)
{
	const unsigned run = 1u << S, q = 1u << lq;

	for (unsigned k = tid; k < (P >> S) * T; k += nthreads) {

		unsigned c, m;
		split(k, T, &c, &m);

		const unsigned pos = m & (q - 1);
		const unsigned base = ((m >> lq) << (S + lq)) + pos;

		if constexpr (ARITHMETIC) {

			cplx(&r)[1u << S] = reinterpret_cast<cplx(&)[1u << S]>(held);
			cplx w[1u << S];

			if (!fwd)
				butterfly<S>::inverse(r);

			if (0 != pos) {

				butterfly<S>::powers(w, Known{ held[15] }, pos);
				MRLANG_UNROLL
				for (unsigned i = 1; i < run; i++)
					r[i] = fwd ? cmul(r[i], w[i]) : cmulc(r[i], w[i]);
			}

			if (fwd)
				butterfly<S>::forward(r);

		} else {

			const auto p = spots_of<false>(Q, base, lq, c);
			cplx* const at = tile + p.first;
			cplx r[1u << S];

			MRLANG_UNROLL
			for (unsigned i = 0; i < run; i++)
				r[i] = at[p[i]];

			if (0 != pos) {	/* the entries that `powers` reads */

				MRLANG_UNROLL
				for (unsigned i = 1; i < run; i *= 2)
					r[i] = cadd(r[i], tw[i * pos * (P >> (S + lq))]);
			}

			MRLANG_UNROLL
			for (unsigned i = 0; i < run; i++)
				at[p[i]] = r[i ^ 1];
		}
	}
}

template <bool ARITHMETIC>
MRLANG_DEVICE void part(cplx* tile, Row Q, unsigned T, Length l, Roots tw, cplx (&held)[16], bool fwd, unsigned tid, unsigned nthreads)
{
	const Passes passes = passes_of(l.log2);
	unsigned left = fwd ? l.log2 : 0;

	for (unsigned n = 0; n < passes.count; n++) {

		const unsigned S = passes.steps(fwd ? n : passes.count - 1 - n);

		if (fwd)
			left -= S;

		if (3 == S)
			part_pass<3, ARITHMETIC>(tile, Q, T, l.P, left, tw, held, fwd, tid, nthreads);
		else
			part_pass<4, ARITHMETIC>(tile, Q, T, l.P, left, tw, held, fwd, tid, nthreads);

		if (!fwd)
			left += S;

		if constexpr (!ARITHMETIC)
			MRLANG_SYNC();
	}
}

/* The largest distance from what was given, relative to it, at this thread's values. */
template <int WAY, class L>
MRLANG_DEVICE float rounds_of(cplx* smem, const cplx* table, L l, unsigned T, unsigned rounds, unsigned block, unsigned tid, unsigned nthreads)
{
	const Row Q = laid(l.P, T);
	cplx* tile = smem + Roots::place(l.P - 1) + 1;
	const Roots turns{ smem };
	cplx held[16];

	for (unsigned k = tid; k < l.P; k += nthreads)
		smem[Roots::place(k)] = table[k];

	for (unsigned k = tid; k < l.P * T; k += nthreads)
		tile[(size_t)(k / T) * Q + k % T] = given(k / T, k % T, block);

	MRLANG_UNROLL
	for (unsigned i = 0; i < 16; i++)
		held[i] = given(i, tid, block);

	MRLANG_SYNC();

	float scale = (float)(1ull << 60);

	for (unsigned n = 0; n < rounds; n++) {

		if constexpr (FULL == WAY) {

			forward(tile, Q, T, l, turns, l.P, tid, nthreads);
			inverse(tile, Q, T, l, turns, l.P, tid, nthreads);

		} else if constexpr (WAITS == WAY) {

			const unsigned count = 2 * passes_of(l.log2).count;

			for (unsigned i = 0; i < count; i++)
				MRLANG_SYNC();

		} else {

			part<REGISTERS == WAY>(tile, Q, T, l, turns, held, true, tid, nthreads);
			part<REGISTERS == WAY>(tile, Q, T, l, turns, held, false, tid, nthreads);
		}

		scale /= (float)l.P;
	}

	float off = 0.f;

	for (unsigned k = tid; k < l.P * T; k += nthreads) {

		const cplx v = tile[(size_t)(k / T) * Q + k % T], w = given(k / T, k % T, block);
		const float x = fabsf(v.x * scale - w.x * (float)(1ull << 60)), y = fabsf(v.y * scale - w.y * (float)(1ull << 60));

		off = fmaxf(off, fmaxf(x, y));
	}

	if constexpr (REGISTERS == WAY) {	/* what was computed is looked at */

		MRLANG_UNROLL
		for (unsigned i = 0; i < 16; i++)
			off += held[i].x + held[i].y;
	}

	return off;
}

/* Where a line's values lie: `rows` of P one after the other, or in columns, `across`
 * of them side by side. */
struct MRLANG_LOCAL Lines {
	unsigned to_next, to_line;

	MRLANG_DEVICE unsigned operator()(unsigned c, unsigned e) const { return c * to_line + e * to_next; }
};

/* Lines of `src` forward, the frequencies in their natural order in `dst`. */
template <class L>
MRLANG_DEVICE void row_of(cplx* smem, const cplx* table, L l, unsigned T, Lines at, const cplx* src, cplx* dst, unsigned tid, unsigned nthreads)
{
	const Row Q = laid(l.P, T);
	cplx* tile = smem + Roots::place(l.P - 1) + 1;
	const bool columns = (1 != at.to_next);

	for (unsigned k = tid; k < l.P; k += nthreads)
		smem[Roots::place(k)] = table[k];

	for (unsigned k = tid; k < l.P * T; k += nthreads) {

		const unsigned c = columns ? k % T : k / l.P, e = columns ? k / T : k % l.P;
		tile[(size_t)e * Q + c] = src[at(c, e)];
	}

	MRLANG_SYNC();
	forward(tile, Q, T, l, Roots{ smem }, l.P, tid, nthreads);

	for (unsigned k = tid; k < l.P * T; k += nthreads) {

		const unsigned c = columns ? k % T : k / l.P, e = columns ? k / T : k % l.P;
		dst[at(c, e)] = tile[(size_t)(l.bare ? e : spot(l, e)) * Q + c];
	}
}

struct MRLANG_LOCAL Plainly {
	const cplx* at;
	MRLANG_DEVICE cplx operator[](size_t k) const { return at[k]; }
};

/* Pass n of `straight`: the first from `src` and the last into `dst`, a value goes
 * through shared memory once less at either end.  L: the length read at run time, or
 * one whose numbers the compiler knows. */
template <unsigned S, bool BEGINS, bool ENDS, class L, class W>
MRLANG_DEVICE void straight_pass(cplx* tile, L l, W tw, unsigned T, Row Q, unsigned lq, const cplx* src, cplx* dst, Lines at, unsigned tid, unsigned nthreads)
{
	const unsigned run = 1u << S, q = 1u << lq, P = l.P;

	for (unsigned k = tid; k < (P >> S) * T; k += nthreads) {

		unsigned c = k / (P >> S), m = k % (P >> S);

		if (1 != at.to_next)	/* columns: neighbours in memory are neighbouring lines */
			split(k, T, &c, &m);

		const unsigned pos = m & (q - 1);
		const unsigned base = ((m >> lq) << (S + lq)) + pos;
		cplx r[1u << S];

		MRLANG_UNROLL
		for (unsigned i = 0; i < run; i++) {

			if constexpr (BEGINS)
				r[i] = src[at(c, base + (i << lq))];
			else
				r[i] = tile[(size_t)(base + (i << lq)) * Q + c];
		}

		butterfly<S>::forward(r);

		if (0 != pos) {

			cplx w[1u << S];
			butterfly<S>::powers(w, tw, pos * (P >> (S + lq)));

			MRLANG_UNROLL
			for (unsigned i = 1; i < run; i++)
				r[i] = cmul(r[i], w[i]);
		}

		if constexpr (ENDS) {	/* the frequency of place base + i: that of base, and i's own */

			const unsigned first = at(c, order(l, base)), step = (P >> S) * at.to_next;

			MRLANG_UNROLL
			for (unsigned i = 0; i < run; i++)
				dst[first + reversed(i, S) * step] = r[i];

		} else {

			MRLANG_UNROLL
			for (unsigned i = 0; i < run; i++)
				tile[(size_t)(base + (i << lq)) * Q + c] = r[i];
		}
	}

	if constexpr (!ENDS)
		MRLANG_SYNC();
}

/* The passes one by one, for a length read at run time. */
template <class W>
MRLANG_DEVICE void straight_line(cplx* tile, Length l, W tw, unsigned T, const cplx* src, cplx* dst, Lines at, unsigned tid, unsigned nthreads)
{
	const Row Q = laid(l.P, T);
	const Passes passes = passes_of(l.log2);
	unsigned left = l.log2;

	for (unsigned n = 0; n < passes.count; n++) {

		const unsigned S = passes.steps(n);

		left -= S;

#define ONE(B, E) ((3 == S) ? straight_pass<3, B, E>(tile, l, tw, T, Q, left, src, dst, at, tid, nthreads) \
		: straight_pass<4, B, E>(tile, l, tw, T, Q, left, src, dst, at, tid, nthreads))
		if (0 == n)
			ONE(true, false);
		else if (n + 1 == passes.count)
			ONE(false, true);
		else
			ONE(false, false);
#undef ONE
	}
}

/* The same for 256 (16 16) and 512 (8 8 8), every number known to the compiler. */
template <unsigned P, unsigned T, class W>
MRLANG_DEVICE void straight_known(cplx* tile, W tw, const cplx* src, cplx* dst, Lines at, unsigned tid)
{
	Length l;
	length_of(P, &l);
	const Row Q = laid(P, T);

	if constexpr (256 == P) {

		straight_pass<4, true, false>(tile, l, tw, T, Q, 4, src, dst, at, tid, 16 * T);
		straight_pass<4, false, true>(tile, l, tw, T, Q, 0, src, dst, at, tid, 16 * T);

	} else {

		straight_pass<3, true, false>(tile, l, tw, T, Q, 6, src, dst, at, tid, 64 * T);
		straight_pass<3, false, false>(tile, l, tw, T, Q, 3, src, dst, at, tid, 64 * T);
		straight_pass<3, false, true>(tile, l, tw, T, Q, 0, src, dst, at, tid, 64 * T);
	}
}

/* Where block b of T lines starts and how its lines lie, `rows` lines in all. */
MRLANG_BOTH Lines lying(unsigned P, unsigned rows, bool columns)
{
	Lines at;
	at.to_next = columns ? rows : 1;
	at.to_line = columns ? 1 : P;
	return at;
}

#ifdef __CUDACC__

#define SHARED ((size_t)96 << 10)	/* a processor's, for the blocks at work together */

/* The registers of the line kernels (lines.cuh, MRLANG_REGISTERS). */
#define REGISTERS_OF(L) __maxnreg__((std::is_same<L, Light>::value ? 64 : 128))

template <int WAY, class L>
__global__ REGISTERS_OF(L) void rounds_kernel(L l, const cplx* table, unsigned T, unsigned rounds, float* off)
{
	extern __shared__ __align__(16) unsigned char smem[];
	const float mine = rounds_of<WAY>(reinterpret_cast<cplx*>(smem), table, l, T, rounds, blockIdx.x, threadIdx.x, blockDim.x);

	/* A block's answer and not a thread's, and only of the ways that keep the values: the
	 * counter was most of the time otherwise. */
	if constexpr (FULL == WAY) {

#ifndef NO_WAITS
		if (!(mine <= 1e-3f))
			atomicAdd(off, 1.f);
#endif
	}

	if (mine == 1234.5f)	/* never, but the compiler does not know */
		*off = mine;
}

template <class L>
__global__ REGISTERS_OF(L) void row_kernel(L l, const cplx* table, unsigned T, Lines at, const cplx* src, cplx* dst)
{
	extern __shared__ __align__(16) unsigned char smem[];
	const size_t first = (size_t)blockIdx.x * T * at.to_line;
	row_of(reinterpret_cast<cplx*>(smem), table, l, T, at, src + first, dst + first, threadIdx.x, blockDim.x);
}

template <bool LEFT>
__global__ __maxnreg__(80) void straight_kernel(Length l, const cplx* table, unsigned T, Lines at, const cplx* src, cplx* dst)
{
	extern __shared__ __align__(16) unsigned char smem[];
	cplx* const all = reinterpret_cast<cplx*>(smem);
	const unsigned tid = threadIdx.x, n = blockDim.x;
	const size_t first = (size_t)blockIdx.x * T * at.to_line;

	if constexpr (LEFT) {

		straight_line(all, l, Plainly{ table }, T, src + first, dst + first, at, tid, n);

	} else {

		for (unsigned k = tid; k < l.P; k += n)
			all[Roots::place(k)] = table[k];

		MRLANG_SYNC();
		straight_line(all + Roots::place(l.P - 1) + 1, l, Roots{ all }, T, src + first, dst + first, at, tid, n);
	}
}

/* REGS: what a thread may take, for more blocks at work. */
template <unsigned P, unsigned T, unsigned REGS>
__global__ __maxnreg__(REGS) void known_kernel(const cplx* table, Lines at, const cplx* src, cplx* dst)
{
	extern __shared__ __align__(16) unsigned char smem[];
	const size_t first = (size_t)blockIdx.x * T * at.to_line;

	straight_known<P, T>(reinterpret_cast<cplx*>(smem), Plainly{ table }, src + first, dst + first, at, threadIdx.x);
}

static int answer(void)
{
	return (cudaSuccess == cudaGetLastError()) ? 0 : -3;
}

/* A launch with `room` bytes of shared memory a block: above 48 KiB a kernel has to
 * be allowed them. */
static bool allowed(const void* kernel, size_t room)
{
	return cudaSuccess == cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)room);
}

static size_t room_of(int each)
{
	const size_t room = (SHARED / each) & ~(size_t)255;

	return room;
}

template <int WAY, class L>
static int launch_rounds(L l, int T, int threads, size_t room, int blocks, int rounds, const cplx* table, float* off, cudaStream_t stream)
{
	if (!allowed((const void*)rounds_kernel<WAY, L>, room))
		return -5;

	rounds_kernel<WAY, L><<<blocks, threads, room, stream>>>(l, table, T, rounds, off);
	return answer();
}

template <class L>
static int launch_way(int way, L l, int T, int threads, size_t room, int blocks, int rounds, const cplx* table, float* off, cudaStream_t stream)
{
	switch (way) {
	case FULL: return launch_rounds<FULL>(l, T, threads, room, blocks, rounds, table, off, stream);
	case REGISTERS: return launch_rounds<REGISTERS>(l, T, threads, room, blocks, rounds, table, off, stream);
	case EXCHANGE: return launch_rounds<EXCHANGE>(l, T, threads, room, blocks, rounds, table, off, stream);
	case WAITS: return launch_rounds<WAITS>(l, T, threads, room, blocks, rounds, table, off, stream);
	}

	return -1;
}

/* `each` blocks to a processor, held to it by the shared memory they ask for. */
extern "C" MRLANG_SHARED int alone_rounds(int way, int P, int T, int threads, int each, int blocks, int rounds, const cplx* table, float* off, void* stream)
{
	Length l;
	const size_t room = room_of(each);

	if (!length_of(P, &l))
		return -1;

	if (sizeof(cplx) * values_of(P, T) > room)
		return -2;

	if ((FULL != way) && ((1 != l.odd) || (l.log2 / ((l.log2 + 3) / 4) < 3)))
		return -2;

	if (is_light(l)) {

		Light k;
		static_cast<Length&>(k) = l;
		return launch_way(way, k, T, threads, room, blocks, rounds, table, off, (cudaStream_t)stream);
	}

	Heavy k;
	static_cast<Length&>(k) = l;
	return launch_way(way, k, T, threads, room, blocks, rounds, table, off, (cudaStream_t)stream);
}

/* `straight`: 0 through a tile as the line kernels do it, 1 the first and the last pass
 * between the cache and registers, 2 so with the table left in the cache too. */
template <class L>
static int launch_row(L l, int T, int threads, int rows, int straight, bool columns, int times, const cplx* table, const cplx* src, cplx* dst, cudaStream_t stream)
{
	const size_t room = sizeof(cplx) * values_of(l.P, T);
	const Lines at = lying(l.P, rows, columns);

	if (room > ((size_t)48 << 10))
		return -2;

	for (int n = 0; n < times; n++) {

		if (0 == straight)
			row_kernel<L><<<rows / T, threads, room, stream>>>(l, table, T, at, src, dst);
		else if (1 == straight)
			straight_kernel<false><<<rows / T, threads, room, stream>>>(l, table, T, at, src, dst);
		else
			straight_kernel<true><<<rows / T, threads, room, stream>>>(l, table, T, at, src, dst);
	}

	return answer();
}

extern "C" MRLANG_SHARED int alone_row(int P, int T, int threads, int rows, int bare, int straight, int columns, int times, const cplx* table, const cplx* src, cplx* dst, void* stream)
{
	Length l;

	if (!length_of(P, &l) || ((0 != straight) && (1 != l.odd)))
		return -1;

	l.bare = bare;

	if (is_light(l)) {

		Light k;
		static_cast<Length&>(k) = l;
		return launch_row(k, T, threads, rows, straight, 0 != columns, times, table, src, dst, (cudaStream_t)stream);
	}

	Heavy k;
	static_cast<Length&>(k) = l;
	return launch_row(k, T, threads, rows, straight, 0 != columns, times, table, src, dst, (cudaStream_t)stream);
}

template <unsigned P, unsigned T, unsigned REGS>
static int launch_known(int rows, bool columns, int times, const cplx* table, const cplx* src, cplx* dst, cudaStream_t stream)
{
	const size_t room = sizeof(cplx) * ((size_t)P * (T + 1) + (P / 8) * 3 + T);

	for (int n = 0; n < times; n++)
		known_kernel<P, T, REGS><<<rows / T, (256 == P) ? 16 * T : 64 * T, room, stream>>>(table, lying(P, rows, columns), src, dst);

	return answer();
}

extern "C" MRLANG_SHARED int alone_known(int P, int T, int regs, int rows, int columns, int times, const cplx* table, const cplx* src, cplx* dst, void* stream)
{
#define CASE(p, t) \
	if ((p == P) && (t == T)) \
		return (48 == regs) ? launch_known<p, t, 48>(rows, 0 != columns, times, table, src, dst, (cudaStream_t)stream) \
			: launch_known<p, t, 80>(rows, 0 != columns, times, table, src, dst, (cudaStream_t)stream)
	CASE(256, 4); CASE(256, 8); CASE(256, 16);
	CASE(512, 1); CASE(512, 2); CASE(512, 4); CASE(512, 8);
#undef CASE
	return -2;
}

/* What a meeting of the blocks of a slice costs (`meet`, plane.cuh), with nothing
 * between: `how` 0 as it is there, 1 with a pause between two looks at the counter,
 * 2 its fences and synchronisations without the counter.  The counters of the slices
 * lie `apart` numbers from each other. */
__global__ void meet_kernel(unsigned K, unsigned times, int how, unsigned pause, unsigned apart, unsigned* counters)
{
	extern __shared__ __align__(16) unsigned char smem[];
	unsigned* const met = counters + (size_t)(blockIdx.x / K) * apart;

	smem[threadIdx.x] = 0;	/* the room is what holds the blocks to their number */

	for (unsigned n = 0; n < times; n++) {

		__threadfence();
		__syncthreads();

		if ((0 == threadIdx.x) && (2 != how)) {

			const unsigned all = (atomicAdd(met, 1u) / K + 1) * K;

			while ((int)(*(volatile unsigned*)met - all) < 0) {

				if (1 == how) {

					const unsigned from = (unsigned)clock();

					while ((unsigned)clock() - from < pause)
						;
				}
			}
		}

		__syncthreads();
		__threadfence();
	}
}

extern "C" MRLANG_SHARED int alone_meet(int K, int slices, int threads, int each, int times, int how, int pause, int apart, unsigned* counters, void* stream)
{
	unsigned blocks = (unsigned)(K * slices), k = (unsigned)K, n = (unsigned)times, p = (unsigned)pause, a = (unsigned)apart;
	void* args[] = { &k, &n, &how, &p, &a, &counters };

	if (!allowed((const void*)meet_kernel, room_of(each)))
		return -5;

	if (cudaSuccess != cudaLaunchCooperativeKernel((const void*)meet_kernel, dim3(blocks), dim3(threads), args, room_of(each), (cudaStream_t)stream)) {

		cudaGetLastError();	/* not all of them fit at once */
		return -4;
	}

	return answer();
}

/* A launch and nothing in it. */
__global__ void empty_kernel(void) {}

extern "C" MRLANG_SHARED int alone_empty(int times, void* stream)
{
	for (int n = 0; n < times; n++)
		empty_kernel<<<84, 64, 0, (cudaStream_t)stream>>>();

	return answer();
}

#else

/* c++ -x c++ -std=c++17: the same steps with one thread, for the numbers. */
extern "C" MRLANG_SHARED float alone_host(int P, int T, int rounds)
{
	Length l;
	length_of(P, &l);
	const std::vector<cplx> table = table_of(P);
	std::vector<cplx> smem(values_of(P, T));

	if (is_light(l)) {
		Light k;
		static_cast<Length&>(k) = l;
		return rounds_of<FULL>(smem.data(), table.data(), k, T, rounds, 3, 0, 1);
	}

	Heavy k;
	static_cast<Length&>(k) = l;
	return rounds_of<FULL>(smem.data(), table.data(), k, T, rounds, 3, 0, 1);
}

extern "C" MRLANG_SHARED void alone_row_host(int P, int T, int rows, int straight, int columns, const cplx* src, cplx* dst)
{
	Length l;
	length_of(P, &l);
	Light k;
	static_cast<Length&>(k) = l;
	const std::vector<cplx> table = table_of(P);
	std::vector<cplx> smem(values_of(P, T));

	for (int b = 0; b < rows / T; b++) {

		const Lines at = lying(P, rows, 0 != columns);
		const size_t first = (size_t)b * T * at.to_line;

		if (straight)
			straight_line(smem.data(), l, Plainly{ table.data() }, T, src + first, dst + first, at, 0, 1);
		else
			row_of(smem.data(), table.data(), k, T, at, src + first, dst + first, 0, 1);
	}
}

#endif

extern "C" MRLANG_SHARED void alone_table(cplx* t, int P)
{
	const std::vector<cplx> v = table_of(P);

	for (int k = 0; k < P; k++)
		t[k] = v[k];
}

#if defined(__CUDACC__) && defined(WITH_DX)
#include <cufftdx.hpp>

/* cuFFTDx's transform there and back, on values it holds in registers between. */
template <unsigned P, unsigned T, cufftdx::fft_direction D>
using Dx = decltype(cufftdx::Size<P>() + cufftdx::Precision<float>() + cufftdx::Type<cufftdx::fft_type::c2c>() + cufftdx::Direction<D>()
	+ cufftdx::FFTsPerBlock<T>() + cufftdx::SM<860>() + cufftdx::Block());

template <class F, class I>
__global__ void __launch_bounds__(F::max_threads_per_block) dx_kernel(unsigned rounds, unsigned P, float* off)
{
	extern __shared__ __align__(16) unsigned char smem[];
	typename F::value_type r[F::storage_size];

#pragma unroll
	for (unsigned i = 0; i < F::storage_size; i++) {

		const cplx v = given(threadIdx.x + i * F::stride, threadIdx.y, blockIdx.x);
		r[i].x = v.x;
		r[i].y = v.y;
	}

	float scale = (float)(1ull << 60);

	for (unsigned n = 0; n < rounds; n++) {

		F().execute(r, smem);
		I().execute(r, smem);
		scale /= (float)P;
	}

	float mine = 0.f;

#pragma unroll
	for (unsigned i = 0; i < F::elements_per_thread; i++) {

		const cplx v = given(threadIdx.x + i * F::stride, threadIdx.y, blockIdx.x);
		mine = fmaxf(mine, fmaxf(fabsf(r[i].x * scale - v.x * (float)(1ull << 60)), fabsf(r[i].y * scale - v.y * (float)(1ull << 60))));
	}

	if (!(mine <= 1e-3f))
		atomicAdd(off, 1.f);
}

/* Rows of `src` forward by cuFFTDx, from the cache into its registers and back. */
template <class F>
__global__ void __launch_bounds__(F::max_threads_per_block) dx_row_kernel(unsigned T, Lines at, const cplx* src, cplx* dst)
{
	extern __shared__ __align__(16) unsigned char smem[];
	typename F::value_type r[F::storage_size];
	const size_t first = ((size_t)blockIdx.x * T + threadIdx.y) * at.to_line;

#pragma unroll
	for (unsigned i = 0; i < F::elements_per_thread; i++) {

		const cplx v = src[first + (threadIdx.x + i * F::stride) * at.to_next];
		r[i].x = v.x;
		r[i].y = v.y;
	}

	F().execute(r, smem);

#pragma unroll
	for (unsigned i = 0; i < F::elements_per_thread; i++) {

		cplx v;
		v.x = r[i].x;
		v.y = r[i].y;
		dst[first + (threadIdx.x + i * F::stride) * at.to_next] = v;
	}
}

template <unsigned P, unsigned T>
static int dx_rows(int rows, bool columns, int times, const cplx* src, cplx* dst, cudaStream_t stream)
{
	using F = Dx<P, T, cufftdx::fft_direction::forward>;

	for (int n = 0; n < times; n++)
		dx_row_kernel<F><<<rows / T, F::block_dim, F::shared_memory_size, stream>>>(T, lying(P, rows, columns), src, dst);

	return answer();
}

extern "C" MRLANG_SHARED int alone_dx_row(int P, int T, int rows, int columns, int times, const cplx* src, cplx* dst, void* stream)
{
#define CASE(p, t) if ((p == P) && (t == T)) return dx_rows<p, t>(rows, 0 != columns, times, src, dst, (cudaStream_t)stream)
	CASE(256, 1); CASE(256, 4); CASE(256, 8);
	CASE(512, 1); CASE(512, 4); CASE(512, 8);
	CASE(384, 1); CASE(384, 4); CASE(384, 8);
#undef CASE
	return -2;
}

template <unsigned P, unsigned T>
static int dx_launch(int each, int blocks, int rounds, float* off, cudaStream_t stream)
{
	using F = Dx<P, T, cufftdx::fft_direction::forward>;
	using I = Dx<P, T, cufftdx::fft_direction::inverse>;
	const size_t room = room_of(each);

	if ((F::shared_memory_size > room) || (I::shared_memory_size > room))
		return -2;

	if (!allowed((const void*)dx_kernel<F, I>, room))
		return -5;

	dx_kernel<F, I><<<blocks, F::block_dim, room, stream>>>(rounds, P, off);
	return answer();
}

extern "C" MRLANG_SHARED int alone_dx(int P, int T, int each, int blocks, int rounds, float* off, void* stream)
{
#define CASE(p, t) if ((p == P) && (t == T)) return dx_launch<p, t>(each, blocks, rounds, off, (cudaStream_t)stream)
	CASE(256, 1); CASE(256, 4); CASE(256, 8);
	CASE(512, 1); CASE(512, 4); CASE(512, 8);
	CASE(384, 4); CASE(384, 8);
#undef CASE
	return -2;
}
#endif
