/*
 * A trial by hand: the y and x axes of a zero-filled 3-D Toeplitz normal, plane after
 * plane in the card's cache, between the two passes along z.  Today they are three
 * passes over the volume in the card's memory (y, x with the function, y back).
 *
 * As in runtime/cuda/lines/plane.cuh, the blocks of a plane have T columns of one
 * coefficient each and wait for each other at a counter.  In the place of the coils
 * are the two halves of the frequencies along y, even and odd: each is a transform
 * of length N, and their sum stays in shared memory.  Only one half goes through the
 * cache, N x N values a coefficient.
 */
#define MRLANG_LINES_MANY
#include "../../runtime/cuda/lines/lines.cuh"
#include "../../runtime/cuda/lines/planes.h"
#include "../../runtime/cuda/lines/plane.cuh"
#include <cmath>
#include <vector>

using namespace mrlang_lines;

namespace {

/* The function: pairs of coefficients, planes, halves, N, 2 N; the frequencies in
 * their natural order, the scale inside. */
template <class Real, unsigned R>
struct Function {

	const Real* f;		/* of one plane and half */
	size_t pairs;		/* values from one pair of coefficients to the next */

	MRLANG_DEVICE cplx mid(size_t g, cplx v) const { return cscale(v, widen(f[g])); }

	template <unsigned>
	MRLANG_DEVICE void mixed(size_t g, cplx* v) const
	{
		cplx out[R];

		MRLANG_UNROLL
		for (unsigned a = 0; a < R; a++)
			out[a] = czero();

		MRLANG_UNROLL
		for (unsigned a = 0; a < R; a++) {

			MRLANG_UNROLL
			for (unsigned b = 0; b <= a; b++) {

				const float w = widen(f[(a * (a + 1) / 2 + b) * pairs + g]);

				out[a] = cadd(out[a], cscale(v[b], w));

				if (a != b)
					out[b] = cadd(out[b], cscale(v[a], w));
			}
		}

		MRLANG_UNROLL
		for (unsigned a = 0; a < R; a++)
			v[a] = out[a];
	}
};

/* A half's turn at row y: exp(-2 pi i y / 2 N), from the table of the longer axis. */
struct Half {

	const cplx* turns;
	unsigned odd;

	MRLANG_DEVICE cplx at(unsigned y) const { return turns[Roots::place(y)]; }
};

struct InHalf {

	const cplx* V;
	cplx* W;
	Half h;

	MRLANG_DEVICE cplx load(size_t g, unsigned line, unsigned, unsigned) const { return h.odd ? cmul(V[g], h.at(line)) : V[g]; }
	MRLANG_DEVICE void store(size_t g, cplx v) const { W[g] = v; }
};

struct OutHalf {

	const cplx* W;
	cplx* sum;
	Half h;
	unsigned x0, T;

	MRLANG_DEVICE cplx load(size_t g) const { return W[g]; }

	MRLANG_DEVICE void store(size_t, cplx v, unsigned line, unsigned, unsigned col) const
	{
		cplx* const at = sum + line * T + (col - x0);

		*at = h.odd ? cadd(*at, cmulc(v, h.at(line))) : v;
	}
};

template <class Real>
struct Volume {

	cplx* V;		/* coefficients, planes, N, N: read and written */
	const Real* f;
	cplx* work;		/* planes at once, coefficients, N, N */
	unsigned* met;
	const cplx *t0, *t1;	/* tables of N and 2 N */
	unsigned N, planes, K, T0, T1, turns, room;
	unsigned bare;
};

/* A table's values, spread (planes.h). */
MRLANG_BOTH unsigned table_of(unsigned P) { return Roots::place(P - 1) + 1; }

/* What a block has in shared memory. */
struct Own {

	cplx *first, *second, *tile, *sum;

	template <class Real>
	MRLANG_DEVICE Own(cplx* all, const Volume<Real>& a)
		: first(all), second(all + table_of(a.N)), tile(second + table_of(2 * a.N)), sum(tile + a.room) {}
};

template <class Real, unsigned R, bool STRAIGHT, class L>
MRLANG_DEVICE void there(const Volume<Real>& a, L l0, Own o, cplx* W, unsigned z, unsigned half, unsigned b, unsigned tid, unsigned n)
{
	const unsigned N = a.N, across = a.K / R, own = b / across;
	const size_t NN = (size_t)N * N;
	const Geom g = { N, N, N, N, N, N, N };
	const InHalf in = { a.V + ((size_t)own * a.planes + z) * NN, W + own * NN, { o.second, half } };

	strided_tile<STRAIGHT>(g, l0, in, true, a.T0, o.tile, Roots{ o.first }, b % across, 0, tid, n);
}

template <class Real, unsigned R, bool STRAIGHT, class L>
MRLANG_DEVICE void rows(const Volume<Real>& a, L l0, L l1, Own o, cplx* W, unsigned z, unsigned half, unsigned t, unsigned tid, unsigned n)
{
	const size_t N = a.N, one = 2 * N * N;
	const Outer outer = { { l0, l1 }, 1, 0, 0 };
	const Function<Real, R> f = { a.f + (2 * (size_t)z + half) * one, 2 * a.planes * one };

	if constexpr (1 == R)
		inner_tile<STRAIGHT>(W, N, N, l1, outer, f, a.T1, o.tile, Roots{ o.second }, t, tid, n);
	else
		mixed_tile<STRAIGHT>(W, N, N, R, N * N, l1, outer, f, a.T1, o.tile, Roots{ o.second }, t, tid, n);
}

template <class Real, unsigned R, bool STRAIGHT, class L>
MRLANG_DEVICE void back(const Volume<Real>& a, L l0, Own o, const cplx* W, unsigned half, unsigned b, unsigned tid, unsigned n)
{
	const unsigned N = a.N, across = a.K / R, own = b / across, bx = b % across;
	const Geom g = { N, N, N, N, N, N, N };
	const OutHalf out = { W + own * (size_t)N * N, o.sum, { o.second, half }, bx * a.T0, a.T0 };

	strided_tile<STRAIGHT>(g, l0, out, false, a.T0, o.tile, Roots{ o.first }, bx, 0, tid, n);
}

template <class Real, unsigned R>
MRLANG_DEVICE void end(const Volume<Real>& a, Own o, unsigned z, unsigned b, unsigned tid, unsigned n)
{
	const unsigned N = a.N, across = a.K / R, own = b / across, x0 = (b % across) * a.T0;
	cplx* const to = a.V + ((size_t)own * a.planes + z) * N * N;

	for (Walk w(a.T0, tid, n); w.row < N; w.next())
		if (x0 + w.col < N)
			to[(size_t)w.row * N + x0 + w.col] = o.sum[w.row * a.T0 + w.col];
}

template <class Real>
mrlang::planes::Laid laid_out(Volume<Real>& a, unsigned R, unsigned T)
{
	const mrlang::planes::Slices slices{ a.N, a.N, a.N, 2 * a.N, R, a.planes };
	const auto way = mrlang::planes::laid(slices, T);

	a.K = way.K;
	a.T0 = way.T0;
	a.T1 = way.T1;
	a.turns = way.turns;
	a.room = (unsigned)way.tile;
	return way;
}

} // namespace

#ifdef __CUDACC__

extern __shared__ __align__(16) unsigned char smem[];

template <class Real, unsigned R, unsigned FIXED, bool STRAIGHT>
__global__ __launch_bounds__(MRLANG_PLANE_THREADS, 2) void k_volume(Volume<Real> a, Light l0, Light l1)
{
	if constexpr (0 != FIXED) {

		const unsigned bare = l0.bare;

		l0 = length_known<FIXED>();
		l1 = length_known<2 * FIXED>();
		l0.bare = l1.bare = bare;
	}

	const unsigned tid = threadIdx.x, n = blockDim.x;
	const unsigned g = blockIdx.x / a.K, b = blockIdx.x % a.K, G = gridDim.x / a.K;
	const Own o(reinterpret_cast<cplx*>(smem), a);
	cplx* const W = a.work + (size_t)g * R * a.N * a.N;
	unsigned* const met = a.met + 32 * g;

	for (unsigned k = tid; k < a.N; k += n)
		o.first[Roots::place(k)] = a.t0[k];

	for (unsigned k = tid; k < 2 * a.N; k += n)
		o.second[Roots::place(k)] = a.t1[k];

	__syncthreads();

	for (unsigned z = g; z < a.planes; z += G) {

		for (unsigned half = 0; half < 2; half++) {

			there<Real, R, STRAIGHT>(a, l0, o, W, z, half, b, tid, n);
			meet(met, a.K);

			for (unsigned t = b * a.turns; (t < (b + 1) * a.turns) && (t * a.T1 < a.N); t++) {

				rows<Real, R, STRAIGHT>(a, l0, l1, o, W, z, half, t, tid, n);
				__syncthreads();
			}

			meet(met, a.K);
			back<Real, R, STRAIGHT>(a, l0, o, W, half, b, tid, n);
			__syncthreads();
		}

		end<Real, R>(a, o, z, b, tid, n);
		__syncthreads();
	}
}

/* `groups` planes at a time, 0: as many as fit; answers how many, or what is wrong. */
template <class Real, unsigned R, unsigned FIXED, bool STRAIGHT>
int launched(Volume<Real> a, Light l0, Light l1, int T, int groups, cudaStream_t stream)
{
	const auto way = laid_out(a, R, T);
	const auto f = k_volume<Real, R, FIXED, STRAIGHT>;
	int device = 0, units = 0, each = 0;

	if (!way)
		return -2;

	cudaGetDevice(&device);
	cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount, device);

	if (   (cudaSuccess != cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)way.room))
	    || (cudaSuccess != cudaOccupancyMaxActiveBlocksPerMultiprocessor(&each, f, MRLANG_PLANE_THREADS, way.room)))
		return -(int)cudaGetLastError();

	const int most = units * each / (int)a.K;

	if ((0 == most) || (groups > most))
		return -10000 - most;

	const int G = (groups > 0) ? groups : most;

	cudaMemsetAsync(a.met, 0, 128 * (size_t)G, stream);

	const cudaError_t e = launched_together(f, G * a.K, way.room, stream, a, l0, l1);

	return (cudaSuccess == e) ? G : -(int)e;
}

/* bfloat: the function in bfloat16; known: the length in the code (192, 256). */
extern "C" MRLANG_SHARED int volume_planes(cplx* V, const void* f, cplx* work, unsigned* met, const cplx* t0, const cplx* t1,
		int N, int R, int bfloat, int known, int straight, int T, int groups, int bare, void* stream)
{
	Light l0, l1;

	if (!length_of(N, &l0) || !length_of(2 * N, &l1))
		return -1;

	l0.bare = l1.bare = bare;

	const auto on = [&](auto* fn) {

		using Real = std::remove_const_t<std::remove_pointer_t<decltype(fn)>>;

		const Volume<Real> a{ V, fn, work, met, t0, t1, (unsigned)N, 2 * (unsigned)N, 0, 0, 0, 0, 0, (unsigned)bare };

#define KIND(r, k, s) if ((r == R) && ((0 != k) == (0 != known)) && ((0 == k) || (k == N)) && (s == !!straight)) \
		return launched<Real, r, k, s>(a, l0, l1, T, groups, (cudaStream_t)stream)
		KIND(1, 0, false); KIND(1, 0, true); KIND(1, 192, true); KIND(1, 256, true);
		KIND(4, 0, false); KIND(4, 0, true); KIND(4, 192, true); KIND(4, 256, true);
#undef KIND
		return -3;
	};

	return bfloat ? on(static_cast<const __nv_bfloat16*>(f)) : on(static_cast<const float*>(f));
}

#else

/* c++ -std=c++20 -O2 -fPIC -shared -x c++ volume.cu: the same steps, block after block
 * with one thread each, for the numbers. */
template <class Real, unsigned R, bool STRAIGHT>
static void on_host(Volume<Real> a, Light l0, Light l1, int T)
{
	const auto way = laid_out(a, R, T);
	std::vector<std::vector<cplx>> smem(a.K, std::vector<cplx>(way.room / 8 + 1));

	for (auto& s : smem) {

		const Own o(s.data(), a);

		for (unsigned k = 0; k < a.N; k++)
			o.first[Roots::place(k)] = a.t0[k];

		for (unsigned k = 0; k < 2 * a.N; k++)
			o.second[Roots::place(k)] = a.t1[k];
	}

	const auto each = [&](auto f) {
		for (unsigned b = 0; b < a.K; b++)
			f(b, Own(smem[b].data(), a));
	};

	for (unsigned z = 0; z < a.planes; z++) {

		for (unsigned half = 0; half < 2; half++) {

			each([&](unsigned b, Own o) { there<Real, R, STRAIGHT>(a, l0, o, a.work, z, half, b, 0, 1); });
			each([&](unsigned b, Own o) {
				for (unsigned t = b * a.turns; (t < (b + 1) * a.turns) && (t * a.T1 < a.N); t++)
					rows<Real, R, STRAIGHT>(a, l0, l1, o, a.work, z, half, t, 0, 1);
			});
			each([&](unsigned b, Own o) { back<Real, R, STRAIGHT>(a, l0, o, a.work, half, b, 0, 1); });
		}

		each([&](unsigned b, Own o) { end<Real, R>(a, o, z, b, 0, 1); });
	}
}

extern "C" MRLANG_SHARED int volume_host(cplx* V, const float* f, cplx* work, const cplx* t0, const cplx* t1, int N, int R, int planes, int straight, int T)
{
	Light l0, l1;

	if (!length_of(N, &l0) || !length_of(2 * N, &l1))
		return -1;

	const Volume<float> a{ V, f, work, nullptr, t0, t1, (unsigned)N, (unsigned)planes, 0, 0, 0, 0, 0, 0 };

	if (1 == R)
		straight ? on_host<float, 1, true>(a, l0, l1, T) : on_host<float, 1, false>(a, l0, l1, T);
	else
		straight ? on_host<float, 4, true>(a, l0, l1, T) : on_host<float, 4, false>(a, l0, l1, T);

	return 0;
}
#endif
