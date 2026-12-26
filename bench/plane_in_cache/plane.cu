/*
 * A trial by hand (docs/design/limits.md, "Where to push", 1): the normal operator
 * of Cartesian lines, sum_c conj(S_c) F^H M F S_c for every plane along the readout,
 * in one launch that goes over the card's memory once.
 *
 * K blocks share a plane.  Each has T columns of it for good and keeps their sum over
 * the coils in its own shared memory (and, by KEEP, the coil's map and the image), so
 * between the blocks goes nothing but the half-done transform of one coil, 512 KiB
 * at 256 x 256, which stays in the card's cache.  Coils follow one another; blocks
 * of a plane wait for each other twice a coil at a counter.  That needs all of
 * them on the card at once, which a cooperative launch promises.
 *
 * The transform and how its tiles lie are the line kernels' (runtime/cuda/lines).
 */
#include "../../runtime/cuda/lines/transform.h"

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include <cmath>
#include <vector>

using namespace mrlang_lines;

namespace {

struct Plane {

	cplx* out;
	const cplx* image;	/* planes, P, P */
	const cplx* maps;	/* coils, planes, P, P */
	const float* mask;	/* P, P, zero frequency first, with the scale */
	cplx* work;		/* groups, P, P */
	unsigned* met;		/* groups, 32 apart */
	const cplx* table;
	unsigned coils, planes, K, T;
};

/* What a block has in shared memory. */
struct Own {

	cplx *tile, *sum, *map, *image;
};

/* lines.cuh's row_across and row_along */
MRLANG_DEVICE Row across(unsigned T) { return Row(T, (T > 1) ? T / 2 : 1); }
MRLANG_DEVICE Row along(unsigned P, unsigned T) { return Row(T, ((P - 1) / 16 + (P - 1) / 8 * 3 + T <= P) ? 3 : 0); }

MRLANG_BOTH unsigned roots_of(unsigned P) { return P - 1 + ((P - 1) >> 4) + 1; }
MRLANG_BOTH unsigned tile_of(unsigned P, unsigned T) { return P * T + P / 8 * ((T > 5) ? T / 2 : 3); }

MRLANG_BOTH unsigned shared_of(unsigned P, unsigned T, int keep) { return roots_of(P) + tile_of(P, T) + (1 + keep) * P * T; }

MRLANG_DEVICE Own own_of(cplx* smem, unsigned P, unsigned T, int keep)
{
	Own o;
	o.tile = smem + roots_of(P);
	o.sum = o.tile + tile_of(P, T);
	o.map = o.sum + P * T;
	o.image = o.map + P * T;
	return o;
}

/* A plane begins: nothing summed, the image fetched where it is kept. */
template <int KEEP>
MRLANG_DEVICE void begin(const Plane& a, unsigned P, unsigned T, Own o, unsigned x, unsigned b, unsigned tid, unsigned n)
{
	const cplx* in = a.image + (size_t)x * P * P + b * T;

	for (unsigned k = tid; k < P * T; k += n) {

		o.sum[k] = czero();

		if (KEEP >= 2)
			o.image[k] = in[(size_t)(k / T) * P + k % T];
	}
}

/* Columns: the coil's image, transformed, to the work plane. */
template <int KEEP>
MRLANG_DEVICE void there(const Plane& a, Light l, unsigned T, Roots tw, Own o, cplx* W, unsigned x, unsigned c, unsigned b, unsigned tid, unsigned n)
{
	const unsigned P = l.P;
	const Row Q = across(T);
	const cplx* in = a.image + (size_t)x * P * P + b * T;
	const cplx* map = a.maps + ((size_t)c * a.planes + x) * P * P + b * T;

	for (unsigned k = tid; k < P * T; k += n) {

		const unsigned j = k / T, i = k % T;
		const size_t g = (size_t)j * P + i;
		const cplx s = map[g];

		if (KEEP >= 1)
			o.map[k] = s;

		o.tile[(size_t)j * Q + i] = cmul((KEEP >= 2) ? o.image[k] : in[g], s);
	}

	MRLANG_SYNC();
	forward(o.tile, Q, T, l, tw, P, tid, n);

	for (unsigned k = tid; k < P * T; k += n)
		W[(size_t)(k / T) * P + b * T + k % T] = o.tile[(size_t)(k / T) * Q + k % T];
}

struct Weigh {

	const float* mask;
	MRLANG_DEVICE cplx mid(size_t g, cplx v) const { return cscale(v, mask[g]); }
};

/* Rows: there, the pattern, and back. */
MRLANG_DEVICE void rows(const Plane& a, Light l, unsigned T, Roots tw, Own o, cplx* W, unsigned b, unsigned tid, unsigned n)
{
	const unsigned P = l.P;
	const Row Q = along(P, T);
	cplx* const w = W + (size_t)b * T * P;

	for (unsigned k = tid; k < P * T; k += n)
		o.tile[(size_t)(k % P) * Q + k / P] = w[k];

	MRLANG_SYNC();
	there_and_back(o.tile, Q, T, l, tw, P, 0, T, tid, n, [&](unsigned c) { return (size_t)order(l, b * T + c) * P; }, Weigh{ a.mask });

	for (unsigned k = tid; k < P * T; k += n)
		w[k] = o.tile[(size_t)(k % P) * Q + k / P];
}

/* Columns back, times the map's conjugate, added up. */
template <int KEEP>
MRLANG_DEVICE void back(const Plane& a, Light l, unsigned T, Roots tw, Own o, const cplx* W, unsigned x, unsigned c, unsigned b, unsigned tid, unsigned n)
{
	const unsigned P = l.P;
	const Row Q = across(T);
	const cplx* map = a.maps + ((size_t)c * a.planes + x) * P * P + b * T;

	for (unsigned k = tid; k < P * T; k += n)
		o.tile[(size_t)(k / T) * Q + k % T] = W[(size_t)(k / T) * P + b * T + k % T];

	MRLANG_SYNC();
	inverse(o.tile, Q, T, l, tw, P, tid, n);

	for (unsigned k = tid; k < P * T; k += n) {

		const cplx s = (KEEP >= 1) ? o.map[k] : map[(size_t)(k / T) * P + k % T];
		o.sum[k] = cadd(o.sum[k], cmulc(o.tile[(size_t)(k / T) * Q + k % T], s));
	}
}

MRLANG_DEVICE void end(const Plane& a, unsigned P, unsigned T, Own o, unsigned x, unsigned b, unsigned tid, unsigned n)
{
	cplx* out = a.out + (size_t)x * P * P + b * T;

	for (unsigned k = tid; k < P * T; k += n)
		out[(size_t)(k / T) * P + k % T] = o.sum[k];
}

std::vector<cplx> table_of(unsigned P)
{
	std::vector<cplx> t(P);

	for (unsigned k = 0; k < P; k++) {

		t[k].x = (float)std::cos(2. * M_PI * k / P);
		t[k].y = (float)-std::sin(2. * M_PI * k / P);
	}

	return t;
}

#ifdef __CUDACC__

/* All blocks of a plane have written what the others read next. */
__device__ __forceinline__ void meet(unsigned* met, unsigned K)
{
	__threadfence();
	__syncthreads();

	if (0 == threadIdx.x) {

		const unsigned n = atomicAdd(met, 1u);
		const unsigned all = (n / K + 1) * K;

		while ((int)(*(volatile unsigned*)met - all) < 0)
			;
	}

	__syncthreads();
	__threadfence();	/* nothing of the plane as the first level cache had it */
}

extern __shared__ __align__(16) char smem[];

template <unsigned T, int KEEP, unsigned THREADS, unsigned EACH>
__global__ void __launch_bounds__(THREADS, EACH) k_plane(Plane a, Light l)
{
	const unsigned P = l.P, tid = threadIdx.x, n = THREADS;
	const unsigned g = blockIdx.x / a.K, b = blockIdx.x % a.K, G = gridDim.x / a.K;
	cplx* const all = reinterpret_cast<cplx*>(smem);
	const Roots tw{ all };
	const Own o = own_of(all, P, T, KEEP);
	cplx* const W = a.work + (size_t)g * P * P;

	for (unsigned k = tid; k < P; k += n)
		all[Roots::place(k)] = a.table[k];

	for (unsigned x = g; x < a.planes; x += G) {

		begin<KEEP>(a, P, T, o, x, b, tid, n);

		for (unsigned c = 0; c < a.coils; c++) {

			MRLANG_SYNC();
			there<KEEP>(a, l, T, tw, o, W, x, c, b, tid, n);
			meet(a.met + 32 * g, a.K);
			rows(a, l, T, tw, o, W, b, tid, n);
			meet(a.met + 32 * g, a.K);
			back<KEEP>(a, l, T, tw, o, W, x, c, b, tid, n);
		}

		MRLANG_SYNC();
		end(a, P, T, o, x, b, tid, n);
		MRLANG_SYNC();
	}
}

/* EACH: blocks a processor is to hold, which limits the registers.
 * `groups` planes at a time, 0: as many as fit on the card; answers how many. */
template <unsigned T, int KEEP, unsigned THREADS, unsigned EACH>
int launched(Plane a, Light l, int groups, cudaStream_t stream)
{
	const size_t room = sizeof(cplx) * shared_of(l.P, T, KEEP);
	const auto f = k_plane<T, KEEP, THREADS, EACH>;
	int device, units, each = 0;

	cudaGetDevice(&device);
	cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount, device);
	cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)room);

	if (cudaSuccess != cudaOccupancyMaxActiveBlocksPerMultiprocessor(&each, f, THREADS, room))
		return -(int)cudaGetLastError();

	const int most = units * each / (int)a.K;

	if ((0 == most) || (groups > most))
		return -10000 - most;

	const int G = (groups > 0) ? groups : most;

	cudaMemsetAsync(a.met, 0, 128 * (size_t)G, stream);

	void* args[] = { &a, &l };
	const cudaError_t e = cudaLaunchCooperativeKernel((const void*)f, dim3(G * a.K), dim3(THREADS), args, room, stream);

	return (cudaSuccess == e) ? G : -(int)e;
}

#endif

} // namespace

#ifdef __CUDACC__

/* The table, and room for the work planes and the counters: `work` holds
 * 128 (P P + 16) values. */
extern "C" MRLANG_SHARED int plane_normal(cplx* out, const cplx* image, const cplx* maps, const float* mask, cplx* work, const cplx* table,
		int coils, int planes, int P, int T, int keep, int threads, int each, int groups, int bare, void* stream)
{
	Light l;

	if (!length_of(P, &l) || (0 != P % T))
		return -1;

	l.bare = bare;	/* what the traffic and the waiting cost alone */

	Plane a{ out, image, maps, mask, work, reinterpret_cast<unsigned*>(work + (size_t)128 * P * P), table,
		(unsigned)coils, (unsigned)planes, (unsigned)(P / T), (unsigned)T };

#define KIND(t, k, n, e) if ((t == T) && (k == keep) && (n == threads) && (e == each)) return launched<t, k, n, e>(a, l, groups, (cudaStream_t)stream)
	KIND(8, 0, 256, 2); KIND(8, 1, 256, 2); KIND(8, 2, 256, 1); KIND(8, 0, 256, 4);
	KIND(4, 0, 128, 4); KIND(4, 1, 128, 4); KIND(4, 2, 128, 4); KIND(4, 2, 256, 2);
	KIND(16, 0, 256, 1); KIND(16, 0, 256, 2);
#undef KIND
	return -2;
}

extern "C" MRLANG_SHARED void plane_table(cplx* t, int P)
{
	const std::vector<cplx> v = table_of(P);
	for (int k = 0; k < P; k++)
		t[k] = v[k];
}

#else

/* c++ -std=c++20 -O2 -fPIC -shared -x c++ plane.cu -o plane_host.so
 * The same steps, block after block with one thread each: the numbers, not the order. */
template <int KEEP>
static void on_host(Plane a, Light l)
{
	const unsigned P = l.P, T = a.T;
	const std::vector<cplx> table = table_of(P);
	std::vector<std::vector<cplx>> smem(a.K, std::vector<cplx>(shared_of(P, T, KEEP)));
	std::vector<cplx> W((size_t)P * P);

	for (auto& s : smem)
		for (unsigned k = 0; k < P; k++)
			s[Roots::place(k)] = table[k];

	const auto each = [&](auto f) {
		for (unsigned b = 0; b < a.K; b++)
			f(b, Roots{ smem[b].data() }, own_of(smem[b].data(), P, T, KEEP));
	};

	for (unsigned x = 0; x < a.planes; x++) {

		each([&](unsigned b, Roots, Own o) { begin<KEEP>(a, P, T, o, x, b, 0, 1); });

		for (unsigned c = 0; c < a.coils; c++) {

			each([&](unsigned b, Roots tw, Own o) { there<KEEP>(a, l, T, tw, o, W.data(), x, c, b, 0, 1); });
			each([&](unsigned b, Roots tw, Own o) { rows(a, l, T, tw, o, W.data(), b, 0, 1); });
			each([&](unsigned b, Roots tw, Own o) { back<KEEP>(a, l, T, tw, o, W.data(), x, c, b, 0, 1); });
		}

		each([&](unsigned b, Roots, Own o) { end(a, P, T, o, x, b, 0, 1); });
	}
}

extern "C" MRLANG_SHARED int plane_host(cplx* out, const cplx* image, const cplx* maps, const float* mask, int coils, int planes, int P, int T, int keep)
{
	Light l;

	if (!length_of(P, &l) || (0 != P % T))
		return -1;

	Plane a{ out, image, maps, mask, nullptr, nullptr, nullptr, (unsigned)coils, (unsigned)planes, (unsigned)(P / T), (unsigned)T };

	(0 == keep) ? on_host<0>(a, l) : (1 == keep) ? on_host<1>(a, l) : on_host<2>(a, l);
	return 0;
}
#endif
