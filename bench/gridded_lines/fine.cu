/*
 * The transforms of a gridded product by line kernels, in place in the oversampled grid:
 * a trial against cuFFT with callbacks (runtime/cuda/nufft_fine.cuh), which moves the
 * whole grid in every pass and works in a second array of its size.
 *
 *   forward   z: image * map * scale / kernel into the columns of the grid it reaches,
 *             y: the columns of those in place, x: all rows in place
 *   adjoint   the same back, conj(map) * scale / kernel added into the image
 *
 * The grid holds its frequencies from 0 on; the image's middle is its point 0.
 */
#include "transform.h"
#ifdef __CUDACC__
#include "planes.h"
#else
#include "twiddles.h"
#endif

using namespace mrlang_lines;

struct MRLANG_LOCAL Fine {
	unsigned n, N;		/* the image's edge, the grid's */
	cplx* image;
	const cplx* map;	/* or null */
	const float* kernel;	/* the transform of the spreading kernel, by distance from the middle */
	cplx* grid;
	float scale;
	unsigned add;
};

/* Where voxel i of an axis lies in the grid, and which voxel lies at k (n and more: none). */
MRLANG_DEVICE unsigned lies(const Fine& f, unsigned i) { return (i >= f.n / 2) ? i - f.n / 2 : f.N - f.n / 2 + i; }
MRLANG_DEVICE unsigned voxel(const Fine& f, unsigned k) { const unsigned i = k + f.n / 2; return (i >= f.N) ? i - f.N : i; }
MRLANG_DEVICE float weight(const Fine& f, unsigned i) { return f.kernel[(i >= f.n / 2) ? i - f.n / 2 : f.n / 2 - i]; }

MRLANG_DEVICE Row laid(unsigned P, unsigned T, bool along)
{
	if (T >= 16)
		return Row(along ? T + 1 : T);

	return along ? Row(T, ((P - 1) / 16 + (P - 1) / 8 * 3 + T <= P) ? 3 : 0) : Row(T, (T > 1) ? T / 2 : 1);
}

enum { X = 0, Y = 1, Z = 2 };

/* Lines of one axis, T side by side along the image's x (z and y) or rows (x). */
template <unsigned AXIS, bool FWD, class L>
MRLANG_DEVICE void fine_block(const Fine& f, L l, const cplx* table, unsigned T, cplx* smem, size_t bx, size_t by, unsigned tid, unsigned nthreads)
{
	const unsigned N = f.N, n = f.n;
	const Row Q = laid(N, T, X == AXIS);
	cplx* const tile = smem + Roots::place(N - 1) + 1;
	const Roots turns{ smem };
	const size_t row = N, plane = (size_t)N * N;

	for (unsigned k = tid; k < N; k += nthreads)
		smem[Roots::place(k)] = table[k];

	const unsigned x0 = (unsigned)bx * T;
	const size_t lines = (X == AXIS) ? plane : n;

	/* A place of the grid: element e of line c. */
	const auto at = [&](unsigned c, unsigned e) -> cplx* {

		if (X == AXIS)
			return f.grid + (bx * T + c) * row + e;

		const unsigned x = lies(f, x0 + c);

		return (Y == AXIS) ? f.grid + by * plane + e * row + x : f.grid + e * plane + lies(f, (unsigned)by) * row + x;
	};

	const float across = (Z == AXIS) ? f.scale / weight(f, (unsigned)by) : 1.f;

	/* What a value of the image is multiplied by, and where it lies. */
	const auto by_of = [&](unsigned c, unsigned i) { return across / (weight(f, x0 + c) * weight(f, i)); };
	const auto of = [&](unsigned c, unsigned i) { return ((size_t)i * n + by) * n + x0 + c; };

	for (unsigned k = tid; k < N * T; k += nthreads) {

		const unsigned c = (X == AXIS) ? k / N : k % T, e = (X == AXIS) ? k % N : k / T;
		const bool there = ((X == AXIS) ? bx * T : (size_t)x0) + c < lines;
		cplx v = czero();

		if (FWD) {

			const unsigned i = voxel(f, e);

			if (there && (i < n)) {

				if (Z == AXIS) {

					const size_t g = of(c, i);
					v = f.image[g];

					if (nullptr != f.map)
						v = cmul(v, f.map[g]);

					v = cscale(v, by_of(c, i));

				} else {

					v = *at(c, e);
				}
			}

			tile[(size_t)e * Q + c] = v;

		} else {

			tile[(size_t)spot(l, e) * Q + c] = there ? *at(c, e) : v;
		}
	}

	MRLANG_SYNC();

	if (FWD)
		forward(tile, Q, T, l, turns, N, tid, nthreads);
	else
		inverse(tile, Q, T, l, turns, N, tid, nthreads);

	for (unsigned k = tid; k < N * T; k += nthreads) {

		const unsigned c = (X == AXIS) ? k / N : k % T, e = (X == AXIS) ? k % N : k / T;

		if (((X == AXIS) ? bx * T : (size_t)x0) + c >= lines)
			continue;

		if (FWD) {

			*at(c, e) = tile[(size_t)spot(l, e) * Q + c];
			continue;
		}

		const unsigned i = voxel(f, e);

		if (i >= n)
			continue;

		cplx v = tile[(size_t)e * Q + c];

		if (Z != AXIS) {

			*at(c, e) = v;
			continue;
		}

		const size_t g = of(c, i);

		if (nullptr != f.map)
			v = cmulc(v, f.map[g]);

		v = cscale(v, by_of(c, i));
		f.image[g] = f.add ? cadd(v, f.image[g]) : v;
	}
}

#ifdef __CUDACC__
template <unsigned AXIS, bool FWD, class L>
__global__ __maxnreg__(64) void fine_kernel(Fine f, L l, const cplx* table, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	fine_block<AXIS, FWD>(f, l, table, T, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}
#endif

template <unsigned AXIS, bool FWD>
static int pass(const Fine& f, Light l, const cplx* table, unsigned T, unsigned threads, void* stream)
{
	const size_t across = (X == AXIS) ? ((size_t)f.N * f.N + T - 1) / T : (f.n + T - 1) / T;
	const size_t down = (X == AXIS) ? 1 : (Y == AXIS) ? f.N : f.n;
#ifdef __CUDACC__
	const size_t room = sizeof(cplx) * mrlang::planes::shared_values(f.N, T);

	if ((cudaSuccess != cudaFuncSetAttribute(fine_kernel<AXIS, FWD, Light>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)room)))
		return -1;

	fine_kernel<AXIS, FWD, Light><<<dim3((unsigned)across, (unsigned)down), threads, room, (cudaStream_t)stream>>>(f, l, table, T);
	return (int)cudaGetLastError();
#else
	std::vector<cplx> smem(8 * f.N + (size_t)(f.N + 8) * (T + 9));

	for (size_t by = 0; by < down; by++)
		for (size_t bx = 0; bx < across; bx++)
			fine_block<AXIS, FWD>(f, l, table, T, smem.data(), bx, by, 0, 1);
	return 0;
#endif
}

/* `upto`: only the first so many passes, for timing them. */
extern "C" __attribute__((visibility("default"))) int fine_transform(int n, int N, int fwd, cplx* image, const cplx* map, const float* kernel, cplx* grid,
	float scale, int add, const cplx* table, int across, int rows, int threads, int upto, void* stream)
{
	Light l;

	if (!length_of((unsigned)N, &l) || !is_light(l))
		return -3;

	const Fine f = { (unsigned)n, (unsigned)N, image, map, kernel, grid, scale, (unsigned)add };
	int bad = 0;

	if (fwd) {

		bad = pass<Z, true>(f, l, table, across, threads, stream);
		if (!bad && (upto > 1)) bad = pass<Y, true>(f, l, table, across, threads, stream);
		if (!bad && (upto > 2)) bad = pass<X, true>(f, l, table, rows, threads, stream);

	} else {

		bad = pass<X, false>(f, l, table, rows, threads, stream);
		if (!bad && (upto > 1)) bad = pass<Y, false>(f, l, table, across, threads, stream);
		if (!bad && (upto > 2)) bad = pass<Z, false>(f, l, table, across, threads, stream);
	}

	return bad;
}
