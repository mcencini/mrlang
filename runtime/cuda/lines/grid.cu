/* The trips of grid.cuh that hold nothing of the product. */
#include "grid.cuh"

#ifdef MRLANG_LINES_CUBE

namespace mrlang_lines MRLANG_LOCAL {

/* Zeros where samples will be spread. */
__global__ void grid_clear_kernel(Grid a, cplx* grid)
{
	const unsigned N = a.N[2], y = blockIdx.x % a.N[1], z = blockIdx.x / a.N[1];

	for (unsigned x = threadIdx.x; x < N; x += blockDim.x)
		if (a.seen(z, y, x))
			grid[(size_t)blockIdx.x * N + x] = czero();
}

bool grid_clear(const Grid& a, cplx* grid, cudaStream_t stream)
{
	const unsigned threads = std::min((0 != tune().threads) ? tune().threads : 128u, 128u);

	grid_clear_kernel<<<a.N[1] * a.N[0], threads, 0, stream>>>(a, grid);
	return true;
}

unsigned grid_split(const Grid& a, bool there)
{
	const size_t most = cube_most();
	unsigned best = 0;

	if (0 != tune().slabs)
		return 0;

	for (unsigned v = 8; v <= 10; v++) {

		const unsigned w = a.N[1] / v;

		if ((0 == a.N[1] % v) && grid_of_length<20, 24, 25, 27, 30, 32>(w, [](auto) { return true; })
				&& (shared_of(a.N[0], v * FEW) <= most) && (shared_of(a.N[2], w) <= most) && (there || (0 == best)))
			best = v;
	}

	/* Without `touched` most ways back lose by it, some 4 % (A40, 160^3, 200^3, 300^3). */
	if (!there && (nullptr == a.touched) && ((8 != best) || (a.N[1] / best < 27)))
		return 0;

	return best;
}

bool grid_rows_there(const Grid& a, cplx* grid, cudaStream_t s)
{
	const unsigned v = grid_split(a, true);

	if (0 == v)
		return launch_grid_lines<1, true>(a, Between{}, grid, s) && launch_grid_lines<2, true>(a, Between{}, grid, s);

	return grid_of_length<20, 24, 25, 27, 30, 32>(a.N[1] / v, [&](auto n) { return launch_grid_trip<decltype(n)::value, false, true>(a, Between{}, grid, s); });
}

bool grid_columns_back(const Grid& a, cplx* grid, cudaStream_t s)
{
	const unsigned v = grid_split(a, false);

	if (0 == v)
		return launch_grid_lines<2, false>(a, Between{}, grid, s) && launch_grid_lines<1, false>(a, Between{}, grid, s);

	return grid_of_length<8, 9, 10>(v, [&](auto n) { return launch_grid_trip<decltype(n)::value, true, false>(a, Between{}, grid, s); });
}

/* The least grid taken where the image fills more than a third of it. */
#ifndef MRLANG_GRID_LEAST
#define MRLANG_GRID_LEAST ((size_t)1 << 21)
#endif

bool grid_of(const size_t* n, const int64_t* N, const unsigned* touched, Grid* a)
{
	/* Public dimensions are untrusted. Bound both products before forming
	 * them, including the signed fine-grid volume. */
	for (int d = 0; d < 3; d++)
		if ((N[d] < 2) || (N[d] > 1024) || (n[d] < 2) || (n[d] > (size_t)N[d]))
			return false;

	const size_t all = (size_t)(N[0] * N[1] * N[2]);

	if ((all < MRLANG_GRID_LEAST) && (3 * n[0] * n[1] * n[2] > all))
		return false;

	for (int d = 0; d < 3; d++) {

		Length l;

		if (!length_of((unsigned)N[d], &l) || !is_light(l)
				|| (0 == tile_of((unsigned)N[d])) || (nullptr == twiddles((unsigned)N[d])))
			return false;

		a->n[d] = (unsigned)n[d];
		a->N[d] = (unsigned)N[d];
		a->len[d] = Light{ l };
	}

	a->touched = touched;
	return true;
}

/* Like the stream in support.cu, this one-shot descriptor belongs to the
 * submitting thread. Another caller can publish before this one launches. */
static thread_local const MrlangSamples* given = nullptr;

const MrlangSamples* samples_given(void)
{
	const MrlangSamples* const s = given;

	given = nullptr;
	return s;
}

} // namespace mrlang_lines

/* Whether kernels take images of n on grids of N, (z, y, x) both. */
extern "C" int mrlang_lines_grid_takes(const int64_t* n, const int64_t* N)
{
	const size_t image[3] = { (size_t)n[0], (size_t)n[1], (size_t)n[2] };
	mrlang_lines::Grid a;

	return mrlang_lines::grid_of(image, N, nullptr, &a);
}

/* The samples between the transforms of the next kernel, which must have some. */
extern "C" void mrlang_lines_samples(const void* samples) { mrlang_lines::given = (const MrlangSamples*)samples; }

#endif
