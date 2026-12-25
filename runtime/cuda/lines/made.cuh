/* Weights that are made where they are used: a small array taken onto the grid
 * by a matrix along each of its last three axes (`mri.expand`).  Coil maps kept as
 * k-space kernels are that, as `kernels_to_maps` (src/mrlang/_coils.py, after
 * bartorch's ops/sense.c) makes them, there for a whole coil at a time.
 *
 * A processor makes a piece of one coil's, a few places of the innermost axis
 * wide: along that axis first, which leaves few numbers, along the longest last.
 */
#ifndef MRLANG_MADE_CUH
#define MRLANG_MADE_CUH

#include "fold.cuh"

#include <algorithm>
#include <cmath>
#include <vector>

namespace mrlang_lines {

/* The arrays as the kernel is handed them: matrix a is (n[a], m[a]). */
struct Made {

	const cplx* core;	/* (coils, m[0], m[1], m[2]) */
	const cplx* by[3];
	size_t m[3];
	enum { bytes = 8 };
};

#if !defined(__CUDACC__) && defined(MRLANG_LINES_LIBRARY)

/* A matrix with its real and its imaginary parts apart.  Where row c + p is the
 * conjugate of row c - p, as the transform's are about the centre, the two come
 * out of one pass over the input: their real parts' sum plus and minus i times
 * that of their imaginary ones. */
struct Matrix {

	size_t n = 0, m = 0, centre = 0;
	std::vector<float> re, im;
	bool mirrored = true;

	Matrix(const cplx* from, size_t n_, size_t m_) : n(n_), m(m_), centre(n_ / 2), re(n_ * m_), im(n_ * m_)
	{
		for (size_t i = 0; i < n * m; i++) {

			re[i] = from[i].x;
			im[i] = from[i].y;
		}

		for (size_t i = 0; mirrored && (i < n); i++) {

			const size_t other = 2 * centre - i;

			for (size_t j = 0; (i <= 2 * centre) && (other < n) && (j < m); j++)
				if ((1e-5f * scale_of() < std::fabs(re[i * m + j] - re[other * m + j])) || (1e-5f * scale_of() < std::fabs(im[i * m + j] + im[other * m + j])))
					mirrored = false;
		}
	}

	/* Every entry of a transform is as large as its first. */
	float scale_of(void) const { return re.empty() ? 0.f : std::sqrt(re[0] * re[0] + im[0] * im[0]); }
};

/* out (n, W) = matrix * in (m, W), W neighbours side by side, V of them in
 * registers at a time; both with real and imaginary parts apart. */
template <size_t V>
void across(const Matrix& a, const float* __restrict re, const float* __restrict im, float* __restrict to_re, float* __restrict to_im, size_t W)
{
	for (size_t w = 0; w < W; w += V)
		for (size_t i = 0; i < a.n; i++) {

			const size_t other = 2 * a.centre - i;
			const bool both = a.mirrored && (i < a.centre) && (other < a.n);

			if (a.mirrored && (i > a.centre) && (i <= 2 * a.centre))	/* came with its mirror */
				continue;

			const float* const ar = a.re.data() + i * a.m;
			const float* const ai = a.im.data() + i * a.m;
			float rr[V] = {}, ri[V] = {}, ir[V] = {}, ii[V] = {};

			for (size_t j = 0; j < a.m; j++) {

				const float x = ar[j], y = ai[j];
				const float* __restrict p = re + j * W + w;
				const float* __restrict q = im + j * W + w;

				MRLANG_LANES
				for (size_t v = 0; v < V; v++) {

					rr[v] += x * p[v];
					ri[v] += x * q[v];
					ir[v] += y * p[v];
					ii[v] += y * q[v];
				}
			}

			MRLANG_LANES
			for (size_t v = 0; v < V; v++) {

				to_re[i * W + w + v] = rr[v] - ii[v];
				to_im[i * W + w + v] = ri[v] + ir[v];
			}

			if (both)
				MRLANG_LANES
				for (size_t v = 0; v < V; v++) {

					to_re[other * W + w + v] = rr[v] + ii[v];
					to_im[other * W + w + v] = ri[v] - ir[v];
				}
		}
}

/* What a thread needs to make pieces T places wide (a multiple of 8). */
struct Maker {

	const Made& from;
	const Matrix &z, &y, &x;
	size_t T;
	std::vector<float> a, b, c, along;	/* the last matrix with its places side by side */

	Maker(const Made& f, const Matrix* by, size_t T_) : from(f), z(by[0]), y(by[1]), x(by[2]), T(T_),
		a(2 * z.m * y.m * T_), b(2 * z.n * y.m * T_), c(2 * y.n * T_), along(2 * x.n * x.m)
	{
		for (size_t i = 0; i < x.n; i++)
			for (size_t j = 0; j < x.m; j++) {

				along[2 * j * x.n + i] = x.re[i * x.m + j];
				along[(2 * j + 1) * x.n + i] = x.im[i * x.m + j];
			}
	}

	void apply(const Matrix& by, std::vector<float>& in, size_t at, size_t in_half, std::vector<float>& out, size_t W) const
	{
		const float* const re = in.data() + at;
		float* const to = out.data();

		if (0 == W % 16)
			across<16>(by, re, re + in_half, to, to + by.n * W, W);
		else
			across<8>(by, re, re + in_half, to, to + by.n * W, W);
	}

	/* The coil's piece at the `n` places from `x0` on: (n[0], n[1], T). */
	void make(size_t coil, size_t x0, size_t n, cplx* out)
	{
		const size_t lines = z.m * y.m;
		const cplx* const core = from.core + coil * lines * x.m;

		std::fill(a.begin(), a.end(), 0.f);

		for (size_t l = 0; l < lines; l++) {

			float* const __restrict re = a.data() + l * T;
			float* const __restrict im = re + lines * T;

			for (size_t j = 0; j < x.m; j++) {

				const cplx k = core[l * x.m + j];
				const float* const __restrict p = along.data() + j * 2 * x.n + x0;
				const float* const __restrict q = p + x.n;

				MRLANG_LANES
				for (size_t v = 0; v < n; v++) {

					re[v] += k.x * p[v] - k.y * q[v];
					im[v] += k.x * q[v] + k.y * p[v];
				}
			}
		}

		apply(z, a, 0, lines * T, b, y.m * T);

		for (size_t row = 0; row < z.n; row++) {

			apply(y, b, row * y.m * T, z.n * y.m * T, c, T);

			float* const __restrict to = (float*)(out + row * y.n * T);
			const float* const __restrict re = c.data();
			const float* const __restrict im = re + y.n * T;

			MRLANG_LANES
			for (size_t i = 0; i < y.n * T; i++) {

				to[2 * i] = re[i];
				to[2 * i + 1] = im[i];
			}
		}
	}
};

#endif

} // namespace mrlang_lines

#endif
