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

/* Bytes of a piece of the image, which a thread holds four times. */
#ifndef MRLANG_MADE_CACHE
#define MRLANG_MADE_CACHE (1024 * 1024)
#endif

/* The arrays as the kernel is handed them: matrix a is (n[a], m[a]). */
struct Made {

	const cplx* core;	/* (coils, m[0], m[1], m[2]) */
	const cplx* by[3];
	size_t m[3];
	const float* scale;	/* a real image that all maps are multiplied by, or none */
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

/* Coil maps as their arrays, with the matrices once for all threads. */
struct MadeOf {

	Made from;
	Matrix by[3];

	MadeOf(const Made& m, const size_t* n) : from(m), by{ Matrix(m.by[0], n[0], m.m[0]), Matrix(m.by[1], n[1], m.m[1]), Matrix(m.by[2], n[2], m.m[2]) } {}
};

/* A regular pattern (fold.cuh) a few places of the readout at a time: these of
 * the image are taken out, every coil's maps of them are made and all short lines
 * go through these, and what they add up to is put back. */
inline int fold_normal(const Folded& f, const Made& m)
{
	const size_t n[3] = { f.N[0], f.N[1], f.nx }, rows = n[0] * n[1];
	const size_t places = (size_t)f.second.many * f.first.many * f.P;
	const size_t threads = (size_t)mrlang_max_threads();
	size_t T = 32;

	if ((0 == m.m[0]) || (0 == m.m[1]) || (0 == m.m[2]))
		return 1;

	while ((T > 8) && ((T * rows * sizeof(cplx) > MRLANG_MADE_CACHE) || (4 * threads * T > f.nx)))
		T /= 2;

	const MadeOf maps(m, n);

	over_threads((f.nx + T - 1) / T, [&](size_t begin, size_t end) {

		const size_t held = places * T;
		std::vector<cplx> room(4 * rows * T + T * ((size_t)f.second.many * f.P + 1)), phases(f.rows * places);
		std::vector<size_t> place(f.rows * places);
		cplx *const in = room.data(), *const out = in + rows * T, *const image = out + rows * T, *const made = image + rows * T;
		Maker maker(maps.from, maps.by, T);
		Folded part = f;

		part.src = image;
		part.dst = image;
		part.nx = T;
		part.coils = 1;
		part.adds = false;

		const auto piece = [&](unsigned row, size_t wide) {

			return FoldedPiece{ part, row, 0, wide, place.data() + row * places, phases.data() + row * places, in + row * held, out + row * held };
		};

		for (size_t at_x = begin; at_x < end; at_x++) {

			const size_t x0 = at_x * T, wide = (f.nx - x0 < T) ? f.nx - x0 : T;

			part.weights = f.weights ? f.weights + x0 * f.apart[2] : nullptr;

			for (size_t r = 0; r < rows; r++) {

				memcpy((void*)(image + r * T), f.src + r * f.nx + x0, sizeof(cplx) * wide);

				if (m.scale)
					weighted(image + r * T, m.scale + r * f.nx + x0, 1, wide);
			}

			for (unsigned row = 0; row < f.rows; row++)
				piece(row, wide).take();

			for (size_t coil = 0; coil < f.coils; coil++) {

				maker.make(coil, x0, wide, made);

				for (unsigned row = 0; row < f.rows; row++)
					piece(row, wide).coil(Maps{ made, 0 }, 0, made + rows * T);
			}

			for (unsigned row = 0; row < f.rows; row++)
				piece(row, wide).put_down();

			for (size_t r = 0; r < rows; r++) {

				cplx* const __restrict to = f.dst + r * f.nx + x0;
				cplx* const __restrict from = image + r * T;

				if (m.scale)
					weighted(from, m.scale + r * f.nx + x0, 1, wide);

				for (size_t x = 0; x < wide; x++)
					put(to, x, f.adds ? cadd(at(to, x), at(from, x)) : at(from, x));
			}
		}
	});

	return 0;
}

#endif

} // namespace mrlang_lines

#endif
