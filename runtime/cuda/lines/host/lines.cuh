/*
 * Host stand-in for ../lines.cuh: the same names, with every pass run as
 * plain loops on the CPU and the transform of a line taken by its
 * definition.  It lets the kernels the compiler writes (mri-emit-lines) be
 * compiled and checked where there is no card: what a pass reads, where it
 * writes and what the generated functors do are the same code; only the
 * staging through shared memory and cuFFTDx are absent.  For tests, not for
 * use: a transform here costs P^2.
 */
#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#define __device__
#define cudaSuccess 0

typedef void* cudaStream_t;

struct __nv_bfloat16 { uint16_t bits; };

namespace mrlang_lines {

struct cplx { float x, y; };

inline cplx cmul(cplx a, cplx b) { return { a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x }; }
inline cplx cmulc(cplx a, cplx b) { return { a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y }; }
inline cplx cscale(cplx a, float s) { return { a.x * s, a.y * s }; }
inline cplx cadd(cplx a, cplx b) { return { a.x + b.x, a.y + b.y }; }
inline cplx czero(void) { return { 0.f, 0.f }; }
inline float widen(float w) { return w; }

inline float widen(__nv_bfloat16 w)
{
	uint32_t u = (uint32_t)w.bits << 16;
	float f;
	memcpy(&f, &u, sizeof f);
	return f;
}

struct Geom {

	size_t nx;
	size_t S_in, O_in;
	size_t S_out, O_out;
	unsigned n_in, n_out;
};

/* The transform of `line` at its own length, by its definition. */
inline void transform(std::vector<cplx>& line, int sign)
{
	const size_t P = line.size();
	std::vector<cplx> out(P);
	const double step = sign * 2. * 3.14159265358979323846 / (double)P;

	for (size_t k = 0; k < P; k++) {

		std::complex<double> sum = 0.;

		for (size_t j = 0; j < P; j++)
			sum += std::complex<double>(line[j].x, line[j].y) * std::polar(1., step * (double)((k * j) % P));

		out[k] = { (float)sum.real(), (float)sum.imag() };
	}

	line = out;
}

template <unsigned P, class Op>
bool strided(const Geom& m, Op op, size_t rows, int sign, size_t length = P)
{
	for (size_t row = 0; row < rows; row++) {

		for (size_t x = 0; x < m.nx; x++) {

			std::vector<cplx> line(length, czero());

			for (unsigned j = 0; j < m.n_in; j++)
				line[j] = op.load(x + row * m.O_in + (size_t)j * m.S_in);

			transform(line, sign);

			for (unsigned j = 0; j < m.n_out; j++)
				op.store(x + row * m.O_out + (size_t)j * m.S_out, line[j]);
		}
	}

	return true;
}

template <unsigned P, class Op>
bool pass_in(const Geom& m, Op op, cudaStream_t, size_t rows) { return strided<P, Op>(m, op, rows, -1); }

template <unsigned P, class Op>
bool pass_out(const Geom& m, Op op, cudaStream_t, size_t rows) { return strided<P, Op>(m, op, rows, +1); }

template <unsigned P, class Op>
bool pass_inner(cplx* B, size_t rows, size_t nx, Op op, cudaStream_t)
{
	for (size_t row = 0; row < rows; row++) {

		std::vector<cplx> line(P, czero());

		for (size_t e = 0; e < nx; e++)
			line[e] = B[row * nx + e];

		transform(line, -1);

		for (size_t e = 0; e < P; e++)
			line[e] = op.mid(row * P + e, line[e]);

		transform(line, +1);

		for (size_t e = 0; e < nx; e++)
			B[row * nx + e] = line[e];
	}

	return true;
}

#define MRLANG_LINES_MOST 16

/* The innermost pass with a matrix across `count` coefficients, `apart`
 * from one another: every coefficient's row transformed, `op.mix(g, v)` on
 * the `count` values at each frequency, every row transformed back. */
template <unsigned P, class Op>
bool pass_mixed(cplx* B, size_t rows, size_t nx, unsigned count, size_t apart, Op op, cudaStream_t)
{
	for (size_t row = 0; row < rows; row++) {

		std::vector<std::vector<cplx>> lines(count, std::vector<cplx>(P, czero()));

		for (unsigned b = 0; b < count; b++) {

			for (size_t e = 0; e < nx; e++)
				lines[b][e] = B[b * apart + row * nx + e];

			transform(lines[b], -1);
		}

		for (size_t e = 0; e < P; e++) {

			cplx v[MRLANG_LINES_MOST];

			for (unsigned b = 0; b < count; b++)
				v[b] = lines[b][e];

			op.mix(row * P + e, v);

			for (unsigned b = 0; b < count; b++)
				lines[b][e] = v[b];
		}

		for (unsigned b = 0; b < count; b++) {

			transform(lines[b], +1);

			for (size_t e = 0; e < nx; e++)
				B[b * apart + row * nx + e] = lines[b][e];
		}
	}

	return true;
}

struct Plain {

	const cplx* src;
	cplx* dst;

	cplx load(size_t g) const { return src[g]; }
	void store(size_t g, cplx v) const { dst[g] = v; }
};

inline bool plain_in(unsigned P, const Geom& m, Plain op, cudaStream_t, size_t rows)
{
	(void)P;
	return strided<1, Plain>(m, op, rows, -1, m.n_out);
}

inline bool plain_out(unsigned P, const Geom& m, Plain op, cudaStream_t, size_t rows)
{
	(void)P;
	return strided<1, Plain>(m, op, rows, +1, m.n_in);
}

inline void* scratch(int slot, size_t bytes)
{
	static void* held[4] = {};
	held[slot] = realloc(held[slot], bytes);
	return held[slot];
}

inline cudaStream_t stream(void) { return nullptr; }

} // namespace mrlang_lines

inline int cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t) { memset(p, v, n); return 0; }
