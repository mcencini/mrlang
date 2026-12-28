/* The acquired lines of a volume's k-space on a card, and the way back from them
 * (lined.cuh), compiled once for all kernels that call it.
 *
 * Two passes.  Along the phase encodes, a coil's partitions go straight from the image
 * to an array of those phase encodes that have lines, `held`: (coils, phase encodes,
 * partitions, readout).  Along the partitions, from there to the lines.  A shot has a
 * few of the phase encodes, so `held` is a fraction of a coil's k-space, and is taken
 * for a few coils at a time.
 *
 * - Maps: the first pass is one from the image, and the coils of one place follow each
 *   other, so that the image comes from the card's memory once and then from its cache.
 * - Maps, and phase encodes that all lie `step` apart: the pieces of a line fall on each
 *   other before a transform that is as many times shorter (`Folding` of lined.cuh, for
 *   the processor).  A block has its part of the image in shared memory for all coils, and
 *   on the way back their sum.  This is `k_halve` and `k_unfold` of runtime/cuda/shots.cu
 *   with a fast transform in the place of the small matrix.
 * - Maps kept as k-space kernels: a block transforms the image once.  A coil's value at
 *   a phase encode is a sum over its kernel's few frequencies of that spectrum, which
 *   stays in shared memory while the coils pass; no map is made.  This is `k_meet` and
 *   `k_part` of runtime/cuda/shots.cu, after src/csrc/ops/rows.cu of bartorch, in one
 *   block with the transform.
 *
 * What says where the lines lie is sorted on the host for every call and sent along.
 */
/* parts: 4 */
#include "lined.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>

namespace mrlang_lines MRLANG_LOCAL {

/* Bytes of `held`: as many coils as fit, but one at least. */
#ifndef MRLANG_LINED_HELD
#define MRLANG_LINED_HELD ((size_t)64 << 20)
#endif

/* The shortest transform of a line in pieces: the threads of a block share its places. */
#ifndef MRLANG_PIECES_LEAST
#define MRLANG_PIECES_LEAST 16
#endif

/* The lines by phase encode and partition: entries first[u * nz + p] to the next one. */
struct Sorted {

	const unsigned* first;
	const unsigned* line;
	const cplx* weight;	/* with the transforms' scale */
	unsigned nz, many;	/* partitions, and phase encodes that have lines */
};

/* ---------------------------------------------- along the phase encodes, with maps */

template <class Map>
struct Seen {

	cplx* image;		/* a partition of it */
	const cplx* from;
	cplx* held;		/* the first phase encode's */
	Map map;
	size_t coil, at;	/* where the partition lies in the map */
	size_t apart;		/* from phase encode to phase encode */
	const int* row;		/* which of them, or -1 */
	bool first;

	/* There */
	MRLANG_DEVICE cplx load(size_t g) const { return cmul(map(coil, at + g), from[g]); }

	MRLANG_DEVICE void store(size_t, cplx v, unsigned line, unsigned, unsigned col) const
	{
		const int u = row[line];

		if (0 <= u)
			held[(size_t)u * apart + col] = v;
	}
};

/* and back. */
template <class Map>
struct SeenBack : Seen<Map> {

	MRLANG_DEVICE cplx load(size_t, unsigned line, unsigned, unsigned col) const
	{
		const int u = this->row[line];

		return (0 <= u) ? this->held[(size_t)u * this->apart + col] : czero();
	}

	MRLANG_DEVICE void store(size_t g, cplx v) const
	{
		const cplx a = cmulc(v, this->map(this->coil, this->at + g));

		this->image[g] = this->first ? a : cadd(this->image[g], a);
	}
};

/* Coil c and partition z of a batch as image c * nz + z (`Images`). */
template <class Map, template <class> class One>
struct SeenAll {

	cplx* image;
	const cplx* from;
	cplx* held;
	Map map;
	size_t coil;
	const int* row;
	size_t rows, nx;	/* ny nx */
	unsigned nz, many;
	bool adds;

	MRLANG_DEVICE One<Map> item(size_t i, bool = true) const
	{
		const unsigned c = (unsigned)i / nz, z = (unsigned)i - c * nz;
		One<Map> one;

		one.image = image + z * rows;
		one.from = from + z * rows;
		one.held = held + ((size_t)c * many * nz + z) * nx;
		one.map = map;
		one.coil = coil + c;
		one.at = z * rows;
		one.apart = nz * nx;
		one.row = row;
		one.first = !adds && (0 == c);
		return one;
	}
};

template <class Map>
using ThereOf = SeenAll<Map, Seen>;
template <class Map>
using BackOf = SeenAll<Map, SeenBack>;

/* ---------------------------------------------- the same with evenly spaced ones */

template <class Map>
struct Pieces {

	const cplx* from;
	cplx* image;
	cplx* held;
	Map map;
	const cplx* phase;	/* (ny): of the first phase encode */
	const unsigned* spot;	/* (many): where the short transform has a phase encode */
	size_t nx;
	unsigned nz, ny, many, coil, coils;
	unsigned step;		/* pieces of a line */
	unsigned beside;	/* where shared memory is free behind the short tile */
	bool adds;
};

template <class Map, class L>
MRLANG_DEVICE void pieces_there(const Pieces<Map>& f, L l, const cplx* table, unsigned T, cplx* smem, size_t bx, unsigned z, unsigned tid, unsigned nthreads)
{
	const Row Q = row_across(T);
	const unsigned P = l.P;
	const size_t x0 = bx * T, plane = (size_t)z * f.ny * f.nx + x0;
	const unsigned live = (f.nx - x0 < T) ? (unsigned)(f.nx - x0) : T;
	cplx* const tile = staged(smem, table, l, tid, nthreads);
	cplx* const image = smem + f.beside;

	ahead(f.ny, T, tid, nthreads,
		[&](unsigned y, unsigned c) { return (c < live) ? cmul(f.from[plane + y * f.nx + c], f.phase[y]) : czero(); },
		[&](unsigned y, unsigned c, cplx v) { image[(size_t)y * T + c] = v; });

	for (unsigned c = 0; c < f.coils; c++) {

		cplx* const held = f.held + ((size_t)c * f.many * f.nz + z) * f.nx + x0;

		MRLANG_SYNC();

		for (Walk w(T, tid, nthreads); w.row < P; w.next()) {

			cplx v = czero();

			for (unsigned s = 0; (w.col < live) && (s < f.step); s += MRLANG_AHEAD) {

				cplx m[MRLANG_AHEAD];

				MRLANG_UNROLL
				for (unsigned i = 0; i < MRLANG_AHEAD; i++)
					m[i] = (s + i < f.step) ? f.map(f.coil + c, plane + ((s + i) * P + w.row) * f.nx + w.col) : czero();

				MRLANG_UNROLL
				for (unsigned i = 0; i < MRLANG_AHEAD; i++)
					if (s + i < f.step)
						v = cadd(v, cmul(m[i], image[(size_t)((s + i) * P + w.row) * T + w.col]));
			}

			tile[(size_t)w.row * Q + w.col] = v;
		}

		MRLANG_SYNC();
		forward(tile, Q, T, l, Roots{ smem }, P, tid, nthreads);

		for (Walk w(T, tid, nthreads); w.row < f.many; w.next())
			if (w.col < live)
				held[(size_t)w.row * f.nz * f.nx + w.col] = tile[(size_t)f.spot[w.row] * Q + w.col];
	}
}

template <class Map, class L>
MRLANG_DEVICE void pieces_back(const Pieces<Map>& f, L l, const cplx* table, unsigned T, cplx* smem, size_t bx, unsigned z, unsigned tid, unsigned nthreads)
{
	const Row Q = row_across(T);
	const unsigned P = l.P;
	const size_t x0 = bx * T, plane = (size_t)z * f.ny * f.nx + x0;
	const unsigned live = (f.nx - x0 < T) ? (unsigned)(f.nx - x0) : T;
	cplx* const tile = staged(smem, table, l, tid, nthreads);
	cplx* const sum = smem + f.beside;

	for (Walk w(T, tid, nthreads); w.row < f.ny; w.next())
		sum[(size_t)w.row * T + w.col] = czero();

	for (unsigned c = 0; c < f.coils; c++) {

		const cplx* const held = f.held + ((size_t)c * f.many * f.nz + z) * f.nx + x0;

		MRLANG_SYNC();

		for (Walk w(T, tid, nthreads); w.row < P; w.next())
			tile[(size_t)w.row * Q + w.col] = czero();

		MRLANG_SYNC();

		for (Walk w(T, tid, nthreads); w.row < f.many; w.next())
			if (w.col < live)
				tile[(size_t)f.spot[w.row] * Q + w.col] = held[(size_t)w.row * f.nz * f.nx + w.col];

		MRLANG_SYNC();
		inverse(tile, Q, T, l, Roots{ smem }, P, tid, nthreads);

		ahead(f.ny, T, tid, nthreads,
			[&](unsigned y, unsigned x) { return (x < live) ? f.map(f.coil + c, plane + y * f.nx + x) : czero(); },
			[&](unsigned y, unsigned x, cplx m) {

			cplx* const to = sum + (size_t)y * T + x;
			*to = cadd(*to, cmulc(tile[(size_t)(y % P) * Q + x], m));
		});
	}

	MRLANG_SYNC();

	for (Walk w(T, tid, nthreads); w.row < f.ny; w.next()) {

		cplx* const to = f.image + plane + w.row * f.nx + w.col;

		if (w.col >= live)
			continue;

		const cplx v = cmulc(sum[(size_t)w.row * T + w.col], f.phase[w.row]);

		*to = f.adds ? cadd(*to, v) : v;
	}
}

template <class Map, class L>
__global__ MRLANG_REGISTERS(L) void pieces_there_kernel(Pieces<Map> f, L l, const cplx* table, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	pieces_there(f, l, table, T, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

template <class Map, class L>
__global__ MRLANG_REGISTERS(L) void pieces_back_kernel(Pieces<Map> f, L l, const cplx* table, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	pieces_back(f, l, table, T, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

template <class Map, class L>
bool launch_pieces(const Pieces<Map>& f, L l, unsigned T, size_t shared, bool back)
{
	static const Room there = room_of(pieces_there_kernel<Map, L>), and_back = room_of(pieces_back_kernel<Map, L>);
	const Room room = back ? and_back : there;
	const unsigned most = room.most / 32 * 32, threads = std::min(most, filling(room.registers, shared));
	const cplx* const table = twiddles(l.P);
	const dim3 grid((unsigned)((f.nx + T - 1) / T), f.nz);

	l.bare = tune().bare;

	if (back) {
		pieces_back_kernel<Map, L><<<grid, threads, shared, stream()>>>(f, l, table, T);
	} else {
		pieces_there_kernel<Map, L><<<grid, threads, shared, stream()>>>(f, l, table, T);
	}

	return cudaSuccess == cudaGetLastError();
}

/* ---------------------------------------------- along the partitions */

struct ToLines {

	const cplx* held;
	cplx* lines;
	size_t between[2];
	Sorted s;

	MRLANG_DEVICE cplx load(size_t g) const { return held[g]; }

	MRLANG_DEVICE void store(size_t, cplx v, unsigned p, unsigned row, unsigned col) const
	{
		const unsigned c = row / s.many, u = row - c * s.many;

		for (unsigned e = s.first[u * s.nz + p]; e < s.first[u * s.nz + p + 1]; e++)
			lines[c * between[0] + s.line[e] * between[1] + col] = cmul(v, s.weight[e]);
	}
};

struct FromLines {

	cplx* held;
	const cplx* lines;
	size_t between[2];
	Sorted s;

	MRLANG_DEVICE cplx load(size_t, unsigned p, unsigned row, unsigned col) const
	{
		const unsigned c = row / s.many, u = row - c * s.many;
		cplx v = czero();

		for (unsigned e = s.first[u * s.nz + p]; e < s.first[u * s.nz + p + 1]; e++)
			v = cadd(v, cmulc(lines[c * between[0] + s.line[e] * between[1] + col], s.weight[e]));

		return v;
	}

	MRLANG_DEVICE void store(size_t g, cplx v) const { held[g] = v; }
};

/* There and back: a place of k-space by the squares of its lines' weights. */
struct Squared {

	const cplx* held;
	const float* squares;	/* (phase encodes, partitions) */
	unsigned nz, many;

	MRLANG_DEVICE cplx load(size_t g) const { return held[g]; }

	MRLANG_DEVICE cplx mid(size_t, cplx v, unsigned p, unsigned row, unsigned) const
	{
		return cscale(v, squares[row % many * nz + p]);
	}
};

struct Rows {

	cplx* held;

	MRLANG_DEVICE void store(size_t g, cplx v) const { held[g] = v; }
};

using SquaredRows = Both<Squared, Rows>;

/* The same with a matrix (partitions, n[0]) in the place of the transform: a sum over
 * the volume's few slices for every line, */
struct Slices {

	const cplx* matrix;
	const unsigned* at;	/* the phase encode of an entry and its partition, */
	const unsigned* partition;
	const unsigned* of;	/* and where a phase encode's entries begin */
	Sorted s;
	unsigned count, nx;	/* entries */
};

struct AcrossLines {

	Slices a;
	const cplx* held;
	cplx* lines;
	size_t between[2];

	MRLANG_DEVICE cplx load(size_t g) const
	{
		const unsigned l = (unsigned)g / a.nx, x = (unsigned)g - l * a.nx, c = l / a.count, e = l - c * a.count;
		const cplx* const row = held + ((size_t)(c * a.s.many + a.at[e]) * a.s.nz) * a.nx + x;
		const cplx* const m = a.matrix + (size_t)a.partition[e] * a.s.nz;
		cplx v = czero();

		for (unsigned z = 0; z < a.s.nz; z++)
			v = cadd(v, cmul(m[z], row[(size_t)z * a.nx]));

		return cmul(v, a.s.weight[e]);
	}

	MRLANG_DEVICE void store(size_t g, cplx v) const
	{
		const unsigned l = (unsigned)g / a.nx, x = (unsigned)g - l * a.nx, c = l / a.count;

		lines[c * between[0] + a.s.line[l - c * a.count] * between[1] + x] = v;
	}
};

/* and over a phase encode's lines for every slice. */
struct AcrossBack {

	Slices a;
	cplx* held;
	const cplx* lines;
	size_t between[2];

	MRLANG_DEVICE cplx load(size_t g) const
	{
		const unsigned r = (unsigned)g / a.nx, x = (unsigned)g - r * a.nx, i = r / a.s.nz, z = r - i * a.s.nz;
		const unsigned c = i / a.s.many, u = i - c * a.s.many;
		cplx v = czero();

		for (unsigned e = a.of[u]; e < a.of[u + 1]; e++) {

			const cplx w = cmul(a.matrix[(size_t)a.partition[e] * a.s.nz + z], a.s.weight[e]);

			v = cadd(v, cmulc(lines[c * between[0] + a.s.line[e] * between[1] + x], w));
		}

		return v;
	}

	MRLANG_DEVICE void store(size_t g, cplx v) const { held[g] = v; }
};

/* A line that is only padding is zero. */
struct Padding {

	cplx* lines;
	const unsigned* line;
	size_t between[2];
	unsigned count, nx;

	MRLANG_DEVICE cplx load(size_t) const { return czero(); }

	MRLANG_DEVICE void store(size_t g, cplx v) const
	{
		const unsigned l = (unsigned)g / nx, c = l / count;

		lines[c * between[0] + line[l - c * count] * between[1] + ((unsigned)g - l * nx)] = v;
	}
};

/* ---------------------------------------------- coils as k-space kernels */

/* The kernels taken onto the partitions, (coils, n[0], m[1], m[2]), each of the
 * frequencies along y by its factor (`Shifts`). */
struct OnPartitions {

	const cplx* core;
	const cplx* by;		/* (n[0], m[0]) */
	const cplx* factor;	/* (m[1]) */
	cplx* to;
	unsigned nz, mz, my, mx;

	MRLANG_DEVICE cplx load(size_t g) const
	{
		const unsigned r = (unsigned)g / mx, m = (unsigned)g - r * mx, i = r / my, k = r - i * my;
		const unsigned c = i / nz, z = i - c * nz;
		cplx v = czero();

		for (unsigned q = 0; q < mz; q++)
			v = cadd(v, cmul(core[((size_t)(c * mz + q) * my + k) * mx + m], by[(size_t)z * mz + q]));

		return cmul(v, factor[k]);
	}

	MRLANG_DEVICE void store(size_t g, cplx v) const { to[g] = v; }
};

/* What the two blocks below share, for a batch of coils. */
struct Meeting {

	const cplx* from;
	cplx* image;
	const float* scale;
	cplx* held;
	const cplx* core;	/* (coils, nz, my, mx), the batch's */
	const cplx* onto;	/* (nx, mx) */
	const unsigned* meet;	/* (many, my): the row of the tile that frequency k of a phase encode's sum has */
	const unsigned* first;	/* (chunks, ny + 1): the pairs of a row of the tile, */
	const unsigned* pairs;	/* the phase encode in its chunk << 16 | the frequency k */
	size_t nx;
	unsigned nz, ny, my, mx, many, coils;
	unsigned beside;	/* where shared memory is free behind the tile */
	unsigned chunk;		/* phase encodes staged at a time on the way back */
	bool adds;
};

/* Partition z of a coil's kernels at the block's places of the readout: (my, T). */
MRLANG_DEVICE void onto_x(const Meeting& f, unsigned c, unsigned z, size_t x0, unsigned T, cplx* line, unsigned tid, unsigned nthreads)
{
	const cplx* const core = f.core + (size_t)(c * f.nz + z) * f.my * f.mx;

	for (Walk w(T, tid, nthreads); w.row < f.my; w.next()) {

		const cplx* const row = core + w.row * f.mx;
		const cplx* const to = f.onto + (x0 + w.col) * f.mx;
		cplx v = czero();

		if (x0 + w.col < f.nx)
			for (unsigned m = 0; m < f.mx; m++)
				v = cadd(v, cmul(row[m], to[m]));

		line[w.row * T + w.col] = v;
	}
}

template <class L>
MRLANG_DEVICE void meet_block(const Meeting& f, L l, const cplx* table, unsigned T, cplx* smem, size_t bx, unsigned z, unsigned tid, unsigned nthreads)
{
	const Row Q = row_across(T);
	const size_t x0 = bx * T, plane = (size_t)z * f.ny * f.nx + x0;
	cplx* const tile = staged(smem, table, l, tid, nthreads);
	cplx* const line = smem + f.beside;

	ahead(f.ny, T, tid, nthreads, [&](unsigned j, unsigned c) {

		const size_t g = plane + j * f.nx + c;

		if (x0 + c >= f.nx)
			return czero();

		return (nullptr != f.scale) ? cscale(f.from[g], f.scale[g]) : f.from[g];

	}, [&](unsigned j, unsigned c, cplx v) { tile[(size_t)j * Q + c] = v; });

	MRLANG_SYNC();
	forward(tile, Q, T, l, Roots{ smem }, f.ny, tid, nthreads);

	for (unsigned c = 0; c < f.coils; c++) {

		cplx* const held = f.held + ((size_t)c * f.many * f.nz + z) * f.nx + x0;

		MRLANG_SYNC();
		onto_x(f, c, z, x0, T, line, tid, nthreads);
		MRLANG_SYNC();

		for (Walk w(T, tid, nthreads); w.row < f.many; w.next()) {

			const unsigned* const meet = f.meet + (size_t)w.row * f.my;
			cplx v = czero();

			if (x0 + w.col >= f.nx)
				continue;

			for (unsigned k = 0; k < f.my; k++)
				v = cadd(v, cmul(line[k * T + w.col], tile[(size_t)meet[k] * Q + w.col]));

			held[(size_t)w.row * f.nz * f.nx + w.col] = v;
		}
	}
}

template <class L>
MRLANG_DEVICE void part_block(const Meeting& f, L l, const cplx* table, unsigned T, cplx* smem, size_t bx, unsigned z, unsigned tid, unsigned nthreads)
{
	const Row Q = row_across(T);
	const size_t x0 = bx * T, plane = (size_t)z * f.ny * f.nx + x0;
	cplx* const tile = staged(smem, table, l, tid, nthreads);
	cplx* const line = smem + f.beside;
	cplx* const rows = line + f.my * T;

	for (Walk w(T, tid, nthreads); w.row < f.ny; w.next())
		tile[(size_t)w.row * Q + w.col] = czero();

	for (unsigned c = 0; c < f.coils; c++) {

		const cplx* const held = f.held + ((size_t)c * f.many * f.nz + z) * f.nx + x0;

		MRLANG_SYNC();
		onto_x(f, c, z, x0, T, line, tid, nthreads);

		for (unsigned r0 = 0, part = 0; r0 < f.many; r0 += f.chunk, part++) {

			const unsigned here = (f.many - r0 < f.chunk) ? f.many - r0 : f.chunk;
			const unsigned* const first = f.first + (size_t)part * (f.ny + 1);

			MRLANG_SYNC();

			for (Walk w(T, tid, nthreads); w.row < here; w.next())
				rows[w.row * T + w.col] = (x0 + w.col < f.nx) ? held[(size_t)(r0 + w.row) * f.nz * f.nx + w.col] : czero();

			MRLANG_SYNC();

			for (Walk w(T, tid, nthreads); w.row < f.ny; w.next()) {

				const unsigned end = first[w.row + 1];
				unsigned e = first[w.row];

				if (e == end)
					continue;

				cplx v = tile[(size_t)w.row * Q + w.col];

				for (; e < end; e++) {

					const unsigned pair = f.pairs[e];

					v = cadd(v, cmulc(rows[(pair >> 16) * T + w.col], line[(pair & 0xffffu) * T + w.col]));
				}

				tile[(size_t)w.row * Q + w.col] = v;
			}
		}
	}

	MRLANG_SYNC();
	inverse(tile, Q, T, l, Roots{ smem }, f.ny, tid, nthreads);

	for (Walk w(T, tid, nthreads); w.row < f.ny; w.next()) {

		const size_t g = plane + w.row * f.nx + w.col;

		if (x0 + w.col >= f.nx)
			continue;

		const cplx a = tile[(size_t)w.row * Q + w.col], v = (nullptr != f.scale) ? cscale(a, f.scale[g]) : a;

		f.image[g] = f.adds ? cadd(f.image[g], v) : v;
	}
}

template <class L>
__global__ MRLANG_REGISTERS(L) void meet_kernel(Meeting f, L l, const cplx* table, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	meet_block(f, l, table, T, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

template <class L>
__global__ MRLANG_REGISTERS(L) void part_kernel(Meeting f, L l, const cplx* table, unsigned T)
{
	extern __shared__ __align__(16) unsigned char smem[];
	part_block(f, l, table, T, reinterpret_cast<cplx*>(smem), blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

template <class L>
bool launch_meeting(const Meeting& f, L l, unsigned T, size_t shared, bool back)
{
	static const Room there = room_of(meet_kernel<L>), and_back = room_of(part_kernel<L>);
	const Room room = back ? and_back : there;
	const unsigned most = room.most / 32 * 32, threads = std::min(most, filling(room.registers, shared));
	const cplx* const table = twiddles(l.P);
	const dim3 grid((unsigned)((f.nx + T - 1) / T), f.nz);

	l.bare = tune().bare;

	if (back) {
		part_kernel<L><<<grid, threads, shared, stream()>>>(f, l, table, T);
	} else {
		meet_kernel<L><<<grid, threads, shared, stream()>>>(f, l, table, T);
	}

	return cudaSuccess == cudaGetLastError();
}

} // namespace mrlang_lines

#define MRLANG_KIND_meeting(OP, L) template bool mrlang_lines::launch_meeting<mrlang_lines::L>(const mrlang_lines::OP&, mrlang_lines::L, unsigned, size_t, bool);
#define MRLANG_KIND_pieces(M, L) template bool mrlang_lines::launch_pieces<M, mrlang_lines::L>(const mrlang_lines::Pieces<M>&, mrlang_lines::L, unsigned, size_t, bool);
#define MRLANG_LINED_MAPS(M) \
	MRLANG_KINDS(pieces, mrlang_lines::M) \
	MRLANG_KINDS(strided_many, mrlang_lines::ThereOf<mrlang_lines::M>) \
	MRLANG_KINDS(strided_added, mrlang_lines::BackOf<mrlang_lines::M>)

MRLANG_KINDS(meeting, Meeting)
MRLANG_LINED_MAPS(Maps)
MRLANG_LINED_MAPS(PairMaps)
MRLANG_KINDS(strided, mrlang_lines::ToLines)
MRLANG_KINDS(strided, mrlang_lines::FromLines)
MRLANG_KINDS(turned, mrlang_lines::SquaredRows)

#if MRLANG_FIRST

namespace mrlang_lines MRLANG_LOCAL {

/* ---------------------------------------------- the tables of a call */

static bool on_card(const void* p)
{
	cudaPointerAttributes a;

	if (cudaSuccess != cudaPointerGetAttributes(&a, p)) {

		cudaGetLastError();
		return false;
	}

	return cudaMemoryTypeDevice == a.type;
}

/* An array for the host to read.  One on the card is waited for. */
template <class T>
struct Near {

	std::vector<T> own;
	const T* p;

	Near(const T* from, size_t n) : p(from)
	{
		if (!on_card(from))
			return;

		own.resize(n);
		cudaMemcpyAsync(own.data(), from, n * sizeof(T), cudaMemcpyDeviceToHost, stream());
		cudaStreamSynchronize(stream());
		p = own.data();
	}

	const T& operator[](size_t i) const { return p[i]; }
};

/* The arrays that go to the card with a call, one after the other, with room behind them. */
struct Sent {

	std::vector<unsigned char> bytes;
	size_t size = 0;

	template <class T>
	size_t room(size_t n)
	{
		const size_t at = size;

		size += (n * sizeof(T) + 63) / 64 * 64;
		return at;
	}

	template <class T>
	size_t put(const T* from, size_t n)
	{
		const size_t at = room<T>(n);

		bytes.resize(size);

		if (0 < n)
			memcpy(bytes.data() + at, from, n * sizeof(T));

		return at;
	}

	template <class T>
	size_t put(const std::vector<T>& v) { return put(v.data(), v.size()); }

	/* What was put, in pieces that the driver takes without waiting. */
	unsigned char* send(void) const
	{
		unsigned char* const to = (unsigned char*)scratch(1, size);

		for (size_t i = 0; (nullptr != to) && (i < bytes.size()); i += 32768)
			cudaMemcpyAsync(to + i, bytes.data() + i, std::min((size_t)32768, bytes.size() - i), cudaMemcpyHostToDevice, stream());

		return to;
	}
};

/* Lines sorted by phase encode, then partition. */
struct Entries {

	std::vector<unsigned> first, line, rows, partition, at, of, padding;
	std::vector<cplx> weight;
	std::vector<float> squares;
	std::vector<int> row;
	bool fits = true;

	Entries(const Lined& f, const int32_t* at_, const cplx* w, size_t P, double scale) : row(f.n[1], -1)
	{
		const size_t ny = f.n[1];

		for (size_t l = 0; l < f.count; l++) {

			if (0 > at_[l])
				padding.push_back((unsigned)l);
			else if (P * ny <= (size_t)at_[l])
				fits = false;
			else
				row[(size_t)at_[l] % ny] = 0;
		}

		if (!fits)
			return;

		for (size_t y = 0; y < ny; y++)
			if (0 <= row[y]) {

				row[y] = (int)rows.size();
				rows.push_back((unsigned)y);
			}

		first.assign(rows.size() * P + 1, 0);

		const auto place = [&](size_t l) { return (size_t)row[(size_t)at_[l] % ny] * P + (size_t)at_[l] / ny; };

		for (size_t l = 0; l < f.count; l++)
			if (0 <= at_[l])
				first[place(l) + 1]++;

		for (size_t i = 1; i < first.size(); i++)
			first[i] += first[i - 1];

		const size_t entries = first.back();
		std::vector<unsigned> next(first.begin(), first.end());

		line.resize(entries);
		weight.resize(entries);
		at.resize(entries);
		partition.resize(entries);
		squares.assign(rows.size() * P, 0.f);

		for (size_t l = 0; l < f.count; l++) {

			if (0 > at_[l])
				continue;

			const size_t i = place(l), e = next[i]++;
			const cplx v = { w[l].x * (float)scale, w[l].y * (float)scale };

			line[e] = (unsigned)l;
			weight[e] = v;
			at[e] = (unsigned)(i / P);
			partition[e] = (unsigned)(i % P);
			squares[i] += v.x * v.x + v.y * v.y;
		}

		for (size_t u = 0; u <= rows.size(); u++)
			of.push_back(first[u * P]);
	}
};

/* The kernels' frequencies along y on the image's own grid: column k of the matrix is
 * factor[k] exp(2 pi i y shift[k] / n).  false: they are not. */
static bool shifts_of(const cplx* m, size_t n, size_t many, std::vector<unsigned>& shift, std::vector<cplx>& factor)
{
	std::vector<cplx> turns(n);
	float most = 0.f;

	for (size_t y = 0; y < n; y++) {

		const double at = 2. * M_PI * (double)y / (double)n;
		turns[y] = cplx{ (float)std::cos(at), (float)std::sin(at) };
	}

	for (size_t i = 0; i < many; i++)
		most = std::max(most, std::fabs(m[i].x) + std::fabs(m[i].y));

	for (size_t k = 0; k < many; k++) {

		const cplx a = m[k];
		long s = 0;

		if (1 < n)
			s = std::lround((std::atan2(m[many + k].y, m[many + k].x) - std::atan2(a.y, a.x)) * (double)n / (2. * M_PI));

		s = ((s % (long)n) + (long)n) % (long)n;
		shift.push_back((unsigned)s);
		factor.push_back(a);

		for (size_t y = 0, at = 0; y < n; y++, at = (at + (size_t)s) % n) {

			const cplx t = turns[at], v = { a.x * t.x - a.y * t.y, a.x * t.y + a.y * t.x };

			if (std::fabs(v.x - m[y * many + k].x) + std::fabs(v.y - m[y * many + k].y) > 2e-5f * most)
				return false;
		}
	}

	return true;
}

/* ---------------------------------------------- the product */

struct Way {

	const Lined& f;
	LinedWay way;
	Length z, y;
	bool across;		/* a matrix along the partitions */
	size_t P, many, coils;	/* phase encodes with lines, coils at a time */
	cplx* held;
	Sorted s;
	Slices a;
	const float* squares;
	cplx* between_ways;	/* lines that nobody asked for: there and back with a matrix */

	Lined lines_of(size_t coil) const
	{
		Lined g = f;

		if (LINED_BOTH == way) {

			g.lines = between_ways;
			g.between[0] = f.count * f.n[2];
			g.between[1] = f.n[2];

		} else {

			g.lines = f.lines + coil * f.between[0];
		}

		return g;
	}

	/* From `held` to the lines, back, or both. */
	bool partitions(size_t coil, size_t some) const
	{
		const size_t nx = f.n[2], nz = f.n[0], rows = some * many;
		const Lined g = lines_of(coil);
		const Geom m = { nx, nx, nz * nx, nx, nz * nx, (unsigned)nz, (unsigned)nz, (unsigned)(LINED_BACK == way), (unsigned)(LINED_THERE == way), 0 };
		bool done = true;

		if (across) {

			if (LINED_BACK != way)
				done = pass_each(some * a.count * nx, AcrossLines{ a, held, g.lines, { g.between[0], g.between[1] } }, stream());

			if (done && (LINED_THERE != way))
				done = pass_each(rows * nz * nx, AcrossBack{ a, held, g.lines, { g.between[0], g.between[1] } }, stream());

			return done;
		}

		if (LINED_THERE == way)
			return pass(m, z, ToLines{ held, g.lines, { g.between[0], g.between[1] }, s }, stream(), rows, true);

		if (LINED_BACK == way)
			return pass(m, z, FromLines{ held, g.lines, { g.between[0], g.between[1] }, s }, stream(), rows, false);

		return pass_turned(m, z, Squared{ held, squares, (unsigned)nz, (unsigned)many }, Rows{ held }, stream(), rows);
	}
};

/* `along` takes a batch of coils along the phase encodes: along(from, first coil, how
 * many, back, adds).  `more` puts its own tables beside those of the lines, and `ready`
 * is told where they are. */
template <class More, class Ready, class Along>
static int lined_by(const Lined& of, LinedWay way, More more, Ready ready, Along along)
{
	Lined f = of;
	Length z = {}, y;
	const size_t nz = f.n[0], ny = f.n[1], nx = f.n[2], volume = nz * ny * nx;

	if (!length_of((unsigned)ny, &y) || (0 == tile_for(y.P, tune().strided)) || (nullptr == twiddles(y.P)))
		return 1;

	const bool plain = (nullptr == f.across) && ((1 == nz) || !length_of((unsigned)nz, &z) || (0 == tile_of(z.P)) || (nullptr == twiddles(z.P)));
	const bool across = plain || (nullptr != f.across);
	const size_t P = f.across ? f.partitions : nz;
	const Near<int32_t> at(f.at, f.count);
	const Near<cplx> weights(f.weights, f.count);
	const Entries all(f, at.p, weights.p, P, 1. / std::sqrt((double)ny * (f.across ? 1. : (double)nz)));

	if (!all.fits)
		return 1;

	const size_t many = all.rows.size(), row = many * nz * nx, count = all.line.size();
	size_t coils = f.coils;

	while ((1 < coils) && (coils * row * sizeof(cplx) > MRLANG_LINED_HELD))
		coils = (coils + 1) / 2;

	/* The kernels count what has no transform in 32 bits. */
	if ((coils * row >= (size_t)1 << 32) || (coils * f.count * nx >= (size_t)1 << 32))
		return 1;

	Sent sent;
	std::vector<cplx> matrix;

	if (plain)
		for (size_t p = 0; p < nz; p++)
			for (size_t i = 0; i < nz; i++) {

				const double turn = -2. * M_PI * (double)((p * i) % nz) / (double)nz;
				matrix.push_back(cplx{ (float)std::cos(turn), (float)std::sin(turn) });
			}
	else if (f.across && !on_card(f.across))
		matrix.assign(f.across, f.across + P * nz);

	const size_t t_first = sent.put(all.first), t_line = sent.put(all.line), t_weight = sent.put(all.weight), t_row = sent.put(all.row);
	const size_t t_at = sent.put(all.at), t_partition = sent.put(all.partition), t_of = sent.put(all.of);
	const size_t t_squares = sent.put(all.squares), t_padding = sent.put(all.padding), t_matrix = sent.put(matrix);
	const int refused = more(sent, all, y);

	if (0 != refused)
		return refused;

	/* The image that is read is written over before the last coils have read it. */
	const bool copied = (LINED_BOTH == way) && (f.from == f.image) && (coils < f.coils);
	const size_t t_lines = ((LINED_BOTH == way) && across) ? sent.room<cplx>(coils * f.count * nx) : 0;
	unsigned char* const tables = sent.send();
	cplx* const held = (cplx*)scratch(0, std::max((size_t)1, coils * row) * sizeof(cplx));
	cplx* const image = copied ? (cplx*)scratch(2, volume * sizeof(cplx)) : nullptr;

	if ((nullptr == tables) || (nullptr == held) || (copied && (nullptr == image)))
		return 1;

	if (copied) {

		cudaMemcpyAsync(image, f.from, volume * sizeof(cplx), cudaMemcpyDeviceToDevice, stream());
		f.from = image;
	}

	const auto table = [&](auto* type, size_t from) { return (decltype(type))(tables + from); };
	const Sorted s = { table((const unsigned*)0, t_first), table((const unsigned*)0, t_line), table((const cplx*)0, t_weight), (unsigned)nz, (unsigned)many };
	const Slices a = { matrix.empty() ? f.across : table((const cplx*)0, t_matrix), table((const unsigned*)0, t_at),
		table((const unsigned*)0, t_partition), table((const unsigned*)0, t_of), s, (unsigned)count, (unsigned)nx };

	if (!ready(tables))
		return 4;

	if ((LINED_THERE == way) && !all.padding.empty()) {

		const Padding p = { f.lines, table((const unsigned*)0, t_padding), { f.between[0], f.between[1] }, (unsigned)all.padding.size(), (unsigned)nx };
		pass_each(f.coils * all.padding.size() * nx, p, stream());
	}

	if (0 == count) {

		if ((LINED_THERE != way) && !f.adds)
			cudaMemsetAsync(f.image, 0, volume * sizeof(cplx), stream());

		return ran(true);
	}

	Way to = { f, way, z, y, across, P, many, coils, held, s, a, table((const float*)0, t_squares), table((cplx*)0, t_lines) };

	for (size_t coil = 0; coil < f.coils; coil += coils) {

		const size_t some = std::min(coils, f.coils - coil);
		bool done = true;

		if (LINED_BACK != way)
			done = along(f, y, held, table((const int*)0, t_row), many, coil, some, false, false);

		done = done && to.partitions(coil, some);

		if (done && (LINED_THERE != way))
			done = along(f, y, held, table((const int*)0, t_row), many, coil, some, true, f.adds || (0 < coil));

		if (!done)
			return 4;
	}

	return ran(true);
}

/* How far apart the phase encodes lie, all of them, or as much of it as leaves a transform
 * that is long enough.  1: less than 3, where the pieces cost more than the shorter
 * transform saves, by the count of `Folding`. */
static unsigned step_of(const std::vector<unsigned>& rows, unsigned ny, Length* l)
{
	unsigned apart = ny;

	for (unsigned y : rows)
		apart = std::gcd(apart, y - rows[0]);

	for (unsigned step = apart; 2 < step; step--)
		if ((0 == apart % step) && (MRLANG_PIECES_LEAST <= ny / step) && length_of(ny / step, l) && (nullptr != twiddles(l->P)))
			return step;

	return 1;
}

template <class Map>
static int lined_maps(const Lined& of, const Map& map, LinedWay way)
{
	const size_t ny = of.n[1];
	Pieces<Map> pieces = {};
	Length l = {};
	unsigned T = 0;
	size_t shared = 0, t_phase = 0, t_spot = 0;

	const auto more = [&](Sent& sent, const Entries& all, Length) {

		const unsigned step = all.rows.empty() ? 1 : step_of(all.rows, (unsigned)ny, &l);

		if (1 == step)
			return 0;

		const auto bytes = [&](unsigned T) { return sizeof(cplx) * (mrlang::planes::shared_values(l.P, T) + ny * T); };

		for (T = 16; (T >= 4) && (bytes(T) > MRLANG_LINES_SHARED); T /= 2)
			;

		if (T < 4) {

			T = 0;
			return 0;
		}

		T = spread(T, of.n[2] * of.n[0], 0);
		shared = bytes(T);
		pieces.step = step;
		pieces.beside = (unsigned)mrlang::planes::shared_values(l.P, T);

		std::vector<cplx> phase(ny);
		std::vector<unsigned> spots;

		for (size_t y = 0; y < ny; y++) {

			const double turn = -2. * M_PI * (double)(y * (all.rows[0] % step) % ny) / (double)ny;
			phase[y] = cplx{ (float)std::cos(turn), (float)std::sin(turn) };
		}

		for (unsigned y : all.rows)
			spots.push_back(spot(l, y / step));

		t_phase = sent.put(phase);
		t_spot = sent.put(spots);
		return 0;
	};

	const auto ready = [&](unsigned char* at) {

		pieces.phase = (const cplx*)(at + t_phase);
		pieces.spot = (const unsigned*)(at + t_spot);
		return true;
	};

	return lined_by(of, way, more, ready,
		[&](const Lined& f, Length y, cplx* held, const int* row, size_t many, size_t coil, size_t some, bool back, bool adds) {

		if (0 < T) {

			Pieces<Map> p = pieces;

			p.from = f.from;
			p.image = f.image;
			p.held = held;
			p.map = map;
			p.nx = f.n[2];
			p.nz = (unsigned)f.n[0];
			p.ny = (unsigned)f.n[1];
			p.many = (unsigned)many;
			p.coil = (unsigned)coil;
			p.coils = (unsigned)some;
			p.adds = adds;

			return by_length(l, [&](auto l) { return launch_pieces(p, l, T, shared, back); });
		}

		const size_t nx = f.n[2];
		const Geom m = { nx, nx, 0, nx, 0, y.P, y.P, back, !back, 0 };
		const Images images = { 1, (unsigned)f.n[0], (unsigned)some };

		if (back)
			return pass_added(m, y, BackOf<Map>{ f.image, nullptr, held, map, coil, row, f.n[1] * nx, nx, (unsigned)f.n[0], (unsigned)many, adds }, stream(), images);

		return pass_many(m, y, ThereOf<Map>{ nullptr, f.from, held, map, coil, row, f.n[1] * nx, nx, (unsigned)f.n[0], (unsigned)many, false }, stream(), images);
	});
}

int lined(const Lined& f, const Maps& map, LinedWay way) { return lined_maps(f, map, way); }
int lined(const Lined& f, const PairMaps& map, LinedWay way) { return lined_maps(f, map, way); }

int lined(const Lined& of, const Made& made, LinedWay way)
{
	const size_t nz = of.n[0], ny = of.n[1], nx = of.n[2], mz = made.m[0], my = made.m[1], mx = made.m[2];
	const size_t each = nz * my * mx;

	if ((0 == mz) || (0 == my) || (0 == mx) || (0xffff < ny) || (0xffff < my) || (of.coils * each >= (size_t)1 << 32))
		return 1;

	std::vector<unsigned> shift;
	std::vector<cplx> factor;
	Meeting meeting = {};
	unsigned T = 0;
	size_t shared = 0, t_factor = 0, t_meet = 0, t_first = 0, t_pairs = 0, t_by = 0, t_onto = 0, t_core = 0, t_made = 0;
	const bool sent_by = !on_card(made.by[0]), sent_onto = !on_card(made.by[2]), sent_core = !on_card(made.core);

	{
		const Near<cplx> by(made.by[1], ny * my);

		if (!shifts_of(by.p, ny, my, shift, factor))
			return 1;
	}

	const auto more = [&](Sent& sent, const Entries& all, Length y) {

		/* A tile of the image, a coil's kernels beside it, and some of its phase encodes. */
		const size_t many = all.rows.size(), least = std::min(many, (size_t)32);

		for (T = 16; T >= 4; T /= 2)
			if (sizeof(cplx) * (mrlang::planes::shared_values(y.P, T) + (my + least) * T) <= MRLANG_LINES_SHARED)
				break;

		if (T < 4)
			return 1;

		T = spread(T, nx * nz, 0);

		const size_t before = mrlang::planes::shared_values(y.P, T) + my * T;
		const size_t chunk = std::max((size_t)1, std::min(many, (MRLANG_LINES_SHARED / sizeof(cplx) - before) / T));

		shared = sizeof(cplx) * (before + chunk * T);

		std::vector<unsigned> meet(many * my), first, pairs;

		for (size_t u = 0; u < many; u++)
			for (size_t k = 0; k < my; k++)
				meet[u * my + k] = spot(y, (unsigned)((all.rows[u] + ny - shift[k]) % ny));

		for (size_t r = 0; (LINED_THERE != way) && (r < many); r += chunk) {

			const size_t end = std::min(many, r + chunk), start = pairs.size();
			std::vector<unsigned> next(ny + 1, 0);

			for (size_t i = r * my; i < end * my; i++)
				next[meet[i] + 1]++;

			for (size_t j = 0; j < ny; j++)
				next[j + 1] += next[j];

			for (size_t j = 0; j <= ny; j++)
				first.push_back((unsigned)(start + next[j]));

			pairs.resize(start + (end - r) * my);

			for (size_t i = r * my; i < end * my; i++)
				pairs[start + next[meet[i]]++] = (unsigned)((i / my - r) << 16 | i % my);
		}

		meeting.beside = (unsigned)mrlang::planes::shared_values(y.P, T);
		meeting.chunk = (unsigned)chunk;
		t_factor = sent.put(factor);
		t_meet = sent.put(meet);
		t_first = sent.put(first);
		t_pairs = sent.put(pairs);
		t_by = sent_by ? sent.put(made.by[0], nz * mz) : 0;
		t_onto = sent_onto ? sent.put(made.by[2], nx * mx) : 0;
		t_core = sent_core ? sent.put(made.core, of.coils * mz * my * mx) : 0;
		t_made = sent.room<cplx>(of.coils * each);
		return 0;
	};

	const auto ready = [&](unsigned char* at) {

		meeting.scale = made.scale;
		meeting.onto = sent_onto ? (const cplx*)(at + t_onto) : made.by[2];
		meeting.core = (const cplx*)(at + t_made);
		meeting.meet = (const unsigned*)(at + t_meet);
		meeting.first = (const unsigned*)(at + t_first);
		meeting.pairs = (const unsigned*)(at + t_pairs);
		meeting.nx = nx;
		meeting.nz = (unsigned)nz;
		meeting.ny = (unsigned)ny;
		meeting.my = (unsigned)my;
		meeting.mx = (unsigned)mx;

		return pass_each(of.coils * each, OnPartitions{ sent_core ? (const cplx*)(at + t_core) : made.core, sent_by ? (const cplx*)(at + t_by) : made.by[0],
			(const cplx*)(at + t_factor), (cplx*)(at + t_made), (unsigned)nz, (unsigned)mz, (unsigned)my, (unsigned)mx }, stream());
	};

	return lined_by(of, way, more, ready,
		[&](const Lined& f, Length y, cplx* held, const int*, size_t many, size_t coil, size_t some, bool back, bool adds) {

		Meeting m = meeting;

		m.from = f.from;
		m.image = f.image;
		m.held = held;
		m.core = meeting.core + coil * each;
		m.many = (unsigned)many;
		m.coils = (unsigned)some;
		m.adds = adds;

		return by_length(y, [&](auto l) { return launch_meeting(m, l, T, shared, back); });
	});
}

} // namespace mrlang_lines

#endif
