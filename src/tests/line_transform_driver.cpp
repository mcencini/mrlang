// Host driver for tests/test_frontend.py::test_line_transform_against_numpy:
// the transform of runtime/cuda/lines/transform.h on one tile, as plain C++.
#include "lines.cuh"

using namespace mrlang_lines;

extern "C" int mrlang_test_order(unsigned P, unsigned* out)
{
	Length l;

	if (!length_of(P, &l))
		return 1;

	for (unsigned e = 0; e < P; e++)
		out[e] = order(l, e);

	return 0;
}

// `lines` lines of P, line c at data[c * P + j] (interleaved float pairs).
// Forward reads only the first `part` of each line; inverse writes them.
extern "C" int mrlang_test_transform(unsigned P, unsigned lines, unsigned part, int fwd, float* data)
{
	Length l;

	if (!length_of(P, &l))
		return 1;

	const unsigned T = lines, Q = T + 1;
	const cplx* table = twiddles(P);
	std::vector<cplx> laid(Roots::place(P - 1) + 1);
	const Roots tw{ laid.data() };

	for (unsigned k = 0; k < P; k++)
		laid[Roots::place(k)] = table[k];

	std::vector<cplx> tile((size_t)P * Q);
	cplx* d = reinterpret_cast<cplx*>(data);

	for (unsigned c = 0; c < T; c++)
		for (unsigned j = 0; j < P; j++) {

			// What must not be read is poisoned.
			cplx v = d[(size_t)c * P + j];

			if (fwd && (j >= part))
				v.x = v.y = 1e30f;

			tile[(size_t)j * Q + c] = v;
		}

	if (fwd)
		forward(tile.data(), Q, T, l, tw, part, 0, 1);
	else
		inverse(tile.data(), Q, T, l, tw, part, 0, 1);

	for (unsigned c = 0; c < T; c++)
		for (unsigned j = 0; j < P; j++)
			d[(size_t)c * P + j] = tile[(size_t)j * Q + c];

	return 0;
}
