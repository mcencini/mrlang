/* What the generated line kernels share: the stream and the scratch. */
#include "lines.cuh"

#include <cuda_runtime.h>

namespace mrlang_lines {

static thread_local cudaStream_t current = nullptr;
static void* held[4] = {};
static size_t sizes[4] = {};

cudaStream_t stream(void) { return current; }

void* scratch(int slot, size_t bytes)
{
	if (sizes[slot] < bytes) {

		if (nullptr != held[slot]) {

			cudaStreamSynchronize(current);
			cudaFree(held[slot]);
		}

		held[slot] = nullptr;
		sizes[slot] = 0;

		if (cudaSuccess != cudaMalloc(&held[slot], bytes)) {

			cudaGetLastError();
			return nullptr;
		}

		sizes[slot] = bytes;
	}

	return held[slot];
}

} // namespace mrlang_lines

extern "C" void mrlang_lines_stream(void* s) { mrlang_lines::current = (cudaStream_t)s; }

extern "C" void mrlang_lines_release(void)
{
	for (int i = 0; i < 4; i++) {

		cudaFree(mrlang_lines::held[i]);
		mrlang_lines::held[i] = nullptr;
		mrlang_lines::sizes[i] = 0;
	}
}

extern "C" int mrlang_lines_last_error(void) { return (int)cudaGetLastError(); }

#include "lines_sizes.h"

namespace mrlang_lines {

bool plain_in(unsigned P, const Geom& m, Plain op, cudaStream_t stream, size_t rows)
{
	switch (P) {
#define MRLANG_LINES_PLAIN(n) case n: return pass_in<n>(m, op, stream, rows);
	MRLANG_LINES_SIZES(MRLANG_LINES_PLAIN)
#undef MRLANG_LINES_PLAIN
	}

	return false;
}

bool plain_out(unsigned P, const Geom& m, Plain op, cudaStream_t stream, size_t rows)
{
	switch (P) {
#define MRLANG_LINES_PLAIN(n) case n: return pass_out<n>(m, op, stream, rows);
	MRLANG_LINES_SIZES(MRLANG_LINES_PLAIN)
#undef MRLANG_LINES_PLAIN
	}

	return false;
}

} // namespace mrlang_lines

/* The shortest compiled length that is at least `need`, or 0. */

extern "C" int64_t mrlang_lines_length(int64_t need)
{
	int64_t best = 0;
#define MRLANG_LINES_LENGTH(n) if (((n) >= need) && ((0 == best) || ((n) < best))) best = (n);
	MRLANG_LINES_SIZES(MRLANG_LINES_LENGTH)
#undef MRLANG_LINES_LENGTH
	return best;
}
