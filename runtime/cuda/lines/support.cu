/* What the generated line kernels share: the stream, the scratch volumes
 * and the transform's tables.  Compiled by nvcc for a card and by the
 * host's compiler for the tests. */
#include "lines.cuh"
#include "twiddles.h"

namespace mrlang_lines {

#ifdef __CUDACC__

static thread_local cudaStream_t current = nullptr;
static void* held[4] = {};
static size_t sizes[4] = {};
static std::map<unsigned, cplx*> tables;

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

const cplx* twiddles(unsigned P)
{
	auto found = tables.find(P);

	if (tables.end() != found)
		return found->second;

	std::vector<cplx> t = table_of(P);
	cplx* d = nullptr;

	if (   (cudaSuccess != cudaMalloc((void**)&d, sizeof(cplx) * P))
	    || (cudaSuccess != cudaMemcpy(d, t.data(), sizeof(cplx) * P, cudaMemcpyHostToDevice))) {

		cudaGetLastError();
		cudaFree(d);
		return nullptr;
	}

	return tables[P] = d;
}

#else

const cplx* twiddles(unsigned P)
{
	static std::map<unsigned, std::vector<cplx>> tables;
	auto found = tables.find(P);

	if (tables.end() == found)
		found = tables.emplace(P, table_of(P)).first;

	return found->second.data();
}

#endif

} // namespace mrlang_lines

#ifdef __CUDACC__

extern "C" void mrlang_lines_stream(void* s) { mrlang_lines::current = (cudaStream_t)s; }

extern "C" void mrlang_lines_release(void)
{
	for (int i = 0; i < 4; i++) {

		cudaFree(mrlang_lines::held[i]);
		mrlang_lines::held[i] = nullptr;
		mrlang_lines::sizes[i] = 0;
	}

	for (auto& t : mrlang_lines::tables)
		cudaFree(t.second);

	mrlang_lines::tables.clear();
}

/* What the scratch volumes hold on the card, for the planner: it hands
 * them back (mrlang_lines_release) before it calls memory short. */
extern "C" unsigned long long mrlang_lines_held_bytes(void)
{
	unsigned long long total = 0;

	for (int i = 0; i < 4; i++)
		total += mrlang_lines::sizes[i];

	return total;
}

extern "C" int mrlang_lines_last_error(void) { return (int)cudaGetLastError(); }

#endif
