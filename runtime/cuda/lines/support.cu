/* What the generated line kernels share: the stream, the scratch volumes
 * and the transform's tables.  Compiled by nvcc for a card and by the
 * host's compiler for the tests. */
#include "lines.cuh"
#include "twiddles.h"

namespace mrlang_lines {

#ifdef __CUDACC__

static thread_local cudaStream_t current = nullptr;

/* What is kept on a card.  A process may compute on several (mr.distribute),
 * and none can use another's memory or events. */
struct Card {

	void* held[4] = {};
	size_t sizes[4] = {};
	std::map<unsigned, cplx*> tables;
	cudaEvent_t marked = nullptr;
};

static std::map<int, Card> cards;

/* That of the current device. */
static Card& card(void)
{
	int device = 0;

	if (cudaSuccess != cudaGetDevice(&device))
		cudaGetLastError();

	return cards[device];
}

cudaStream_t stream(void) { return current; }

static Tune tuned = { 0, 0, 0, 0, 0, 0, 0 };

Tune& tune(void) { return tuned; }

/* A function that crosses from host memory while the kernels run (bartorch
 * slot_ready and slot_read, src/csrc/substitute/nufft_finufft.c): the first
 * middle pass of the next kernel waits for `awaited`, so that the passes
 * before it run while the function is still crossing, and with `marks` the
 * kernel records `marked` behind its last middle pass, the function's last
 * reader, so that the next crossing starts under the passes after it. */
static cudaEvent_t awaited = nullptr;
static bool marks = false;
static cudaEvent_t did_mark = nullptr;	/* the event it recorded, on whichever card it ran */

void before_middle(cudaStream_t s)
{
	if (nullptr != awaited)
		cudaStreamWaitEvent(s, awaited, 0);

	awaited = nullptr;
}

void after_middle(cudaStream_t s)
{
	if (!marks)
		return;

	marks = false;

	cudaEvent_t& marked = card().marked;

	if ((nullptr == marked) && (cudaSuccess != cudaEventCreateWithFlags(&marked, cudaEventDisableTiming))) {

		cudaGetLastError();
		marked = nullptr;
		return;
	}

	did_mark = (cudaSuccess == cudaEventRecord(marked, s)) ? marked : nullptr;
}

void* scratch(int slot, size_t bytes)
{
	auto& [held, sizes, tables, marked] = card();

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
	auto& tables = card().tables;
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

/* The next kernel's last store does this as well (lines.cuh, `Ends`), if it
 * can; null: nothing. */
extern "C" void mrlang_lines_ends(void* ends) { mrlang_lines::asked() = (mrlang_lines::Ends*)ends; }

#ifdef __CUDACC__

extern "C" void mrlang_lines_stream(void* s) { mrlang_lines::current = (cudaStream_t)s; }

/* The next kernel's first middle pass waits for this event (a cudaEvent_t). */
extern "C" void mrlang_lines_middle_waits(void* event) { mrlang_lines::awaited = (cudaEvent_t)event; }

/* The next kernel records an event behind its last middle pass. */
extern "C" void mrlang_lines_middle_marks(void)
{
	mrlang_lines::marks = true;
	mrlang_lines::did_mark = nullptr;
}

/* A kernel that did not run forgets what was asked of it. */
extern "C" void mrlang_lines_forget(void)
{
	mrlang_lines::marks = false;
	mrlang_lines::awaited = nullptr;
	mrlang_lines::asked() = nullptr;
}

/* Whether it did; then `stream` (a cudaStream_t) waits for that event. */
extern "C" int mrlang_lines_marked_wait(void* stream)
{
	mrlang_lines::marks = false;
	mrlang_lines::awaited = nullptr;

	cudaEvent_t event = mrlang_lines::did_mark;

	if (nullptr == event)
		return 0;

	mrlang_lines::did_mark = nullptr;
	return (cudaSuccess == cudaStreamWaitEvent((cudaStream_t)stream, event, 0)) ? 1 : 0;
}

/* Hands back what the current card holds. */
extern "C" void mrlang_lines_release(void)
{
	mrlang_lines::Card& c = mrlang_lines::card();

	for (int i = 0; i < 4; i++) {

		cudaFree(c.held[i]);
		c.held[i] = nullptr;
		c.sizes[i] = 0;
	}

	for (auto& t : c.tables)
		cudaFree(t.second);

	c.tables.clear();
}

/* What the scratch volumes hold on the cards, for the planner: it hands
 * them back (mrlang_lines_release) before it calls memory short. */
extern "C" unsigned long long mrlang_lines_held_bytes(void)
{
	unsigned long long total = 0;

	for (const auto& [device, c] : mrlang_lines::cards)
		for (int i = 0; i < 4; i++)
			total += c.sizes[i];

	return total;
}

/* 0: threads to a block (32 to 1024, a multiple of 32); 1 and 2: lines to
 * a block along outer axes and along the innermost (0, 1, 2, 4, 8, 16);
 * 3: passes without their transforms; 4: stop after this pass (0: all).
 * Threads 0: the measured choice by length.  Returns what was there, or -1. */
extern "C" int mrlang_lines_tune(int what, int value)
{
	mrlang_lines::Tune& t = mrlang_lines::tune();
	unsigned* field[8] = { &t.threads, &t.strided, &t.inner, &t.bare, &t.upto, &t.slabs, &t.keep, &t.heard };

	if ((what < 0) || (what > 7) || (value < 0))
		return -1;

	if ((0 == what) && (0 != value) && ((value < 32) || (value > 1024) || (0 != value % 32)))
		return -1;

	if (((1 == what) || (2 == what)) && (value > 16))
		return -1;

	const int was = (int)*field[what];

	*field[what] = (unsigned)value;
	return was;
}

extern "C" int mrlang_lines_last_error(void) { return (int)cudaGetLastError(); }

#else

/* The host's kernels have two of those: 6, add to what the output holds, and
 * 7, whether a kernel asked for that. */
extern "C" int mrlang_lines_tune(int what, int value)
{
	mrlang_lines::Tune& t = mrlang_lines::tune();

	if (((6 != what) && (7 != what)) || (value < 0))
		return -1;

	unsigned& field = (6 == what) ? t.keep : t.heard;
	const int was = (int)field;

	field = (unsigned)value;
	return was;
}

#endif
