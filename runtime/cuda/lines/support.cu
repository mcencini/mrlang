/* What the generated line kernels share: the stream, the scratch volumes
 * and the transform's tables.  Compiled by nvcc for a card and by the
 * host's compiler for the tests. */
#include "lines.cuh"
#include "twiddles.h"

namespace mrlang_lines MRLANG_LOCAL {

#ifdef __CUDACC__

static thread_local cudaStream_t current = nullptr;

/* What is kept on a card.  A process may compute on several (mr.distribute),
 * and none can use another's memory or events. */
struct Card {

	void* held[4] = {};
	size_t sizes[4] = {};
	std::map<unsigned, cplx*> tables;
	cudaEvent_t marked = nullptr;
	unsigned processors = 0;
	mrlang_limits limits = {};
	std::map<unsigned long long, Blocks> best;	/* by `launch_of`; zeros: the rule, for now or for good */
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

unsigned processors(void)
{
	Card& c = card();
	int device = 0, n = 0;

	if (0 != c.processors)
		return c.processors;

	if ((cudaSuccess != cudaGetDevice(&device)) || (cudaSuccess != cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, device))) {

		cudaGetLastError();
		return 1;
	}

	return c.processors = (unsigned)n;
}

mrlang_limits limits(void)
{
	Card& c = card();
	int device = 0, major = 0, minor = 0;

	if (0 != c.limits.warps)
		return c.limits;

	if ((cudaSuccess != cudaGetDevice(&device)) || (cudaSuccess != cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device))
	    || (cudaSuccess != cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device)))
		cudaGetLastError();	/* 0.0: as the oldest */

	return c.limits = mrlang_limits_of(major, minor);
}

/* Launches alike: a kind of pass, a length, a number of coefficients, and the
 * lines there are, or 0 where every processor has work for longer
 * (MRLANG_LINES_FULL).  Of a small launch the number itself counts: 100 blocks
 * on the 84 processors of an A40 leave some with two at once, which 512 threads
 * have no registers for, where 84 blocks run fastest with 512.  Taken for the
 * same they made flat images of 352 to 640 up to 18 % slower. */
static unsigned long long launch_of(unsigned kind, unsigned P, unsigned count, unsigned few)
{
	return ((unsigned long long)kind << 56) | ((unsigned long long)count << 48) | ((unsigned long long)few << 16) | P;
}

/* Those nobody has asked about, the oldest first. */
static std::vector<unsigned long long> wanted;

/* The launch a trial is for, whatever its number of lines rounds to. */
static unsigned long long trying = 0;
static bool tries = false;

void trial(unsigned kind, unsigned P, unsigned count, unsigned few, bool on)
{
	trying = launch_of(kind, P, count, few);
	tries = on;
}

Blocks found(unsigned kind, unsigned P, unsigned count, size_t lines)
{
	const Tune& t = tune();

	if (tries)
		return card().best[trying];

	/* Set by hand, or passes that are not whole: nothing to learn. */
	if ((0 != t.threads) || (0 != t.strided) || (0 != t.inner) || (0 != t.bare) || (0 != t.upto))
		return Blocks{ 0, 0 };

	const bool full = lines >= (size_t)MRLANG_LINES_FULL * processors();
	const unsigned long long launch = launch_of(kind, P, count, full ? 0 : (unsigned)lines);
	Card& c = card();
	const auto known = c.best.find(launch);

	if (c.best.end() != known)
		return known->second;

	wanted.push_back(launch);
	return c.best[launch] = Blocks{ 0, 0 };
}

static Tune tuned = { 0, 0, 0, 0, 0, 0, 0 };

Tune& tune(void) { return tuned; }

static unsigned spent = 0;

unsigned& spending(void) { return spent; }

static unsigned questioned = 0;

unsigned& query(void) { return questioned; }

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
	Card& c = card();
	auto& held = c.held;
	auto& sizes = c.sizes;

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

size_t scratch_held(int slot) { return card().sizes[slot]; }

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

#ifdef MRLANG_LINES_DX

/* The architectures these kernels are compiled for, as in "_86_89"
 * (tools/build_lines.py). */
#define MRLANG_WORD(x) #x
#define MRLANG_TEXT(x) MRLANG_WORD(x)
extern "C" const char* mrlang_lines_archs(void) { return MRLANG_TEXT(MRLANG_LINES_ARCHS); }

#endif

/* Whether a card's kernels transform lines of this length themselves. */
extern "C" int mrlang_lines_takes(int64_t P)
{
	mrlang_lines::Length l;
	return (0 < P) && (P <= 1024) && mrlang_lines::length_of((unsigned)P, &l) && (0 != mrlang_lines::tile_of((unsigned)P));
}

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
	unsigned* field[10] = { &t.threads, &t.strided, &t.inner, &t.bare, &t.upto, &t.slabs, &t.keep, &t.heard, &mrlang_lines::spending(), &mrlang_lines::query() };

	if ((what < 0) || (what > 9) || (value < 0))
		return -1;

	if ((0 == what) && (0 != value) && ((value < 32) || (value > 1024) || (0 != value % 32)))
		return -1;

	if (((1 == what) || (2 == what)) && (value > 16))
		return -1;

	const int was = (int)*field[what];

	*field[what] = (unsigned)value;
	return was;
}

/* A launch that ran by the rule and could be tried other ways: its kind, the
 * length, the coefficients and the lines (0: more than enough), into `what`.  0: none. */
extern "C" int mrlang_lines_wants(int* what)
{
	using mrlang_lines::wanted;

	if (wanted.empty())
		return 0;

	const unsigned long long launch = wanted.front();

	wanted.erase(wanted.begin());
	what[0] = (int)(launch >> 56);
	what[1] = (int)(launch & 0xffff);
	what[2] = (int)((launch >> 48) & 0xff);
	what[3] = (int)((launch >> 16) & 0xffffffffull);
	return 1;
}

/* From now on such launches on the current card have these blocks (threads 0,
 * lines 0: the rule).  Returns 0, or 1 for blocks no card takes. */
extern "C" int mrlang_lines_blocks(int kind, int P, int count, int few, int threads, int lines)
{
	using namespace mrlang_lines;

	if ((threads < 0) || (threads > 1024) || (0 != threads % 32) || (lines < 0) || (lines > 16) || (0 != (lines & (lines - 1))))
		return 1;

	if ((PASS_MIXED != kind) && (0 != lines) && (shared_of((unsigned)P, (unsigned)lines) > MRLANG_LINES_SHARED))
		return 1;

	card().best[launch_of((unsigned)kind, (unsigned)P, (unsigned)count, (unsigned)few)] = Blocks{ (unsigned)threads, (unsigned)lines };
	return 0;
}

/* Forget them all, and what was noted. */
extern "C" void mrlang_lines_blocks_forget(void)
{
	for (auto& c : mrlang_lines::cards) {

		c.second.best.clear();
		c.second.processors = 0;
	}

	mrlang_lines::wanted.clear();
}

extern "C" int mrlang_lines_last_error(void) { return (int)cudaGetLastError(); }

#else

/* The host's kernels have four of those: 6, add to what the output holds, 7,
 * whether a kernel asked for that, 8, write over the input, and 9, say what you
 * can and do nothing (`Able`). */
extern "C" int mrlang_lines_tune(int what, int value)
{
	mrlang_lines::Tune& t = mrlang_lines::tune();

	if ((what < 6) || (what > 9) || (value < 0))
		return -1;

	unsigned* const fields[4] = { &t.keep, &t.heard, &mrlang_lines::spending(), &mrlang_lines::query() };
	unsigned& field = *fields[what - 6];
	const int was = (int)field;

	field = (unsigned)value;
	return was;
}

#endif
