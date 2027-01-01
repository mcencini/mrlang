/* What the generated line kernels share: the stream, the scratch volumes
 * and the transform's tables.  Compiled by nvcc for a card and by the
 * host's compiler for the tests. */
#include "lines.cuh"
#include "twiddles.h"

#include <cstdlib>
#include <cstring>

#ifdef __CUDACC__
#include <algorithm>
#include <deque>
#include <mutex>
#endif

namespace mrlang_lines MRLANG_LOCAL {

#ifdef __CUDACC__

static thread_local cudaStream_t current = nullptr;

/* A launch whose blocks are being found, and the marks around those of its launches
 * whose times are still to come, the oldest first. */
struct Watch {

	enum { MARKS = 2 * Climb::TIMES };

	bool on = false;		/* the caller said so */
	bool climbing = false;
	bool under_way = false;		/* a launch between its two marks */
	Climb climb{ Blocks{ 0, 0 }, 0, 1, 0, [](unsigned) { return 0u; } };
	cudaEvent_t marks[MARKS][2] = {};
	unsigned first = 0, held = 0;	/* a ring */

	/* Reads the times that are there; never waits.  False: the card refused. */
	bool collect(void)
	{
		for (; 0 < held; held--, first = (first + 1) % MARKS) {

			const cudaError_t there = cudaEventQuery(marks[first][1]);
			float ms = 0.f;

			if (cudaErrorNotReady == there)
				return true;

			if ((cudaSuccess != there) || (cudaSuccess != cudaEventElapsedTime(&ms, marks[first][0], marks[first][1])))
				return cudaGetLastError(), false;

			climb.took(1e3 * ms);
		}

		return true;
	}

	void close(void)
	{
		for (auto& pair : marks)
			for (cudaEvent_t& e : pair) {

				if (nullptr != e)
					cudaEventDestroy(e);

				e = nullptr;
			}
	}
};

/* What is kept on a card.  A process may compute on several (mr.distribute),
 * and none can use another's memory or events. */
struct Card {

	void* held[4] = {};
	size_t sizes[4] = {};
	std::map<unsigned, cplx*> tables;
	cudaEvent_t marked = nullptr;
	unsigned processors = 0;
	mrlang_limits limits = {};
	std::map<unsigned long long, Blocks> best;	/* by `launch_of`; zeros: the rule */
	std::map<unsigned long long, Watch> watches;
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

	return c.limits = mrlang_runtime_limits(major, minor, device);
}

bool planes_wanted(void)
{
	static const char* const said = getenv("MRLANG_PLANES");

	return (nullptr == said) || (0 != strcmp(said, "0"));
}

bool planes_asked(void)
{
	return (nullptr != getenv("MRLANG_PLANES")) && planes_wanted();
}

/* What the caller is to hear (mrlang_lines_news): of a launch that nobody has asked
 * about, or of blocks that were found. */
struct News {

	unsigned long long launch;
	int what[8];	/* kind, length, coefficients, lines; blocks found; those of the rule */
	double us[2];
	bool over;
};

static std::deque<News> news;
static std::mutex one;	/* two threads of the caller may run kernels at once */

bool found(const Asked& a, Blocks* b, const std::function<Climb(void)>& start)
{
	std::lock_guard<std::mutex> lock(one);
	Card& c = card();
	const auto known = c.best.find(a.launch);
	const int* const what = a.what;

	if (c.best.end() != known) {

		if (0 != known->second.threads)
			*b = known->second;

		return false;
	}

	const bool first = 0 == c.watches.count(a.launch);
	Watch& w = c.watches[a.launch];

	if (first)
		news.push_back(News{ a.launch, { what[0], what[1], what[2], what[3] }, {}, false });

	/* Another thread is at the same launch: by the rule. */
	if (!w.on || w.under_way)
		return false;

	if (!w.climbing) {

		w.climb = start();
		w.climbing = true;
	}

	const Blocks rule = *b;
	bool well = w.collect();

	if (well && !w.climb.done()) {

		if (!w.climb.next(b))
			return false;

		cudaEvent_t* const pair = w.marks[(w.first + w.held) % Watch::MARKS];

		for (int i = 0; i < 2; i++)
			if ((nullptr == pair[i]) && (cudaSuccess != cudaEventCreate(&pair[i]))) {

				pair[i] = nullptr;
				well = false;
			}

		if (well && (cudaSuccess == cudaEventRecord(pair[0], a.stream)))
			return w.under_way = true;

		cudaGetLastError();
		well = false;
	}

	/* Done, or a card that keeps no time: then the rule. */
	const Blocks best = well ? w.climb.chosen() : rule;
	const bool same = best == rule;

	if (well)
		news.push_back(News{ a.launch, { what[0], what[1], what[2], what[3], same ? 0 : (int)best.threads, same ? 0 : (int)best.lines,
				(int)rule.threads, (int)rule.lines }, { w.climb.before(), w.climb.after() }, true });

	w.close();
	c.watches.erase(a.launch);
	c.best[a.launch] = same ? Blocks{ 0, 0 } : best;
	*b = best;
	return false;
}

/* A launch's own error is still the caller's to see: nothing is cleared here. */
void timed(const Asked& a)
{
	std::lock_guard<std::mutex> lock(one);
	auto& watches = card().watches;
	const auto at = watches.find(a.launch);

	if ((watches.end() == at) || !at->second.under_way)
		return;	/* forgotten meanwhile */

	Watch& w = at->second;

	cudaEventRecord(w.marks[(w.first + w.held) % Watch::MARKS][1], a.stream);
	w.held++;
	w.under_way = false;
}

static thread_local Tune tuned = { 0, 0, 0, 0, 0, 0, 0 };

Tune& tune(void) { return tuned; }

static thread_local unsigned spent = 0;

unsigned& spending(void) { return spent; }

static thread_local unsigned questioned = 0;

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

/* And with R coefficients that a matrix couples, in flat images (series.cuh). */
extern "C" int mrlang_lines_series(int64_t P, int64_t R)
{
	return (0 != mrlang_lines_takes(P)) && (1 < R) && (R <= MRLANG_COLUMNS_MOST) && (0 != mrlang_lines::series_strip((unsigned)P, (unsigned)R).T);
}

/* And in volumes, along the axis whose pass holds the matrix (columns.cuh). */
extern "C" int mrlang_lines_columned(int64_t P, int64_t R)
{
	return (0 != mrlang_lines_takes(P)) && (1 < R) && (R <= MRLANG_COLUMNS_MOST) && (0 != mrlang_lines::columned_places((unsigned)P, (size_t)R));
}

/* And whether a block that has all coils (strips.cuh) also holds what makes a coil's map of
 * a k-space kernel with m places along the first axis, of length P. */
extern "C" int mrlang_lines_strung(int64_t P, int64_t R, int64_t m)
{
	if (!mrlang_lines_takes(P) || (R < 1) || (R > MRLANG_COLUMNS_MOST) || (m < 2) || (m > P))
		return 0;

	const mrlang_lines::Strip s = mrlang_lines::series_strip((unsigned)P, (unsigned)R);

	return (0 != s.T) && (s.shared + sizeof(mrlang_lines::cplx) * (size_t)m * s.T <= MRLANG_LINES_SHARED);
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

/* Hands back what the current card holds, but for the tables of the transforms: a few
 * KiB for a length, all lengths in one page of 2 MiB, which is the least the driver
 * gives.  Taken anew after each release, that page came on top of every product.  A
 * kernel by hand has its tables in its code, which stays on the card as well. */
extern "C" void mrlang_lines_release(void)
{
	mrlang_lines::Card& c = mrlang_lines::card();

	for (int i = 0; i < 4; i++) {

		cudaFree(c.held[i]);
		c.held[i] = nullptr;
		c.sizes[i] = 0;
	}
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

/* What is new since the last call: 1, a launch met for the first time on this card,
 * `what` its kind, length, coefficients and lines; 2, its blocks were found, `what` also
 * their threads and lines (zeros: the rule stays) and those of the rule, and `us` the
 * times of the rule and of what was found; 0, nothing. */
extern "C" int mrlang_lines_news(unsigned long long* launch, int* what, double* us)
{
	using namespace mrlang_lines;

	std::lock_guard<std::mutex> lock(one);

	if (news.empty())
		return 0;

	const News n = news.front();

	news.pop_front();
	*launch = n.launch;
	std::copy(n.what, n.what + 8, what);
	std::copy(n.us, n.us + 2, us);
	return n.over ? 2 : 1;
}

/* Such launches on the current card are timed from now on until their blocks are
 * found. */
extern "C" void mrlang_lines_watch(unsigned long long launch)
{
	using namespace mrlang_lines;

	std::lock_guard<std::mutex> lock(one);
	Card& c = card();

	if (0 == c.best.count(launch))
		c.watches[launch].on = true;
}

/* From now on they have these blocks (threads 0, lines 0: the rule).  Returns 0, or 1
 * for blocks no card takes. */
extern "C" int mrlang_lines_blocks(unsigned long long launch, int threads, int lines)
{
	using namespace mrlang_lines;

	if ((threads < 0) || (threads > 1024) || (0 != threads % 32) || (lines < 0) || (lines > MRLANG_LINES_MOST) || ((0 == threads) != (0 == lines)))
		return 1;

	std::lock_guard<std::mutex> lock(one);
	Card& c = card();
	const auto at = c.watches.find(launch);

	if (c.watches.end() != at) {

		at->second.close();
		c.watches.erase(at);
	}

	c.best[launch] = Blocks{ (unsigned)threads, (unsigned)lines };
	return 0;
}

/* Forget them all, and what was noted. */
extern "C" void mrlang_lines_blocks_forget(void)
{
	using namespace mrlang_lines;

	std::lock_guard<std::mutex> lock(one);

	for (auto& c : cards) {

		for (auto& w : c.second.watches)
			w.second.close();

		c.second.watches.clear();
		c.second.best.clear();
		c.second.processors = 0;
		c.second.limits = {};
	}

	news.clear();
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
