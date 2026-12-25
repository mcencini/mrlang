/* The blocks of every launch of the line kernels: by the rule, or as found on the
 * card while they work (climb.h; support.cu keeps what is known). */
#include "lines.cuh"

namespace mrlang_lines MRLANG_LOCAL {

/* The blocks of a launch by the rule, or what mrlang_lines_tune asks for;
 * `lines_asked`: with so many lines. */
static Blocks blocks_by_rule(unsigned kind, unsigned P, unsigned count, size_t lines, Room room, unsigned lines_asked = 0)
{
	const Tune& t = tune();
	const unsigned asked = (0 != lines_asked) ? lines_asked : ((PASS_STRIDED == kind) ? t.strided : t.inner);
	Blocks b;

	if (PASS_MIXED == kind)
		b.lines = count;
	else if (PASS_INNER == kind)
		b.lines = row_tile_for(P, asked);
	else
		b.lines = spread(tile_for(P, asked), lines, asked);

	if (0 != t.threads)
		b.threads = t.threads;
	else if ((0 == room.registers) || (0 == b.lines))
		b.threads = threads_for(P);
	else
		b.threads = filling(room.registers, shared_of(P, b.lines));

	if (b.threads > room.most)
		b.threads = room.most / 32 * 32;

	return b;
}

/* A number for a launch: `who`, the kernel and what it does, and its sizes. */
static unsigned long long launch_of(const char* who, std::initializer_list<unsigned long long> sizes)
{
	unsigned long long h = 14695981039346656037ull;	/* FNV-1a */

	for (; 0 != *who; who++)
		h = (h ^ (unsigned char)*who) * 1099511628211ull;

	for (unsigned long long n : sizes)
		for (unsigned i = 0; i < 8; i++)
			h = (h ^ ((n >> (8 * i)) & 255)) * 1099511628211ull;

	return h;
}

/* The most lines side by side: a power of two that fits, and for rows no more than
 * places, as a row keeps where it starts beside the place of its number. */
static unsigned most_lines(unsigned kind, unsigned P)
{
	unsigned n = 1;

	while ((n < 16) && (shared_of(P, 2 * n) <= MRLANG_LINES_SHARED) && ((PASS_INNER != kind) || (2 * n <= P)))
		n *= 2;

	return n;
}

Launch::Launch(const char* who, std::initializer_list<unsigned long long> sizes, unsigned kind, unsigned P, unsigned count, size_t all, Room room, cudaStream_t s)
	: asked{ 0, { (int)kind, (int)P, (int)count, (int)all }, s }
{
	const Blocks rule = blocks_by_rule(kind, P, count, all, room);
	const Tune& t = tune();
	Blocks b = rule;

	/* Set by hand, or passes that are not whole: nothing to learn. */
	if ((0 != b.lines) && (0 == t.threads) && (0 == t.strided) && (0 == t.inner) && (0 == t.bare) && (0 == t.upto)) {

		const bool mixed = PASS_MIXED == kind;
		const unsigned most = mixed ? count : most_lines(kind, P);

		asked.launch = launch_of(who, sizes);
		times = found(asked, &b, [&] {

			return Climb(rule, room.most, mixed ? count : ((PASS_INNER == kind) ? 1 : 4), most,
				[&](unsigned n) { return blocks_by_rule(kind, P, count, all, room, n).threads; });
		});

		/* What was remembered is of this very launch, but nothing hangs on it. */
		if ((b.threads > room.most) || (mixed ? (b.lines != count) : ((b.lines > most) && (b.lines != rule.lines))))
			b = rule;
	}

	threads = b.threads;
	lines = b.lines;
}

Launch::~Launch()
{
	if (times)
		timed(asked);
}

} // namespace mrlang_lines
