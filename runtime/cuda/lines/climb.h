/* The blocks of one launch, found while it does its work.
 *
 * The answer is the same to the last bit whatever the blocks, so the launches of a
 * solve can be the trials: nothing is run besides them, and what is timed is the
 * kernel itself with its data.  (Launches of a likeness on zeros came first.  They
 * chose blocks up to 15 % slower on an A40: lines half empty, a matrix, the card's
 * cache, everything the likeness lacked counted.)
 *
 * A climb from the rule: twice and half the lines, then more and fewer threads, on
 * as long as it gets faster.  A way is taken in turns with the best so far, so that
 * a clock that rises or another program slows both, and has to be faster by STAY.
 * What is left at the end has to win against the rule itself once more: one lucky time
 * in a dozen comparisons is not rare, and on an A40 it cost up to 0.6 %.
 * Times arrive later than launches are made: `next` hands out what is still to be
 * timed, `took` takes the times in the same order. */
#pragma once

#include "transform.h"

namespace mrlang_lines MRLANG_LOCAL {

/* What the blocks of a pass hold: threads, and lines side by side.  Zero: the rule. */
struct Blocks {

	unsigned threads;
	unsigned lines;
};

inline bool operator==(Blocks a, Blocks b) { return (a.threads == b.threads) && (a.lines == b.lines); }

class Climb {

public:

	enum { TIMES = 4 };	/* of each of two ways; the least counts */

	/* `rule`: the blocks by the rule, `threads_of(lines)` its threads for other
	 * lines; `most` threads, and `lines` from least to most, that a block can have. */
	template <class Threads>
	Climb(Blocks rule, unsigned most, unsigned least_lines, unsigned most_lines, const Threads& threads_of)
		: best(rule), rule(rule), most(most), low(least_lines), high(most_lines)
	{
		for (unsigned n = 1, i = 0; i < 5; i++, n *= 2)
			ruled[i] = ((n >= low) && (n <= high)) ? threads_of(n) : 0;

		propose();
	}

	bool done(void) const { return LAST == stage; }
	Blocks chosen(void) const { return best; }
	double before(void) const { return first; }	/* the rule's time and the best's, us */
	double after(void) const { return least; }

	/* Whether the launch at hand is to be timed, and its blocks. */
	bool next(Blocks* b)
	{
		*b = best;

		if (done() || (2 * TIMES <= given))
			return false;

		if (its_turn(given++))
			*b = other;

		return true;
	}

	void took(double us)
	{
		double& t = its_turn(taken++) ? its : mine;

		t = ((0. == t) || (us < t)) ? us : t;

		if (2 * TIMES > taken)
			return;

		if (AGAINST_RULE == stage) {

			first = its;
			least = mine;

			if (mine >= (1. - STAY) * its) {

				best = rule;
				least = its;
			}

			stage = LAST;
			return;
		}

		if (0. == first)
			first = mine;

		least = mine;

		if (its < (1. - STAY) * mine) {

			best = other;
			least = its;
			moved = true;

		} else {

			turn();
		}

		if (SHORT > least)	/* the launch itself takes as long */
			stage = AGAINST_RULE;

		propose();
	}

private:

	/* 0 1 1 0 1 0 0 1: launches that come in pairs, one of them dearer (two coils, the
	 * first behind a cold cache), are shared out evenly too. */
	static bool its_turn(unsigned i) { return 0 != ((0x96u >> i) & 1); }

	static constexpr double STAY = 0.03, SHORT = 20.;

	enum { MORE_LINES, FEWER_LINES, MORE_THREADS, FEWER_THREADS, AGAINST_RULE, LAST };

	/* Nothing gained this way: the other way about, unless it came from there. */
	void turn(void)
	{
		if (AGAINST_RULE == stage) {

			stage = LAST;
			return;
		}

		stage += ((0 == stage % 2) && !moved) ? 1 : (2 - stage % 2);
		moved = false;
	}

	/* The next way there is, if any. */
	void propose(void)
	{
		given = taken = 0;
		mine = its = 0.;

		for (; !done(); turn()) {

			other = best;

			if (AGAINST_RULE == stage) {

				if (best == rule)
					continue;

				other = rule;

			} else if (MORE_LINES == stage || FEWER_LINES == stage) {

				if (0 == best.lines)
					continue;

				other.lines = (MORE_LINES == stage) ? 2 * best.lines : best.lines / 2;

				if ((other.lines < low) || (other.lines > high) || (0 != (other.lines & (other.lines - 1))))
					continue;

				unsigned i = 0;
				while ((1u << i) < other.lines)
					i++;

				other.threads = ruled[i];

			} else {

				other.threads = (MORE_THREADS == stage) ? best.threads / STEP * STEP + STEP : (best.threads - 1) / STEP * STEP;

				if ((other.threads > most) || (other.threads > 512) || (other.threads < STEP))
					continue;
			}

			return;
		}
	}

	enum { STEP = 64 };

	Blocks best, rule, other = {};
	unsigned most, low, high, ruled[5];
	unsigned given = 0, taken = 0;
	int stage = MORE_LINES;
	bool moved = false;
	double mine = 0., its = 0., first = 0., least = 0.;
};

} // namespace mrlang_lines
