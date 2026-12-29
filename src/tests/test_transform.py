"""The transform inside the line kernels (runtime/cuda/lines/transform.h), by
itself: every length it takes, against the sum it stands for."""

import pathlib
import shutil
import subprocess

import pytest

CXX = shutil.which("g++") or shutil.which("clang++")
LINES = pathlib.Path(__file__).resolve().parents[2] / "runtime" / "cuda" / "lines"

PROGRAM = r"""
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>
#include "transform.h"
using namespace mrlang_lines;

/* Every length there is a kernel of this kind for, forward and back. */
template <class L>
int check(unsigned fewest)
{
	unsigned seen = 0, halves = 0;  // halves: of 32 and of 512, two each

	for (unsigned P = 2; P <= 1280; P += 2) {

		Length any;

		if (!length_of(P, &any) || (std::is_same<L, Light>::value && !is_light(any)) ||
			(std::is_same<L, Wide>::value && (!is_wide(any) || is_light(any))) ||
			(std::is_same<L, Heavy>::value && is_wide(any)))
			continue;

		const L l{ any };

		std::vector<cplx> tw(P), x(P);

		for (unsigned k = 0; k < P; k++) {

			tw[k] = { (float)cos(-2 * M_PI * k / P), (float)sin(-2 * M_PI * k / P) };
			x[k] = { (float)sin(k * 1.3 + .2), (float)cos(k * k * .7) };
		}

		std::vector<cplx> t(x);
		std::vector<char> once(P, 0);
		forward(t.data(), 1, 1, l, tw.data(), P, 0, 1);

		double off = 0, all = 0;

		for (unsigned j = 0; j < P; j++) {

			const unsigned f = order(l, j);
			std::complex<double> s = 0;

			for (unsigned k = 0; k < P; k++)
				s += std::complex<double>(x[k].x, x[k].y)
					* std::polar(1., -2 * M_PI * (double)((size_t)k * f % P) / P);

			off += std::norm(s - std::complex<double>(t[j].x, t[j].y));
			all += std::norm(s);

			if ((f >= P) || once[f]++ || (spot(l, f) != j))
				return printf("order at %u of %u\n", j, P), 1;
		}

		if (off > 1e-13 * all)
			return printf("forward %u: %g\n", P, sqrt(off / all)), 1;

		inverse(t.data(), 1, 1, l, tw.data(), P, 0, 1);
		off = all = 0;

		for (unsigned k = 0; k < P; k++) {

			off += pow(t[k].x / P - x[k].x, 2) + pow(t[k].y / P - x[k].y, 2);
			all += pow(x[k].x, 2) + pow(x[k].y, 2);
		}

		if (off > 2e-13 * all)
			return printf("inverse %u: %g\n", P, sqrt(off / all)), 1;

		// Three lines filled to a half (its step of two taken beside the transform
		// at 32 and 512) or a little more or less, weighted at every frequency on the
		// way, against the two transforms and a weighting apart.
		for (unsigned filled : { P / 2 - (P > 2), P / 2, P / 2 + 1 }) {

		const Row row(3, 3);

		halves += halved(l, filled);
		const auto weight = [=](unsigned c, unsigned k) {
			return 1.f + .5f * cosf(c + k * .37f);
		};
		std::vector<cplx> table(P + P / 16 + 1), tile((P - 1) * row + 3), want(P);
		const Roots turns{ table.data() };

		for (unsigned k = 0; k < P; k++)
			table[turns.place(k)] = tw[k];

		for (unsigned k = 0; k < filled; k++)
			for (unsigned c = 0; c < 3; c++)
				tile[k * row + c] = x[(k + c) % P];

		const unsigned on = (P & 2) ? P / 2 : 0;
		const auto period = [=](unsigned k) { return (k + on) % P; };
		struct {
			decltype(weight)& of;
			unsigned P;
			cplx mid(size_t g, cplx v) const { return cscale(v, of(g / P, g % P)); }
		} op{ weight, P };

		there_and_back(tile.data(), row, 3, l, turns, filled, P & 2, 3, 0, 1,
				[=](unsigned c) { return (size_t)c * P; }, op);

		for (unsigned c = 0; c < 3; c++) {

			for (unsigned k = 0; k < P; k++)
				want[k] = (k < filled) ? x[(k + c) % P] : czero();

			forward(want.data(), 1, 1, l, tw.data(), P, 0, 1);

			for (unsigned j = 0; j < P; j++)
				want[j] = cscale(want[j], weight(c, period(order(l, j))));

			inverse(want.data(), 1, 1, l, tw.data(), P, 0, 1);
			off = all = 0;

			for (unsigned k = 0; k < filled; k++) {

				const cplx v = tile[k * row + c];

				off += pow(v.x - want[k].x, 2) + pow(v.y - want[k].y, 2);
				all += pow(want[k].x, 2) + pow(want[k].y, 2);
			}

			if (off > 2e-13 * all)
				return printf("both, %u of %u: %g\n", filled, P, sqrt(off / all)), 1;
		}
		}

		seen++;
	}

	const bool none = std::is_same<L, Wide>::value || std::is_same<L, Heavy>::value;
	const bool right = halves == (none ? 0 : 4);

	return ((seen > fewest) && right) ? 0 : (printf("%u, %u\n", seen, halves), 1);
}

int main(void)
{
	return check<Length>(300) || check<Light>(40) ||
		check<Wide>(40) || check<Heavy>(100);
}
"""


@pytest.mark.skipif(CXX is None, reason="needs a C++ compiler")
def test_every_length_is_its_sum_and_back(tmp_path):
    source, program = tmp_path / "t.cpp", tmp_path / "t"
    source.write_text(PROGRAM)
    build = [
        CXX,
        "-D_USE_MATH_DEFINES",
        "-std=c++17",
        "-O2",
        "-w",
        "-I",
        LINES,
        source,
        "-o",
        program,
    ]
    subprocess.run(build, check=True)
    done = subprocess.run([program], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout
