/* Transforms of a few values in a thread's registers, any length of factors 2, 3, 5 up
 * to 25: natural order in and out.  The lengths and turns are numbers in the code. */
#pragma once

#include <utility>

#include "transform.h"

namespace mrlang_lines MRLANG_LOCAL {

/* cos and sin of 2 pi K / N, made by the compiler. */
constexpr double series_of(double x, double term, int from)
{
	double sum = term;

	for (int i = from; i < 40; i += 2) {

		term *= -x * x / (i * (i + 1));
		sum += term;
	}

	return sum;
}

template <int K, int N>
struct turn_of {

	static constexpr double angle = 6.283185307179586476925 * (2 * K > N ? K - N : K) / N;
	static constexpr float c = (float)series_of(angle, 1., 1);
	static constexpr float s = (float)series_of(angle, angle, 2);
};

/* v exp(SIGN 2 pi i K / N) */
template <int K, int N, int SIGN>
MRLANG_DEVICE cplx by_turn(cplx v)
{
	if constexpr (0 == K % N)
		return v;

	constexpr float c = turn_of<K % N, N>::c, s = SIGN * turn_of<K % N, N>::s;
	cplx w;
	w.x = v.x * c - v.y * s;
	w.y = v.x * s + v.y * c;
	return w;
}

/* v (SIGN i) */
template <int SIGN>
MRLANG_DEVICE cplx quarter(cplx v)
{
	cplx w;
	w.x = -SIGN * v.y;
	w.y = SIGN * v.x;
	return w;
}

template <int SIGN>
MRLANG_DEVICE void short_run(cplx (&v)[2])
{
	const cplx a = v[0];

	v[0] = cadd(a, v[1]);
	v[1] = csub(a, v[1]);
}

template <int SIGN>
MRLANG_DEVICE void short_run(cplx (&v)[3])
{
	const cplx s = cadd(v[1], v[2]), d = quarter<SIGN>(cscale(csub(v[1], v[2]), turn_of<1, 3>::s));
	const cplx m = cadd(v[0], cscale(s, -0.5f));

	v[0] = cadd(v[0], s);
	v[1] = cadd(m, d);
	v[2] = csub(m, d);
}

template <int SIGN>
MRLANG_DEVICE void short_run(cplx (&v)[4])
{
	const cplx a = cadd(v[0], v[2]), b = csub(v[0], v[2]), c = cadd(v[1], v[3]), d = quarter<SIGN>(csub(v[1], v[3]));

	v[0] = cadd(a, c);
	v[1] = cadd(b, d);
	v[2] = csub(a, c);
	v[3] = csub(b, d);
}

template <int SIGN>
MRLANG_DEVICE void short_run(cplx (&v)[5])
{
	constexpr float c1 = turn_of<1, 5>::c, c2 = turn_of<2, 5>::c, s1 = turn_of<1, 5>::s, s2 = turn_of<2, 5>::s;
	const cplx a = cadd(v[1], v[4]), b = cadd(v[2], v[3]), p = csub(v[1], v[4]), q = csub(v[2], v[3]), o = v[0];
	const cplx m1 = cadd(o, cadd(cscale(a, c1), cscale(b, c2))), m2 = cadd(o, cadd(cscale(a, c2), cscale(b, c1)));
	const cplx d1 = quarter<SIGN>(cadd(cscale(p, s1), cscale(q, s2)));
	const cplx d2 = quarter<SIGN>(csub(cscale(p, s2), cscale(q, s1)));

	v[0] = cadd(o, cadd(a, b));
	v[1] = cadd(m1, d1);
	v[2] = cadd(m2, d2);
	v[3] = csub(m2, d2);
	v[4] = csub(m1, d1);
}

constexpr int radix_of(int n)
{
	return (0 == n % 4) ? 4 : (0 == n % 5) ? 5 : (0 == n % 3) ? 3 : 2;
}

/* The transform of v in its place: v[k] = sum over n of v[n] exp(SIGN 2 pi i k n / N). */
template <int N, int SIGN>
struct brief {

	static constexpr int R = radix_of(N), M = N / R;

	static_assert(0 == N % R, "factors 2, 3 and 5");

	template <int m, int... k>
	MRLANG_DEVICE static void column(const cplx (&v)[N], cplx (&w)[N], std::integer_sequence<int, k...>)
	{
		cplx r[R] = { v[m + M * k]... };

		short_run<SIGN>(r);
		((w[k * M + m] = by_turn<m * k, N, SIGN>(r[k])), ...);
	}

	template <int k, int... m>
	MRLANG_DEVICE static void row(const cplx (&w)[N], cplx (&v)[N], std::integer_sequence<int, m...>)
	{
		cplx r[M] = { w[k * M + m]... };

		brief<M, SIGN>::run(r);
		((v[k + R * m] = r[m]), ...);
	}

	template <int... m, int... k>
	MRLANG_DEVICE static void both(cplx (&v)[N], std::integer_sequence<int, m...> ms, std::integer_sequence<int, k...> ks)
	{
		cplx w[N];

		(column<m>(v, w, ks), ...);
		(row<k>(w, v, ms), ...);
	}

	MRLANG_DEVICE static void run(cplx (&v)[N])
	{
		if constexpr (1 == M)
			short_run<SIGN>(v);
		else
			both(v, std::make_integer_sequence<int, M>{}, std::make_integer_sequence<int, R>{});
	}
};

} // namespace mrlang_lines
