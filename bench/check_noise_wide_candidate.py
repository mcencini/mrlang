"""Post-#412 candidate, not runtime code or package validation.

Source: a1f4b73a runtime/moments.h (54a7dec2), uncertainty.py (6374c7fa).
Native draw_place sums L*z then scales; back_place sums conj(L)*(s*g).
Check a widened arithmetic candidate with explicit input conversion refusal.
Synthetic unit variates test arithmetic, not RNG or public Cholesky admission.
"""

import math
from fractions import Fraction

import numpy as np


def admit(x):
    """One possible strict policy, not selected for production."""
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(over="ignore", under="ignore"):
        y = x.astype(np.float32)
    if not np.isfinite(y).all() or np.any((x != 0) & (y == 0)):
        raise ValueError("destructive noise operand conversion")
    return y


def sequential(terms):
    value = 0.0
    for t in terms:
        value += t
    return value


def transform(l, s, x, back, compensated=False):
    """Reference shape of a widened row/column evaluation, no native launch."""
    n = len(s)
    out = []
    for i in range(n):
        terms = [[], []]
        for k in range(i, n) if back else range(i + 1):
            a, b = map(float, l[k, i] if back else l[i, k])
            u, v = map(float, x[k])
            if back:
                u, v = float(s[k]) * u, float(s[k]) * v
                terms[0].extend((a * u, b * v))
                terms[1].extend((a * v, -b * u))
            else:
                terms[0].extend((a * u, -b * v))
                terms[1].extend((a * v, b * u))
        reduce = math.fsum if compensated else sequential
        scale = 1.0 if back else float(s[i])
        out.append([scale * reduce(t) for t in terms])
    return np.asarray(out, dtype=np.float32)


def exact(l, s, x, back):
    n = len(s)
    out = []
    for i in range(n):
        a, b = Fraction(0), Fraction(0)
        for k in range(i, n) if back else range(i + 1):
            p, q = map(lambda t: Fraction(float(t)), l[k, i] if back else l[i, k])
            u, v = map(lambda t: Fraction(float(t)), x[k])
            w = Fraction(float(s[k] if back else s[i]))
            a += w * (p * u + q * v if back else p * u - q * v)
            b += w * (p * v - q * u if back else p * v + q * u)
        out.append([float(a), float(b)])
    # These fixtures avoid binary64-to-binary32 double-rounding boundaries.
    return np.asarray(out, dtype=np.float32)


def main():
    rejected = 0
    for x in (2.0**-160, -(2.0**-160), 2.0**140, -math.inf, math.nan):
        try:
            admit([x])
        except ValueError:
            rejected += 1
    assert rejected == 5
    assert np.array_equal(admit([0, 2.0**-149, -2.0**-149, 1]),
                          [0, 2.0**-149, -2.0**-149, 1])
    # Correlated lower triangular factors, per-channel scales and complex values.
    extreme = 0
    for le, se, xe in ((-100, 100, 40), (100, -100, -60), (127, -100, 2)):
        for n in (1, 3):
            for complex_data in (False, True):
                l = np.zeros((n, n, 2), dtype=np.float32)
                for i in range(n):
                    for k in range(i + 1):
                        l[i, k, 0] = 2.0**le * (1 if i == k else -0.5)
                        l[i, k, 1] = 2.0**le * 0.25 if complex_data and i != k else 0
                s = admit([2.0**se] * n)
                x = admit([[2.0**xe, -2.0**(xe-1) if complex_data else 0]] * n)
                for back in (False, True):
                    ref = exact(l, s, x, back)
                    assert np.isfinite(ref).all()
                    assert np.array_equal(transform(l, s, x, back), ref)
                    extreme += 1
    ordinary = 0
    rng = np.random.default_rng(412230)
    for n in (1, 3, 8):
        for _ in range(32):
            l = admit(rng.uniform(-2, 2, (n, n, 2)))
            l[np.triu_indices(n, 1)] = 0
            l[np.diag_indices(n)] = np.stack((np.abs(l[np.diag_indices(n)][:, 0]), np.zeros(n)), -1)
            s, x = admit(rng.uniform(0.25, 2, n)), admit(rng.uniform(-2, 2, (n, 2)))
            for back in (False, True):
                ref = exact(l, s, x, back)
                got = transform(l, s, x, back)
                np.testing.assert_allclose(got, ref, rtol=2e-6, atol=1e-7)
                ordinary += 1
    # Widening removes intermediate exponent-range loss, not cancellation.
    l = np.zeros((4, 4, 2), dtype=np.float32)
    l[:, :, 0] = np.eye(4) * 2.0**100
    l[3, :3, 0] = [2.0**100, 1, -2.0**100]
    s = admit(np.ones(4))
    x = admit([[1, 0], [1, 0], [1, 0], [0, 0]])
    assert exact(l, s, x, False)[3, 0] == 1
    assert transform(l, s, x, False)[3, 0] == 0
    assert transform(l, s, x, False, compensated=True)[3, 0] == 1
    # Adjoint column cancellation with a positive diagonal.
    l[1:, 0, 0] = [1, -2.0**100, 0]
    assert exact(l, s, x, True)[0, 0] == 1
    assert transform(l, s, x, True)[0, 0] == 0
    assert transform(l, s, x, True, compensated=True)[0, 0] == 1
    print(f"{rejected} explicit refusals, {extreme} extreme, {ordinary} ordinary, 2 cancellation controls")


if __name__ == "__main__":
    main()
