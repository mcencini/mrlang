"""Exact scalar least-squares reference for #230/#294 (not native MRLang).

F(x,a)=(a*x,x), regularizer lambda*(x-c)^2/2. F is affine in x,
so residual curvature in x vanishes, but the mixed derivative dJ/da does not.
_model.py::_data_for and _GaussNewton.jvp freeze J and replace dy by
 dy - F_a da; the omitted term is (y1-a*x)*da in the tangent RHS.
Shared acquisition/calibration perturbations must keep this term too.
"""

import random
from fractions import Fraction as Q


def solution(a, y1, y2, c, lam):
    return (a * y1 + y2 + lam * c) / (a * a + 1 + lam)


def tangents(p, v):
    a, y1, y2, c, lam = p
    da, dy1, dy2, dc, dl = v
    x = solution(*p)
    den = a * a + 1 + lam
    frozen = (a * (dy1 - x * da) + dy2 + lam * dc + (c - x) * dl) / den
    exact = frozen + (y1 - a * x) * da / den
    return exact, frozen


def main():
    p = tuple(map(Q, (2, 3, 0, Q(1, 2), 2)))
    assert solution(*p) == 1
    exact, frozen = tangents(p, tuple(map(Q, (1, 0, 0, 0, 0))))
    assert (exact, frozen) == (Q(-1, 7), Q(-2, 7))
    # One common unit-variance latent variable in a and y1.
    v = tuple(map(Q, (1, 1, 0, 0, 0)))
    exact, frozen = tangents(p, v)
    assert (exact, frozen) == (Q(1, 7), 0)
    assert (exact**2, frozen**2) == (Q(1, 49), 0)
    rng = random.Random(294230)
    h = Q(1, 100000)
    for _ in range(500):
        p = tuple(Q(rng.randrange(-12, 13), 4) for _ in range(4)) + (
            Q(rng.randrange(1, 13), 4),
        )
        v = tuple(Q(rng.randrange(-8, 9), 4) for _ in range(5))
        exact, frozen = tangents(p, v)
        plus = solution(*(q + h * d for q, d in zip(p, v, strict=False)))
        minus = solution(*(q - h * d for q, d in zip(p, v, strict=False)))
        fd = (plus - minus) / (2 * h)
        assert abs(fd - exact) < Q(1, 1000000) * max(1, abs(exact))
        a, y1, _, _, lam = p
        assert exact - frozen == (y1 - a * solution(*p)) * v[0] / (a * a + 1 + lam)
    print("500 rational mixed-sensitivity cases; shared-source variance 1/49 vs 0")


if __name__ == "__main__":
    main()
