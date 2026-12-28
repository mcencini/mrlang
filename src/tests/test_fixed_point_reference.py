"""Closed-form sensitivities of a separable complex L1 fixed point.

Unlike adjoint duality, this detects a common error in tangent and adjoint.
The reference needs only the Python standard library:
python test_fixed_point_reference.py --seed 92817 --cases 128
The native tests additionally exercise MRLang's solver and uncertainty code.
"""

import argparse
import cmath
import math
import random

WEIGHT = 0.3
STEP = 0.6
SHAPE = (4, 5)
N = math.prod(SHAPE)


def problem(seed):
    rng = random.Random(seed)
    d = [rng.uniform(0.65, 1.35) for _ in range(N)]
    # Both active and inactive voxels, deliberately separated from the kink.
    r = [
        rng.uniform(0.08, 0.18) if (i + seed) % 2 else rng.uniform(0.5, 1.4)
        for i in range(N)
    ]
    b = [v * cmath.exp(1j * rng.uniform(-math.pi, math.pi)) for v in r]
    v = [complex(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(N)]
    w = [complex(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(N)]
    c = [rng.gauss(0, 1) for _ in range(N)]
    std = [rng.uniform(0.005, 0.04) for _ in range(N)]
    return d, b, v, w, c, std


def shrink(v, threshold):
    r = abs(v)
    return 0j if r <= threshold else v * (1 - threshold / r)


def solution(d, b):
    # min_x sum(d |x|^2/2 - Re(conj(b) x) + WEIGHT |x|).
    return shrink(b, WEIGHT) / d


def jacobian(d, b):
    # Exact blocks in real coordinates. For the active branch radial and
    # tangential eigenvalues are 1/d and (1-WEIGHT/|b|)/d, respectively.
    r = abs(b)
    if abs(r - WEIGHT) < 1e-5:
        raise ValueError("the derivative is not defined at the threshold")
    if r < WEIGHT:
        return ((0.0, 0.0), (0.0, 0.0))
    u, v = b.real / r, b.imag / r
    a = WEIGHT / r
    return (
        ((1 - a + a * u * u) / d, a * u * v / d),
        (a * u * v / d, (1 - a + a * v * v) / d),
    )


def apply(j, v, transpose=False):
    if transpose:
        j = tuple(zip(*j, strict=True))
    return complex(*(row[0] * v.real + row[1] * v.imag for row in j))


def covariance_of_sum(j, c, std):
    # Independent noise per real and imaginary component, std per real number.
    # Covariance of one complex, weighted ROI sum, in real coordinates.
    return [
        [
            sum(
                (ci * si) ** 2 * sum(ji[a][k] * ji[b][k] for k in (0, 1))
                for ji, ci, si in zip(j, c, std, strict=True)
            )
            for b in (0, 1)
        ]
        for a in (0, 1)
    ]


def plain_iteration(d, b, steps=120):
    # Documented ISTBlock order: prox, gradient step, final prox.
    x = 0j
    for _ in range(steps):
        z = shrink(x, STEP * WEIGHT)
        x = z - STEP * (d * z - b)
    return shrink(x, STEP * WEIGHT)


def close(a, b, rtol=2e-6, atol=2e-8):
    assert abs(a - b) <= atol + rtol * abs(b), (a, b)


def validate_oracle(seed, cases):
    for k in range(cases):
        d, b, v, w, c, std = problem(seed + k)
        j = [jacobian(di, bi) for di, bi in zip(d, b, strict=True)]
        for di, bi, vi, wi, ji in zip(d, b, v, w, j, strict=True):
            actual = solution(di, bi)
            close(plain_iteration(di, bi), actual)
            # Central differences of both independently defined solution and
            # actual discrete iterative map, not the analytic derivative itself.
            eps = 2e-6
            for direction in (1, 1j, vi):
                expected = apply(ji, direction)
                for f in (solution, plain_iteration):
                    fd = (f(di, bi + eps * direction) - f(di, bi - eps * direction)) / (
                        2 * eps
                    )
                    close(fd, expected, rtol=2e-5, atol=2e-7)
            close(
                (wi.conjugate() * apply(ji, vi)).real,
                (apply(ji, wi, transpose=True).conjugate() * vi).real,
                rtol=1e-10,
                atol=1e-10,
            )

        # Independently assemble the full covariance via finite-difference
        # columns of the weighted sum rather than reusing the analytic blocks.
        columns = []
        for di, bi, ci, si in zip(d, b, c, std, strict=True):
            for direction in (1, 1j):
                columns.append(
                    si
                    * ci
                    * (
                        solution(di, bi + eps * direction)
                        - solution(di, bi - eps * direction)
                    )
                    / (2 * eps)
                )
        dense = [
            [sum(z.real**2 for z in columns), sum(z.real * z.imag for z in columns)],
            [sum(z.real * z.imag for z in columns), sum(z.imag**2 for z in columns)],
        ]
        exact = covariance_of_sum(j, c, std)
        for a in (0, 1):
            for b in (0, 1):
                close(dense[a][b], exact[a][b], rtol=2e-5, atol=1e-10)


def test_closed_form_oracle():
    validate_oracle(92817, 8)


def test_native_fixed_point_against_reference():
    import mrlang as mr
    import pytest
    import torch
    from mrlang._runtime import moments_library
    from mrlang.uncertainty import Noisy, _Sensitivity, covariance

    if moments_library("cpu") is None:
        pytest.skip("the moments module is not built")

    def image(values):
        return torch.tensor(values, dtype=torch.complex64).reshape(SHAPE)

    def real(values):
        return torch.tensor(values, dtype=torch.float32).reshape(SHAPE)

    for seed in (15, 882, 931):
        d, b, v, w, c, std = problem(seed)
        # Normal operator formed as A.H A, not a purported normal.
        # Use the actual stored weights and inputs for the reference.
        weights = real([math.sqrt(di) for di in d])
        A = mr.Diagonal(weights)
        d = [wi**2 for wi in weights.flatten().tolist()]
        tb, tv, tw, tc, ts = image(b), image(v), image(w), real(c), real(std)
        b, c, std = (t.flatten().tolist() for t in (tb, tc, ts))
        j = [jacobian(di, bi) for di, bi in zip(d, b, strict=True)]
        expected_image = image([solution(di, bi) for di, bi in zip(d, b, strict=True)])

        def derivative(direction, transpose=False, blocks=j):
            return image(
                [
                    apply(ji, vi, transpose)
                    for ji, vi in zip(blocks, direction.flatten().tolist(), strict=True)
                ]
            )

        for anderson in (0, 4):

            def program(b, mix=anderson, normal=A.N):
                return mr.FixedPoint(
                    mr.ISTBlock(mr.priors.L1(WEIGHT), step=STEP),
                    iters=300,
                    tol=1e-7,
                    backward_iters=300,
                    backward_tol=1e-7,
                    anderson=mix,
                )(normal, b)

            sensitivity = _Sensitivity(program, [Noisy(tb)])
            torch.testing.assert_close(
                sensitivity.made[0].detach(), expected_image, rtol=1e-4, atol=3e-6
            )
            for direction in (tv, -tw):  # also test reusing the recorded tangent
                # The internal tangent may consume its input buffer.
                got = sensitivity.forth([direction.clone()])[0].detach()
                torch.testing.assert_close(
                    got, derivative(direction), rtol=3e-4, atol=4e-6
                )
            back = sensitivity.back([tw])[0].detach()
            torch.testing.assert_close(
                back, derivative(tw, transpose=True), rtol=3e-4, atol=4e-6
            )

            # Exact first-order covariance of a weighted complex ROI sum,
            # including Re/Im cross-covariance, without stochastic probe error.
            result = covariance(
                lambda b, weight=tc, evaluate=program: (weight * evaluate(b)).sum(),
                Noisy(tb, ts),
                space=0,
                joint=True,
                method="gradients",
                check=False,
            )
            assert result.method == "gradients"
            names = ((0, "re"), (0, "im"))
            actual = torch.tensor(
                [[float(result.between(a, b)) for b in names] for a in names]
            )
            expected = torch.tensor(covariance_of_sum(j, c, std))
            torch.testing.assert_close(actual, expected, rtol=1e-3, atol=2e-7)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=92817)
    parser.add_argument("--cases", type=int, default=128)
    args = parser.parse_args()
    validate_oracle(args.seed, args.cases)
    print(f"Reference: {args.cases} cases, seed {args.seed}, passed")
