"""Independent spatial-matrix reference of the five Fourier shears.

Run ``python test_pose_reference.py`` to check the reference without MRLang,
Torch, an FFT library or a compiler. The native integration test additionally
needs the project's normal card-on-host line-kernel setup.
"""

import cmath
import functools
import itertools
import math
import random

# Array axes are z, y, x. The physical pass order x, y, z, y, x means
# array axes 2, 1, 0, 1, 2. Parameter lo multiplies the first remaining
# physical axis, hi the second, and moved is a displacement in voxels.
AXES = (2, 1, 0, 1, 2)
GRID = (6, 10, 22)


@functools.lru_cache(maxsize=512)
def line_kernel(n, move, derivative):
    """The circulant matrix column of periodic translation by ``move``.

    This is the explicit Fourier-series sum in spatial coordinates, not an
    FFT implementation. For an even length k=n/2 denotes *negative* Nyquist.
    Differentiate each term with respect to the displacement, not the sample
    index. No approximation as an interpolating polynomial is made.
    """
    waves = range(-(n // 2), (n + 1) // 2)
    terms = [
        (
            cmath.exp(-2j * math.pi * k * move / n)
            * (-2j * math.pi * k / n if derivative else 1)
            / n,
            k,
        )
        for k in waves
    ]
    return tuple(
        sum(w * cmath.exp(2j * math.pi * k * d / n) for w, k in terms)
        for d in range(n)
    )


def lines(shape, axis):
    strides = (shape[1] * shape[2], shape[2], 1)
    lo, hi = sorted((a for a in range(3) if a != axis), reverse=True)
    for i, j in itertools.product(range(shape[lo]), range(shape[hi])):
        start = i * strides[lo] + j * strides[hi]
        at = tuple(start + k * strides[axis] for k in range(shape[axis]))
        yield at, (i - shape[lo] // 2, j - shape[hi] // 2, 1)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def spatial_leg(image, shape, axis, p, derivative=None):
    """Multiply by the explicit line matrix (or its directional derivative)."""
    result = [0j] * len(image)
    n = shape[axis]
    for at, locations in lines(shape, axis):
        scale = 1 if derivative is None else dot(derivative, locations)
        if scale == 0:
            continue
        kernel = line_kernel(n, dot(p, locations), derivative is not None)
        x = tuple(image[i] for i in at)
        for i, row in enumerate(at):
            result[row] = scale * sum(kernel[(i - j) % n] * v for j, v in enumerate(x))
    return result


def pose(image, shape, params, adjoint=False):
    steps = tuple(zip(AXES, params, strict=True))
    for axis, p in reversed(steps) if adjoint else steps:
        image = spatial_leg(image, shape, axis, tuple(-v for v in p) if adjoint else p)
    return image


def real_inner(a, b):
    return math.fsum((x.conjugate() * y).real for x, y in zip(a, b, strict=True))


def norm(a):
    return math.sqrt(real_inner(a, a))


def relative(got, expected):
    return norm([a - b for a, b in zip(got, expected, strict=True)]) / norm(expected)


def gradient(image, cotangent, shape, params):
    """Differentiate Re <cotangent, pose(image)> in all 15 real parameters.

    The matrix and its derivative are constructed independently in the
    spatial domain. Apply the chain rule to each step and move the cotangent
    back using the negative-displacement matrix. The result is not a
    derivative of the factorization of a 3-by-3 rotation matrix.
    """
    states = [image]
    for axis, p in zip(AXES, params, strict=True):
        states.append(spatial_leg(states[-1], shape, axis, p))
    found = [None] * len(AXES)
    for j in reversed(range(len(AXES))):
        axis, p = AXES[j], params[j]
        found[j] = tuple(
            real_inner(
                cotangent,
                spatial_leg(states[j], shape, axis, p, derivative=direction),
            )
            for direction in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
        )
        cotangent = spatial_leg(cotangent, shape, axis, tuple(-v for v in p))
    return cotangent, found


def from_moved(moved, cotangent, shape, params):
    # The native gather accepts T x, not x. Unitarity gives x=T^H(T x).
    image = pose(moved, shape, params, adjoint=True)
    return gradient(image, cotangent, shape, params)


def flat(rows):
    return [v for row in rows for v in row]


def inputs(shape, seed):
    rng = random.Random(seed)
    params = [tuple(0.3 * rng.gauss(0, 1) for _ in range(3)) for _ in AXES]
    params[1] = (0.0, 0.0, 0.0)  # still moves under differentiation
    moved, cotangent = tuple(
        [complex(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(math.prod(shape))]
        for _ in range(2)
    )
    return params, moved, cotangent


def close(got, expected, rtol=2e-11, atol=2e-12):
    assert abs(got - expected) <= atol + rtol * abs(expected), (got, expected)


def test_integer_shift_and_even_nyquist():
    # An integer translation samples a known periodic location. The shear's
    # lo coefficient varies with y (second input dimension) when moving x.
    shape = (3, 5, 6)
    data = [complex(k) for k in range(math.prod(shape))]
    got = spatial_leg(data, shape, 2, (1, 0, 1))
    for z, y, x in itertools.product(range(3), range(5), range(6)):
        index = (z * 5 + y) * 6 + x
        shifted = (z * 5 + y) * 6 + (x - (1 + y - 2)) % 6
        close(got[index], data[shifted])
    # For even n, a Nyquist wave (-1)^i is represented at k=-n/2. Its
    # fractional translation has phase exp(+i*pi*move), not its conjugate.
    move = 0.37
    k = line_kernel(6, move, False)
    derived = line_kernel(6, move, True)
    for i in range(6):
        expected = (-1) ** i * cmath.exp(1j * math.pi * move)
        close(sum(k[(i - j) % 6] * (-1) ** j for j in range(6)), expected)
        close(
            sum(derived[(i - j) % 6] * (-1) ** j for j in range(6)),
            1j * math.pi * expected,
        )


def test_reference_adjoint_and_gradient():
    # Both odd and even lengths; all directions including a still pass.
    for shape, seed in (((3, 4, 5), 385), ((4, 5, 6), 92817)):
        p, moved, v = inputs(shape, seed)
        x = pose(moved, shape, p, adjoint=True)
        close(norm(moved), norm(x))
        assert relative(pose(x, shape, p), moved) < 2e-12
        back, g = from_moved(moved, v, shape, p)
        close(real_inner(v, pose(x, shape, p)), real_inner(back, x))
        assert relative(back, pose(v, shape, p, adjoint=True)) < 2e-12
        eps = 2e-6
        for j in range(5):
            for k in range(3):
                plus = [list(row) for row in p]
                minus = [row.copy() for row in plus]
                plus[j][k] += eps
                minus[j][k] -= eps
                fd = (
                    real_inner(v, pose(x, shape, plus))
                    - real_inner(v, pose(x, shape, minus))
                ) / (2 * eps)
                close(g[j][k], fd, rtol=1e-7, atol=2e-8)
        assert any(abs(value) > 1e-4 for value in g[1])


def test_card_pose_gradient_against_spatial_matrix(tmp_path, monkeypatch):
    import pytest
    import torch
    from mrlang import _rigid as rigid
    from test_frontend import _host_line_kernel

    op = rigid.turning(rigid.GRADIENT, False)
    made = _host_line_kernel(op, tmp_path)
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    fn, weights = made
    named = rigid._named(op, weights)

    def run(*args, instead):
        assert not instead
        return fn(*args) == 0

    monkeypatch.setattr(rigid, "_kernel", lambda *_: (run, named))
    # Seed locally rather than depend on the suite's global Torch RNG state.
    for seed in (385, 92817):
        p, moved, v = inputs(GRID, seed)
        params = torch.tensor(p, dtype=torch.float64)
        work = [
            torch.tensor(a, dtype=torch.complex64).reshape(GRID) for a in (moved, v)
        ]
        moved64, v64 = (a.flatten().tolist() for a in work)
        want, sums = from_moved(moved64, v64, GRID, params.tolist())
        expected_moved = pose(moved64, GRID, p, adjoint=True)
        found = torch.zeros(5, 3, dtype=torch.float64)
        assert rigid._turned(-params.flip(0), GRID, rigid.GRADIENT, work, by=found)
        errors = (
            relative(work[0].flatten().tolist(), expected_moved),
            relative(work[1].flatten().tolist(), want),
            relative(flat(found.flip(0).tolist()), flat(sums)),
        )
        # Same relative threshold as the original pose-alone gradient test.
        assert max(errors) < 1e-6, (seed, errors)


if __name__ == "__main__":
    test_integer_shift_and_even_nyquist()
    test_reference_adjoint_and_gradient()
    print("Independent spatial matrix, shift/Nyquist, adjoint, 30 derivatives passed")
