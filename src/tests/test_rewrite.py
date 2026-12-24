"""The compiler's rules for products (mrlang._rewrite) against the same rules in
Python, which are what runs where the library is not built."""

import random
import re

import mrlang as mr
import pytest
import torch
from mrlang import _linop, _rewrite, _runtime
from mrlang._algebra import _Scale
from mrlang._linop import FFT, Coils, Diagonal, Mix, Multiply, _Compose, form

needs_library = pytest.mark.skipif(
    _runtime.rewrite_library() is None, reason="rewrite_cpu.so is not built"
)
N = (6, 8)


def cplx(*shape):
    return torch.randn(shape, dtype=torch.complex64)


@pytest.fixture
def both(monkeypatch):
    """Make something with the library's rules, and with Python's."""

    def run(make):
        new = make()
        with monkeypatch.context() as m:
            m.setattr(_rewrite, "rewrite_library", lambda: None)
            old = make()
        return new, old

    return run


def alike(new, old, x, numbers=True):
    if numbers:
        assert repr(new) == repr(old)
    else:  # 5 i against 5 and i: which it is depends on what cancels first
        kinds = [
            [type(f) for f in A._factors() if type(f) is not _Scale] for A in (new, old)
        ]
        assert kinds[0] == kinds[1]
    a, b = new(x), old(x)
    assert torch.linalg.vector_norm(a - b) <= 2e-6 * torch.linalg.vector_norm(b)


def encodings():
    maps, basis = cplx(3, *N), torch.randn(2, 5)
    mask, frames = (torch.rand(*N) > 0.5).float(), (torch.rand(5, *N) > 0.5).float()
    phases = cplx(2, *N)
    return {
        "fully sampled": lambda: mr.Sense(maps, N),
        "mask": lambda: mr.Sense(maps, mask=mask),
        "subspace": lambda: mr.Sense(maps, mask=frames, basis=basis),
        "complex basis": lambda: mr.Sense(maps, mask=frames, basis=basis + 0j),
        "two axes": lambda: mr.Sense(
            maps, mask=torch.ones(5, 4, *N), basis=(basis, None)
        ),
        "slices": lambda: mr.Sense(
            cplx(2, 3, *N), mask=mask, sets=True, slice_phase=phases
        ),
        "sets and basis": lambda: mr.Sense(
            cplx(2, 3, *N), mask=frames, basis=basis, sets=True
        ),
        "radial": lambda: mr.Sense(maps, traj=torch.rand(40, 2) * 6 - 3),
        "radial subspace": lambda: mr.Sense(
            maps, traj=torch.rand(5, 40, 2) * 6 - 3, basis=basis
        ),
        "a number in front": lambda: 2.5 * mr.Sense(maps, mask=mask),
        "a complex number": lambda: (1 + 2j) * mr.Sense(maps, mask=mask),
    }


@needs_library
@pytest.mark.parametrize("name", encodings())
def test_encodings_and_their_normals_are_as_python_made_them(both, name):
    torch.manual_seed(0)
    make = encodings()[name]
    # The same tensors for both: drawn again from the same seed.

    def pair():
        torch.manual_seed(1)
        A = make()
        return A, A.N, A.H @ A, A.N.N

    new, old = both(pair)
    for a, b in zip(new, old, strict=True):
        torch.manual_seed(2)
        alike(a, b, cplx(*a.ishape))
        plans = [re.sub(r"budget .*", "", op.plan()) for op in (a, b)]
        assert plans[0] == plans[1]  # but for the memory that is free just now
        if not any(getattr(f, "_native", False) for f in a._factors()):
            assert form(a)[0] == form(b)[0]


@needs_library
def test_random_products_are_as_python_made_them(both):
    rng = random.Random(0)
    F, G = FFT(N, (0, 1)), FFT(N, 1)
    square = [F, F, G, FFT(N, 1), Diagonal(cplx(*N), N), Diagonal(cplx(*N), N)]
    square += [mr.Identity(N), 2 * mr.Identity(N), (1 + 2j) * mr.Identity(N)]
    square += [(1 - 2j) * mr.Identity(N), mr.Roll(N, 2, 1), mr.Roll(N, -2, 1)]
    square += [mr.Roll(N, 6, 1), mr.Roll(N, 4, 1), 0.5 * mr.Identity(N)]
    C = Coils(cplx(3, *N), N)
    for _ in range(400):
        factors = []
        for _ in range(rng.randint(1, 8)):
            f = rng.choice(square)
            some = rng.choice([[f], [f.H], [f.H, f], [f, f.H], [C.H, C]])
            factors.insert(rng.randint(0, len(factors)), some)
        factors = [f for some in factors for f in some]
        new, old = both(lambda factors=factors: _Compose(factors))
        alike(new, old, cplx(*N), numbers=False)


@needs_library
def test_a_mask_and_a_basis_become_one_matrix_only_where_they_may(both):
    maps, basis = cplx(3, *N), torch.randn(2, 5)
    A = mr.Sense(maps, mask=torch.ones(5, *N), basis=basis)
    kinds = [type(f) for f in A.N._factors()]
    assert kinds.count(Mix) == 1 and A.N._factors()[2].packed
    # A mask that differs from coil to coil has no matrix for all of them.
    image = (3, 2, *N)
    B = Mix(basis.T, image, axis=1)
    by_coil = Diagonal(torch.rand(3, 5, *N), B.oshape)
    new, old = both(lambda: (by_coil @ B @ FFT(image, (2, 3))).N)
    alike(new, old, cplx(*image))
    assert not any(isinstance(f, Mix) and f.packed for f in new._factors())


@needs_library
def test_a_number_in_front_does_not_bring_the_frames_back():
    A = mr.Sense(
        cplx(3, *N),
        mask=torch.ones(4, 5, *N),
        basis=(None, torch.randn(2, 5)),
    )
    twice, x = (2 * A).N, cplx(*A.ishape)
    kinds = [type(f) for f in twice._factors()]
    assert kinds.count(Mix) == 1 and mr.Sampling not in kinds
    assert torch.allclose(twice(x), 4 * A.N(x), rtol=1e-5, atol=1e-4)


@needs_library
def test_coils_against_themselves_leave_no_coil_images(both):
    C = Coils(cplx(3, *N), N)
    new, old = both(lambda: C.H @ C)
    assert type(new) is Diagonal and isinstance(new, Multiply)
    alike(new, old, cplx(*N))


@needs_library
def test_numbers_gather_in_front_and_complex_ones_stay(both):
    J = mr.TorchOp(lambda x: x.real + 0j, N, N)
    i, two = 1j * mr.Identity(N), 2 * mr.Identity(N)
    new, old = both(lambda: _Compose([J, i, J, two, J]))
    assert repr(new) == repr(old)
    assert new.factors[0].value == 2.0 and new.factors[2].value == 1j


def test_without_the_library_python_has_the_rules(monkeypatch):
    monkeypatch.setattr(_rewrite, "rewrite_library", lambda: None)
    F = FFT(N, (0, 1))
    assert _rewrite.rewritten([F.H, F]) is None
    assert isinstance(_linop._product([F.H, F]), mr.Identity)
