"""The algebra of linear operators, against the matrices of the operators."""

import mrlang as mr
import pytest
import torch
from mrlang import _algebra, _apply, _choices, _stream
from mrlang._algebra import _Block, _MovedBlock

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp(min=1e-30))


def cplx(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=g)


def matrix(A, device="cpu"):
    """The matrix of an operator, a column per input entry."""
    n = int(torch.tensor(A.ishape).prod())
    eye = torch.eye(n, dtype=torch.complex64, device=device)
    return torch.stack([A(e.reshape(A.ishape)).flatten() for e in eye], 1)


def parts(device):
    shape = (4, 6)
    D = mr.Diagonal(cplx(*shape, seed=1).to(device))
    F = mr.FFT(shape, axes=(0, 1))
    P = mr.Sampling((cplx(*shape, seed=2).real > 0).to(device), shape)
    roll = mr.TorchOp(lambda x: torch.roll(x, 1, -1), shape, shape, name="Roll")
    return D, F, P @ F @ D, roll


def check(A, want, device):
    """Forward, adjoint and normal operator against a matrix, and gradient."""
    assert rel(matrix(A, device), want) < 2e-6
    assert rel(matrix(A.H, device), want.mH) < 2e-6
    assert rel(matrix(A.N, device), want.mH @ want) < 5e-6
    assert A.H.H is A or rel(matrix(A.H.H, device), want) < 2e-6
    x = cplx(*A.ishape, seed=9).to(device).requires_grad_()
    kept = x.detach().clone()
    (A(x).abs() ** 2).sum().backward()
    assert rel(x.grad.flatten(), 2 * want.mH @ (want @ kept.flatten())) < 1e-5
    assert torch.equal(x.detach(), kept)  # no term works in the caller's array
    A.plan(device)


@pytest.mark.parametrize("device", DEVICES)
def test_sums_differences_and_numbers(device):
    D, F, E, R = parts(device)
    d, f, e, r = (matrix(A, device) for A in (D, F, E, R))
    i = torch.eye(24, device=device)
    for A, want in [
        (D + F, d + f),
        (E - F, e - f),
        (-E, -e),
        (2 * E, 2 * e),
        (E * (1 - 2j), (1 - 2j) * e),
        (E / 4, e / 4),
        (R + D, r + d),
        (2j * R - 0.5 * E, 2j * r - 0.5 * e),
        (0.3 * (D + 2 * F) - E, 0.3 * d + 0.6 * f - e),
        (D @ (E + F) @ D, d @ (e + f) @ d),
        (E.N + 0.1 * mr.Identity(E.ishape), e.mH @ e + 0.1 * i),
        (mr.Identity(E.ishape) - R, i - r),
        (F**3, f @ f @ f),
        (sum([D, E, F]), d + e + f),
        (torch.tensor(2.0) * D, 2 * d),
        ((1j * D) @ (2j * R), -2 * d @ r),
    ]:
        check(A, want, device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("axis", [0, 1, -1])
def test_stacks_and_blocks(device, axis):
    D, F, E, R = parts(device)
    x, y = cplx(4, 6, seed=3).to(device), cplx(4, 6, seed=4).to(device)
    xy = torch.cat([x, y], axis)
    A = mr.concatenate([E, 2 * F, mr.Identity((4, 6))], axis)
    assert rel(A(x), torch.cat([E(x), 2 * F(x), x], axis)) < 1e-6
    check(A, matrix(A, device), device)
    A = mr.stack([E, -1j * F, R], axis)
    assert rel(A(x), torch.stack([E(x), -1j * F(x), R(x)], axis)) < 1e-6
    check(A, matrix(A, device), device)
    A = mr.hstack([E, 3 * D], axis)
    assert rel(A(xy), E(x) + 3 * D(y)) < 1e-6
    check(A, matrix(A, device), device)
    A = mr.block_diag([E, 0.5 * R], axis)
    assert rel(A(xy), torch.cat([E(x), 0.5 * R(y)], axis)) < 1e-6
    check(A, matrix(A, device), device)
    A = mr.block([[E, mr.Zero((4, 6))], [F, D]], axis)
    assert rel(A(xy), torch.cat([E(x), F(x) + D(y)], axis)) < 1e-6
    check(A, matrix(A, device), device)


def test_blocks_of_different_sizes_and_axes():
    A, B = mr.Diagonal(cplx(2, 4)), mr.FFT((3, 4), axes=-1)
    both = mr.block_diag([A, B])
    assert both.ishape == both.oshape == (5, 4)
    x = cplx(5, 4, seed=2)
    assert rel(both(x), torch.cat([A(x[:2]), B(x[2:])])) < 1e-6
    C = mr.Coils(cplx(3, 4, 5), (4, 5))
    both = mr.block_diag([C, C], axis=2, domain_axis=0)
    assert both.ishape == (8, 5) and both.oshape == (3, 4, 10)
    x = cplx(8, 5, seed=2)
    assert rel(both(x), torch.cat([C(x[:4]), C(x[4:])], 2)) < 1e-6
    check(both, matrix(both), "cpu")


def test_what_the_algebra_knows_is_not_computed():
    D, F, E, R = parts("cpu")
    shape = (4, 6)
    eye = mr.Identity(shape)
    assert isinstance(F.N, mr.Identity) and isinstance(F.H @ F, mr.Identity)
    assert isinstance(mr.FFT(shape, (0, 1)).H @ F, mr.Identity)  # built apart
    assert isinstance(mr.FFT(shape, (0, 1), inverse=True) @ F, mr.Identity)
    assert not isinstance(mr.FFT(shape, 0).H @ F, mr.Identity)
    W = mr.Wavelet((16, 16), levels=2)
    assert isinstance(W.N, mr.Identity) and isinstance(W @ W.H, mr.Identity)
    assert E @ eye @ mr.Identity(shape) is not None
    assert repr(E @ eye) == repr(E)
    assert isinstance(E - E, mr.Zero) and isinstance(0 * E, mr.Zero)
    assert isinstance(E @ mr.Zero(shape), mr.Zero)
    assert len((E + F + E).terms) == 2  # applied once
    minus = -D
    assert -minus is D and 2 * (0.5 * D) is D
    # The normal operator of a stack is made of the rows' own normal forms.
    maps = cplx(3, 8, 8)
    A = mr.Sense(maps, mask=torch.ones(8, 8))
    both = mr.concatenate([A, 2 * A])
    assert rel(both.N(maps[0]), 5 * A.N(maps[0])) < 1e-6
    assert "1 kernels" in both.N.plan() or "1 fused" in both.N.plan()


@pytest.mark.parametrize("storage", [None, torch.bfloat16])
def test_fully_sampled_sense_needs_no_transform(storage):
    maps = cplx(5, 8, 8)
    A = mr.Sense(maps, (3, 8, 8), storage=storage)
    x = cplx(3, 8, 8, seed=3)
    before = mr.counters()["fft_calls"]
    got = A.N(x)
    assert mr.counters()["fft_calls"] == before
    assert rel(got, A.H(A(x))) < 1e-6
    assert "1 fused kernel" in A.N.plan()


def test_operators_print_the_product():
    maps, mask = cplx(3, 8, 8), torch.ones(8, 8)
    A = mr.Sense(maps, mask=mask)
    assert repr(A) == "Sampling @ FFT @ Coils: (8, 8) -> (3, 8, 8)"
    assert repr(A.H) == "Coils.H @ FFT.H @ Sampling.H: (3, 8, 8) -> (8, 8)"
    W = mr.Wavelet((8, 8), levels=2)
    assert repr(A @ W.H).startswith("Sampling @ FFT @ Coils @ Wavelet.H: ")
    G = A.N + 0.1 * mr.Identity((8, 8))
    assert " + 0.1 Identity: " in repr(G)
    assert "(FFT - 2 Identity) @ FFT" in repr(
        (mr.FFT((8, 8), (0, 1)) - 2 * mr.Identity((8, 8))) @ mr.FFT((8, 8), 0)
    )
    plan = G.plan()
    assert "sum of 2 terms" in plan and "1 fused kernel" in plan
    assert "... 9 operators" in repr(mr.stack([A] * 9))


def test_in_slabs_a_scaled_or_summed_operator_gives_the_same():
    maps = cplx(6, 8, 8)
    A = mr.Sense(maps, mask=(cplx(8, 8, seed=4).real > 0))
    x = cplx(8, 8, seed=2)
    B = 0.5j * A
    C = A.N + 0.1 * mr.Identity(A.ishape)
    want = B(x), B.H(B(x)), B.N(x), C(x)
    with mr.memory(slab=2):
        got = B(x), B.H(B(x)), B.N(x), C(x)
        assert "3 slab(s) of 2" in B.plan() and "3 slab(s) of 2" in C.plan()
    for a, b in zip(got, want, strict=True):
        assert rel(a, b) < 1e-6


def test_solvers_take_sums():
    A = mr.Sense(cplx(4, 16, 16), mask=(cplx(16, 16, seed=4).real > -0.5))
    G = mr.Gradient((16, 16))
    b = A.H(A(cplx(16, 16, seed=1)))
    normal = A.N + 0.2 * G.N + 0.1 * mr.Identity(A.ishape)
    x = mr.cg(normal, b, iters=80)
    assert rel(normal(x), b) < 1e-4
    assert rel(mr.cg(A.N + 0.2 * G.N, b, lam=0.1, iters=80), x) < 1e-4


def test_mistakes_are_named():
    D, F, *_ = parts("cpu")
    small = mr.Identity((2, 2))
    for make, match in [
        (lambda: D + small, "same shapes"),
        (lambda: mr.concatenate([D, small]), "must agree"),
        (lambda: mr.concatenate([]), "at least one"),
        (lambda: mr.stack([D, F], axis=3), "out of range"),
        (lambda: mr.block([[D], [D, F]]), "same length"),
        (lambda: mr.Coils(cplx(2, 4, 6), (4, 6)) ** 2, "square"),
    ]:
        with pytest.raises(ValueError, match=match):
            make()
    with pytest.raises(TypeError, match="@"):
        D * F
    with pytest.raises(TypeError):
        D + 1


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("new", [True, False])
def test_frames_go_where_they_are_stored_without_a_second_array(adjoint, new):
    g = torch.Generator().manual_seed(3)
    maps = torch.randn(4, 12, 10, dtype=torch.complex64, generator=g)
    masks = (torch.rand(3, 12, 1, generator=g) > 0.4).float().expand(3, 12, 10)
    blocks = [(1.0, mr.Sense(maps, mask=m)) for m in masks]
    B = _Block(blocks, 0, 0, new, new)  # frames, coils; or both along one axis
    laid = mr.Reshape((1, 3, 4, 12, 10), B.oshape)
    images = mr.Reshape(B.ishape, (3, 12, 10)) @ mr.Permute((12, 3, 10), (1, 0, 2))
    A = mr.Permute(laid.oshape, (2, 0, 1, 4, 3)) @ laid @ B @ images
    A = A.H if adjoint else A
    x = torch.randn(A.ishape, dtype=torch.complex64, generator=g)
    want = x
    for f in reversed(A._factors()):
        want = f(want)
    assert torch.equal(A(x), want)
    if new:  # frames along part of an axis are at no even distance behind a Permute
        (step,) = _apply._plan(A, x.device).steps
        assert type(step.op) is _MovedBlock
    y = torch.randn(A.oshape, dtype=torch.complex64, generator=g)
    left, right = torch.vdot(y.flatten(), A(x).flatten()), A.H(y).flatten()
    assert abs(left - torch.vdot(right, x.flatten())) < 1e-4 * abs(left)


def test_parts_at_uneven_distances_are_moved_behind_the_blocks():
    maps = torch.randn(4, 6, 6, dtype=torch.complex64)
    B = _Block([(1.0, mr.Sense(maps))] * 3, 0, 0, True, True)
    # Two axes that hold half of the coils each with the frames: no part lies evenly.
    A = mr.Permute((6, 2, 6, 6), (1, 0, 2, 3)) @ mr.Reshape((6, 2, 6, 6), B.oshape) @ B
    x = torch.randn(A.ishape, dtype=torch.complex64)
    want = B(x).reshape(6, 2, 6, 6).permute(1, 0, 2, 3)
    torch.testing.assert_close(A(x), want)  # each by the way that was timed faster


@pytest.mark.parametrize("phase", [None, "shared", "each"])
@pytest.mark.parametrize("order", [(0, 1, 2), (1, 0, 2)])
def test_blocks_take_the_real_part_of_their_own_images(phase, order):
    """A series of real images behind blocks: a real image at a time, not all."""
    n, frames = (6, 5), 3
    each = [mr.Sense(cplx(2, *n, seed=t)) for t in range(frames)]
    blocks = _Block([(1.0, t) for t in each], 0, 0, True, True)
    stored = [(frames, *n)[a] for a in order]
    back = [order.index(a) for a in range(3)]
    moves = mr.Permute(stored, back)
    scale = {None: None, "shared": cplx(n[1]), "each": cplx(*stored[1:])}[phase]
    A = blocks @ moves @ mr.RealPart(stored, stored[0], scale)
    x, y = cplx(*stored), cplx(*A.oshape)
    seen = x.real if scale is None else x.real * scale
    want = blocks(seen.to(x.dtype).permute(back).contiguous())
    assert torch.allclose(A(x), want, atol=1e-5)
    left, right = (
        torch.vdot(A(x).ravel(), y.ravel()),
        torch.vdot(x.ravel(), A.H(y).ravel()),
    )
    assert abs(left.real - right.real) < 1e-3
    names = [s.op._name() for s in _apply._plan(A, x.device).steps]
    assert not any(name.startswith("RealPart") for name in names)


def test_a_card_takes_small_series_in_a_pass_of_their_own(monkeypatch):
    """Times of an A40: 200 x 64^2 4.6 ms with a pass for the order of the coils and
    13.5 without, 40 x 192^2 1.5 and 2.6; 6 x 192^3 57 and 58 with 2 GiB less."""
    from types import SimpleNamespace

    card = SimpleNamespace(type="cuda")
    a40 = _choices.Machine(*[5e11, 1e12, 1e8, 1e12, 1e12, 1e12, 6.3e-6])
    monkeypatch.setattr(_choices, "machine", lambda _: a40)
    monkeypatch.setattr(_stream, "available", lambda _: 40 << 30)

    def worth(frames, *n, steps=_algebra.INPUT):
        one = SimpleNamespace(ishape=(8, *n), oshape=n)
        whole = (frames, 8, *n)
        block = SimpleNamespace(terms=[one] * frames, ishape=whole, oshape=(frames, *n))
        return _algebra._worth(block, steps, whole, card)

    assert not worth(200, 64, 64) and not worth(40, 192, 192)
    assert not worth(200, 64, 64, steps=_algebra.OUTPUT)
    assert worth(6, 192, 192, 192)
    monkeypatch.setattr(_stream, "available", lambda _: 200 << 20)
    assert worth(40, 192, 192)  # the memory is short


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("trail", [0, 1, 2])
@pytest.mark.parametrize("shape, axis", [
    ((4,), 0), ((3, 4), 1), ((1, 4), 1), ((2, 3, 4), 2), ((4, 2, 3), 0),
    ((2, 1, 3, 4), 3), ((2, 3, 4, 2, 1, 5), 2), ((2, 1, 3, 2, 2, 4), 5),
])  # fmt: skip
def test_a_matrix_along_any_axis(shape, axis, trail, live):
    behind = len(shape) - axis - 1
    if trail > behind:
        pytest.skip("no such axes behind the matrix")
    own = shape[len(shape) - trail :]
    w = cplx(5, 4, *own, seed=3).requires_grad_(live)
    A = mr.Mix(w, shape, axis=axis)
    full = w.detach().clone().reshape(5, 4, *(1,) * (behind - trail), *own)
    full = full.expand(5, 4, *shape[axis + 1 :])
    x, y = cplx(*A.ishape, seed=4), cplx(*A.oshape, seed=5)

    def by(m, v):
        out = torch.einsum("kj...,aj...->ak...", m, v.reshape(-1, *v.shape[axis:]))
        return out.reshape(*v.shape[:axis], *out.shape[1:])

    ahead = by(full, x)
    back = by(full.transpose(0, 1).conj(), y)
    with torch.no_grad():
        for _ in range(2):
            assert (A(x) - ahead).norm() < 1e-5 * ahead.norm()
            assert (A.H(y) - back).norm() < 1e-5 * back.norm()
            both = by(full.transpose(0, 1).conj(), ahead)
            assert (A.N(x) - both).norm() < 1e-5 * both.norm()
            w.data.mul_(2)  # the values are read where they are
            ahead, back = 2 * ahead, 2 * back
            full = 2 * full
