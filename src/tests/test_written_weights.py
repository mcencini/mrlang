"""Weights written into in place: every operator goes on with the new ones."""

import copy
import functools
import gc
import pickle
import weakref

import mrlang as mr
import pytest
import torch
from mrlang import _origin

N = (12, 16)


def noise(*shape, seed=0, real=False):
    g = torch.Generator().manual_seed(seed)
    dtype = torch.float32 if real else torch.complex64
    return torch.randn(shape, dtype=dtype, generator=g)


def spokes():
    a = torch.arange(9)[:, None] * 2.4
    r = torch.linspace(-0.45, 0.45, 24)[None]
    return torch.stack([r * a.cos(), r * a.sin()], -1) * N[0]


def coils(w):
    return mr.Coils(w, N)


def expanded(w):
    return mr.CoilKernels(w, N)


def masked(w):
    maps = mr.Coils(noise(3, *N, seed=5), N)
    F = mr.FFT(maps.oshape, axes=(-2, -1), centred=True)
    return mr.Sampling(w, maps.oshape) @ F @ maps


def in_turn(w):
    maps = mr.Coils(noise(3, *N, seed=5)[:, None], (2, *N))
    F = mr.FFT(maps.oshape, axes=(-2, -1), centred=False)
    M = mr.Mix(noise(5, 2, seed=6), maps.oshape, axis=1)
    return mr.Multiply(w, M.oshape) @ M @ F @ maps


def basis(w):
    maps = mr.Coils(noise(3, *N, seed=5)[:, None], (2, *N))
    F = mr.FFT(maps.oshape, axes=(-2, -1), centred=False)
    M = mr.Mix(w, maps.oshape, axis=1)
    return mr.Multiply(noise(1, 5, *N, seed=7), M.oshape) @ M @ F @ maps


def summed(w):
    D = mr.Diagonal(w, N)
    return 2.0 * D + mr.Diagonal(noise(*N, seed=8), N) @ D


def stacked(w):
    return mr.concatenate([mr.Diagonal(w, N), mr.Identity(N)])


def sense(w):
    return mr.Sense(w, mask=(noise(*N, seed=3, real=True) > 0).float())


def sense_mask(w):
    return mr.Sense(noise(3, *N, seed=5), mask=w)


def sense_spokes(w):
    return mr.Sense(w, traj=spokes())


def sense_weights(w):
    return mr.Sense(noise(3, *N, seed=5), traj=spokes(), weights=w)


def convolved(w):
    return mr.Convolve(w, N, axes=(0, 1))


def segments(w):
    E = mr.Sense(noise(3, *N, seed=5), mask=torch.ones(N))
    return mr.Segmented(E, w, noise(2, *N, seed=6))


def positions(w):
    return mr.NUFFT(w, N)


CASES = {
    "convolution": (convolved, lambda s: noise(3, 3, seed=s)),
    "segments": (segments, lambda s: noise(2, N[1], seed=s)),
    "positions": (positions, lambda s: spokes() * (0.5 + 0.1 * s)),
    "coils": (coils, lambda s: noise(3, *N, seed=s)),
    "expanded": (expanded, lambda s: noise(3, 4, 4, seed=s)),
    "masked": (masked, lambda s: noise(*N, seed=s, real=True)),
    "masked by lines": (masked, lambda s: noise(N[0], 1, seed=s, real=True)),
    "weights beside a basis": (in_turn, lambda s: noise(1, 5, *N, seed=s)),
    "basis": (basis, lambda s: noise(5, 2, seed=s)),
    "sum": (summed, lambda s: noise(*N, seed=s)),
    "stack": (stacked, lambda s: noise(*N, seed=s)),
    "sense": (sense, lambda s: noise(3, *N, seed=s)),
    "sense, mask": (sense_mask, lambda s: noise(*N, seed=s, real=True)),
    "sense, spokes": (sense_spokes, lambda s: noise(3, *N, seed=s)),
    "sense, density": (
        sense_weights,
        lambda s: noise(9, 24, seed=s, real=True).abs(),
    ),
}


def close(a, b):
    assert (a - b).norm() <= 2e-6 * b.norm(), float((a - b).norm() / b.norm())


@pytest.mark.parametrize("learned", [False, True])
@pytest.mark.parametrize("name", CASES)
def test_the_next_run_has_the_new_weights(name, learned):
    make, weights = CASES[name]
    w = weights(1).requires_grad_(learned)
    A = make(w)
    H, G = A.H, A.N
    x, y = noise(*A.ishape, seed=10), noise(*A.oshape, seed=11)
    runs = (lambda B: B(x), lambda B: B.H(y), lambda B: B.N(x))
    for seed in (2, 3):
        with torch.no_grad():
            for _ in range(2):  # the second is the short call
                old = [run(A) for run in runs]
                H(y), G(x)
            w.copy_(weights(seed))
            new = make(w.detach().clone())
            for _ in range(2):
                for run, before in zip(runs, old, strict=True):
                    close(run(A), run(new))
                    assert (run(A) - before).norm() > 1e-2 * before.norm()
                close(H(y), new.H(y))  # held since before
                close(G(x), new.N(x))


MADE_FROM = "convolution", "segments", "weights beside a basis"
COPIES = {
    "copy": copy.copy,
    "deepcopy": copy.deepcopy,
    "pickle": lambda A: pickle.loads(pickle.dumps(A)),
    "moved": lambda A: A.to("cpu", copy=True),
}


def own(A):
    """The arrays that an operator is made of, or those that are learned."""
    tensors, parts = _origin._held([A.__getstate__()])
    for part in parts:
        tensors += own(part)
    return [t for t in tensors if t.requires_grad] or tensors


@pytest.mark.parametrize("how", COPIES)
@pytest.mark.parametrize("learned", [False, True])
@pytest.mark.parametrize("name", CASES)
def test_a_copy_notices_too(name, learned, how):
    if how == "deepcopy" and learned and name in MADE_FROM:
        pytest.skip("PyTorch copies no tensor that was worked out from a learned one")
    make, weights = CASES[name]
    w = weights(1).requires_grad_(learned)
    A = make(w)
    x, y = noise(*A.ishape, seed=10), noise(*A.oshape, seed=11)
    runs = (lambda B: B(x), lambda B: B.H(y), lambda B: B.N(x))
    with torch.no_grad():
        first = [run(A) for run in runs]
        B = COPIES[how](A)
        for run, want in zip(runs, first, strict=True):
            for _ in range(2):
                close(run(B), want)
        for _ in range(2):
            seen = set()
            for t in own(B):
                if t.is_floating_point() or t.is_complex():
                    if t.data_ptr() not in seen:
                        t.mul_(1.25)
                    seen.add(t.data_ptr())
            C = B.to(
                "cpu", copy=True
            )  # what it holds now, and nothing worked out before
            for run, before in zip(runs, first, strict=True):
                close(run(B), run(C))
                assert (run(B) - before).norm() > 1e-2 * before.norm()
        if how != "copy":
            for run, want in zip(runs, first, strict=True):
                close(run(A), want)


def test_a_copy_of_maps():
    w = noise(3, *N, seed=1)
    A, x = mr.Coils(w, N), noise(*N, seed=2)
    want = A.N(x)
    B = copy.deepcopy(A)
    B(x), B.N(x)
    B.weights.mul_(3)
    close(B.N(x), 9 * want)
    w.mul_(2)
    close(B.N(x), 9 * want)
    close(A.N(x), 4 * want)


def test_a_copied_mask():
    """Kept as it was given, a row for all columns, and written out: either counts."""
    A, x = mr.Sampling(noise(N[0], 1, seed=1, real=True), N), noise(*N, seed=2)
    want = A.N(x)
    for part in ("given", "written out"):
        B = copy.deepcopy(A)
        close(B.N(x), want)
        (B._spread.compact if part == "given" else B.weights).mul_(2)
        close(B.N(x), 4 * want)
        close(B.weights, 2 * A.weights)
        close(A.N(x), want)


def test_a_copied_model_is_trained():
    """With its copied weights, and not those of the first one."""
    w = torch.nn.Parameter(noise(3, *N, seed=1))
    x = noise(*N, seed=2)
    first = {"maps": w, "A": mr.Sense(w, mask=torch.ones(N))}
    want = first["A"].N(x).detach()
    second = copy.deepcopy(first)
    v, B = second["maps"], second["A"]
    B.N(x).abs().square().sum().backward()
    assert v.grad is not None and w.grad is None
    with torch.no_grad():
        v -= 0.1 * v.grad / v.grad.abs().max()
        again = mr.Sense(v.detach().clone(), mask=torch.ones(N))
        close(B.N(x), again.N(x))
        close(mr.cg(B.N, x, iters=3, tol=0), mr.cg(again.N, x, iters=3, tol=0))
        close(first["A"].N(x), want)


@pytest.mark.parametrize("how", COPIES)
def test_a_copy_of_what_cannot_be_made_again(how):
    """An error, and no image of the old numbers."""
    turn = torch.tensor([0.1, 0.05, -0.1], requires_grad=True)
    A, x = mr.RigidTransform((8, 8, 8), (1.0,) * 3, shift=turn), noise(8, 8, 8, seed=2)
    if how == "deepcopy":  # PyTorch refuses it
        return
    B = COPIES[how](A)
    with torch.no_grad():
        close(B(x), A(x))
        for t in own(B):
            t.add_(0.1)
        with pytest.raises(RuntimeError, match="make the operator anew"):
            B(x)


def test_a_solve_after_a_step_of_an_optimizer():
    mask = (noise(*N, seed=3, real=True) > 0).float()
    w = noise(3, *N, seed=1).requires_grad_()
    A = mr.Sense(w, mask=mask)
    G, b = A.N, noise(*N, seed=4)
    optimizer = torch.optim.SGD([w], lr=0.1)
    for _ in range(3):
        optimizer.zero_grad()
        mr.cg(G, b, iters=6, lam=0.1, tol=0).abs().square().sum().backward()
        mine = w.grad.clone()
        v = w.detach().clone().requires_grad_()
        x = mr.cg(mr.Sense(v, mask=mask).N, b, iters=6, lam=0.1, tol=0)
        x.abs().square().sum().backward()
        close(mine, v.grad)
        optimizer.step()


def test_a_factor_that_is_gone_is_made_again():
    w = noise(3, *N, seed=1)
    G = masked_maps(w).N
    x = noise(*N, seed=2)
    G(x)
    gc.collect()
    w.mul_(2)
    close(G(x), masked_maps(w).N(x))


def masked_maps(w):
    C = mr.Coils(w, N)
    F = mr.FFT(C.oshape, axes=(-2, -1), centred=True)
    mask = (noise(N[0], 1, seed=3, real=True) > 0).float()
    return mr.Sampling(mask.expand(N).contiguous(), C.oshape) @ F @ C


LARGE = 128, 128


def test_an_error_where_it_cannot_be_made_again():
    w = noise(*LARGE, seed=1)
    D = mr.Diagonal(w[:, :], LARGE)  # the view is gone at once
    D(noise(*LARGE))
    gc.collect()
    w.mul_(2)
    with pytest.raises(RuntimeError, match="written into"):
        D(noise(*LARGE))


def test_what_was_made_for_the_call_is_there_for_a_learned_encoding():
    w = noise(3, *LARGE, seed=1).requires_grad_()
    mask = noise(*LARGE, seed=3, real=True) > 0
    G = mr.Sense(w, mask=mask.float()).N
    x = noise(*LARGE, seed=2)
    with torch.no_grad():
        G(x)
        gc.collect()
        w.mul_(2)
        close(G(x), mr.Sense(w, mask=mask.float()).N(x))


def test_no_tensor_is_kept_for_it():
    w = noise(3, *LARGE, seed=1)
    assert _origin.counter(w).untyped_storage().nbytes() == 0
    A = mr.Coils(w, LARGE, storage=torch.bfloat16)  # a copy in half the memory
    A.N(noise(*LARGE))
    held = weakref.ref(w)
    del w
    assert held() is None


@pytest.mark.parametrize("learned", [False, True])
def test_an_operator_is_freed_with_its_last_reference(learned):
    w = noise(3, *N, seed=1).requires_grad_(learned)
    A = masked_maps(w)
    A.H(A(noise(*N))), A.N(noise(*N)), A.N.H
    gc.disable()
    try:
        gone, weights = weakref.ref(A), weakref.ref(w)
        del A, w
        assert gone() is None and weights() is None
    finally:
        gc.enable()


def test_nothing_is_made_again_without_need():
    w = noise(3, *N, seed=1)
    A = mr.Coils(w, N)
    G = A.N
    G(noise(*N))
    kept = dict(G._kept)
    G(noise(*N))
    assert A.N is G and G._kept["ready"] is kept["ready"]


HALVES = {"devices": ["cpu", "cpu"]}


@pytest.mark.parametrize("learned", [False, True])
@pytest.mark.parametrize("form", ["operator", "function", "divided"])
def test_an_encoding_in_parts(form, learned):
    w = noise(4, *N, seed=1).requires_grad_(learned)
    mask, x = torch.ones(N), noise(*N, seed=2)
    given = {"mask": mask}
    more = {}
    if form == "divided":  # the function of A^H A in two halves
        given, more = {"traj": spokes()}, {"low_memory": True}
    whole = mr.Sense(w, **given)
    if form != "operator":

        def whole(part):
            return mr.Sense(part(w), **{k: part.whole(t) for k, t in given.items()})

    A = mr.distribute(whole, **HALVES, **more)
    H, normal = A.H, A.N
    with torch.no_grad():
        y = A(x)
        H(y), normal(x)
        for s in (5, 6):
            w.copy_(noise(4, *N, seed=s))
            B = mr.Sense(w.detach().clone(), **given)
            for _ in range(2):
                close(normal(x), A.N(x))
                close(A(x), B(x))
                close(H(y), B.H(y))
                assert (A.N(x) - B.N(x)).norm() < 2e-3 * B.N(x).norm()


def test_an_encoding_in_parts_whose_maps_are_gone():
    """The parts do not keep the whole, nor the old numbers after a write."""
    n = 96, 96  # more than any recipe keeps
    w = noise(4, *n, seed=1)
    A = mr.distribute(mr.Sense(w, mask=torch.ones(n)), **HALVES)
    x = noise(*n, seed=2)
    A.N(x)
    gone, same = weakref.ref(w), w.detach()
    del w
    gc.collect()
    assert gone() is None
    same.mul_(2)
    with pytest.raises(RuntimeError, match="make the operator anew"):
        A.N(x)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bool])
@pytest.mark.parametrize("prior", [mr.priors.L1, mr.priors.TotalVariation])
def test_factors_of_a_weight(prior, dtype):
    """``where`` of a prior, read as it is or in another type."""
    A, b = mr.Sampling(torch.ones(N), N), noise(*N, seed=3)
    one = prior is mr.priors.L1
    make = prior if one else functools.partial(prior, (0, 1))
    where = (torch.rand(N) > 0.3).to(dtype)
    p = make(0.3, where=where)

    def images(p):
        return (
            mr.admm(A.N, b, p, iters=6),
            mr.fista(A.N, b, p, iters=6, step=0.9) if one else b,
        )

    before = images(p)
    where.copy_(torch.rand(N) > 0.7)
    after, want = images(p), images(make(0.3, where=where.clone()))
    for a, w in zip(after, want, strict=True):
        close(a, w)
    assert (before[0] - after[0]).norm() > 1e-3 * before[0].norm()
    if dtype != torch.bool:
        where.fill_(2)
        with pytest.raises(ValueError, match="factors from 0 to 1"):
            images(p)
