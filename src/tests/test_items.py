"""Frames, phases and contrasts solved one after another (``_items.py``)."""

import math

import mrlang as mr
import pytest
import torch
from mrlang import _items, priors
from mrlang._call import extension

FRAMES = 5
DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def cplx(*shape, seed=0):
    g = torch.Generator().manual_seed(seed + sum(shape))
    return torch.randn(*shape, dtype=torch.complex64, generator=g)


def close(a, b, tol=1e-4):
    assert float((a - b).norm()) <= tol * float(b.norm())


def rand(*shape, seed=3):
    return torch.rand(*shape, generator=torch.Generator().manual_seed(seed))


def problem(kind, device="cpu"):
    """An encoding of frames with samplings of their own."""
    return _problem(kind).to(device)


def _problem(kind, frames=FRAMES):
    plane, volume = (12, 14), (6, 12, 14)
    basis = torch.linalg.qr(torch.randn(4, 4))[0][:2]
    if kind == "planes":
        mask = (rand(frames, *plane) < 0.6).float()
        return mr.Sense(cplx(3, *plane), (frames, *plane), mask=mask)
    if kind == "bfloat16":
        mask = (rand(frames, *plane) < 0.6).float()
        how = {"mask": mask, "storage": torch.bfloat16}
        return mr.Sense(cplx(3, *plane), (frames, *plane), **how)
    if kind == "volumes":
        mask = (rand(frames, *volume[:2], 1) < 0.6).float()
        return mr.Sense(cplx(3, *volume), (frames, *volume), mask=mask)
    if kind == "kernels":
        mask = (rand(frames, *volume) < 0.6).float()
        how = {"mask": mask, "kernels": 5}
        return mr.Sense(cplx(3, *volume), (frames, *volume), **how)
    if kind == "contrasts":  # a basis on the second axis
        mask = (rand(frames, 4, *volume) < 0.6).float()
        return mr.Sense(cplx(3, *volume), mask=mask, basis=(None, basis))
    if kind == "contrasts first":
        mask = (rand(4, frames, *plane) < 0.6).float()
        return mr.Sense(cplx(3, *plane), mask=mask, basis=(basis, None))
    if kind == "radial planes":
        traj = (rand(frames, 150, 2) - 0.5) * 12
        return mr.Sense(cplx(3, *plane), traj=traj, basis=(None,), toeplitz=True)
    if kind == "radial":
        traj = (rand(frames, 900, 3) - 0.5) * 6
        return mr.Sense(cplx(3, *volume), traj=traj, basis=(None,), toeplitz=True)
    if kind == "gridded":
        traj = (rand(frames, 900, 3) - 0.5) * 6
        return mr.Sense(cplx(3, *volume), traj=traj, basis=(None,), toeplitz=False)
    raise ValueError(kind)


KINDS = (
    *("planes", "bfloat16", "volumes", "kernels", "contrasts", "contrasts first"),
    *("radial planes", "radial", "gridded"),
)


@pytest.fixture(autouse=True)
def few(monkeypatch):
    monkeypatch.setenv("MRLANG_PLACES", "2")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", KINDS)
def test_items_together_are_the_whole(kind, device):
    A = problem(kind, device)
    found = _items.separate(A.N)
    assert found is not None and found.count == FRAMES
    x = cplx(*A.ishape).to(device)
    want = A.N(x)
    there, back = found.view(x), torch.empty_like(want)
    for i in range(FRAMES):
        found.view(back)[i] = found.one(i, 0)(there[i].contiguous())
    close(back, want)
    if found.beside:
        some = found.one(1, 3)(there[1:4].contiguous())
        close(some, found.view(want)[1:4])


def test_what_joins_the_frames_has_no_items():
    plane = (12, 14)
    basis = torch.linalg.qr(torch.randn(4, 4))[0][:2]
    mask = (rand(4, *plane) < 0.6).float()
    A = mr.Sense(cplx(3, *plane), mask=mask, basis=basis)
    assert _items.separate(A.N) is None


def whole(run, monkeypatch):
    monkeypatch.setenv("MRLANG_PLACES", "0")
    x = run()
    monkeypatch.setenv("MRLANG_PLACES", "2")
    return x


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", KINDS)
def test_a_solve_goes_item_by_item(kind, device, monkeypatch):
    A = problem(kind, device)
    b = A.N(cplx(*A.ishape).to(device))
    b = b / b.abs().max()
    planned = []
    plan = _items.plan
    monkeypatch.setattr(
        _items, "plan", lambda *a: planned.append(plan(*a)) or planned[-1]
    )

    def cg():
        return mr.cg(A.N, b, iters=60, lam=0.1, tol=1e-6)

    close(cg(), whole(cg, monkeypatch), 1e-3)
    assert type(planned[0]) is _items.Items
    x = torch.zeros_like(b)

    def fista():
        return mr.fista(A.N, b, priors.L1(0.01), iters=8, step=0.05, x0=x)

    close(fista(), whole(fista, monkeypatch))
    tv = [priors.TotalVariation((-2, -1), 0.01), priors.L1(0.01)]

    def admm():
        return mr.admm(A.N, b, tv, rho=0.5, iters=6, cg_iters=40, cg_tol=1e-7)

    close(admm(), whole(admm, monkeypatch), 1e-3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", KINDS)
def test_linear_solves_beside_a_prior_along_time(kind, device, monkeypatch):
    A = problem(kind, device)
    b = A.N(cplx(*A.ishape).to(device))
    b = b / b.abs().max()
    at = _items.separate(A.N).axes[0]
    prior = priors.L1(0.05, joint_axes=(at,))
    made = []
    turns = _items.Turns
    monkeypatch.setattr(_items, "Turns", lambda *a: made.append(turns(*a)) or made[-1])

    def admm():
        return mr.admm(A.N, b, prior, rho=0.5, iters=6, cg_iters=40, cg_tol=1e-7)

    got = admm()
    assert made
    close(got, whole(admm, monkeypatch), 1e-3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["volumes", "contrasts", "radial"])
def test_unrolled_steps_and_their_gradient(kind, device, monkeypatch):
    A = problem(kind, device)
    b = A.N(cplx(*A.ishape).to(device))
    b = (b / b.abs().max()).requires_grad_()
    at = _items.separate(A.N).axes[0]

    def run():
        weight = torch.tensor(0.05, requires_grad=True, device=device)
        prior = priors.L1(weight, joint_axes=(at,))
        block = mr.ADMMBlock(prior, rho=0.5, cg_iters=40, cg_tol=1e-7)
        x = mr.Unrolled(block, 3)(A.N, b)
        return x, *torch.autograd.grad(x.abs().square().sum(), (b, weight))

    for got, want in zip(run(), whole(run, monkeypatch), strict=True):
        close(got.detach(), want.detach(), 2e-3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", KINDS)
def test_the_largest_eigenvalue_over_the_items(kind, device):
    """The loop over the parts in C++ and that in Python find the same."""
    from mrlang import _each, _native, _places

    A = problem(kind, device)
    b = A.N(cplx(*A.ishape).to(device))
    parts = _places.plan(A.N, [], b, b.device, 12, 4)
    assert type(parts) is _items.Items
    found = _each.largest(parts, 12, _native.noise)
    want = parts.largest(mr.max_eig)
    assert found is not None and abs(found - want) < 1e-2 * want


def test_a_card_takes_small_frames_together():
    """Until the solver's vectors are 256 MiB; volumes one by one (cost.h)."""

    def at_once(items, *image, coils_in_front=True):
        points = math.prod(image)
        return extension().items_at_once(
            *(True, items, points, True, coils_in_front, 4.0, 4, -1)
        )

    assert at_once(200, 192, 192) == 0  # all
    assert at_once(2000, 192, 192) == 223
    assert at_once(16, 192, 192, 192) == 1
