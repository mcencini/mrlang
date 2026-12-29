"""Coil maps kept as k-space kernels follow the kernels, and their scale, when those are
written into between two calls: as they would be in an operator made anew."""

import gc
import weakref

import mrlang as mr
import pytest
import torch
from mrlang import _composed
from test_maps_where_used import passes  # noqa: F401

IMAGES = {  # the kernels' size, the image's: the last two are cut on the way
    "plane": ((5, 5), (24, 28)),
    "volume": ((5, 4, 5), (12, 16, 20)),
    "thin plane": ((3, 9), (24, 8)),
    "thin volume": ((3, 3, 9), (12, 16, 8)),
}


def cplx(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, dtype=torch.complex64, generator=g)


def rand(*shape, seed=1):
    return torch.rand(*shape, generator=torch.Generator().manual_seed(seed))


def _sense(C, shape, **more):
    return mr.Sense(C, shape, mask=(rand(*shape) > 0.4).float(), **more)


def _frames(C, shape):
    masks = (rand(6, *shape) > 0.6).float()
    basis = torch.linalg.qr(cplx(6, 2))[0].T
    if len(shape) == 3:
        masks = masks[:, :1]  # lines read out along z
    return mr.Sense(C, (2, *shape), mask=masks, basis=basis)


def _grappa(C, shape):
    if len(shape) < 3:
        pytest.skip("kernels of a volume")
    mask = torch.zeros(shape)
    mask[:, ::2] = 1
    F = mr.FFT(C.oshape, axes=(1, 2, 3))
    # Its own kernels are found once, from the maps as they were.
    C0 = mr.Coils(cplx(*C.oshape, seed=2), shape)
    full = F(C0(torch.ones(shape, dtype=torch.complex64)) + 0.1 * cplx(*C.oshape))
    size = tuple(min(n, m) for n, m in zip((3, 3, 3), shape, strict=True))
    return C.H @ F.H @ mr.Grappa(full, mask, size)


def _shots(C, shape):
    if len(shape) < 3:
        pytest.skip("poses of a volume")
    of = (rand(*shape[:2]) * 3).long()
    masks = torch.stack([of == s for s in range(3)])
    A = mr.ShotSense(C, masks)
    skew = 0.1 * rand(3, 3, 3).double()
    return A.posed(torch.linalg.matrix_exp(skew - skew.mT), rand(3, 3))


MADE = {
    "maps": lambda C, shape: C,
    "sampled": _sense,
    "samples": lambda C, s: mr.Sense(C, s, traj=rand(400, len(s)) - 0.5),
    "phase": lambda C, s: _sense(C, s, phase=torch.polar(torch.ones(s), rand(*s))),
    "weighted": lambda C, s: C @ mr.Diagonal(rand(*s) + 0.5),
    "sum": lambda C, s: _sense(C, s).N + 0.5 * C.N + 0.1 * mr.Diagonal(rand(*s)),
    "energy": lambda C, s: 0.5 * C.N + 0.1 * mr.Diagonal(rand(*s)),
    "frames": _frames,
    "grappa": _grappa,
    "shots": _shots,
}

USED = {
    "forward": lambda A, x: A(x),
    "adjoint": lambda A, x: A.H(A(x)),
    "normal": lambda A, x: A.N(x),
    "cg": lambda A, x: mr.cg(A.N, x, iters=3),
    "fista": lambda A, x: mr.fista(A.N, x, mr.priors.L1(1e-3), iters=3),
}


def _written(C, what):
    t = C.kernels if what == "kernels" else C.scale
    t.mul_(torch.linspace(0.2, 2, t.numel()).view(t.shape))


def _off(a, b):
    return float((a - b).norm() / b.norm())


def _coils(image, scaled=True, coils=4):
    size, shape = IMAGES[image]
    scale = rand(*shape, seed=3) + 0.5 if scaled else None
    return mr.CoilKernels(cplx(coils, *size, seed=2), shape, scale=scale), shape


def _anew(C):
    scale = None if C.scale is None else C.scale.clone()
    return mr.CoilKernels(C.kernels.clone(), C.ishape, C.oversampling, scale)


@pytest.mark.parametrize("what", ["kernels", "scale"])
@pytest.mark.parametrize("made", MADE)
@pytest.mark.parametrize("image", IMAGES)
def test_as_an_operator_made_anew(image, made, what):
    C, shape = _coils(image)
    A = MADE[made](C, shape)
    x = cplx(*A.ishape, seed=4)
    uses = USED if made != "grappa" else {"forward": USED["forward"]}
    held = A.N
    for use in uses.values():
        use(A, x), use(A, x)  # the second one by the short way
    _written(C, what)
    B = MADE[made](_anew(C), shape)
    for name, use in uses.items():
        for _ in range(2):
            assert _off(use(A, x), use(B, x)) < 1e-6, name
    assert _off(held(x), B.N(x)) < 1e-6


@pytest.mark.parametrize("made", ["maps", "sampled", "samples"])
@pytest.mark.parametrize("image", IMAGES)
def test_a_slab_of_coils_at_a_time(image, made):
    C, shape = _coils(image)
    A = MADE[made](C, shape)
    x = cplx(*A.ishape, seed=4)
    with mr.memory(slab=2):
        A(x), A.N(x)
        _written(C, "kernels"), _written(C, "scale")
        B = MADE[made](_anew(C), shape)
        assert _off(A(x), B(x)) < 1e-6
        assert _off(A.N(x), B.N(x)) < 1e-6


@pytest.mark.parametrize("image", IMAGES)
def test_every_way_of_the_passes(image, passes, monkeypatch):  # noqa: F811
    monkeypatch.setattr(_composed, "_library", lambda d: _composed._entries(passes))
    monkeypatch.setattr(_composed.Composed, "called", None, raising=False)
    C, shape = _coils(image)
    x = cplx(*shape, seed=4)
    here = torch.device("cpu")
    A = _sense(C, shape).N
    names = list(_composed.ways(A, here, lacking=False))
    assert names
    for name in names:
        A = _sense(C, shape).N
        _composed.force(A, here, name)
        A(x)
        _written(C, "kernels")
        assert _off(A(x), _sense(_anew(C), shape).N(x)) < 1e-5, name


def test_a_gradient_after_the_kernels_were_written():
    C, shape = _coils("plane")
    A = _sense(C, shape)
    x = cplx(*shape).requires_grad_()
    A.N(x.detach()), A.H(A(x.detach()))
    _written(C, "kernels")
    A(x).abs().square().sum().backward()
    assert _off(x.grad, 2 * _sense(_anew(C), shape).N(x.detach())) < 1e-6


def test_maps_given_in_place_of_the_kernels_stay():
    C, shape = _coils("plane", scaled=False)
    C.weights = maps = cplx(4, *shape)
    x = cplx(*shape, seed=5)
    C(x)
    _written(C, "kernels")
    assert _off(C(x), maps * x) < 1e-6


def test_kernels_in_other_memory_are_refused():
    C, shape = _coils("plane")
    x = cplx(*shape)
    C(x)
    C.kernels.data = C.kernels.clone()
    with pytest.raises(RuntimeError, match="other memory"):
        C(x)


def test_nothing_keeps_the_maps():
    """What follows the kernels leads to no circle: all goes with the last reference."""
    C, shape = _coils("thin volume")
    A, x = MADE["sum"](C, shape), cplx(*shape)
    A(x), C(x), C.N(x)
    gone = [weakref.ref(t) for t in (C.weights, C._energy.weights)]
    gc.disable()
    try:
        del A, C
        assert [t() for t in gone] == [None, None]
    finally:
        gc.enable()
