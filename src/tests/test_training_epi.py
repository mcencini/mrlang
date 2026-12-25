"""Echo-planar encodings inside a network that is trained: the gradients to the image,
the coil maps and the network, against every step written out, and what runs."""

import mrlang as mr
import pytest
import torch
import torch.autograd.forward_ad as fwAD
from mrlang import _apply, _live_maps
from test_line_times import case, cplx, off

KINDS = ["lattice", "lines", "random", "one slice", "together"]


def scene(kind, known, field):
    """``make(maps)``, an encoding, and ``written(maps, x)``, the same one line after
    another where there is a field map."""
    E, f, times = case(kind)
    C = E._factors()[-1]
    maps = C.weights.detach().clone()
    if kind == "together":
        maps = maps.movedim(0, 1)  # as Sense takes them: slices, coils
    P = torch.polar(torch.ones(E.ishape), cplx(*E.ishape, seed=9).real)

    def plain(maps):
        factors = E._factors()
        if kind == "together":
            maps = maps.movedim(1, 0)
        new = mr.Coils(maps, E.ishape)
        for g in reversed(factors[:-1]):
            new = g @ new
        return new

    def make(maps):
        A = plain(maps)
        A = mr.FieldCorrected(A, f, times[:, None]) if field else A
        return A @ mr.RealImage(P) if known else A

    def written(maps, x):
        x = x.real * P if known else x
        A = plain(maps)
        if not field:
            for g in reversed(A._factors()):
                x = g(x)
            return x
        out = torch.zeros(E.oshape, dtype=torch.complex64)
        for j, t in enumerate(times):
            turned = x * torch.polar(torch.ones_like(f), 2 * torch.pi * f * t)
            row = torch.zeros(E.oshape[-2], 1)
            row[j] = 1
            for g in reversed(A._factors()):
                turned = g(turned)
            out = out + row * turned
        return out

    return make, written, maps


@pytest.mark.parametrize("field", [False, True])
@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("part", ["A", "A.H", "A.N"])
def test_gradients_reach_the_image_and_the_maps(part, kind, known, field):
    make, written, maps = scene(kind, known, field)
    m, n = maps.clone().requires_grad_(), maps.clone().requires_grad_()
    A = make(m)
    x = cplx(*A.ishape, seed=1)
    y = cplx(*A.oshape, seed=2)
    u, v = (y if part == "A.H" else x).clone().requires_grad_(), None
    v = u.detach().clone().requires_grad_()
    if part == "A":
        w = y
        got = torch.vdot(w.flatten(), A(u).flatten()).real
        want = torch.vdot(w.flatten(), written(n, v).flatten()).real
    elif part == "A.H":  # Re <x, A^H y> = Re <A x, y>
        w = x
        got = torch.vdot(w.flatten(), A.H(u).flatten()).real
        want = torch.vdot(written(n, w).flatten(), v.flatten()).real
    else:
        w = cplx(*A.ishape, seed=3)
        got = torch.vdot(w.flatten(), A.N(u).flatten()).real
        want = torch.vdot(written(n, w).flatten(), written(n, v).flatten()).real
    got.backward()
    want.backward()
    assert abs(got - want) < 1e-5 * w.norm() * u.norm()
    assert off(u.grad, v.grad) < 3e-6
    assert off(m.grad, n.grad) < 3e-6


def test_the_maps_gradient_is_the_kernel_of_the_image_and_keeps_no_coil_images():
    make, _, maps = scene("lattice", False, False)
    A = make(maps.requires_grad_())
    x = cplx(*A.ishape, seed=1).requires_grad_()
    kept = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: kept.append(t.shape) or t, lambda t: t
    ):
        y = A.N(x)
    assert kept == [x.shape, maps.shape]
    (N,) = A.N._kept["normals"]
    assert type(N) is _live_maps.CoilNormal and N.alike
    y.abs().square().sum().backward()
    assert "short transforms" in _apply.describe(N.one[1], torch.device("cpu"))


@pytest.mark.parametrize("field", [False, True])
@pytest.mark.parametrize("kind", ["lattice", "together"])
@pytest.mark.parametrize("part", ["A", "A.H", "A.N"])
def test_second_derivatives_and_changes_forward(part, kind, field):
    make, written, maps = scene(kind, False, field)
    A = make(maps)
    x = cplx(*(A.oshape if part == "A.H" else A.ishape), seed=1)
    w = cplx(*(A.oshape if part == "A" else A.ishape), seed=2)

    def pairing(way, m, u):
        """``Re <w, op(u)>``"""
        if way == "kernel":
            B = make(m)
            y = {"A": lambda: B, "A.H": lambda: B.H, "A.N": lambda: B.N}[part]()(u)
            return torch.vdot(w.flatten(), y.flatten()).real
        a = written(m, w) if part != "A" else w
        b = u if part == "A.H" else written(m, u)
        return torch.vdot(a.flatten(), b.flatten()).real

    found = []
    for way in ("kernel", "written"):
        m, u = maps.clone().requires_grad_(), x.clone().requires_grad_()
        du, dm = torch.autograd.grad(pairing(way, m, u), (u, m), create_graph=True)
        size = du.abs().square().sum() + dm.abs().square().sum()
        second = torch.autograd.grad(size, (u, m))
        found.append((du.detach(), dm.detach(), *second))
    for got, want in zip(*found, strict=True):
        assert off(got, want) < 5e-6

    du, dm = found[1][:2]
    change = cplx(*maps.shape, seed=5), cplx(*x.shape, seed=6)
    with fwAD.dual_level():
        duals = [fwAD.make_dual(v, d) for v, d in zip((maps, x), change, strict=True)]
        got = fwAD.unpack_dual(pairing("kernel", *duals)).tangent
    want = sum(
        torch.vdot(d.flatten(), c.flatten()).real
        for d, c in zip((dm, du), change, strict=True)
    )
    assert abs(got - want) < 1e-5 * w.norm() * x.norm()


@pytest.mark.parametrize("field", [False, True])
@pytest.mark.parametrize("part", ["A", "A.H", "A.N"])
def test_the_transforms_of_torch_func_reach_the_maps(part, field):
    make, _, maps = scene("lattice", False, field)
    A = make(maps)
    x = cplx(*(A.oshape if part == "A.H" else A.ishape), seed=1)

    def energy(m):
        B = make(m)
        y = {"A": lambda: B, "A.H": lambda: B.H, "A.N": lambda: B.N}[part]()(x)
        return y.abs().square().sum()

    got = torch.func.grad(energy)(maps)
    m = maps.clone().requires_grad_()
    energy(m).backward()
    assert off(got, m.grad) < 3e-6


class Net(torch.nn.Module):
    """Small, on real and imaginary parts, of images with any axes in front."""

    def __init__(self):
        super().__init__()
        self.one, self.two = (torch.nn.Conv2d(a, b, 3, padding=1) for a, b in ((2, 4), (4, 2)))  # fmt: skip # noqa: E501

    def forward(self, x):
        v = torch.view_as_real(x).movedim(-1, -3).flatten(0, -4)
        v = v + self.two(torch.tanh(self.one(v)))
        v = v.unflatten(0, x.shape[:-2]).movedim(-3, -1).contiguous()
        return torch.view_as_complex(v)


@pytest.mark.parametrize("frames", [None, 3])
@pytest.mark.parametrize("field", [False, True])
@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize("kind", ["lattice", "together"])
def test_an_unrolled_network_learns(kind, known, field, frames):
    torch.manual_seed(0)
    make, written, maps = scene(kind, known, field)
    A = make(maps)
    lead = () if frames is None else (frames,)
    y = cplx(*lead, *A.oshape, seed=4)
    net = Net()
    prior = mr.priors.ImplicitPrior(net)
    model = mr.Unrolled(mr.ISTBlock(prior, step=0.2), iterations=3)
    found = []
    for way in ("mrlang", "written"):
        m = maps.clone().requires_grad_()
        net.zero_grad()
        if way == "mrlang":
            A = make(m)
            b = A.H(y) if frames is None else torch.stack([A.H(f) for f in y])
            x = model(A.N, b)
        else:

            def adjoint(v, m=m, A=A):
                x = torch.zeros(A.ishape, dtype=torch.complex64, requires_grad=True)
                k = written(m, x)
                return torch.autograd.grad(k, x, v, create_graph=True)[0]

            images = []
            for f in y if frames is not None else [y]:
                b = adjoint(f)
                x = torch.zeros_like(b)
                for _ in range(3):
                    x = net(x)
                    x = x - 0.2 * (adjoint(written(m, x)) - b)
                images.append(net(x))
            x = images[0] if frames is None else torch.stack(images)
        x.abs().square().sum().backward()
        found.append([x.detach(), m.grad, *(p.grad.clone() for p in net.parameters())])
    for got, want in zip(*found, strict=True):
        assert off(got, want) < 2e-5
