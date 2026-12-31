"""Leading channels and tied coefficients in generated CPU stencils."""

import itertools
import sys

import mrlang as mr
import pytest
import torch
from mrlang._stencil import stencil
from test_stencil import compiler  # noqa: F401


def _direct(x, w, offsets, routes, outputs, boundary):
    # Enumerate forward scalar equations only. Autograd through these
    # sums provides both transposes independently of the compiler.
    spatial = x.shape[1:]
    values = []
    for channel in range(outputs):
        for p in itertools.product(*(range(n) for n in spatial)):
            total = x.new_zeros(())
            for delta, (out, inp, slot) in zip(offsets, routes, strict=True):
                if out != channel:
                    continue
                q = []
                for a, n in enumerate(spatial):
                    j = p[a] + delta[a]
                    if boundary[a] == "periodic":
                        j %= n
                    elif boundary[a] == "clamp":
                        j = max(0, min(j, n - 1))
                    elif j < 0 or j >= n:
                        break
                    q.append(j)
                else:
                    weight = w[slot] if w.ndim == 1 else w[(slot, *p)]
                    total = total + weight * x[(inp, *q)]
            values.append(total)
    return torch.stack(values).view(outputs, *spatial)


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("spatial", [(3, 5), (1, 3, 4)])
@pytest.mark.parametrize("varying", [True, False])
def test_channel_stencil(spatial, varying):
    # Input 1, output 2 and slot 1 are deliberately unused.
    routes = [(0, 0, 0), (1, 2, 0), (1, 2, 0), (0, 2, 2), (3, 0, 0)]
    offsets = [(1, -7, 0), (-3, 1, -1), (-3, 1, -1), (0, 0, 1), (-1, 0, 2)]
    offsets = [d[: len(spatial)] for d in offsets]
    boundary = ("clamp", "periodic", "zero")[: len(spatial)]
    rng = torch.Generator().manual_seed(918)
    x = torch.randn(
        3, *spatial, generator=rng, dtype=torch.complex128, requires_grad=True
    )
    y = torch.randn(4, *spatial, generator=rng, dtype=x.dtype)
    w = torch.randn(
        (3, *spatial) if varying else (3,),
        generator=rng,
        dtype=torch.float64 if varying else x.dtype,
        requires_grad=True,
    )

    def apply(u, v, adjoint=False):
        return stencil(
            u,
            v,
            offsets,
            [m == "periodic" for m in boundary],
            clamp=[m == "clamp" for m in boundary],
            channels=(3, 4),
            routes=routes,
            adjoint=adjoint,
        )

    expected = _direct(x, w, offsets, routes, 4, boundary)
    got = apply(x, w)
    torch.testing.assert_close(got, expected)
    dx, dw = torch.autograd.grad(expected, (x, w), y)
    torch.testing.assert_close(torch.autograd.grad(got, (x, w), y), (dx, dw))
    torch.testing.assert_close(apply(y, w, adjoint=True), dx)
    _, tangent = torch.func.jvp(apply, (x, w), (x, w))
    torch.testing.assert_close(tangent, 2 * expected)


@pytest.mark.usefixtures("compiler")
@pytest.mark.skipif(sys.platform == "win32", reason="dynamic binding")
def test_channel_stencil_bundle(tmp_path, monkeypatch):
    x = torch.randn(2, 3, 5, dtype=torch.float32, requires_grad=True)
    w = torch.tensor([2.0, -1.0], requires_grad=True)
    opts = dict(
        offsets=[(0, 0), (1, 0)],
        periodic=[True, False],
        channels=(2, 1),
        routes=[(0, 0, 0), (0, 1, 1)],
    )
    with mr.build_stencils(tmp_path / "routed"):
        stencil(x, w, **opts)
    monkeypatch.setenv("MRLANG_JIT", "0")
    with mr.use_stencils(tmp_path / "routed"):
        got = stencil(x, -w, **opts)
        expected = -(w[0] * x[0] + w[1] * x[1].roll(-1, 0)).unsqueeze(0)
        torch.testing.assert_close(got, expected)
        torch.testing.assert_close(
            torch.autograd.grad(got.sum(), (x, w)),
            torch.autograd.grad(expected.sum(), (x, w)),
        )


@pytest.mark.parametrize(
    "routes", [None, [], [(0, 1)], [(1, 0, 0)], [(0, -1, 0)], [(0, 0, 1)]]
)
def test_route_validation(routes):
    with pytest.raises(ValueError):
        stencil(
            torch.ones(2, 5),
            torch.ones(1),
            [(0,)],
            [False],
            channels=(2, 1),
            routes=routes,
        )
