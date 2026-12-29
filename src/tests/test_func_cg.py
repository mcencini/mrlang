"""torch.func derivatives of the solution map against dense complex128 systems."""

import mrlang as mr
import pytest
import torch
from test_algebra import cplx
from test_cg_weights import system


@pytest.mark.parametrize("real", [False, True])
@pytest.mark.parametrize("kind", ["shared", "maps", "mix"])
def test_func_cg(kind, real):
    shape = (6,) if kind == "mix" else (4, 4)
    w = cplx(*{"shared": shape, "maps": (3, 4, 4), "mix": (8, 6)}[kind], seed=12) / 3
    b = cplx(*shape, seed=13)
    directions = cplx(*w.shape, seed=14), cplx(*shape, seed=15), torch.tensor(0.25)
    if real:
        b = b.real
        directions = directions[0], directions[1].real, directions[2]

    def products(args, dirs, dense):
        def solve(m, r, s):
            if kind == "mix":
                n = m.mH @ m if dense else mr.Mix(m, shape).N
            else:
                n = system(m, kind, dense)
            if dense:
                K = n + s * torch.eye(r.numel(), dtype=n.dtype)
                return torch.linalg.solve(
                    K.to(m.dtype), r.flatten().to(m.dtype)
                ).reshape_as(r)
            return mr.cg(n, r, lam=s, iters=80, tol=1e-7, check=1)

        def loss(*v):
            return solve(*v).abs().square().mean()

        gradient = torch.func.grad(loss, argnums=(0, 1, 2))
        x, dx = torch.func.jvp(solve, args, dirs)
        g, h = torch.func.jvp(gradient, args, dirs)

        def along(*inputs):
            return torch.func.jvp(loss, inputs, dirs)[1]

        other = torch.func.grad(along, argnums=(0, 1, 2))(*args)
        return x, dx, *g, *h, *other

    args = w, b, torch.tensor(0.8)

    def double(t):
        return t.cdouble() if t.is_complex() else t.double()

    want = products(tuple(map(double, args)), tuple(map(double, directions)), True)
    got = products(args, directions, False)
    for result, ref in zip(got, want, strict=True):
        torch.testing.assert_close(result, ref.to(result), atol=5e-5, rtol=3e-4)


def test_fixed_batched():
    w = cplx(6, seed=8)
    normal = mr.Diagonal(w).N
    b = cplx(2, 6, seed=9)

    def solve(r):
        return mr.cg(normal, r, lam=0.8, iters=30, tol=1e-7, check=1)

    d = b.flip(0)
    x, dx = torch.func.jvp(solve, (b,), (d,))
    for v, r in [(x, b), (dx, d)]:
        torch.testing.assert_close(
            v, r / (w.abs().square() + 0.8), atol=2e-5, rtol=2e-5
        )


@pytest.mark.parametrize(
    "opts", [dict(lam=0), dict(lam=1, device="cpu"), dict(lam=1, x0=cplx(6, seed=1))]
)
def test_limits(opts):
    b = cplx(6, seed=9)
    n = mr.Diagonal(b).N
    with pytest.raises(NotImplementedError, match="torch.func CG"):
        torch.func.jvp(lambda r: mr.cg(n, r, **opts), (b,), (b,))
