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


def test_mapped_directions():
    w = cplx(6, seed=10)
    n = mr.Diagonal(w).N
    scale = 1 / (w.abs().square() + 0.8)
    pre = mr.Diagonal(scale)

    def solve(r):
        return mr.cg(n, r, lam=0.8, precond=pre, iters=1, check=1)

    def loss(r):
        return solve(r).abs().square().sum()

    b = cplx(6, seed=11)
    ds = cplx(6, 3, seed=12)

    def hvp(d):
        return torch.func.jvp(torch.func.grad(loss), (b,), (d,))[1]

    for f, ref in [
        (solve, scale),
        (torch.func.grad(loss), 2 * scale.square()),
        (hvp, 2 * scale.square()),
    ]:
        got = torch.vmap(f, in_dims=1, out_dims=1)(ds)
        torch.testing.assert_close(got, ds * ref[:, None], atol=2e-5, rtol=2e-5)


def test_mapped_weight_curvature():
    w = cplx(6, seed=30)
    b = cplx(6, seed=31)
    ds = cplx(3, 6, seed=32)
    pre = mr.Diagonal(torch.linspace(0.7, 1.3, 6))

    def products(dense):
        def loss(v):
            if dense:
                x = b.cdouble() / (v.abs().square() + 0.8)
            else:
                x = mr.cg(
                    mr.Diagonal(v).N,
                    b,
                    lam=0.8,
                    precond=pre,
                    iters=30,
                    check=1,
                    tol=1e-7,
                )
            return x.abs().square().sum()

        def hvp(d):
            return torch.func.jvp(
                torch.func.grad(loss), (w.cdouble() if dense else w,), (d,)
            )[1]

        return torch.vmap(hvp)(ds.cdouble() if dense else ds)

    torch.testing.assert_close(
        products(False), products(True).cfloat(), atol=5e-5, rtol=3e-4
    )


def test_refuse_live_preconditioner():
    b = cplx(6, seed=1)
    n = mr.Diagonal(b).N

    def solve(w):
        return mr.cg(n, b, lam=0.8, precond=mr.Diagonal(w))

    with pytest.raises(NotImplementedError, match="fixed linear preconditioner"):
        torch.func.jvp(solve, (b.abs(),), (b.abs(),))


def test_mapped_loss_shared_weights():
    w = cplx(6, seed=40)
    batch = cplx(4, 6, seed=41)

    def loss(v):
        normal = mr.Diagonal(v).N

        def solve(r):
            return mr.cg(normal, r, lam=0.8, iters=30, check=1, tol=1e-7)

        return torch.vmap(solve)(batch).abs().square().sum()

    expected = -4 * w * batch.abs().square().sum(0) / (w.abs().square() + 0.8) ** 3
    torch.testing.assert_close(torch.func.grad(loss)(w), expected, atol=5e-5, rtol=3e-4)
