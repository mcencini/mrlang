"""Mixed CG sensitivities of block operators against explicit dense matrices."""

import shutil

import mrlang as mr
import pytest
import torch
from test_algebra import cplx


def system(w, kind, dense):
    a, b = w.unbind()
    if dense:
        A, B = torch.diag(a), torch.diag(b)
        if kind == "row":
            return torch.cat((A, 0.5j * B), 1)
        if kind == "diag":
            return torch.block_diag(A, B)
        if kind == "stack":
            return torch.stack((A, B), 1).flatten(0, 1)
        return torch.cat((torch.cat((A, 0.5j * B), 1), torch.cat((B, A), 1)), 0)
    A, B = mr.Diagonal(a), mr.Diagonal(b)
    if kind == "row":
        return mr.hstack([A, 0.5j * B])
    if kind == "diag":
        return mr.block_diag([A, B])
    if kind == "stack":
        return mr.stack([A, B], axis=1)
    return mr.block([[A, 0.5j * B], [B, A]])


@pytest.mark.parametrize("kind", ["row", "diag", "stack", "matrix"])
def test_blocks(kind, monkeypatch, tmp_path):
    # The transformed single-image block needs a diagonal kernel that is
    # absent in some precompiled CPU libraries.
    if shutil.which("mlir-translate-18"):
        monkeypatch.setenv("MRLANG_JIT", "1")
        monkeypatch.setenv("MRLANG_CACHE", str(tmp_path))
    n = 3 if kind == "stack" else 6
    args = (cplx(2, 3, seed=12) / 3, cplx(n, seed=13), torch.tensor(0.7))
    dirs = (cplx(2, 3, seed=14), cplx(n, seed=15), torch.tensor(0.3))

    def products(args, dirs, dense):
        def solve(w, b, s):
            a = system(w, kind, dense)
            if dense:
                return torch.linalg.solve(a.mH @ a + s * torch.eye(n, dtype=a.dtype), b)
            return mr.cg(a.N, b, lam=s, iters=50, tol=1e-7, check=1)

        def loss(*v):
            return solve(*v).abs().square().mean()

        g, h = torch.func.jvp(torch.func.grad(loss, argnums=(0, 1, 2)), args, dirs)
        return *torch.func.jvp(solve, args, dirs), *g, *h

    def double(v):
        return tuple(x.cdouble() if x.is_complex() else x.double() for x in v)

    want = products(double(args), double(dirs), True)
    from mrlang._apply import MissingKernel

    try:
        got = products(args, dirs, False)
    except MissingKernel as error:
        if shutil.which(
            "mlir-translate-18"
        ) or "no precompiled cpu kernel for Diagonal" not in str(error):
            raise
        pytest.skip("missing diagonal kernel and LLVM 18")
    for result, ref in zip(got, want, strict=True):
        torch.testing.assert_close(result, ref.to(result), atol=5e-5, rtol=3e-4)


@pytest.mark.parametrize("kind", ["row", "diag", "stack", "matrix"])
def test_block_reverse(kind):
    n = 3 if kind == "stack" else 6
    w = cplx(2, 3, seed=22) / 3
    b = cplx(2, n, seed=23)
    dw = cplx(2, 3, seed=24)

    def products(v, r, dense):
        v.requires_grad_()
        r.requires_grad_()
        a = system(v, kind, dense)
        if dense:
            x = torch.linalg.solve(a.mH @ a + 0.7 * torch.eye(n, dtype=a.dtype), r.T).T
        else:
            x = mr.cg(a.N, r, lam=0.7, iters=50, tol=1e-7, check=1)
        (g,) = torch.autograd.grad(x.abs().square().mean(), v, create_graph=True)
        return x, g, *torch.autograd.grad((dw.conj() * g).real.sum(), (v, r))

    want = products(w.cdouble(), b.cdouble(), True)
    got = products(w, b, False)
    for result, ref in zip(got, want, strict=True):
        torch.testing.assert_close(result, ref.to(result), atol=5e-5, rtol=3e-4)
