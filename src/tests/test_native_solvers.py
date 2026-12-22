"""The C++ solver loops against their Python versions, and their gradients
against finite differences and a dense solve."""

import mrlang as mr
import pytest
import torch
import torch.autograd.forward_ad as fwAD
from mrlang import _solvers, _stream
from mrlang._native import Program
from mrlang._runtime import solver_library
from test_algebra import DEVICES, cplx, matrix, rel


@pytest.fixture(autouse=True)
def _built():
    if solver_library("cpu") is None:
        pytest.skip("the module is not built: tools/build_modules.py")


def problem(device, shape=(12, 10)):
    maps = cplx(3, *shape, seed=1).to(device)
    mask = (cplx(*shape, seed=2).real > -0.3).to(device)
    A = mr.Sense(maps, mask=mask)
    return A, A.H(A(cplx(*shape, seed=3).to(device)))


def operators(A, device):
    """Normal operators that run as a kernel, as sums, and through Python."""
    G = mr.Gradient(A.ishape)
    roll = mr.TorchOp(lambda x: torch.roll(x, 1, -1), A.ishape, A.ishape)
    return {
        "kernel": (A.N, True),
        "sum": (A.N + 0.2 * G.N + 0.1 * mr.Identity(A.ishape), True),
        "product": (0.02 * A.N @ A.N, True),
        "rolled": (roll.H @ A.N @ roll, False),
        "function": (lambda v: A.N(v) + 0.3 * v, False),
        "indexed": (A[:, 2:9].N, False),
    }


NAMES = list(operators(problem("cpu")[0], "cpu"))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("warm", [False, True])
def test_cg_does_what_the_python_loop_does(device, name, warm):
    A, b = problem(device)
    normal, native = operators(A, device)[name]
    if isinstance(normal, mr.LinearOperator):
        with _stream.reserve(b, 4):
            assert Program(normal, [b.clone() for _ in range(4)]).native == native
    x0 = b.flip(0) if warm else None
    kept = b.clone(), None if x0 is None else x0.clone()
    for settings in (
        {"iters": 6, "tol": 0.0, "check": 5},
        {"iters": 60, "tol": 1e-2, "check": 1},
        {"iters": 0, "tol": 0.0, "check": 5},
    ):
        got = mr.cg(normal, b, lam=0.1, x0=x0, **settings)
        want = _solvers._cg_in_python(normal, b, 0.1, x0, **settings)
        assert rel(got, want) < 1e-5
    assert torch.equal(b, kept[0])
    assert x0 is None or torch.equal(x0, kept[1])


@pytest.mark.parametrize("device", DEVICES)
def test_an_error_in_a_callback_comes_out(device):
    _, b = problem(device)
    calls = []

    def fails(v):
        calls.append(1)
        if len(calls) == 3:
            raise KeyError("mine")
        return v

    with pytest.raises(KeyError, match="mine"):
        mr.cg(fails, b, iters=10)
    assert len(calls) == 3


@pytest.mark.parametrize("device", DEVICES)
def test_the_gradient_of_a_solve_is_a_solve(device):
    A, b = problem(device)
    K = matrix(A.N, device) + 0.5 * torch.eye(b.numel(), device=device)
    c = cplx(*b.shape, seed=8).to(device)
    settings = {"iters": 80, "tol": 1e-7, "check": 1}
    b = b.requires_grad_()
    lam = torch.tensor(0.5, device=device, requires_grad=True)
    x = mr.cg(A.N, b, lam=lam, **settings)
    grads = torch.autograd.grad((c.conj() * x).sum().real, (b, lam))
    w = torch.linalg.solve(K, c.flatten()).reshape(b.shape)
    assert rel(grads[0], w) < 1e-4
    want = -(w.conj() * x.detach()).sum().real
    assert abs(grads[1] - want) < 1e-4 * abs(want)
    # Forward mode: the same map on a tangent.
    db = cplx(*b.shape, seed=9).to(device)
    with fwAD.dual_level():
        dual = fwAD.make_dual(b.detach(), db)
        out = fwAD.unpack_dual(mr.cg(A.N, dual, lam=0.5, **settings)).tangent
    assert rel(out.flatten(), torch.linalg.solve(K, db.flatten())) < 1e-4


@pytest.mark.parametrize("device", DEVICES)
def test_the_gradient_reaches_what_a_function_depends_on(device):
    A, b = problem(device)
    d = torch.full(b.shape, 0.7, device=device, requires_grad=True)
    c = cplx(*b.shape, seed=8).to(device)

    def loss(d):
        x = mr.cg(lambda v: A.N(v) + d * v, b, iters=80, tol=1e-7, check=1)
        return (c.conj() * x).sum().real

    (g,) = torch.autograd.grad(loss(d), d)
    K = matrix(A.N, device) + torch.diag(d.detach().flatten().to(torch.complex64))
    w, x = (torch.linalg.solve(K, v.flatten()) for v in (c, b))
    assert rel(g.flatten(), -(w.conj() * x).real) < 1e-4


def test_a_second_derivative_is_refused():
    A, b = problem("cpu", (4, 3))
    lam = torch.tensor(0.5, requires_grad=True)
    x = mr.cg(A.N, b, lam=lam, iters=60)
    (g,) = torch.autograd.grad(x.abs().square().sum(), lam, create_graph=True)
    with pytest.raises(RuntimeError):
        torch.autograd.grad(g, lam, retain_graph=True)
    with pytest.raises(RuntimeError, match="once_differentiable"):
        g.backward()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_scalars_stay_on_the_card():
    A, b = problem("cuda")
    lib = solver_library("cuda")
    before = lib.mrlang_cuda_solver_reads()
    mr.cg(A.N, b, lam=0.1, iters=20)
    assert lib.mrlang_cuda_solver_reads() == before
    mr.cg(A.N, b, lam=0.1, iters=20, tol=1e-30, check=5)
    assert lib.mrlang_cuda_solver_reads() == before + 4
