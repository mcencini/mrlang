"""Encodings inside ``torch.compile``: one graph, the same numbers."""

import gc
import shutil
import sys
import weakref

import mrlang as mr
import pytest
import torch
from test_algebra import DEVICES, cplx, rel
from test_keeping import Net, encoding
from torch import nn

testing = pytest.importorskip("torch._dynamo.testing")
pytest.importorskip("torch._library.opaque_object")

N = 12


@pytest.fixture(autouse=True)
def fresh():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


class Own(nn.Module):
    """An unrolled network as one writes it without ``mr.Unrolled``."""

    def __init__(self):
        super().__init__()
        self.net = nn.Conv3d(2, 2, 3, padding=1)
        self.step = nn.Parameter(torch.tensor(0.5))

    def forward(self, A, y):
        x = b = A.H(y)
        for _ in range(3):
            x = x - self.step * (A.N(x) - b)
            r = self.net(torch.view_as_real(x).movedim(-1, 0)[None])
            x = x + 0.1 * torch.view_as_complex(r[0].movedim(0, -1).contiguous())
        return A(x), x


def gradients(model, weights, *given):
    y, x = model(*given)
    loss = x.abs().square().sum() + y.abs().square().sum()
    return [x.detach(), *torch.autograd.grad(loss, weights)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("backend", ["eager", "aot_eager", "inductor"])
def test_a_network_around_an_encoding_is_one_graph(device, backend):
    cxx = "cl" if sys.platform == "win32" else "g++"
    if backend == "inductor" and device == "cpu" and not shutil.which(cxx):
        pytest.skip("PyTorch's inductor compiles C++ for the CPU: no compiler here")
    torch.manual_seed(0)
    model = Own().to(device)
    weights = list(model.parameters())
    count = testing.CompileCounterWithBackend(backend)
    compiled = torch.compile(model, backend=count)
    for seed in range(3):  # another scan, no other compilation
        A = encoding(device)
        y = A(cplx(N, N, N, seed=seed).to(device))
        want = gradients(model, weights, A, y)
        for a, b in zip(gradients(compiled, weights, A, y), want, strict=True):
            assert rel(a, b) < 1e-5
    assert count.frame_count == len(count.graphs) == 1
    nodes = [str(n.target) for n in count.graphs[0].graph.nodes]
    assert sum("mrlang" in n for n in nodes) == 5


def test_another_size_is_compiled_again():
    count = testing.CompileCounterWithBackend("eager")
    compiled = torch.compile(lambda A, x: A.N(x), backend=count, dynamic=False)
    for n in (4, 6, 4):
        A, x = mr.Diagonal(cplx(n, seed=1)), cplx(n, seed=2)
        assert rel(compiled(A, x), A.N(x)) < 1e-6
    assert count.frame_count == 2


def test_what_a_network_asks_of_an_operator_stays_right():
    A = encoding("cpu")
    y = A(cplx(N, N, N, seed=1))
    eye, prior = mr.Identity(A.ishape), mr.priors.L1(0.01)
    asked = [
        lambda A, y: (A.N + 0.5 * eye)(A.H(y)),
        lambda A, y: (eye @ A.N)(A.H(y)),
        lambda A, y: (0.5 * A.N - A.N / 3)(A.H(y)),
        lambda A, y: A.H(y).reshape(A.H.oshape),
        lambda A, y: A.H.H(A.H(y)) + A.H.N(y),
        lambda A, y: A.H(torch.stack([y, 2 * y])),
        lambda A, y: mr.cg(A.N, A.H(y), iters=4),
        lambda A, y: mr.fista(A.N, A.H(y), prior, iters=3),
        lambda A, y: mr.admm(A.N, b=A.H(y), priors=prior, iters=2),
        lambda A, y: mr.max_eig(A.N, A.H(y)) * y,
        lambda A, y: mr.Unrolled(mr.ADMMBlock(prior), 2)(A.N, A.H(y)),
    ]
    for f in asked:
        torch._dynamo.reset()
        assert rel(torch.compile(f, backend="eager")(A, y), f(A, y)) < 1e-5


def test_weights_of_an_operator_are_learned_inside():
    maps = cplx(3, N, N, seed=1).requires_grad_()

    def loss(x):
        C = mr.Coils(maps, (N, N))
        return C.N(x).abs().square().sum()

    x = cplx(N, N, seed=2)
    (want,) = torch.autograd.grad(loss(x), maps)
    (got,) = torch.autograd.grad(torch.compile(loss, backend="eager")(x), maps)
    assert rel(got, want) < 1e-5


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_an_operator_is_kept_for_the_gradient_and_freed_after(backend):
    compiled = torch.compile(lambda A, x: A.N(x), backend=backend)
    x = cplx(N, seed=2).requires_grad_()
    A = mr.Diagonal(cplx(N, seed=1))
    (want,) = torch.autograd.grad(A.N(x).abs().square().sum(), x)
    gone, weights = weakref.ref(A), weakref.ref(A.weights)
    loss = compiled(A, x).abs().square().sum()
    del A
    assert gone() is None
    (got,) = torch.autograd.grad(loss, x)
    assert rel(got, want) < 1e-6
    del loss
    torch._dynamo.reset()
    gc.collect()
    assert weights() is None


@pytest.mark.parametrize("memory", [None, "2G"])
def test_a_compiled_denoiser_works_in_an_unrolled_network(memory):
    torch.manual_seed(0)
    net, A = Net(), encoding("cpu")
    b, found = A.N(cplx(N, N, N, seed=4)), []
    for inside in (net, torch.compile(net, backend="aot_eager")):
        D = mr.Denoiser(inside, 6, device="cpu", dtype=None, seed=3)
        block = mr.ADMMBlock(mr.priors.ImplicitPrior(D))
        x = mr.Unrolled(block, 2, memory=memory)(A.N, b)
        loss = x.abs().square().sum()
        found.append([x.detach(), *torch.autograd.grad(loss, list(net.parameters()))])
    for a, b in zip(*found, strict=True):
        assert rel(a, b) < 1e-5
