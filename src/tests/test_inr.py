"""An image as a small network of the place (``mr.INR``), against PyTorch."""

import ctypes

import card_on_host
import mrlang as mr
import pytest
import torch
from inr_torch import Reference, close
from mrlang import _inr
from mrlang._runtime import inr_library

pytestmark = pytest.mark.skipif(
    inr_library("cpu") is None, reason="the module is not built: tools/build_modules.py"
)

CASES = {
    "all in tables": ((9, 12, 20), {"levels": 3, "table": 2**14}),
    "hashed": ((16, 18, 70), {"levels": 5, "table": 2**8, "scale": 3.0}),
    "coefficients": ((8, 10, 33), {"channels": 4, "features": 3, "width": 20}),
    "a slice": ((40, 65), {"levels": 4, "table": 2**9, "layers": 1}),
    "no hidden layer": ((6, 7, 8), {"levels": 2, "layers": 0}),
}


def made(case):
    """Network and numbers, and the seed of what is drawn next: the sums over all
    voxels cancel in some draws, and rounding is large beside what is left of them."""
    torch.manual_seed(1)
    shape, how = CASES[case]
    G = mr.INR(shape, **how)
    g = torch.Generator().manual_seed(1)
    return G, G.start() + 0.1 * torch.randn(G.ishape, generator=g)


@pytest.mark.parametrize("case", CASES)
def test_the_image_and_its_gradient_are_pytorchs(case):
    G, theta = made(case)
    theta.requires_grad_()
    want = Reference(G)(theta)
    s = torch.randn(G.oshape, dtype=torch.complex64)
    (slope,) = torch.autograd.grad(want, theta, s)
    assert close(G(theta.detach()), want.detach()) < 1e-5
    x = G(theta)
    assert close(torch.autograd.grad(x, theta, s)[0], slope) < 2e-5


def test_any_number_of_threads_makes_the_same_image():
    G, theta = made("hashed")
    s, threads = torch.randn(G.oshape, dtype=torch.complex64), torch.get_num_threads()
    x, slope = G(theta), G.linearize(theta).H(s)
    try:
        torch.set_num_threads(1)
        assert torch.equal(G(theta), x)
        assert close(G.linearize(theta).H(s), slope) < 2e-5  # as above
    finally:
        torch.set_num_threads(threads)


def test_a_reconstruction_descends_as_pytorchs_does():
    n = 24
    at = torch.stack(torch.meshgrid(*[torch.linspace(-1, 1, n)] * 3, indexing="ij"))
    x = 5 * ((at.square().sum(0) < 0.6) * torch.exp(1j * at[0])).to(torch.complex64)
    mask = torch.rand(n, n, 1, generator=torch.Generator().manual_seed(0)) < 0.5
    A = mr.Sense(torch.ones(1, n, n, n) + 0j, mask=mask.float().expand(n, n, n))
    y, G = A(x), mr.INR((n, n, n), levels=4, scale=5.0)
    theta, seen = G.start().requires_grad_(), []
    image, adam = Reference(G), torch.optim.Adam([theta], lr=1e-2)
    for _ in range(30):
        adam.zero_grad()
        loss = 0.5 * (A(image(theta)) - y).abs().square().sum()
        loss.backward()
        seen.append(float(loss))
        adam.step()
    values = []
    ours = mr.adam(
        mr.Misfit(A @ G, y), G.start(), step=1e-2, iters=30,
        monitor=lambda i, x, value: values.append(value),
    )  # fmt: skip
    assert seen[-1] < 0.1 * seen[0]
    assert max(abs(a / b - 1) for a, b in zip(values, seen, strict=True)) < 1e-2
    assert (G(ours) - image(theta)).norm() < 1e-2 * image(theta).norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_a_card_makes_the_same():
    for how in ({}, {"channels": 4, "features": 3}, {"levels": 5, "layers": 1}):
        G = mr.INR((40, 70, 66), table=2**12, **how)
        theta, s = G.start(), torch.randn(G.oshape, dtype=torch.complex64)
        there = theta.cuda()
        assert close(G(there).cpu(), G(theta)) < 1e-5
        slope = G.linearize(there).H(s.cuda()).cpu()
        assert close(slope, G.linearize(theta).H(s)) < 2e-5


@pytest.fixture(scope="module")
def card(tmp_path_factory):
    if card_on_host.COMPILER is None or not card_on_host.RUNTIME.is_dir():
        pytest.skip("no g++, or no C++ sources")
    return card_on_host.build("inr", tmp_path_factory.mktemp("inr"))


@pytest.mark.parametrize("case", ["one", "coefficients", "a slice"])
def test_as_a_card_runs_it(case, card):
    """The card's kernels, by a thread a lane: tiles that the image does not fill, and
    more inputs than there are."""
    shape, how = {
        "one": ((5, 10, 12), {"levels": 5, "table": 2**7}),
        "coefficients": ((4, 8, 9), {"channels": 4, "levels": 6, "features": 3}),
        "a slice": ((13, 17), {"levels": 3, "layers": 1}),
    }[case]
    G = mr.INR(shape, coarsest=2, **how)
    g = torch.Generator().manual_seed(1)
    theta = G.start() + 0.1 * torch.randn(G.ishape, generator=g)
    s = torch.randn(G.oshape, dtype=torch.complex64)
    x, slope = torch.full(G.oshape, 7 + 0j), torch.zeros_like(theta)
    for to, grad in ((x, None), (s.clone(), slope)):
        problem = _inr._Problem(
            theta.data_ptr(), None if grad is None else grad.data_ptr(), to.data_ptr(),
            **G._sizes,
        )  # fmt: skip
        assert card(ctypes.byref(problem), None) == 0
    assert close(x, G(theta)) < 1e-5
    assert close(slope, G.linearize(theta).H(s)) < 2e-5


def test_what_it_is_asked_for_is_checked():
    for how in (
        {"table": 100},
        {"levels": 17},
        {"width": 500},
        {"finest": 2},
        {"finest": 32},
    ):
        with pytest.raises(ValueError):
            mr.INR((16, 16, 16), **how)
    G = mr.INR((8, 8, 8), levels=2)
    with pytest.raises(TypeError):
        G(G.start().double())
    with pytest.raises(NotImplementedError):
        G.linearize(G.start())(G.start())
