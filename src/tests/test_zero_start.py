"""An unfolded network that starts from zero does nothing to the zero image: the same
image and gradients as from an image of zeros that it is given."""

import mrlang as mr
import pytest
import torch
from mrlang import _native, _tape
from mrlang import priors as P

PLANE = -2, -1


def number(v):
    return torch.nn.Parameter(torch.tensor(v))


class Scaled(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale, self.shift = number(0.9), number(0.01)

    def forward(self, v, *_):
        return v * self.scale + self.shift


PRIORS = {
    "l1": lambda: P.L1(number(0.05)),
    "wavelet": lambda: P.Wavelet(PLANE, number(0.05)),
    "cosines": lambda: P.LocallySparse(PLANE, 0.05, block=4),
    "mean": lambda: P.Average(P.L1(0.05), P.Wavelet(PLANE, 0.05, randshift=False)),
    "above zero": P.NonNegative,
    "box": lambda: P.Box(0.1, 2.0),
    "network": lambda: P.ImplicitPrior(Scaled()),
}
BLOCKS = {
    "ist": lambda prior: mr.ISTBlock(prior, step=0.8),
    "fista": lambda prior: mr.FISTABlock(prior, step=0.8),
    "pridu": lambda prior: mr.PRIDUBlock([prior, P.TotalVariation(PLANE, 0.02)]),
}


def made(network, normal, b, x0):
    given = b.clone().requires_grad_()
    network.zero_grad()
    with torch.no_grad():
        plain = network(normal, b, x0)
    x = network(normal, given, x0)
    x.abs().square().sum().backward()
    grads = [p.grad.clone() for p in network.parameters()]
    return [plain, x.detach(), given.grad, *grads]


@pytest.mark.parametrize("n", [24, 300])  # one list, and one for each step
@pytest.mark.parametrize("several", [False, True])
@pytest.mark.parametrize("prior", PRIORS)
@pytest.mark.parametrize("block", BLOCKS)
def test_the_same_as_from_an_image_of_zeros(block, prior, several, n, monkeypatch):
    # Only a start from zero may begin in half precision.
    monkeypatch.setattr(_native, "halves", lambda: False)
    g = torch.Generator().manual_seed(n)
    maps = torch.randn(3, n, n, dtype=torch.complex64, generator=g) / 2
    A = mr.Sense(maps, mask=torch.rand(n, n, generator=g) < 0.5)
    b = torch.randn(n, n, dtype=torch.complex64, generator=g)

    def one():
        return BLOCKS[block](PRIORS[prior]())

    def network():  # with shifts of its own, the same each time
        net = mr.Unrolled([one() for _ in range(4)] if several else one(), 4)
        for p in net.parameters():
            p.requires_grad_()
        return net

    ours = made(network(), A.N, b, None)
    for v, w in zip(ours, made(network(), A.N, b, torch.zeros_like(b)), strict=True):
        assert torch.linalg.vector_norm(v - w) <= 2e-5 * torch.linalg.vector_norm(w)


def test_the_first_step_has_no_product(monkeypatch):
    seen, add = [], _tape.Native._add

    def counted(self, kind, *args, **how):
        seen.append(kind)
        return add(self, kind, *args, **how)

    monkeypatch.setattr(_tape.Native, "_add", counted)
    maps = torch.ones(2, 300, 300, dtype=torch.complex64)
    b = torch.randn(300, 300, dtype=torch.complex64)
    network = mr.Unrolled(mr.FISTABlock(P.L1(0.01)), 4)
    for p in network.parameters():
        p.requires_grad_()
    network(mr.Sense(maps).N, b)
    assert seen.count(_tape.RUN) == 3
