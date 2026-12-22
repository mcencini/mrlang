"""Exponentials of small matrices against PyTorch's."""

import pytest
import torch
from mrlang._expm import _Exp, expm

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def matrices(n, dtype, device, count=37, norm=3.0):
    g = torch.Generator().manual_seed(n)
    X = torch.randn((count, n, n), dtype=dtype, generator=g)
    # From nothing to a norm that is halved a dozen times.
    size = torch.logspace(-6, 0, count, dtype=torch.float64)[:, None, None]
    X = norm * size * X
    if norm > 10:  # rates of decay, as intervals have
        X = -X @ X.mH / norm
    return X.to(device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
@pytest.mark.parametrize("n", [1, 2, 3])
def test_exponential_and_derivatives(n, dtype, device):
    for norm in (3.0, 300.0):
        X = matrices(n, dtype, device, norm=norm)
        assert torch.allclose(
            _Exp.apply(X), torch.linalg.matrix_exp(X), rtol=1e-10, atol=1e-12
        )
    X, D, G, W = (matrices(n, dtype, device, norm=1.0 + i) for i in range(4))
    results = []
    for f in (_Exp.apply, torch.linalg.matrix_exp):
        value, slope = torch.func.jvp(f, (X,), (D,))
        held = X.clone().requires_grad_()
        (first,) = torch.autograd.grad(f(held), held, G, create_graph=True)
        (second,) = torch.autograd.grad(first, held, W)
        results.append((value, slope, first, second))
    for ours, theirs in zip(*results, strict=True):
        assert torch.allclose(ours, theirs, rtol=1e-9, atol=1e-11)


def test_larger_matrices_and_none():
    X = matrices(5, torch.float64, "cpu")
    assert torch.equal(expm(X), torch.linalg.matrix_exp(X))
    assert expm(X[:0, :2, :2]).shape == (0, 2, 2)
