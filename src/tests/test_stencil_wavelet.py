import mrlang as mr
import pytest
import torch
from test_stencil import compiler  # noqa:F401

pytestmark = pytest.mark.usefixtures("compiler")


@pytest.mark.parametrize(
    "shape,family,edges,levels",
    [
        ((7, 9), "db2", "mirror", 2),
        ((10, 12), "cdf44", "mirror", 1),
        ((8, 12), "haar", "periodic", 2),
    ],
)
def test_prior(shape, family, edges, levels, tmp_path, monkeypatch):
    prior = mr.priors.Wavelet(
        (0, 1), 0.05, levels=levels, family=family, edges=edges, randshift=False
    )
    W = prior.wavelet(shape)
    op = mr.as_stencil(prior, shape=shape)
    x = torch.randn(shape, dtype=torch.complex64, requires_grad=True)
    y = torch.randn(W.oshape, dtype=x.dtype)
    with mr.build_stencils(tmp_path / "wavelet"):
        op.op(x)
    monkeypatch.setenv("MRLANG_JIT", "0")
    with mr.use_stencils(tmp_path / "wavelet"):
        actual = op.op(x)
        torch.testing.assert_close(actual, W(x))
        torch.testing.assert_close(op.op.inverse(y), W.inverse(y))
        torch.testing.assert_close(op.op.H(y), W.H(y))
        torch.testing.assert_close(torch.autograd.grad(actual, x, y)[0], W.H(y))
        torch.testing.assert_close(op(x), prior(x))
        torch.testing.assert_close(op.prox(x, 0.7), prior.prox(x, 0.7))


def test_periodic_wavelet():
    W = mr.Wavelet((8, 12), axes=(0, 1), levels=2, wavelet="db2")
    op = mr.as_stencil(W)
    x = torch.randn(8, 12, dtype=torch.complex64, requires_grad=True)
    y = torch.randn_like(x)
    torch.testing.assert_close(op(x), W(x))
    torch.testing.assert_close(op.H(y), W.H(y))
    torch.testing.assert_close(op.H(op(x)), x)


def test_guard_unsupported():
    with pytest.raises(ValueError, match="random shifts"):
        mr.as_stencil(mr.priors.Wavelet(0, 0.2, randshift=True), shape=(12,))
    step = mr.Dwt((6,), 0, (6,), torch.ones(2, 2))
    with pytest.raises(ValueError, match="inverse"):
        mr.as_stencil(step).inverse(torch.ones(6, dtype=torch.complex64))
