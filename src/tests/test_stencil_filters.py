import mrlang as mr
import pytest
import torch
from test_stencil import compiler  # noqa:F401

pytestmark = pytest.mark.usefixtures("compiler")


@pytest.mark.parametrize("time", [False, True])
def test_convolution(time, tmp_path, monkeypatch):
    torch.manual_seed(287)
    if time:
        op = mr.nets._Conv(1, 2, 2, True, True, stride=2).double()
        x = torch.randn(1, 1, 4, 3, 5, dtype=torch.double, requires_grad=True)
    else:
        op = torch.nn.Conv2d(
            2, 2, 3, groups=2, padding=2, padding_mode="replicate", dilation=2
        ).double()
        x = torch.randn(2, 2, 3, 5, dtype=torch.double, requires_grad=True)
    ref = op(x)
    generated = mr.as_stencil(op)
    with mr.build_stencils(tmp_path / "filters"):
        generated(x)
    monkeypatch.setenv("MRLANG_JIT", "0")
    with mr.use_stencils(tmp_path / "filters"):
        actual = generated(x)
        torch.testing.assert_close(actual, ref)
        probe = torch.randn_like(actual)
        args = (x, *op.parameters())
        torch.testing.assert_close(
            torch.autograd.grad(actual, args, probe),
            torch.autograd.grad(ref, args, probe),
        )


def test_wcrr(tmp_path, monkeypatch):
    torch.manual_seed(287)
    net = mr.nets.WCRR(channels=(2, 1), kernel=3, rotations=True)
    x = torch.randn(1, 2, 3, 4, 5, requires_grad=True)
    sigma = torch.tensor(0.055, requires_grad=True)
    op = mr.as_stencil(net)
    with mr.build_stencils(tmp_path / "learned", kinds=("cpu", "cuda")):
        op.energy(x, sigma)
    monkeypatch.setenv("MRLANG_JIT", "0")
    with mr.use_stencils(tmp_path / "learned"):
        _check_learned(net, x, sigma)
        if torch.cuda.is_available():
            monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
            _check_learned(
                net.cuda(),
                x.detach().cuda().requires_grad_(),
                sigma.detach().cuda().requires_grad_(),
            )


def _check_learned(net, x, sigma):
    op = mr.as_stencil(net)
    actual = op.both(x, sigma)
    beta, scale = net._levels(x, sigma)
    ref = net._all_at_once(x, beta, scale, net._weights(), True, True)
    torch.testing.assert_close(actual, ref, rtol=1e-4, atol=2e-6)
    args = (x, sigma, *net.parameters())

    def pull(pair):
        e, g = pair
        return torch.autograd.grad(e.sum() + g.square().sum(), args)

    torch.testing.assert_close(pull(actual), pull(ref), rtol=1e-4, atol=2e-5)
    prior = mr.priors.SmoothPrior(op, 0.125, sigma)
    image = torch.complex(x[:, 0], x[:, 1])
    torch.testing.assert_close(prior(image), ref[0].sum() * 0.125, rtol=1e-4, atol=2e-6)
    torch.testing.assert_close(
        prior.gradient(image),
        torch.complex(ref[1][:, 0], ref[1][:, 1]) * 0.125,
        rtol=1e-4,
        atol=2e-6,
    )


def test_refuse_noncentred():
    with pytest.raises(ValueError, match="centred"):
        mr.as_stencil(torch.nn.Conv2d(2, 2, 3))(torch.ones(1, 2, 6, 6))
