"""Short trainings: bench_training.py's comparison with plain PyTorch, a few steps."""

import pytest
import torch
from bench_training import both, train_ours

HOW, NETS = ("unrolled", "pnp", "deq"), ("unet", "drunet", "wcrr")
WAYS = [(how, net) for how in HOW for net in NETS]
# WCRR's gradients: test_pretrained_nets.py; trainings take minutes (bench_training.py).
AGAINST = [("unrolled", "unet", 16), ("pnp", "drunet", 24), ("deq", "drunet", 8)]


@pytest.mark.parametrize("how, net", WAYS)
def test_everything_learns(how, net):
    """Every parameter, of the solver too, gets a gradient and moves."""
    losses, _, _, without, still = train_ours(how, net, 3, tol=1e-2)
    assert torch.tensor(losses).isfinite().all()
    assert not without and not still


@pytest.mark.parametrize("how, net, steps", AGAINST)
def test_as_plain_pytorch(how, net, steps):
    """With implicit gradients: the same losses and images.  In half precision
    only nearly: plain PyTorch's own losses move by up to 2.5 % when its first
    weights are rounded as bfloat16 rounds them."""
    (ours, errors, *_), (plain, wanted, *_) = both(how, net, steps, dtype=torch.float32)
    assert ours == pytest.approx(plain, rel=1e-3)
    assert errors == pytest.approx(wanted, rel=1e-3)
    ours, errors, *_ = train_ours(how, net, steps)
    assert ours == pytest.approx(plain, rel=0.05)
    assert errors == pytest.approx(wanted, rel=0.05)
    assert torch.tensor(ours).isfinite().all()
