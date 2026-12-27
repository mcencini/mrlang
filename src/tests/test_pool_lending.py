"""A solver lends backing allocations, not the numbered views of them."""

import pytest
import torch
from mrlang._native import LENT, Pool
from test_algebra import DEVICES


@pytest.mark.parametrize("device", DEVICES)
def test_aliased_scratch_is_lent_once(device, monkeypatch):
    n = LENT // 8
    block = torch.empty(2 * n, dtype=torch.complex64, device=device)
    p, q = block[:n], block[n:]
    # The coefficient room lies over both of the solve's vectors; the first of
    # those vectors changes places with an unrelated one between turns.
    room, other = block[: n + 4], torch.ones_like(p)
    pool = Pool([p, q, room, other])
    pool.moves = len(pool.buffers)
    pointers = pool.pointers()
    pointers[0], pointers[3] = pointers[3], pointers[0]
    held = block.untyped_storage()
    size = held.nbytes()
    resize = torch.UntypedStorage.resize_
    changes = []

    def recorded(storage, length):
        if storage._cdata == held._cdata:
            changes.append(length)
        return resize(storage, length)

    monkeypatch.setattr(torch.UntypedStorage, "resize_", recorded)
    for _ in range(3):
        with pool.lent((1, 2, 3)):
            assert held.nbytes() == 0
        assert list(pointers) == [t.data_ptr() for t in (other, q, room, p)]
        assert held.nbytes() == size
    with pytest.raises(RuntimeError, match="prior failed"):
        with pool.lent((1, 2, 3)):
            raise RuntimeError("prior failed")
    assert list(pointers) == [t.data_ptr() for t in (other, q, room, p)]
    assert changes == [0, size] * 4
    assert torch.all(other == 1)


@pytest.mark.parametrize("device", DEVICES)
def test_does_not_lend_a_storage_with_a_live_view(device):
    n = LENT // 8
    block = torch.ones(2 * n, dtype=torch.complex64, device=device)
    p, q, room = block[:n], block[n:], block[: n + 4]
    empty = block.new_empty(0)
    tiny = block.new_empty(1)
    pool = Pool([p, q, room, empty, tiny])
    pointers = pool.pointers()
    before = list(pointers)
    # q is live, even though the view that lies over p and q is dead.
    with pool.lent((0, 2, 3, 4)):
        assert block.untyped_storage().nbytes() == 2 * LENT
        assert torch.all(q == 1)
    assert list(pointers) == before


@pytest.mark.parametrize("device", DEVICES)
def test_admm_with_a_called_prior_and_native_wavelet(device, monkeypatch):
    """The two priors of random_on_card.py 730340: a shortened host/card case.

    Force lending even on the small grid.  The overlapping blocks do not
    divide the second axis, so the first prior is called back to Python while
    the wavelet still uses its compiled coefficient room over the solve.
    """
    import mrlang as mr
    from mrlang import _native
    from test_random_solves import admm

    shape = (8, 9, 8)
    g = torch.Generator().manual_seed(730340)
    weight = torch.rand(shape, dtype=torch.float64, generator=g) + 0.5
    b = torch.randn(shape, dtype=torch.complex128, generator=g)
    x0 = b / 2

    def priors():
        P = mr.priors
        return [
            P.LocallySparse(
                (-3, -2, -1), 0.1, block=4, overlapping=True, randshift=False
            ),
            P.Wavelet((1,), 0.2, family="dau2", edges="mirror", randshift=False),
        ]

    want = admm(lambda v: weight * v, b, priors(), [0.7] * 4, 1.0, x0)
    monkeypatch.setattr(_native, "LENT", 1)
    N = mr.Diagonal(weight.to(device, torch.float32))
    for _ in range(3):
        got = mr.admm(
            N,
            b.to(device, torch.complex64),
            priors(),
            iters=4,
            rho=0.7,
            alpha=1.0,
            cg_iters=60,
            cg_tol=1e-7,
            x0=x0.to(device, torch.complex64),
        )
        assert (got.cpu() - want).norm() / want.norm() < 2e-5
