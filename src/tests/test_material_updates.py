"""One pure rewrite can survive renewal without keeping a second hierarchy."""

import weakref

import mrlang as mr
import pytest
import torch
from mrlang import _linop


def _packed(n):
    return next(f.weights for f in n._factors() if type(f) is mr.Mix and f.packed)


@pytest.mark.parametrize("explicit", [False, True])
def test_one_input_edits(monkeypatch, explicit):
    rng = torch.Generator().manual_seed(257)
    shape = 11, 13
    base = torch.randn(4, *shape, 2, dtype=torch.cfloat, generator=rng)
    maps = base[..., 1]
    mask = torch.randn(9, *shape, generator=rng)
    basis = torch.randn(9, 3, generator=rng, dtype=torch.cfloat).T
    x = torch.randn(3, *shape, generator=rng, dtype=torch.cfloat)

    def fresh():
        if explicit:
            c = mr.Coils(maps, x.shape)
            f = mr.FFT(c.oshape, axes=(-2, -1))
            b = mr.Mix(basis.T, c.oshape, axis=1)
            a = mr.Sampling(mask, b.oshape) @ b @ f @ c
        else:
            a = mr.Sense(maps, mask=mask, basis=basis)
        return a.N

    calls = []
    original = _linop._gram_weights

    def counted(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(_linop, "_gram_weights", counted)
    n = fresh()
    n(x)
    for target, hit in [(maps, True), (mask, False), (basis, False), (maps, True)]:
        previous = _packed(n)
        target[..., ::2].mul_(0.85)
        calls.clear()
        y = n(x)
        assert len(calls) == int(not hit)
        current = _packed(n)
        assert (current.data_ptr() == previous.data_ptr()) == hit
        if hit:
            assert n._kept["material_updates"] == (("gram", "reused", current.nbytes),)
        cold = fresh()
        assert _packed(cold).data_ptr() != current.data_ptr()
        torch.testing.assert_close(y, cold(x), atol=0, rtol=0)
        torch.testing.assert_close(
            mr.cg(n, x, lam=0.1, iters=3, tol=0),
            mr.cg(cold, x, lam=0.1, iters=3, tol=0),
        )
        # Independent dense reference to each triangular entry.
        b = basis.T.cdouble()
        g = torch.einsum("fi,fxy,fj->ijxy", b.conj(), mask.double().square(), b)
        upper = torch.stack([g[i, j] for j in range(3) for i in range(j + 1)])
        torch.testing.assert_close(current.cdouble(), upper, atol=1e-5, rtol=1e-5)

    # Mutation that bypasses the mask counter, during an observed edit.
    mask.data[0, 0, 0] += 1
    maps.add_(0.3)
    torch.testing.assert_close(n(x), fresh()(x))
    assert _packed(n).data_ptr() != current.data_ptr()

    # An edited derived array must never be donated either.
    previous = _packed(n)
    previous.zero_()
    maps.add_(0.1)
    torch.testing.assert_close(n(x), fresh()(x))
    assert _packed(n).data_ptr() != previous.data_ptr()
    held = weakref.ref(_packed(n))
    del n
    assert held() is None


def test_cannot_donate_live_or_unversioned_weights():
    with torch.inference_mode():
        b = mr.Mix(torch.rand(7, 3), (3, 5, 8))
        m = mr.Sampling(torch.rand(7, 5, 8), b.oshape)
        assert "_materialized" not in vars(_linop._gram(m, b))
    b = mr.Mix(torch.rand(7, 3, requires_grad=True), (3, 5, 8))
    m = mr.Sampling(torch.rand(7, 5, 8), b.oshape)
    assert "_materialized" not in vars(_linop._gram(m, b))


def test_no_reuse_for_opaque_factor_or_concurrent_input_edit(monkeypatch):
    class Callback(mr.Mix):
        pass

    w = torch.rand(7, 3)
    b = mr.Mix(w, (3, 5, 8))
    m = mr.Sampling(torch.rand(7, 5, 8), b.oshape)
    opaque = Callback(w, b.ishape)
    assert "_materialized" not in vars(_linop._gram(m, opaque))
    build = _linop._gram_weights

    def changing(*args):
        result = build(*args)
        b.weights.add_(1)
        return result

    monkeypatch.setattr(_linop, "_gram_weights", changing)
    with pytest.raises(RuntimeError, match="rewrite inputs changed"):
        _linop._gram(m, b)
