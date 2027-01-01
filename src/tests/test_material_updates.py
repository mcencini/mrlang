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


def _parent():
    c = torch.randn(2, 9, 13, dtype=torch.cfloat)
    b = torch.randn(4, 8, dtype=torch.cfloat)
    m = torch.rand(8, 9, 13)
    return mr.Sense(c, mask=m, basis=b), c, m


def test_native_admission_and_pressure():
    from mrlang import _stream

    plan = _stream.extension().retain
    assert plan(200, 150, 50, 20, 41, 0, 0)
    assert not plan(199, 150, 50, 20, 41, 0, 0)
    assert not plan(200, 150, 50, 20, 40, 0, 0)
    assert not plan(200, 150, 50, 20, 100, 0, 4)
    assert plan(200, 150, 50, 20, 100, 3, 4)
    assert not plan(2**63 - 1, 2**63 - 1, 1, 20, 100, 3, 4)
    with pytest.raises(RuntimeError, match="artifact costs"):
        plan(200, 150, 50, 20, 100, 4, 3)


def test_parent_keeps_only_the_materialization():
    with mr.memory(budget="1MiB"):
        a, c, m = _parent()
        old = weakref.ref(a.N)
        held = weakref.ref(_packed(a.N))
        c.mul_(0.85)
        a._renew()
        offer = a._kept["idle"]
        assert old() is None
        assert offer.status == "admitted"
        assert held().nbytes == offer.size
        ptr = held().data_ptr()
        n = a.N
        assert _packed(n).data_ptr() == ptr
        assert offer.status == "consumed"
        assert a._kept["reuse_history"] == (1, 1)
        m[0].add_(0.1)
        b = a.N
        assert a._kept["idle"].status == "miss"
        assert a._kept["reuse_history"] == (1, 2)
        assert _packed(b).data_ptr() != ptr
        x = torch.randn(a.ishape, dtype=torch.cfloat)
        torch.testing.assert_close(n(x), b(x))


@pytest.mark.parametrize(
    "event", ["scope", "release", "solve", "other", "manual", "budget", "available"]
)
def test_idle_eviction_preserves_existing_readers(event):
    from mrlang import _stream

    with mr.memory(budget="1MiB"):
        a, c, _ = _parent()
        reader = a.N
        original = _packed(reader)
        c.add_(0.1)
        a._renew()
        offer = a._kept["idle"]
        assert offer.status == "admitted"
        if event == "release":
            mr.release(a)
        if event == "solve":
            with _stream.reserve(c, 1):
                assert not offer.entries
        if event == "other":
            other, maps, _ = _parent()
            _ = other.N
            maps.add_(0.2)
            other._renew()
            assert other._kept["idle"].status == "admitted"
        if event in ("manual", "budget", "available"):
            getattr(_stream, event)(c.device)
        if event != "scope":
            assert not offer.entries
    assert not offer.entries
    assert _packed(a.N).data_ptr() != original.data_ptr()
    x = torch.randn(a.ishape, dtype=torch.cfloat)
    torch.testing.assert_close(reader(x), a.N(x))


def test_tight_parent_budget():
    a, c, _ = _parent()
    original = _packed(a.N)
    with mr.memory(budget=original.nbytes):
        c.neg_()
        assert _packed(a.N).data_ptr() != original.data_ptr()
        assert a._kept["idle"].status == "declined"


def test_idle_payload_rechecked_at_consumption():
    a, c, _ = _parent()
    held = _packed(a.N)
    c[0].add_(0.1)
    a._renew()
    offer = a._kept["idle"]
    assert offer.status == "admitted"
    held.zero_()
    assert _packed(a.N).data_ptr() != held.data_ptr()
    assert offer.status == "miss"
    assert not offer.entries
