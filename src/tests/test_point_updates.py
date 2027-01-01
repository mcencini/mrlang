"""Incremental geometry through a retained operator (#257)."""

import contextlib
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

import mrlang as mr
from mrlang import _nufft, _runtime


def _installed(device):
    if not _runtime._file("nufft", device).is_file():
        pytest.skip(f"no {device} NUFFT module")
    if not hasattr(_runtime.nufft_library(device), f"mrlang_{device}_nufft_matches"):
        pytest.skip("rebuild the NUFFT module for the renewal check")


def _close(x, y):
    torch.testing.assert_close(x, y, rtol=3e-5, atol=2e-6)


@pytest.mark.parametrize("basis_used", [False, True])
def test_shared_inputs_and_held_adjoint(basis_used):
    _installed("cpu")
    g = torch.Generator().manual_seed(151257)
    shape = (2, 11, 14) if basis_used else (11, 14)
    x = torch.randn(shape, dtype=torch.cfloat, generator=g)
    source = torch.rand(5, 31, 3, generator=g)
    t, w = source[..., :2], source[..., 2]
    basis = torch.rand(2, 5, generator=g) if basis_used else None

    def make():
        return mr.NUFFT(t, shape, weights=w, basis=basis, toeplitz=False)

    op = make()
    H, N = op.H, op.N
    y = op(x)
    H(y)
    N(x)
    for step in range(10):
        old = op._points
        i = int(torch.randint(5, (), generator=g))
        if step % 3 == 2:
            t[i, :, 0].add_(0.1)
        elif basis_used and step % 3 == 1:
            basis[:, i].mul_(-1)
        else:
            # One version counter covers disjoint views of the same storage.
            source[i, :, 2].mul_(0.8)
        fresh = make()
        _close(op(x), fresh(x))
        assert (op._points is old) == (step % 3 != 2)
        assert op._kept["point_updates"][0][1] == t.numel() * 4
        _close(H(y), fresh.H(y))
        _close(N(x), fresh.N(x))
        with mr.memory(budget="32MiB"):
            _close(
                mr.cg(N, H(y), lam=0.15, iters=3, tol=0),
                mr.cg(fresh.N, fresh.H(y), lam=0.15, iters=3, tol=0),
            )


def test_external_change_during_an_observed_edit_and_no_extra_owner():
    _installed("cpu")
    t, w = torch.randn(28, 2), torch.rand(28)
    x = torch.randn(11, 14, dtype=torch.cfloat)

    def make():
        return mr.NUFFT(t, x.shape, weights=w, toeplitz=False)

    op = make()
    op(x)
    previous = weakref.ref(op._points)
    t.data[1, 0] += 0.35  # unseen by the version counter
    w.mul_(0.5)  # observed edit triggers renewal
    _close(op(x), make()(x))
    assert previous() is None
    held = weakref.ref(op._points)
    w.mul_(0.5)
    _close(op(x), make()(x))
    assert held() is op._points
    del op
    assert held() is None


def test_reuse_never_moves_the_plan_or_crosses_a_policy_boundary():
    _installed("cpu")
    t = torch.randn(18, 2)
    x = torch.randn(8, 12, dtype=torch.cfloat)
    old = mr.NUFFT(t, x.shape)
    want = old(x)

    def compare(i):
        new = mr.NUFFT(t, x.shape, tolerance=1e-5 if i % 2 else old.tolerance)
        _nufft.reuse_points(old, new)
        assert (new._points is old._points) == (i % 2 == 0)
        if i % 2 == 0:
            _close(new(x), want)
        _close(old(x), want)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(compare, range(16)))
    other = mr.NUFFT(t.clone(), x.shape)
    _nufft.reuse_points(old, other)
    assert other._points is not old._points


def test_live_weight_edits_remake_the_derivative():
    _installed("cpu")
    t, w = torch.randn(19, 2), torch.rand(19, requires_grad=True)
    x = torch.randn(8, 14, dtype=torch.cfloat)

    def make():
        return mr.NUFFT(t, x.shape, weights=w, toeplitz=False)

    def grad(op):
        return torch.autograd.grad(op(x).abs().square().sum(), w)[0]

    op = make()
    grad(op)
    old = op._points
    with torch.no_grad():
        w.mul_(0.5)
    _close(grad(op), grad(make()))
    with torch.no_grad():
        _close(op(x), make()(x))
    assert "point_updates" not in op._kept
    assert op._points is not old


def test_card_comparison_requires_a_private_snapshot_on_one_stream(monkeypatch):
    def item():
        return SimpleNamespace(
            private_on=3, device="cuda", places=torch.zeros(2, 3), version=0
        )

    a, b = item(), item()
    stream = SimpleNamespace(cuda_stream=3)
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert _nufft._agrees_on_card(a, b)
    a.places[0, 1] = -0.0
    assert not _nufft._agrees_on_card(a, b)
    a = item()
    stream.cuda_stream = 5
    assert not _nufft._agrees_on_card(a, b)
    stream.cuda_stream = 3
    b.private_on = None
    assert not _nufft._agrees_on_card(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="physical CUDA required")
@pytest.mark.parametrize("kind", ["private", "borrowed", "other stream"])
def test_card_plan_after_weight_edit(kind):
    _installed("cuda")
    t = torch.randn(4, 51, 3, device="cuda")[..., :2]
    if kind == "borrowed":
        t = t.contiguous()
    w = torch.rand(4, 51, device="cuda")
    x = torch.randn(11, 14, dtype=torch.cfloat, device="cuda")

    def make():
        return mr.NUFFT(t, x.shape, weights=w, toeplitz=False)

    op = make()
    op(x)
    old = op._points
    w.mul_(0.7)
    here = torch.cuda.current_stream()
    stream = torch.cuda.Stream() if kind == "other stream" else here
    stream.wait_stream(here)
    with torch.cuda.stream(stream):
        _close(op(x), make()(x))
        assert (op._points is old) == (kind == "private")
        old = op._points
        t[2].neg_()
        _close(op(x), make()(x))
        assert op._points is not old
    here.wait_stream(stream)


def test_sense_branch_edits_through_whole_product():
    _installed("cpu")
    g = torch.Generator().manual_seed(151)
    t = torch.rand(77, 2, generator=g)
    w = torch.rand(77, generator=g)
    x = torch.randn(11, 14, dtype=torch.cfloat, generator=g)
    bank = torch.randn(2, 3, 11, 14, dtype=torch.cfloat, generator=g)

    def make(i):
        return mr.Sense(bank[i], traj=t, weights=w, toeplitz=False)

    ops = [make(i) for i in range(2)]
    for op in ops:
        op(x)
    for edit in [bank[0], w, bank[1], t]:
        with torch.no_grad():
            edit.mul_(-0.6)
        for i, op in enumerate(ops):
            old = op._factors()[0]._points
            fresh = make(i)
            _close(op(x), fresh(x))
            assert (op._factors()[0]._points is old) == (edit is not t)
            _close(op.H(op(x)), fresh.H(fresh(x)))
