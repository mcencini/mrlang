"""Cross-device whole weights of streamed operators, and what depends on them."""

import weakref
from types import SimpleNamespace

import mrlang as mr
import pytest
import torch
from mrlang import _stream


@pytest.mark.parametrize("inference", [False, True])
def test_moved_weight_refresh_rebinds_only_the_affected_device(inference):
    # The cache policy only needs the source's counter. Use stand-in device
    # copies on the CPU, and real PyTorch writes including writes to a base.
    with torch.inference_mode(inference):
        source = torch.arange(8.0)
        view = source[:4]
    other = torch.rand(4)
    a, b = torch.device("cuda:0"), torch.device("cuda:1")
    version = _stream._moved_version(view)
    cached_a = (view, view.clone(), version)
    cached_b = (view, view.clone(), version)
    unchanged = (other, other.clone(), other._version)
    slabs_a = [("slab", n, 0, a, (), 1) for n in (1, 2)]
    slab_b = ("slab", 1, 0, b, (), 1)
    stage_a = ("stage", 1, a, (), 1, False)
    stage_b = ("stage", 1, b, (), 1, False)
    launches_a = [object(), object()]
    launches_b = [object()]
    stage_buffers_a = (
        object(),
        None,
        {"launches": launches_a, "made": [object(), object()]},
    )
    stage_buffers_b = (object(), None, {"launches": launches_b, "made": [object()]})
    split = SimpleNamespace(
        cache={
            ("moved", a): {id(view): cached_a, id(other): unchanged},
            ("moved", b): {id(view): cached_b},
            **{k: object() for k in slabs_a},
            slab_b: object(),
            stage_a: stage_buffers_a,
            stage_b: stage_buffers_b,
            "pre": object(),
        }
    )
    if not inference:
        slabs_before = [split.cache[k] for k in slabs_a]
        launches_before = launches_a.copy()
        _stream._moved_weights(split, a)
        assert [split.cache[k] for k in slabs_a] == slabs_before
        assert launches_a == launches_before
        assert split.cache["moved", a][id(view)] is cached_a

    with torch.inference_mode(inference):
        source.add_(20)
    moved = _stream._moved_weights(split, a)
    assert id(view) not in moved
    assert moved[id(other)] is unchanged
    assert all(k not in split.cache for k in slabs_a)
    assert split.cache[stage_a] is stage_buffers_a
    assert launches_a == [None, None]
    assert stage_buffers_a[2]["made"] == [None, None]
    assert stage_buffers_b[2]["made"][0] is not None
    assert split.cache[stage_b] is stage_buffers_b
    assert launches_b[0] is not None
    assert slab_b in split.cache
    assert split.cache["moved", b][id(view)] is cached_b
    assert "pre" in split.cache


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
@pytest.mark.parametrize("inference", [False, True])
def test_unsliced_weight_update_in_cached_streamed_forward(inference):
    shape = (8, 10)
    maps = torch.randn(6, *shape, dtype=torch.complex64)
    x = torch.randn(shape, dtype=torch.complex64)
    F = mr.FFT(maps.shape, (-2, -1), centred=False)
    C = mr.Coils(maps, shape)
    with torch.inference_mode(inference):
        w = torch.rand(shape)
        # One weight for all six coils, kept whole rather than staged.
        D = mr.Diagonal(w, shape=maps.shape)
        source = D.weights
        A = D @ F @ C

        def reference():
            y = torch.fft.fftn(maps * x, dim=(-2, -1), norm="ortho")
            return y * w

        with mr.memory(slab=2, device="cuda", streams=1):
            torch.testing.assert_close(A(x), reference(), atol=2e-5, rtol=2e-5)
            split = _stream.find_split(A)
            assert split is not None
            device = torch.device("cuda", torch.cuda.current_device())
            moved = split.cache["moved", device]
            assert id(source) in moved  # exercise the actual cross-device path
            first = moved[id(source)][1]
            torch.testing.assert_close(A(x), reference(), atol=2e-5, rtol=2e-5)
            if not inference:
                assert moved[id(source)][1] is first
            w.mul_(0.25)
            torch.testing.assert_close(A(x), reference(), atol=2e-5, rtol=2e-5)
            # With a split of its own, where the values have changed.
            moved = _stream.find_split(A).cache["moved", device]
            assert moved[id(source)][1] is not first


def test_solve_releases_host_weights_with_their_split():
    # A meta destination exercises selection without a transfer or a driver.
    device = torch.device("meta")
    solve = _stream._Solve(device, 1 << 30, 0, 0, {})
    token = _stream._SOLVE.set(solve)
    try:
        cut = SimpleNamespace(plan=lambda *_: (1, 2, 1, 64, 64, "unit"))
        with mr.memory(slab=1):
            for _ in range(64):
                split = _stream.Split([], [], [], [], 2, True, False, cut)
                split.weights = [torch.empty(1024)]
                ref = weakref.ref(split.weights[0])
                choice = _stream.choose(split, device)
                assert choice.host[0] is ref()
                assert choice is _stream.choose(split, device)
                del split, choice
                assert not solve.choices
                assert ref() is None
    finally:
        _stream._SOLVE.reset(token)
