"""Public leading-axis products bound to the compiler's mri.each."""

import random

import pytest
import torch

import mrlang as mr
from mrlang import _rewrite, _runtime, _stream
from mrlang._call import extension


def descriptions(count):
    shape = (7, 9)
    stack = (count, *shape)
    pre = (2, False, shape, shape, -1, -1, 2)
    make = (1, False, shape, stack, 1, -1, 0)
    through = (2, False, stack, stack, -1, 1, 2)
    add = (1, True, stack, shape, -1, 0, 0)
    return pre, make, through, add


def test_native_lowering_and_binder_guards():
    native = extension()
    pre, make, through, add = descriptions(5)
    body = (pre, make, through, add, pre)
    loop = _rewrite.slab_loop(body)
    assert loop == (1, 4, 1, 4, 5, 0, 1)
    assert native.scheduled_cut(body, loop).places() == loop
    for i, bad in enumerate([-1, 6, 2, 1, 4, 1, 0]):
        with pytest.raises(ValueError, match="invalid slab"):
            native.scheduled_cut(body, (*loop[:i], bad, *loop[i + 1 :]))
    with pytest.raises(ValueError, match="invalid slab"):
        native.scheduled_cut(body, loop[:4])
    with pytest.raises(RuntimeError, match="cannot lower"):
        _rewrite.slab_loop((make, pre))  # disconnected types


def test_independent_extent_and_term_choices():
    rng = random.Random(151031)
    native = extension()
    for _ in range(128):
        count = rng.randint(1, 29)
        pre, make, through, add = descriptions(count)
        repeat, summed = rng.choices([True, False], k=2)
        prefix = (pre,) * rng.randrange(3) if repeat else ()
        suffix = (pre,) * rng.randrange(3) if summed else ()
        body = (make,) * repeat + (through,) * rng.randint(1, 4) + (add,) * summed
        factors = prefix + body + suffix
        start, stop = len(prefix), len(prefix) + len(body)
        loop = _rewrite.slab_loop(factors)
        reference = native.cut(factors)
        if count == 1:
            assert loop is reference is None
            continue
        assert loop == (start, stop, start, stop, count, not repeat, summed)
        bound = native.scheduled_cut(factors, loop)
        assert bound.places() == reference.places()
        assert bound.per_entry() == reference.per_entry()


def fft(x, inverse=False):
    dims = (-2, -1)
    transform = torch.fft.ifftn if inverse else torch.fft.fftn
    y = transform(torch.fft.ifftshift(x, dim=dims), dim=dims, norm="ortho")
    return torch.fft.fftshift(y, dim=dims)


@pytest.mark.parametrize("slab", [1, 2, 3])
def test_actual_tail_and_transpose(slab, monkeypatch):
    gen = torch.Generator().manual_seed(151032)
    image = torch.randn(8, 10, generator=gen, dtype=torch.cfloat)
    data = torch.randn(5, 8, 10, generator=gen, dtype=torch.cfloat)
    maps = torch.randn(data.shape, generator=gen, dtype=torch.cfloat)
    mask = torch.rand(image.shape, generator=gen)
    enc = mr.Sense(maps, mask=mask)
    monkeypatch.setenv("MRLANG_JIT", "0")
    before = _runtime.jit_compile_count()
    calls = []
    lower = _rewrite.slab_loop

    def observe(factors):
        chosen = lower(factors)
        calls.append(chosen)
        return chosen

    monkeypatch.setattr(_rewrite, "slab_loop", observe)
    with mr.memory(slab=slab):
        for op, arg, modes in [
            (enc, image, (0, 0)),
            (enc.H, data, (1, 1)),
            (enc.N, image, (0, 1)),
        ]:
            split = _stream.find_split(op)
            assert split.cut.places()[4:] == (5, *modes)
            choice = _stream.choose(split, image.device)
            assert (choice.slab, choice.slabs) == (slab, (5 + slab - 1) // slab)
            for _ in range(2):
                got = op(arg)
                x, m, d = image.cdouble(), maps.cdouble(), data.cdouble()
                y = mask.double() * fft(m * x)
                ref = (
                    y
                    if not modes[1]
                    else (
                        m.conj() * fft(mask.double() * (d if modes[0] else y), True)
                    ).sum(0)
                )
                torch.testing.assert_close(got.cdouble(), ref, rtol=2e-5, atol=2e-6)
    assert any(loop and loop[4] == 5 for loop in calls)
    assert _runtime.jit_compile_count() == before


def test_walk_runs_invariant_ends_once():
    from mrlang import _apply

    gen = torch.Generator().manual_seed(151033)
    x = torch.randn(8, 10, generator=gen, dtype=torch.cfloat)
    maps = torch.randn(5, 8, 10, generator=gen, dtype=torch.cfloat)
    before = mr.FFT(x.shape, axes=(0,))
    after = mr.FFT(maps.shape, axes=(0,))
    op = after @ mr.Coils(maps, x.shape) @ before
    trace = []

    def record(part, *args, **kwargs):
        trace.append((part.ishape[0], part.oshape[0]))
        return _apply._run(part, *args, **kwargs)

    def along(a):
        return torch.fft.fftshift(
            torch.fft.fft(torch.fft.ifftshift(a, dim=0), dim=0, norm="ortho"), dim=0
        )

    with mr.memory(slab=2):
        got = _stream.run(op, x, record)
    assert trace == [(8, 8), (8, 2), (8, 2), (8, 1), (5, 5)]
    expected = along(maps.cdouble() * along(x.cdouble()))
    torch.testing.assert_close(got.cdouble(), expected, rtol=2e-5, atol=2e-6)


def test_segment_maps_kept_whole_inside_coil_loop():
    image = (7, 9)
    segments = (3, *image)
    coils = (5, *segments)
    factors = (
        (1, False, image, segments, 1, -1, 0),
        (1, False, segments, coils, 1, -1, 0),
        (2, False, coils, coils, -1, 1, 2),
        (1, True, coils, segments, -1, 0, 0),
        (1, True, segments, image, -1, 0, 0),
    )
    loop = _rewrite.slab_loop(factors)
    assert loop == (0, 5, 1, 4, 5, 0, 1)
    assert extension().scheduled_cut(factors, loop).places() == loop


def test_recycle_interned_shapes():
    for count in range(2, 1032):
        loop = _rewrite.slab_loop(descriptions(count)[1:])
        assert loop == (0, 3, 0, 3, count, 0, 1)
