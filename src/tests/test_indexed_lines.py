"""Indexed whole-readout transforms: centered, odd, repeated and padded indices."""

import math

import mrlang as mr
import pytest
import torch
from mrlang._apply import _memref, _plan, form
from mrlang._indexed import _canonical, _core, _match, stand_in
from mrlang._linop import _Compose, as_given, resolved
from mrlang._sampled import Sampled
from test_lined_on_host import kernel


def example(shape, d, centered, pairs, weighted, seed):
    g = torch.Generator().manual_seed(seed)
    maps = torch.randn(4, *shape, dtype=torch.complex64, generator=g)
    C = mr.Coils(maps, shape, storage=torch.bfloat16 if pairs else None)
    if pairs:
        maps = torch.view_as_complex(as_given(C).float())
    F = mr.FFT(C.oshape, axes=range(1, len(C.oshape)), centred=centered)
    pos = torch.stack([torch.randint(n, (7,), generator=g) for n in shape[:d]], 1)
    pos[1] = pos[0]
    pos[2] = -1
    w = torch.randn(7, dtype=torch.complex64, generator=g) if weighted else None
    S = Sampled(pos, C.oshape, ndim=len(shape), weights=w)
    cols = tuple(pos.clamp(min=0).T)
    weights = torch.where(pos[:, 0] < 0, 0, 1 if w is None else w)
    weights = weights.reshape(1, -1, *((1,) * (len(shape) - d)))

    def fft(x, axes, back=False):
        if centered:
            x = torch.fft.ifftshift(x, dim=axes)
        f = torch.fft.ifftn if back else torch.fft.fftn
        x = f(x, dim=axes, norm="ortho")
        return torch.fft.fftshift(x, dim=axes) if centered else x

    def plain(x):
        k = fft(maps.to(x.dtype) * x, F.axes)
        return k[(slice(None), *cols)] * weights

    nz, ny, _ = (1, *shape) if len(shape) == 2 else shape
    at, by = _canonical(S, F, nz, ny)
    core = _core(C, at, by)
    return S, F, C, core, fft, plain, g


@pytest.mark.parametrize("where", ["processor", "card"])
@pytest.mark.parametrize("back", [False, True])
@pytest.mark.parametrize("pairs", [False, True])
def test_indexed_lines_generated_on_host(where, back, pairs, tmp_path):
    fn = None
    for seed, (shape, d) in enumerate(
        [
            ((18, 37), 1),
            ((5, 30, 17), 2),
            ((4, 48, 20), 1),
            ((7, 45, 19), 2),
            ((3, 25, 16), 1),
            ((7, 90, 19), 2),
            ((3, 50, 16), 1),
        ],
        start=923641,
    ):
        for centered, weighted in [(True, True), (False, False)]:
            S, _, C, core, fft, plain, g = example(
                shape, d, centered, pairs, weighted, seed
            )
            op = core.H if back else core
            fn = fn or kernel(op, tmp_path, where)
            if fn is None:
                pytest.skip("needs the compiler and C++")
            x = torch.randn(C.ishape, dtype=torch.complex64, generator=g)
            y = torch.randn(S.oshape, dtype=torch.complex64, generator=g)
            if back:
                given = fft(y, (-1,), back=True).reshape(core.oshape).contiguous()
                zero = torch.zeros(C.ishape, dtype=torch.complex128, requires_grad=True)
                (want,) = torch.autograd.grad(plain(zero), zero, y.to(torch.complex128))
            else:
                given = x.reshape(core.ishape).contiguous()
                want = plain(x.to(torch.complex128))
            w = form(op, device=torch.device("cuda"), dtype=torch.complex64)[1]
            args = [a for v in w for a in _memref(resolved(v))]
            out = torch.empty(op.oshape, dtype=torch.complex64)
            status = fn(*_memref(given), *args, *_memref(out))
            if where == "card" and shape[-2] % 2:
                # The existing card transform requires an even phase length
                # (transform.h::length_of). The runtime declines this route.
                assert status == 1
                continue
            assert status == 0
            result = (
                out.reshape(C.ishape) if back else fft(out, (-1,)).reshape(S.oshape)
            )
            assert (result - want).norm() / want.norm() < 4e-6


def test_indexed_lines_admission_and_plan():
    # The acquired-line pass must be a whole kernel, not a phase FFT after
    # a materialized coil image. The readout FFT sees only sampled lines.
    from mrlang._call import extension

    ext = extension()
    assert ext.indexed_lines_admit(64, 128, 256, 32, 8, 1, 8, True, 4, 2**32)
    assert not ext.indexed_lines_admit(64, 128, 256, 32, 8, 1, 8, True, 4, 1024)
    assert not ext.indexed_lines_admit(64, 128, 256, 32, 8192, 1, 8192, True, 4, 2**32)
    S, F, C, _, _, plain, g = example((16, 48, 128), 2, True, False, True, 923509)
    A = _Compose([S, F, C], simple=True)
    assert _match(A._factors()) is not None
    assert _match(A.H._factors()) is not None
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        device = torch.device("cpu")
        made = stand_in(A, device)
        if made is None:
            pytest.fail("the installed CPU line catalog must take the admitted product")
        plan = _plan(made, device)
        assert any(len(step.op._factors()) == 3 for step in plan.steps)
        assert all(
            math.prod(step.op.oshape) < math.prod(C.oshape) for step in plan.steps
        )
        x = torch.randn(C.ishape, dtype=torch.complex64, generator=g)
        want = plain(x.to(torch.complex128))
        got = made(x)
        assert (got - want).norm() / want.norm() < 4e-6
        back = stand_in(A.H, device)
        assert back is not None
        y = torch.randn(S.oshape, dtype=torch.complex64, generator=g)
        assert (
            abs(
                torch.vdot(got.flatten(), y.flatten())
                - torch.vdot(x.flatten(), back(y).flatten())
            )
            < 2e-3
        )
    finally:
        torch.set_num_threads(threads)


def test_indexed_lines_pay_on_a_card():
    """As timed on an A40 with 8 coils: volumes with few lines gain, small flat images
    lose more by the kernel's own price than the bytes they save."""
    from mrlang import _choices
    from mrlang._call import extension

    card = _choices._reached(_choices.MACHINES["NVIDIA A40"], "cuda")

    def pays(nz, ny, nx, lines, coils=8, back=False):
        size = nz, ny, nx, coils, lines, 1, min(lines, ny)
        return extension().indexed_lines_pays(*size, back, _choices._numbers(card))

    assert pays(128, 128, 128, 819)
    assert pays(192, 192, 192, 3686)
    assert not pays(1, 256, 256, 13)
    assert not pays(1, 256, 256, 64)
    assert pays(1, 256, 256, 64, coils=32)
    assert not pays(1, 256, 256, 64, coils=32, back=True)
    for back in (False, True):
        assert pays(1, 512, 512, 128, back=back)
        assert pays(1, 512, 512, 128, coils=32, back=back)
        assert pays(128, 128, 128, 819, back=back)
        assert pays(192, 192, 192, 3686, back=back)


def test_indexed_lines_descriptor_admission_fresh(monkeypatch):
    """Only explicit dense map descriptors may be read by the native ABI."""
    from mrlang import _indexed
    from mrlang._coils import CoilKernels

    def explicit_maps(op):
        assert not isinstance(op, CoilKernels), "must not materialize compact maps"
        return as_given(op)

    monkeypatch.setattr(_indexed, "as_given", explicit_maps)
    for seed in range(924001, 924129):
        g = torch.Generator().manual_seed(seed)
        ndim = int(torch.randint(2, 4, (), generator=g))
        shape = tuple(torch.randint(5, 12, (ndim,), generator=g).tolist())
        coils = int(torch.randint(2, 6, (), generator=g))
        d = int(torch.randint(1, ndim, (), generator=g))
        pos = torch.stack([torch.randint(n, (5,), generator=g) for n in shape[:d]], 1)
        maps = torch.randn(coils, *shape, dtype=torch.complex64, generator=g)
        compact = torch.randn(coils, *((3,) * ndim), dtype=torch.complex64, generator=g)
        dense = mr.Coils(maps, shape)
        F = mr.FFT(dense.oshape, axes=range(1, ndim + 1), centred=bool(seed % 2))
        S = Sampled(pos, dense.oshape, ndim=ndim)
        for C, accepted in [(dense, True), (CoilKernels(compact, shape), False)]:
            A = _Compose([S, F, C], simple=True)
            assert (_match(A._factors()) is not None) == accepted, seed
            assert (_match(A.H._factors()) is not None) == accepted, seed
