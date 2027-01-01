"""The passes between unknown maps and the images of some coils, as the compiler writes
them, against sums over arrays that hold everything."""

import functools

import pytest
import torch
from mrlang._between import KINDS, Between
from mrlang._samples import Factors

DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()
GRID = (3, 5, 9)  # 135 voxels: registers of 16, and some left over


def cplx(*shape, seed=0, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, dtype=torch.complex64, generator=g).to(device)


def made(kind, maps, images, grid=GRID, device="cpu"):
    """Signals, or their amplitude, and derivative."""
    c = functools.partial(cplx, device=device)
    if kind in ("decay", "echoes"):
        a, b = c(images, maps, seed=1), c(images, maps, seed=2)
        x = c(maps, *grid, seed=4)
        after = torch.linspace(0, 5, images).flip(0)
        if kind == "decay":
            return None, Factors(x, a, b, after, c(1, *grid, seed=3).abs())
        tissues = 1 + (maps > 5)  # water, and fat; R2* without and with the field
        signals = maps - 3 * tissues
        slot = [0] * signals + [[0, 0, 0], [0, 1, 0, 0, 1, 1]][tissues - 1]
        rates, echo = c(tissues, *grid, seed=3).abs(), c(*grid, seed=5)
        echo.real.abs_()
        how = dict(slot=slot, linear=signals + tissues, signals=signals)
        how |= dict(late=torch.arange(images) % 3 * 0.7, echo=echo)
        return None, Factors(x, a, b, after, rates, **how)
    w = c(images, maps, *grid, seed=1)
    w = w if kind == "complex" else w.real.to(torch.bfloat16)
    return c(*([images] * (kind != "amplitude")), *grid, seed=5), w


def written_out(s, w, images):
    """The signals and the derivative of every image, all held."""
    if s is not None:
        full = w.to(torch.complex64)
        return (full[:, -1] * s if s.dim() == len(GRID) else s), full
    left = torch.exp(-torch.einsum("t,m...->tm...", w.after, w.rates))[:, list(w.slot)]
    each = (..., *[None] * len(GRID))
    full = w.a[each] + w.b[each] * left
    if w.echo is not None:
        full *= torch.exp(-w.late[each] * w.echo)[:, None]
    s = (full * w.x)[:, w.linear :].sum(1)
    full[:, : w.signals] = w.a[each][:, : w.signals] * s[:, None]
    return s, full


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("apart", [False, True])
@pytest.mark.parametrize("gather", [False, True])
@pytest.mark.parametrize(
    "kind, maps, coils",
    [(k, *n) for k in KINDS[:3] for n in ((1, 1), (3, 7), (6, 13))]
    + [("decay", 3, 1), ("decay", 3, 7)]
    + [("echoes", m, n) for m, n in ((4, 1), (5, 7), (7, 1), (8, 7))],
)
def test_against_the_sums(kind, maps, coils, gather, apart, device):
    images, t, count = 9, 2, 4
    s, w = made(kind, maps, images, device=device)
    S = cplx(coils, *GRID, seed=6, device=device)
    between = Between(s, w, S)
    if not between.served():
        pytest.skip("models without these kernels")
    x = cplx(maps + coils, *GRID, device=device)
    shape = (count, coils) if apart else (coils, count)
    u = cplx(*shape, *GRID, seed=7, device=device)
    signals, full = (v[t : t + count] for v in written_out(s, w, images))
    if gather:
        seen = 0.7 * (u.transpose(0, 1) if apart else u)
        back = torch.einsum("tm...,c...,ct...->m...", full.conj(), S.conj(), seen)
        onto = torch.einsum("t...,ct...->c...", signals.conj(), seen)
        want = x + torch.cat([back, onto])
        between(t, True, x, u, 0.7, apart)
        got = x
    else:
        want = S[:, None] * torch.einsum("tm...,m...->t...", full, x[:maps])
        want += signals * x[maps:, None]
        want = want.transpose(0, 1) if apart else want
        between(t, False, x, u, 1.0, apart)
        got = u
    assert (got - want).norm() <= 2e-6 * want.norm()


def test_more_maps_than_there_are_kernels_for(monkeypatch):
    """The step is then taken by the general operators."""
    monkeypatch.delenv("MRLANG_JIT", raising=False)
    s, w = made("complex", 7, 2)
    assert not Between(s, w, cplx(1, *GRID)).served()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "kind, maps",
    [(k, n) for k in KINDS[:3] for n in (1, 3, 6)]
    + [("decay", 3), ("echoes", 4), ("echoes", 5)],
)
def test_what_images_say_of_a_voxels_maps_together(kind, maps, device):
    images = 9
    s, w = made(kind, maps, images, device=device)
    between = Between(s, w, cplx(1, *GRID, device=device))
    if between.kernel(False, 0) is None:
        pytest.skip("models without these kernels")
    density = torch.rand(images, generator=torch.manual_seed(8), device="cpu")
    signals, full = written_out(s, w, images)
    seen = density.to(device).to(full.dtype)
    each = torch.einsum("t,ti...,tj...->ij...", seen, full.conj(), full).real
    want = [each[i, j] for i in range(maps) for j in range(i + 1)]
    want += [torch.einsum("t,t...->...", seen.real, signals.abs().square())]
    want = torch.stack(want).flatten(1)
    got = between.coupled(density.tolist())
    assert float((got - want).norm() / want.norm()) < 2e-6


def test_coupled_native_width_and_cached_operands(monkeypatch):
    s, w = made("half", 3, 5)
    coils = cplx(2, *GRID)
    with pytest.raises(ValueError, match="buffer"):
        Between(s, w.half(), coils)
    b = Between(s, w, coils)
    with pytest.raises(ValueError, match="complex64"):
        b(0, False, torch.empty(5, *GRID), cplx(2, 5, *GRID))
    with pytest.raises(ValueError, match="extent"):
        b(2, False, cplx(5, *GRID), cplx(2, 5, *GRID))
    seen = []
    monkeypatch.setattr(
        torch.Tensor,
        "record_stream",
        lambda t, stream: seen.append((t.data_ptr(), stream)),
    )
    stream = object()
    b._record_stream(stream)
    assert seen == [(t.data_ptr(), stream) for t in (coils, w, s)]
    monkeypatch.setattr(b, "kernel", lambda *args: object())
    monkeypatch.setattr(b, "run", lambda calls: None)
    with pytest.raises(ValueError, match="density"):
        b.coupled([1.0] * 6)
    saved = torch.get_default_dtype()
    try:
        for dtype in (torch.float16, torch.float64):
            torch.set_default_dtype(dtype)
            assert b.coupled([1.0] * 5).dtype == torch.float32
    finally:
        torch.set_default_dtype(saved)
