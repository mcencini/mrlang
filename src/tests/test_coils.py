"""Coil maps kept as k-space kernels (_coils.py)."""

import mrlang as mr
import pytest
import torch


@pytest.mark.parametrize("rank", [1, 4])
def test_a_slab_of_maps_made_from_kernels_is_one_kernel(rank, monkeypatch):
    """The maps of a slab and their adjoint are one operand, so the slab's normal
    has the kernels of the whole operator (as two operands it ran in
    pieces: 174 ms instead of bartorch's 112 on the A40, gridded, 256^3)."""
    from mrlang import _apply

    g = torch.Generator().manual_seed(4)
    n, coils = (8, 10, 12), 3
    maps = torch.randn(coils, *n, dtype=torch.complex64, generator=g)
    image = n if rank == 1 else (rank, *n)
    if rank == 1:
        mask = (torch.rand(n, generator=g) < 0.4).float()
        S = mr.Sampling(mask, (coils, *n))
    else:
        at = [torch.randint(0, k, (20, 30), generator=g) for k in n]
        basis = torch.randn(rank, 20, generator=g)
        S = mr.Sampled(torch.stack(at, -1), (coils, *image), ndim=3, basis=basis)
    d = len(image)
    F = mr.FFT((coils, *image), axes=tuple(range(d - 2, d + 1)))
    N = (S @ F @ mr.CoilKernels(mr.coil_kernels(maps, 6), image)).N
    x = torch.randn(image, dtype=torch.complex64, generator=g)
    want, asked, kernel = N(x), [], _apply.kernel

    def counted(text, *args, **more):
        asked.append(text)
        return kernel(text, *args, **more)

    monkeypatch.setattr(_apply, "kernel", counted)
    with mr.memory(slab=1):
        got = N(x)
    assert (got - want).norm() <= 1e-5 * want.norm()
    assert len(asked) == coils and len(set(asked)) == 1


@pytest.mark.parametrize("coils", [4, 5])
def test_slabs_add_into_one_answer(coils, monkeypatch):
    """Where a slab is one kernel of a card, those after the first add into the
    answer, and the answer is where the solver wants it: no volume of a slab's
    own.  The card's kernel is played by the CPU's here."""
    from mrlang import _apply, _runtime, _stream

    g = torch.Generator().manual_seed(5)
    n = (8, 10, 12)
    maps = torch.randn(coils, *n, dtype=torch.complex64, generator=g)
    mask = (torch.rand(n, generator=g) < 0.4).float()
    N = mr.Sense(maps, mask=mask).N
    x = torch.randn(n, dtype=torch.complex64, generator=g)
    want, calls = N(x), {"fused": 0, "plain": 0}
    keep, taken = [0], []

    def tuned(**settings):
        keep[0] = settings["keep"]

    def kernel(op, v, out=None):
        calls["fused"] += 1
        y = _apply._run(op, v)
        taken.append((tuple(op._factors()[-1].oshape)[0], keep[0], out is not None))
        if out is None:
            return y
        return out.add_(y) if keep[0] else out.copy_(y)

    monkeypatch.setattr(_stream, "_adds", lambda op, device: True)
    monkeypatch.setattr(_runtime, "tune_lines", tuned)
    monkeypatch.setattr(_runtime, "LINE_CALLS", calls)
    into = torch.full(n, float("nan"), dtype=torch.complex64)
    with mr.memory(slab=2):
        got = _stream.run(N, x, kernel, into)
    assert got is into
    assert (got - want).norm() <= 1e-6 * want.norm()
    short = [(1, 0, False)] if coils % 2 else []
    assert taken == [(2, 0, True), (2, 1, True), *short]
    monkeypatch.undo()
    # The solver's own vector, with whatever kernels this machine has.
    b = mr.cg(N, x, lam=0.1, iters=5, tol=0.0)
    with mr.memory(slab=2):
        c = mr.cg(N, x, lam=0.1, iters=5, tol=0.0)
    assert (b - c).norm() <= 1e-5 * b.norm()
