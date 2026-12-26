"""Which encodings run as one kernel, and what the others are made of.

    python bench/one_kernel.py            # every protocol below, planned, nothing timed
    python bench/one_kernel.py cine       # those with the word, with their whole plan

Sizes are small versions of real ones: what fuses follows from the form of an encoding,
not from its size, but how it is taken apart may.
"""

import math
import sys

import mrlang as mr
import torch
from mrlang import _apply, _lattice

CPU = torch.device("cpu")
g = torch.Generator().manual_seed(0)


def cplx(*s):
    return torch.randn(*s, dtype=torch.complex64, generator=g)


def lines(*s, of=0.3):
    return (torch.rand(*s, 1, generator=g) < of).float()


def basis(rank, frames, real=True):
    q = torch.linalg.qr(torch.randn(frames, frames, generator=g))[0].T[:rank]
    return q.contiguous() if real else q.contiguous().to(torch.complex64)


def spokes(count, read, d, *lead):
    a = torch.rand(*lead, count, generator=g) * 2 * math.pi
    r = torch.linspace(-0.5, 0.49, read)
    k = [torch.cos(a), torch.sin(a)]
    if d == 3:
        z = 2 * torch.rand(*lead, count, generator=g) - 1
        k = [k[0] * (1 - z**2).sqrt(), k[1] * (1 - z**2).sqrt(), z]
    return torch.stack([v[..., None] * r for v in k], -1)


def off(A, segments=4):
    """The same with a field map, the readout in segments."""
    read = A.oshape[-1]
    return mr.Segmented(A, cplx(segments, read), cplx(segments, *A.ishape[-FLAT:]))


FLAT = 2


def cases():
    global FLAT
    N, T, R, C = 64, 12, 4, 8
    V = 32
    two, three = cplx(C, N, N), cplx(C, V, V, V)
    m2 = lambda *s: lines(*s, N)  # noqa: E731
    m3 = lambda *s: lines(*s, V, V)  # noqa: E731
    FLAT = 2
    yield "2-D lines", lambda: mr.Sense(two, mask=m2())
    yield "2-D lines, two sets of maps", lambda: mr.Sense(
        cplx(2, C, N, N), mask=m2(), sets=True
    )
    yield "2-D lines, phase of the image", lambda: mr.Sense(
        two, mask=m2(), phase=torch.polar(torch.ones(N, N), torch.rand(N, N))
    )
    yield "2-D cine, a mask a frame", lambda: mr.Sense(two, mask=m2(T), basis=(None,))
    yield "2-D cine, frames and echoes", lambda: mr.Sense(
        two, mask=m2(T, 3), basis=(None, None)
    )
    yield "2-D shuffling, rank 4", lambda: mr.Sense(two, mask=m2(T), basis=basis(R, T))
    yield "2-D shuffling, two sets of maps", lambda: mr.Sense(
        cplx(2, C, N, N), mask=m2(T), basis=basis(R, T), sets=True
    )
    yield "2-D shuffling, contrasts beside", lambda: mr.Sense(
        two, mask=m2(3, T), basis=(None, basis(R, T))
    )
    yield "2-D field map", lambda: off(mr.Sense(two, mask=m2()))
    yield "2-D cine, field map", lambda: off(mr.Sense(two, mask=m2(T), basis=(None,)))
    yield "2-D slices together (2)", lambda: mr.Sense(
        cplx(2, C, N, N), mask=m2(), sets=True, slice_phase=cplx(2, N, N)
    )
    yield "2-D radial", lambda: mr.Sense(two, traj=spokes(40, 128, 2) * N)
    yield "2-D radial, two sets of maps", lambda: mr.Sense(
        cplx(2, C, N, N), traj=spokes(40, 128, 2) * N, sets=True
    )
    yield "2-D radial cine", lambda: mr.Sense(
        two, traj=spokes(13, 128, 2, T) * N, basis=(None,)
    )
    yield "2-D fingerprinting, rank 4", lambda: mr.Sense(
        two, traj=spokes(3, 128, 2, 30) * N, basis=basis(R, 30)
    )
    yield "2-D fingerprinting, field map", lambda: off(
        mr.Sense(two, traj=spokes(3, 128, 2, 30) * N, basis=basis(R, 30))
    )
    yield "2-D radial, field map", lambda: off(
        mr.Sense(two, traj=spokes(40, 128, 2) * N)
    )
    FLAT = 3
    yield "3-D lines", lambda: mr.Sense(three, mask=m3())
    yield "3-D lines, coil kernels", lambda: mr.Sense(
        cplx(C, 12, 12, 12), mask=m3(), kernels=True, image_shape=(V, V, V)
    )
    yield "3-D lines, two sets of maps", lambda: mr.Sense(
        cplx(2, C, V, V, V), mask=m3(), sets=True
    )
    yield "3-D echoes", lambda: mr.Sense(three, mask=m3(5), basis=(None,))
    yield "3-D shuffling, rank 4", lambda: mr.Sense(
        three, mask=m3(T), basis=basis(R, T)
    )
    yield "3-D shuffling, coil kernels", lambda: mr.Sense(
        cplx(C, 12, 12, 12),
        mask=m3(T),
        basis=basis(R, T),
        kernels=True,
        image_shape=(R, V, V, V),
    )
    yield "3-D phases and echoes, a basis each", lambda: mr.Sense(
        three, mask=m3(6, T), basis=(basis(2, 6), basis(R, T))
    )
    yield "3-D lines, field map", lambda: off(mr.Sense(three, mask=m3()))
    yield "3-D wave", lambda: mr.Wave(three, 2 * V, cplx(V, V, 2 * V), mask=lines(V, V))
    yield "3-D wave, rank 4", lambda: mr.Wave(
        three, 2 * V, cplx(V, V, 2 * V), mask=lines(T, V, V), basis=basis(R, T)
    )
    yield "3-D radial", lambda: mr.Sense(three, traj=spokes(400, 64, 3) * V)
    yield "3-D radial, coil kernels", lambda: mr.Sense(
        cplx(C, 12, 12, 12),
        traj=spokes(400, 64, 3) * V,
        kernels=True,
        image_shape=(V, V, V),
    )
    yield "3-D radial, phases", lambda: mr.Sense(
        three, traj=spokes(100, 64, 3, 4) * V, basis=(None,)
    )
    yield "3-D fingerprinting, rank 4", lambda: mr.Sense(
        three, traj=spokes(20, 64, 3, 30) * V, basis=basis(R, 30)
    )
    yield "3-D fingerprinting, phases beside", lambda: mr.Sense(
        three, traj=spokes(20, 64, 3, 4, 30) * V, basis=(None, basis(R, 30))
    )
    yield "3-D radial, field map", lambda: off(
        mr.Sense(three, traj=spokes(400, 64, 3) * V)
    )
    where = lambda *s: torch.stack(  # noqa: E731
        torch.unravel_index(torch.randint(V**3, (*s, 4000), generator=g), (V,) * 3), -1
    )
    yield "3-D on the grid (iGROG)", lambda: mr.Sense(three, positions=where())
    yield "3-D on the grid, rank 4", lambda: mr.Sense(
        three, positions=where(T), basis=basis(R, T)
    )


def main():
    word = " ".join(sys.argv[1:])
    print(f"{'':42}  A.N    A  A.H")
    for name, make in cases():
        if word not in name:
            continue
        try:
            A = make()
        except Exception as e:  # noqa: BLE001
            print(f"{name:42}  {type(e).__name__}: {e}")
            continue
        ways = [_lattice.stand_in(o, CPU) for o in (A.N, A, A.H)]
        print(f"{name:42}" + "".join(f"{_apply.kernels(o, CPU):5}" for o in ways))
        if word:
            for o in (A.N, A):
                print(_apply.describe(o, CPU))


if __name__ == "__main__":
    main()
