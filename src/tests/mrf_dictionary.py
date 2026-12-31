"""Common 500-pulse fingerprinting experiment for dictionary benchmarks."""

import math

import torch

import mrlang as mr


def atoms_of(K, turning, step, *, stream=False, acquisition=False):
    """Atoms ``(n, K)`` of 500 pulses in the basis of their largest singular vectors,
    and their T1 and T2; ``turning``: with an off-resonance, so that they are complex.
    """

    def axis(a, b):
        return torch.exp(torch.arange(math.log(a), math.log(b), step))

    T1, T2 = torch.meshgrid(axis(20, 5000), axis(10, 4000), indexing="ij")
    keep = T2 <= T1
    T1, T2 = T1[keep], T2[keep]
    t = torch.linspace(0, 1, 500)
    lobes = (1 - torch.cos(2 * math.pi * t)) * (
        0.75 + 0.25 * torch.sin(5 * math.pi * t)
    )
    TR = torch.full((500,), 12.5)
    TR[-1] += 1200
    train = mr.MRF(10 + 32 * lobes, TR=TR, TI=15.0, states=20)

    def blocks():
        return zip(T1.split(8192), T2.split(8192), strict=True)

    def simulate(some):
        s = train(T1=some[0], T2=some[1])
        if turning:
            s = s * torch.exp(2j * t[:, None] * torch.log(some[0] / some[1]))
        s = s if turning else s.real if s.real.abs().max() > 0 else s.imag
        return s

    gram, series = 0, []
    for block in blocks():
        s = simulate(block)
        gram = gram + (s @ s.mH).to(torch.complex128 if turning else torch.float64)
        if not stream:
            series.append(s)
    basis = torch.linalg.eigh(gram)[1][:, -K:].flip(1).to(s.dtype)
    del s
    if stream:
        series = (simulate(block) for block in blocks())
    atoms = torch.cat([(basis.mH @ s).mT for s in series])
    values = torch.stack((T1, T2), 1)
    if acquisition:
        return atoms, values, (basis.mT.contiguous(), simulate)
    return atoms, values
