"""Products with the normal operator that ``mr.admm`` needs, as it comes, to 3, 1, 0.3
and 0.1 % of its converged image.

    python bench/iterations.py planes|volumes [--rho 1.4] [--start no] prior ...

``--rho`` is a factor on the one it chooses, ``--start no`` has it begin at zero, and a
prior is tv, tgv, wavelet, llr or both (wavelets and total variation).  The five
products of the start are not counted, since the choice of ``rho`` takes them anyway.
Weights go with the size of the image, as ``rho`` does.  Wavelets and blocks are not
shifted, so that there is one image to reach.
"""

import argparse
import itertools
import math

import momentum
import mrlang as mr
import noncartesian
import torch
from mrlang import _native, _solvers

P = mr.priors
LEVELS = (0.03, 0.01, 0.003, 0.001)
VOLUMES = [
    ("cartesian", (28, 24, 32), 0, 0.3),
    ("cartesian", (24, 24, 24), 4, 0.15),
    ("spiral", (28, 24, 32), 4, 1.5),
    ("radial", (28, 28, 24), 0, 1.5),
]


def noisy(y, seed=11, much=0.08):
    g = torch.Generator().manual_seed(seed)
    e = torch.randn(y.shape, dtype=y.dtype, generator=g)
    return y + much * y.norm() / e.norm() * e * (y != 0)


def problems(which):
    """Name, operator, ``A^H y`` and the axes in space."""
    if which == "volumes":
        for kind, shape, rank, samples in VOLUMES:
            a = argparse.Namespace(kind=kind, rank=rank, samples=samples)
            a.coils, a.device, a.toeplitz = 6, "cpu", None
            if kind == "cartesian":
                A, x = momentum.cartesian(shape, rank, samples)
            else:
                A, x = noncartesian.problem(a, shape)
            yield f"{kind} {shape} rank {rank or 1}", A, A.H(noisy(A(x))), (-3, -2, -1)
        return
    from accuracy import encodings  # needs bartorch

    for radial, subspace in itertools.product((False, True), (False, True)):
        made, _, x = encodings(88, radial, subspace)
        A = made()
        name = f"{'radial' if radial else 'lines'} 88 x 88 rank {4 if subspace else 1}"
        yield name, A, A.H(noisy(A(x))), (-2, -1)


def terms(kind, w, axes):
    if kind == "both":
        return [terms("wavelet", w, axes), terms("tv", w, axes)]
    if kind == "wavelet":
        return P.Wavelet(axes, w, randshift=False)
    if kind == "llr":
        block = 8 if len(axes) == 2 else 4
        return P.LocallyLowRank(axes, w, 0, block=block, randshift=False)
    return {"tv": P.TotalVariation, "tgv": P.TotalGeneralizedVariation}[kind](axes, w)


@torch.no_grad()
def main() -> None:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("which", choices=("planes", "volumes"))
    a.add_argument("priors", nargs="+")
    a.add_argument("--rho", type=float, default=1.0)
    a.add_argument("--start", choices=("yes", "no"), default="yes")
    a = a.parse_args()
    _solvers.THRESHOLD /= a.rho
    for name, A, b, axes in problems(a.which):
        x = mr.cg(A.N, b, iters=5, tol=0.0)
        square = x.abs().square()
        size = float(square.square().sum() / square.sum()) ** 0.5
        size *= float(mr.max_eig(A.N, b))
        for kind in a.priors:
            if kind == "llr" and b.dim() == len(axes):
                continue
            for w in (0.01, 0.05) if kind == "llr" else (2e-3, 1e-2):
                prior = terms(kind, w * size, axes)
                end = mr.admm(A.N, b, prior, iters=500, cg_iters=10, cg_tol=1e-7)
                _native.solves(b)
                products, off = [0], []

                def look(_, x, products=products, off=off, b=b, end=end):
                    products.append(products[-1] + _native.solves(b)[0].steps)
                    off.append(float((x - end).norm() / end.norm()))

                x0 = torch.zeros_like(b) if a.start == "no" else None
                mr.admm(A.N, b, prior, iters=120, monitor=look, x0=x0)
                first = [
                    next((i for i, e in enumerate(off) if e < v), None) for v in LEVELS
                ]
                found = [math.nan if i is None else products[i + 1] for i in first]
                print(f"{name:32s} {kind:8s} {w:<6g}", *(f"{v:6g}" for v in found))


if __name__ == "__main__":
    main()
