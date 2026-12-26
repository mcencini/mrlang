"""Where a whole volume's fit spends its time: the T1 or the Bloch fit of
src/tests/bench_volume_t1.py and bench_volume_bloch.py, made in 5 Gauss-Newton steps
on half the side and one on the full grid.

    PYTHONPATH=src:src/tests python bench/volume_fit.py FOLDER t1|bloch [cpu|cuda] [8G]

``FOLDER`` holds the ``scan.pt`` of the same program's ``data``.  First the fit, its
steps timed one by one; then for either grid, with the samples and the encoding the
fit has there, making the operators, the right-hand side, the preconditioner and one
product ``J^H E^H E J``, and every kernel of that product.
"""

import contextlib
import os
import sys
import time

import torch

INNER = "5x3+5x3+5x3+5x3+20x3,1x4"


def main() -> None:
    folder, which, *more = sys.argv[1:]
    device = next((v for v in more if v in ("cpu", "cuda")), "cpu")
    budget = next((v for v in more if v.endswith("G")), None)
    os.environ |= {"INNER": INNER, "GRIDS": "5,1", "SOLVER": "voxelwise"}
    os.chdir(folder)
    import bench_volume_bloch
    import bench_volume_t1
    import mrlang as mr
    from bench_bart_t1 import limited
    from mrlang import _coarse
    from mrlang._model import _Problem

    module = {"t1": bench_volume_t1, "bloch": bench_volume_bloch}[which]

    @contextlib.contextmanager
    def timed(what: str, times: int = 1):
        wait(device)
        begun = time.perf_counter()
        yield
        wait(device)
        took = 1e3 * (time.perf_counter() - begun) / times
        print(f"{what:32s} {took:10.1f} ms", flush=True)

    plain, seen = _coarse.irgnm, []

    def irgnm(F, y, x, **how):
        with timed(f"  step of {tuple(x.shape[1:])}"):
            out = plain(F, y, x, **how)
        if not seen or seen[-1][0].ishape != F.ishape:
            seen.append((F, y, x.clone()))
        else:
            seen[-1] = (F, y, x.clone())
        return out

    _coarse.irgnm = irgnm
    with timed("the fit"):
        module.fit(device, budget)
    if seen[-1][2].shape[-1] >= 64:  # tissues of some voxels
        module.compare()
    print("whatever is below is made anew, outside the fit")
    for F, y, x in seen:
        n = x.shape[-1]
        print(f"-- {n}^3, {y.shape[-1]} samples an image")
        with limited(budget):
            P = _Problem(F, y)
            with timed("first step, operators too"):
                P.step(x)
            with timed("right-hand side"):
                _, N, _ = P.step(x)
            with timed("preconditioner"):
                inner = N if hasattr(N, "within") else _bare(N)
                if inner is not None:
                    inner.within(mr.Voxelwise(), 1.0, False)
            N(x)
            with timed("product", 3):
                for _ in range(3):
                    N(x)
            if device == "cuda":
                bench_volume_t1.kernels(lambda N=N, x=x: N(x))


def _bare(N):
    """The step's own normal operator inside a number times it."""
    terms = getattr(N, "terms", None)
    return next((t for _, t in terms if hasattr(t, "within")), None) if terms else None


def wait(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
