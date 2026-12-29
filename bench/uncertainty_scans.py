"""What ``mrlang.uncertainty`` says of one scan against many simulated scans.

    python bench/uncertainty_scans.py apart
    python bench/uncertainty_scans.py joint --std 5e-3 --scans 100

Maps of R2 and of the signal from a multi-echo scan of every second line.  The coils
come from the middle lines of its first echo, by ``tools.nlinv``, inside the program:
``apart`` reconstructs each echo by CG and fits then, ``prior`` does so by ADMM with
total variation, ``joint`` fits straight to the samples.  Every scan has its own noise.
Printed, inside the object:

- bias: the mean of all scans less the truth, in standard deviations of one scan, with
  what is expected of so many scans without one;
- ratio: the standard deviation from one scan, by ``--probes`` draws, over that of all;
- correlation of the two maps in a voxel, from one scan and over all;
- held: how often 1.96 standard deviations around a scan's result hold the truth, and
  the mean of all scans, which leaves the bias out; for voxels of ``--looked`` scans,
  and for the mean of a region in every scan, by its gradient.
"""

import argparse

import mrlang as mr
import torch
from mrlang import tools
from mrlang.uncertainty import Noisy, covariance
from uncertainty import scan


def program_of(way: str, n: int, coils: int, echoes: int, known: bool, weight=0.0):
    maps, mask, TE, size, rate = scan(n, coils, echoes, "cpu")
    turn = torch.exp(2j * torch.pi * torch.arange(coils) / coils)[:, None, None]
    maps = maps.abs() * turn  # smooth enough for the middle lines
    maps = maps / torch.linalg.vector_norm(maps, dim=0)  # as nlinv gives them
    middle = torch.zeros(n, n)
    middle[n // 2 - 8 : n // 2 + 8] = 1
    mask = torch.maximum(middle, (torch.arange(n) % 2 == 0).float()[:, None])
    M = mr.MultiEcho(TE, (n, n), field=False, fat=None, scale={"R2": 20.0})
    y = (mr.Sense(maps, (echoes, n, n), mask=mask) @ M)(M.initial(R2=rate, water=size))
    start = M.initial(R2=20.0, water=0.5)

    def program(y):
        if known:
            E = mr.Sense(maps, (echoes, n, n), mask=mask)
        else:
            first = y[:, 0]  # (coils, echoes, ...)
            to_the_end = {"iters": 24, "alpha_min": 1e-4, "cg_tol": 1e-2}
            fit = tools.nlinv(first, (n, n), mask=middle, size=16, **to_the_end)
            E = mr.Sense(fit.coils(), (echoes, n, n), mask=mask)
        how = {"iters": 10, "lam": 1e-4}
        if way == "joint":
            found = mr.gauss_newton(E @ M, y, start, cg_iters=100, **how)
        else:
            if way == "prior":
                tv = mr.priors.TotalVariation((-2, -1), weight)
                images = mr.admm(E.N, E.H(y), tv, rho=0.1, iters=100)
            else:
                images = mr.cg(E.N, E.H(y), lam=1e-4, iters=60, tol=1e-6)
            found = mr.gauss_newton(M, images, start, cg_iters=10, **how)
        # The phase of the signal is shared between it and the coils.
        return 20 * found[0].real, found[1].abs()

    return y, program, (rate, size)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("way", choices=["apart", "prior", "joint"])
    p.add_argument("--known", action="store_true", help="the true coils")
    p.add_argument("--weight", type=float, default=1e-3, help="of total variation")
    p.add_argument("--std", type=float, default=2e-3)
    p.add_argument("--scans", type=int, default=50)
    p.add_argument("--looked", type=int, default=3)
    p.add_argument("--probes", type=int, default=100)
    p.add_argument("--size", type=int, default=32)
    p.add_argument("--coils", type=int, default=6)
    p.add_argument("--echoes", type=int, default=6)
    p.add_argument("--first", type=int, default=0, help="number of the first scan")
    a = p.parse_args()

    clean, program, truth = program_of(
        a.way, a.size, a.coils, a.echoes, a.known, a.weight
    )
    inside = truth[1] > 0.5
    part = slice(a.size // 2 - 4, a.size // 2 + 4)

    def region(y):
        return tuple(m[part, part].mean() for m in program(y))

    results, spread, looked = [], [], []
    for i in range(a.first, a.first + a.scans):
        y = clean + Noisy(clean, a.std).draw(1000 + i, 0, 0)
        with torch.no_grad():
            results.append(torch.stack(program(y)))
        c = covariance(region, Noisy(y, a.std), check=False)
        spread.append(torch.stack([c.std(0), c.std(1)]))
        if len(looked) < a.looked:
            how = {"probes": a.probes, "method": "probes", "joint": True, "seed": i}
            looked.append(covariance(program, Noisy(y, a.std), **how))
    results, spread = torch.stack(results), torch.stack(spread)

    print(f"{a.way}, noise {a.std:g}, {a.scans} scans, coils known: {a.known}")
    centre, std = results.mean(0), results.std(0)
    pair = ((results - centre).prod(1).sum(0) / (a.scans - 1) / std.prod(0))[inside]
    said = torch.stack([c.correlation(0, 1)[inside] for c in looked])
    print(f"  correlation {float(said.mean()):.3f} of one, {float(pair.mean()):.3f}")
    for k, name in enumerate(("R2", "signal")):
        one = torch.stack([c.std(k) for c in looked])
        far = [(results[: len(looked), k] - t).abs() for t in (truth[k], centre[k])]
        voxels = [float((f < 1.96 * one)[:, inside].float().mean()) for f in far]
        bias = ((centre[k] - truth[k]) / std[k])[inside]
        line = max(c.linearity[k] for c in looked)
        ratio = (one / std[k])[:, inside]
        print(
            f"  {name}: {float((std[k] / truth[k])[inside].median()):.1%} noise, "
            f"bias {float(bias.square().mean().sqrt()):.2f} ({a.scans**-0.5:.2f}), "
            f"ratio {float(ratio.median()):.3f}, linearity {line:.2f}, "
            f"held {voxels[0]:.3f} and {voxels[1]:.3f}"
        )
        means = results[:, k, part, part].mean((-2, -1))
        off = [means - truth[k][part, part].mean(), means - means.mean()]
        held = [float((o.abs() < 1.96 * spread[:, k]).float().mean()) for o in off]
        print(
            f"    region: bias {float(off[0].mean() / means.std()):.2f}, ratio "
            f"{float(spread[:, k].mean() / means.std()):.3f}, "
            f"held {held[0]:.2f} and {held[1]:.2f}"
        )


if __name__ == "__main__":
    main()
