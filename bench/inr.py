"""A 3-D radial scan with few spokes, its image a small network of the place.

    PYTHONPATH=src:src/tests python bench/inr.py step 128       # a step, and its peak
    ... step 128 --torch             # the same network and descent in PyTorch
    ... image 128                    # the image, beside CG and wavelets
    ... image 128 --iters 400 --set levels=6 finest=64
    ... step 256 --device cuda

``--torch`` writes the network as one would there (src/tests/inr_torch.py) and takes
the encoding's normal operator as a multiplication on the grid of twice the size, a
coil at a time.  Peaks are what a step adds to the data, on
the card with ``--device cuda``.
"""

import argparse
import ctypes
import json
import math
import time

import mrlang as mr
import torch
from card_memory import host_peak, peak
from cases import _spokes
from inr_torch import Reference

#: Centre, half axes, turn about z and what each adds: Shepp and Logan's head with
#: contrast one can see, and rows of small balls in it.
HEAD = [
    ((0, 0, 0), (0.69, 0.92, 0.81), 0, 1.0),
    ((0, -0.0184, 0), (0.6624, 0.874, 0.78), 0, -0.8),
    ((0.22, 0, 0), (0.11, 0.31, 0.22), -18, -0.2),
    ((-0.22, 0, 0), (0.16, 0.41, 0.28), 18, -0.2),
    ((0, 0.35, -0.15), (0.21, 0.25, 0.41), 0, 0.1),
    ((0, 0.1, 0.25), (0.046, 0.046, 0.05), 0, 0.1),
    ((0, -0.1, 0.25), (0.046, 0.046, 0.05), 0, 0.1),
    *[
        ((-0.35 + 0.14 * i, -0.62 + 0.12 * j, 0.1), (r, r, r), 0, 0.4)
        for j, r in enumerate((0.045, 0.03, 0.02))
        for i in range(6)
    ],
]


def head(n: int) -> torch.Tensor:
    z, y, x = torch.meshgrid(*[(torch.arange(n) - n // 2) * 2 / n] * 3, indexing="ij")
    image = torch.zeros(n, n, n)
    for (a, b, c), (u, v, w), turn, adds in HEAD:
        t = math.radians(turn)
        p = (x - a) * math.cos(t) + (y - b) * math.sin(t)
        q = (y - b) * math.cos(t) - (x - a) * math.sin(t)
        at = ((p / u) ** 2 + (q / v) ** 2 + ((z - c) / w) ** 2).sqrt()
        # An edge as wide as a voxel: a sharp one is not in the band that is sampled.
        image += adds * (0.5 - (at - 1) * min(u, v, w) * n / 2).clamp(0, 1)
    return image * torch.exp(0.8j * (x + y * z))


def scan(n: int, coils: int, spokes: int, noise: float, even: float, device: str):
    x = head(n).to(device)
    at = torch.linspace(0, 2 * math.pi, coils + 1)[:-1]
    grid = torch.meshgrid(*[torch.linspace(-1, 1, n)] * 3, indexing="ij")
    maps = torch.stack(
        [
            torch.exp(
                -(
                    (grid[2] - 1.2 * math.cos(a)) ** 2
                    + (grid[1] - 1.2 * math.sin(a)) ** 2
                )
                / 2
                + 1j * (a + grid[0])
            )
            for a in at.tolist()
        ]
    ).to(device, torch.complex64)
    maps /= maps.abs().square().sum(0).sqrt()
    traj = _spokes(n, spokes).to(device)
    A = mr.Sense(maps, traj=traj)
    y = A(x)
    g = torch.Generator().manual_seed(0)
    more = torch.randn(y.shape, dtype=y.dtype, generator=g)
    y = y + noise * y.abs().square().mean().sqrt() * more.to(device)
    # As a descent sees them: a sample counts by the part of k-space it stands for,
    # which is as the square of its distance from the centre.
    r = traj.square().sum(-1).sqrt() / (n / 2)
    w = r.clamp(min=0.5 / n) ** even
    return (A, y), (mr.Sense(maps, traj=traj, weights=w + 0j), w * y), x


def in_pytorch(A, G, y, theta, step):
    """A step of the descent by PyTorch alone, but for the function it multiplies
    with."""
    F, C = A._factors()
    n, N = G.shape[0], mr.NUFFT(F.traj * 2, [2 * k for k in G.shape], upsampling=2.0)
    # The normal operator sees the weights of the samples squared.
    maps, seen = C.weights, F.weights.abs().square() + 0j
    M = torch.fft.fftn(torch.fft.ifftshift(N.H(seen.expand(N.oshape)))).real
    b, theta = A.H(y), theta.clone().requires_grad_()
    image, adam = Reference(G, y.device), torch.optim.Adam([theta], lr=step)

    def normal(x):
        out = 0
        for m in maps:
            k = torch.fft.fftn(m * x, (2 * n,) * 3).mul_(M)
            out = out + m.conj() * torch.fft.ifftn(k)[:n, :n, :n]
        return out

    v = torch.randn_like(b)  # sets the scale of the transforms
    want, got = A.N(v), normal(v)
    M *= float(torch.vdot(got.flatten(), want.flatten()).real / got.norm() ** 2)
    off = float((normal(v) - want).norm() / want.norm())
    print("the two normal operators differ by", off)
    if not off < 5e-3:
        raise RuntimeError("PyTorch's descent would solve another problem")

    def go():
        adam.zero_grad()
        x = image(theta)
        with torch.no_grad():
            g = normal(x) - b
        x.backward(g)
        adam.step()

    go.image = lambda: image(theta.detach())
    return go


def added(f, device) -> float:
    """MiB; what the setup freed goes back first, or ``f`` would seem to take less."""
    if device == "cuda":
        return peak(f)[0]
    ctypes.CDLL(None).malloc_trim(0)
    return host_peak(f)


def seconds(f, device) -> float:
    wait = torch.cuda.synchronize if device == "cuda" else lambda: None
    wait()
    begun = time.perf_counter()
    f()
    wait()
    return time.perf_counter() - begun


def value(text: str):
    name, given = text.split("=")
    return name, float(given) if "." in given else int(given)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=("step", "image"))
    p.add_argument("n", type=int)
    p.add_argument("--coils", type=int, default=6)
    p.add_argument("--spokes", type=int, help="n^2 / 4 unless given")
    p.add_argument("--noise", type=float, default=0.01)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--step", type=float, default=3e-2)
    p.add_argument("--others", type=int, default=200, help="iterations of the others")
    p.add_argument("--l1", type=float, default=2e-3, help="of the largest of A^H y")
    p.add_argument("--l2", type=float, default=0.02, help="of the largest eigenvalue")
    p.add_argument("--even", type=float, default=1.0, help="0: samples count alike")
    p.add_argument("--only", nargs="*", help="inr, cg, wavelets, ...")
    p.add_argument("--device", default="cpu")
    p.add_argument("--torch", action="store_true")
    p.add_argument("--set", nargs="*", type=value, default=[])
    a = p.parse_args()
    given = a.n, a.coils, a.spokes or a.n**2 // 4, a.noise, a.even, a.device
    (E, d), (A, y), x = scan(*given)
    b, c = A.H(y), E.H(d)
    # The size of the image: b by the largest eigenvalue.
    scale = float(b.abs().max()) / mr.max_eig(A.N, b)
    G = mr.INR(x.shape, scale=scale, **dict(a.set))
    print(G.plan())
    said = {"n": a.n, "coils": a.coils, "threads": torch.get_num_threads()}

    def smaller(i):  # to a thirtieth: Adam's steps do not get smaller by themselves
        return a.step * 30 ** (-i / a.iters)

    def wavelets(E, c):
        g = mr.priors.Wavelet((a.n,) * 3, a.l1 * float(c.abs().max()))
        return mr.fista(E.N, c, g, iters=a.others)

    def variation(E, c):
        g = mr.priors.TotalVariation((0, 1, 2), a.l1 * float(c.abs().max()))
        return mr.admm(E.N, c, g, iters=a.others // 5, cg_iters=5)

    def off(z):
        return round(float((z - x).norm() / x.norm()), 4)

    if a.what == "step":
        misfit = mr.Misfit(A @ G, y)

        def ours(k):
            return lambda: mr.adam(
                misfit, G.start(device=a.device), step=a.step, iters=k
            )

        if a.torch:
            one = in_pytorch(A, G, y, G.start(device=a.device), a.step)
            most = added(one, a.device)
            each = min(seconds(one, a.device) for _ in range(3))
        else:
            most = added(ours(2), a.device)
            few, more = (seconds(ours(k), a.device) for k in (2, 22))
            each = (more - few) / 20
        by = "torch" if a.torch else "mrlang"
        said |= {"by": by, "s_a_step": round(each, 4), "peak_mib": round(most)}
    else:
        ways = {
            "inr": lambda: G(
                mr.adam(
                    mr.Misfit(A @ G, y),
                    G.start(device=a.device),
                    step=smaller,
                    iters=a.iters,
                )
            ),
            "cg": lambda: mr.cg(E.N, c, lam=a.l2 * mr.max_eig(E.N, c), iters=a.others),
            "wavelets": lambda: wavelets(E, c),
            "wavelets, weighted": lambda: wavelets(A, b),
            "variation": lambda: variation(E, c),
            "variation, weighted": lambda: variation(A, b),
        }
        for name in a.only or ways:
            begun = time.perf_counter()
            error = off(ways[name]())  # a number, so a card has ended by then
            said[name] = [error, round(time.perf_counter() - begun, 1)]
            print(name, said[name], flush=True)
    print(json.dumps(said))


if __name__ == "__main__":
    main()
