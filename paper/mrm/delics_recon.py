"""One raw Deli-CS case reconstructed by mrlang: 256^3, five coefficients.

    python paper/mrm/delics_recon.py prepare CASE SHARED WORK --published ref_2min.npy
    python paper/mrm/delics_recon.py solve WORK --iters 40 --lam 5e-5

``CASE`` holds ``raw_mrf.npy`` and ``noise.npy`` (Zenodo 7703200), ``SHARED`` the
trajectories, densities and basis (Zenodo 7734431).  The steps are those of the public
pipeline (github.com/SetsompopLab/deli-cs, pipeline/00_prepare.py and params.py): coils
whitened and compressed by ROVir from 40 directions to 10, the first 10 samples of a
readout left out, sensitivities from the centre of k-space, then FISTA with a locally
low rank prior on blocks of 8^3.  What is not the same, and so written into the result:

- ROVir and whitening are bartorch's (``ROViR.from_noncartesian``, ``NoiseWhitening``),
  as the containers of that pipeline are not public code; the calibration is the centre
  of the scan itself, not the separate gradient echo;
- the sensitivities are ``mrlang.tools.nlinv``'s, not JSENSE;
- the shift of the field of view (``AutoFOV`` there, made from the gradient echo) is
  taken from the published volume, by the peak of a cross-correlation, so that maps lie
  on the published ones;
- the weight of the prior is relative to the largest eigenvalue 1, as there, but a
  block's threshold has mrlang's (BART's) scale: ``--lam`` is not the same number.

Memory and time of every step go into ``WORK/recon.json``.
"""

import argparse
import json
import pathlib
import time

import numpy as np
import torch
from scipy.io import loadmat

N, FRAMES, SKIP, RANK = 256, 500, 10, 5
ROVIR, COILS = 40, 10


def held(what: str) -> float:
    rows = pathlib.Path("/proc/self/status").read_text().splitlines()
    return next(int(r.split()[1]) for r in rows if r.startswith(what)) / 2**10


class Steps(dict):
    """Seconds and the peak of the process (MiB) of every step."""

    def __call__(self, name):
        self.name, self.start = name, time.perf_counter()
        pathlib.Path("/proc/self/clear_refs").write_text("5")
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self[self.name] = {
            "s": round(time.perf_counter() - self.start, 2),
            "process_peak_mib": round(held("VmHWM")),
            "process_after_mib": round(held("VmRSS")),
        }
        print(self.name, self[self.name], flush=True)


def groups_of(minutes: int) -> np.ndarray:
    """``(frames, groups)``: which of the 48 repeats a frame keeps.  Two minutes are 16
    of the first 32, even ones in even frames (00_prepare.py, step 3)."""
    if minutes == 6:
        return np.tile(np.arange(48), (FRAMES, 1))
    even = np.arange(0, 32, 2)
    return np.stack([even + f % 2 for f in range(FRAMES)])


def trajectory(shared, minutes) -> torch.Tensor:
    """``(frames, groups, samples, 3)`` in grid units, from the 6 minutes' file.  Its
    first component is of the published volumes' first axis; mrlang has it last.
    """
    k = np.asarray(loadmat(shared / "traj_grp48_inacc1.mat")["k_3d"], dtype=np.float32)
    kept, at = groups_of(minutes), np.arange(FRAMES)[:, None]
    k = k[SKIP:].transpose(3, 2, 0, 1)[at, kept]
    return torch.from_numpy(np.ascontiguousarray(k[..., ::-1])).mul_(N)


def quick(y, traj, dcf, basis, n=128) -> torch.Tensor:
    """``|c_2|`` as the published volumes have it, on ``n^3`` after a few steps of CG.

    Gridded data with coils by root of squares are not enough: their shading alone moves
    the best agreement by 6 voxels of 256.  The third coefficient of the published
    volumes shows the cortex best.
    """
    from delics_preview import coefficient_transform

    import mrlang as mr
    from mrlang import tools

    keep = int((traj.abs().amax((0, 1, 3)) < n / 2).int().cumprod(0).sum())
    y, traj, root = y[..., :keep], traj[:, :, :keep], dcf[..., :keep].sqrt()
    late, centre, shape = slice(200, None, 4), slice(0, 160), (n,) * 3
    fit = tools.nlinv(
        y[:, late, :, centre].contiguous(),
        shape,
        traj[late, :, centre].contiguous(),
        radius=12.0,
        iters=12,
    )
    A = mr.Sense(
        fit.coils(),
        (RANK, *shape),
        traj=traj.contiguous(),
        weights=root.contiguous(),
        basis=basis,
    )
    x = mr.cg(A.N, A.H(y * root), iters=8)
    turn = torch.from_numpy(coefficient_transform(RANK).conj()[:, 2]).to(x)
    return torch.einsum("k...,k->...", x, turn).abs()


def shift_of(mine, published) -> tuple[torch.Tensor, float]:
    """By how many voxels of 256 ``mine`` has to move, and the correlation after it.

    The peak of the cross-correlation of the gradients.  Coils shade the images, and
    whatever looks at their lowest frequencies (``bartorch.tools.estimate_shift``, as
    ``bart estshift``) takes that for a shift of up to 4 voxels.
    """
    n = mine.shape[0]
    k = torch.fft.fftshift(torch.fft.fftn(torch.from_numpy(published.copy())))
    cut = slice(N // 2 - n // 2, N // 2 + n // 2)
    want = torch.fft.ifftn(torch.fft.ifftshift(k[cut, cut, cut])).abs()
    f = torch.fft.fftfreq(n, dtype=torch.float64)
    square = f[:, None, None] ** 2 + f[:, None] ** 2 + f**2

    def edges(v):
        v = torch.fft.fftn((v - v.mean()).double())
        return v * square.sqrt() * torch.exp(-square / 0.08)

    a, b = edges(want), edges(mine)
    cross = torch.fft.ifftn(a * b.conj()).real
    at = [int(i) for i in np.unravel_index(int(cross.argmax()), cross.shape)]
    by = torch.zeros(3, dtype=torch.float64)
    for axis in range(3):  # a parabola through the peak and its neighbours
        near = [list(at) for _ in range(3)]
        for step, place in zip((-1, 0, 1), near, strict=True):
            place[axis] = (place[axis] + step) % n
        low, top, high = (cross[tuple(place)] for place in near)
        by[axis] = (at[axis] + n // 2) % n - n // 2
        by[axis] += (low - high) / (2 * (low - 2 * top + high))
    same = float(cross.max() * n**3 / (a.norm() * b.norm()))
    return by * N / n, same


def prepare(args) -> None:
    from bartorch.tools import NoiseWhitening, ROViR

    steps, minutes = Steps(), args.minutes
    raw = np.load(args.case / "raw_mrf.npy", mmap_mode="r")
    channels = raw.shape[1]
    samples = 1688  # of the trajectory; what a readout has beyond is not on it
    if raw.shape[2] != 48 * FRAMES or raw.shape[0] < samples:
        raise ValueError(f"unexpected raw data {raw.shape}")
    with steps("trajectory"):
        traj = trajectory(args.shared, minutes)
        kept = groups_of(minutes)
    with steps("whitening and ROVir"):
        noise = torch.from_numpy(np.load(args.case / "noise.npy")).to(torch.complex64)
        white = NoiseWhitening(noise.reshape(channels, -1))
        start = slice(SKIP, SKIP + 160)
        some = [(f, g) for f in range(0, FRAMES, 4) for g in range(kept.shape[1])]
        lines = [kept[f, g] * FRAMES + f for f, g in some]
        centre = np.stack([raw[start, :, i] for i in lines], -1)  # (samples, ch, lines)
        centre = torch.from_numpy(centre).to(torch.complex64).permute(1, 2, 0)
        centre = white(centre.contiguous())
        f, g = map(list, zip(*some, strict=True))
        rovir = ROViR.from_noncartesian(centre, traj[f, g, :160], COILS, keep=ROVIR)
        del centre
    with steps("compression"):
        y = torch.empty(
            COILS, FRAMES, kept.shape[1], samples - SKIP, dtype=torch.complex64
        )
        for g in np.unique(kept):
            block = np.asarray(raw[SKIP:samples, :, g * FRAMES : (g + 1) * FRAMES])
            block = torch.from_numpy(block).to(torch.complex64).permute(1, 2, 0)
            block = white(block.contiguous())
            block = (rovir.projection.to(block) @ block.flatten(1)).view(
                COILS, FRAMES, -1
            )
            frames, slot = np.nonzero(kept == g)
            y[:, frames, slot] = block[:, frames]
    dcf = np.load(args.shared / f"dcf_{minutes}min.npy")
    if dcf.shape != tuple(y.shape[1:]):
        raise ValueError(f"density {dcf.shape} is not of samples {tuple(y.shape)}")
    args.work.mkdir(parents=True, exist_ok=True)
    out = {"y": y, "traj": traj, "dcf": torch.from_numpy(dcf / dcf.max()).float()}
    phi = loadmat(args.shared / "phi.mat")["phi"][:, :RANK]
    if np.abs(phi.imag).max() > 1e-5:
        raise ValueError("the first coefficients of the basis are not real")
    out["basis"] = torch.from_numpy(np.ascontiguousarray(phi.real.T)).float()
    with steps("shift of the field of view"):
        published = np.load(args.published, mmap_mode="r")[..., 2]
        by, given = torch.zeros(3).double(), (traj, out["dcf"], out["basis"])
        left, same = shift_of(quick(y, *given), published)
        for _ in range(2):  # what is left is small, and better known then
            # An image moved by +s has k-space times exp(-2 pi i k s / N).
            turn = torch.zeros(traj.shape[:-1])
            for axis in range(3):
                turn += traj[..., 2 - axis] * float(-2 * np.pi * left[axis] / N)
            y *= torch.polar(torch.ones(()), turn)
            by += left
            left, same = shift_of(quick(y, *given), published)
            print("shift", by.tolist(), "left", left.tolist(), "alike", same)
    if same < 0.85 or left.abs().max() > 0.2:
        raise ValueError("the scan is not on the published volume")
    out |= {"minutes": minutes, "steps": dict(steps), "shift_voxels": by.tolist()}
    torch.save(out, args.work / "prepared.pt")


def solve(args) -> None:
    import mrlang as mr
    from mrlang import tools

    given = torch.load(args.work / "prepared.pt")
    steps, device = Steps(given["steps"]), args.device
    y, traj, dcf, basis = (given[k] for k in ("y", "traj", "dcf", "basis"))
    shape = (N,) * 3
    with steps("sensitivities"):
        # The centre of late frames, whose contrast hardly changes along the train.
        late, centre = slice(200, None, 4), slice(0, 160)
        fit = tools.nlinv(
            y[:, late, :, centre].contiguous().to(device),
            shape,
            traj[late, :, centre].contiguous().to(device),
            radius=12.0,
            iters=12,
        )
        coils = fit.coils()
        del fit
    with steps("operator"):
        root = dcf.sqrt()
        y *= root
        A = mr.Sense(
            coils,
            (RANK, *shape),
            traj=traj.to(device),
            weights=root.to(device),
            basis=basis.to(device),
            toeplitz_storage=torch.bfloat16,
        )
        normal = A.N
    with steps("adjoint"):
        b = A.H(y.to(device))
        del y, given["y"]
    with steps("largest eigenvalue"):
        top = float(mr.max_eig(normal, b, iters=args.power))
    with steps("one iteration"):
        normal(b)
    # The problem with eigenvalue 1 and data of peak 1, so that --lam has no units.
    scale = float(b.abs().max()) / top
    prior = mr.priors.LocallyLowRank((-3, -2, -1), args.lam * top * scale, block=8)
    torch.manual_seed(0)
    with steps("fista"):
        x = mr.fista(normal, b, prior, step=0.95 / top, iters=args.iters)
    steps["fista"]["iterations"] = args.iters
    np.save(args.work / f"{args.name}.npy", x.cpu().numpy())
    said = {
        "minutes": given["minutes"],
        "shift_voxels": given["shift_voxels"],
        "iters": args.iters,
        "lam": args.lam,
        "largest eigenvalue": top,
        "scale": scale,
        "device": device,
        "threads": torch.get_num_threads(),
        "plan": normal.plan(device),
        "steps": dict(steps),
    }
    (args.work / f"{args.name}.json").write_text(json.dumps(said, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="do", required=True)
    p = sub.add_parser("prepare")
    for name in ("case", "shared", "work"):
        p.add_argument(name, type=pathlib.Path)
    p.add_argument("--published", type=pathlib.Path, required=True, help="ref_2min.npy")
    p.add_argument("--minutes", type=int, choices=[2, 6], default=2)
    p.set_defaults(run=prepare)
    p = sub.add_parser("solve")
    p.add_argument("work", type=pathlib.Path)
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--lam", type=float, default=5e-5)
    p.add_argument("--power", type=int, default=8)
    p.add_argument("--device", default="cpu")
    p.add_argument("--name", default="recon")
    p.set_defaults(run=solve)
    args = ap.parse_args()
    args.run(args)
