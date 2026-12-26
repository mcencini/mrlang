# ruff: noqa: E402
"""iGROG alone, by mrlang and by bartorch, at the Deli-CS size: 256^3, 6 coils,
500 frames of 6 spirals of 1678 samples (5 million), a calibration of 24^3 for
each quarter of the scan.

    python bench/gridding.py [cuda|cpu] [who=mrlang|bartorch] [frames=500]
        [coils=6] [samples=host|card] [inplace=1] [keep=FILE] [repeats=3]
        [at_once=1|4] [few=0|1]

One library per process.  Peak: what the process takes in memory beyond the
data it was given, of the host and of the card.  ``keep`` stores the result, or
says how far it is from one already there.  The samples are noise, on which
single precision shows most.  ``at_once``: runs of the table a card's thread reads at
once, in place of mrlang's choice; ``few=0``: all nodes of it, not half.
"""

import pathlib
import sys
import time

given = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
device = next((a for a in sys.argv[1:] if "=" not in a), "cpu")
sys.argv = ["x", device, "case=delics", "turns=2.7"]
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src" / "tests"))
import bench_tolerance as B
import torch
from card_memory import host_peak, peak

who, frames = given.get("who", "mrlang"), int(given.get("frames", 500))
coils, n, groups, edge = int(given.get("coils", 6)), 256, 4, 24


def problem():
    traj = B.spirals(frames=500)[:frames].contiguous()
    r = torch.linspace(-1, 1, edge)
    g = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1)
    calibs = []
    for part in range(groups):  # a ball that shrinks, seen by smooth coils
        ball = (g.square().sum(-1) < 0.8 - 0.1 * part).float()
        images = []
        for c in range(coils):
            a = torch.tensor(2 * torch.pi * c / coils)
            at = torch.stack([0.6 * a.cos().sign(), a.sin(), a.cos()])
            far = (g - at).square().sum(-1)
            images.append(ball * torch.polar((-far / 1.5).exp(), g @ at))
        k = torch.fft.ifftshift(torch.stack(images), dim=(1, 2, 3))
        k = torch.fft.fftn(k, dim=(1, 2, 3), norm="ortho")
        calibs.append(torch.fft.fftshift(k, dim=(1, 2, 3)))
    group = (torch.arange(frames) * groups // frames)[:, None].expand(frames, 6)
    make = torch.Generator().manual_seed(1)
    y = torch.randn((coils, *traj.shape[:-1]), dtype=torch.complex64, generator=make)
    return y, traj, calibs, group.contiguous()


y, traj, calibs, group = problem()
if given.get("samples", "host") == "card":
    y = y.to(device)
shape = (n, n, n)

if who == "mrlang":
    from mrlang import _igrog as own
    from mrlang import tools

    own._AT_ONCE = int(given.get("at_once", 0))
    own._FEW = given.get("few", "1") == "1"

    def run():
        out = y if "inplace" in given else None
        more = dict(device=device, group=group, out=out)
        return tools.igrog(y, traj, shape, calibs, **more)

else:
    from bartorch.tools import _igrog

    def run():
        return _igrog.igrog(y, traj, shape, calibs, group=group, device=device)


cuda = device == "cuda"
card = [0.0]
if cuda:
    torch.zeros(1, device=device)
first = time.perf_counter()
high = host_peak(run)
first = time.perf_counter() - first
if cuda:
    card = peak(run)
took = []
for _ in range(int(given.get("repeats", 3))):
    start = time.perf_counter()
    out = run()
    if cuda:
        torch.cuda.synchronize()
    took.append(time.perf_counter() - start)
print(
    f"| {who} | {device}, {torch.get_num_threads()} threads | {traj[..., 0].numel()} "
    f"samples, {coils} coils | first {first:.2f} s, then "
    f"{1e3 * min(took):.0f} to {1e3 * max(took):.0f} ms | "
    f"host +{high:.0f} MiB | card +{card[-1]:.0f} MiB |",
    flush=True,
)
if "keep" in given:
    if who == "mrlang":
        inside = out.places >= 0
        kept = out.places[inside], out.samples[:, inside], out.noise[inside]
    else:
        kept = out.index, out.values, out.noise
    file = pathlib.Path(given["keep"])
    if file.is_file():
        place, values, noise = torch.load(file, weights_only=True)
        assert torch.equal(place.to(kept[0]), kept[0])
        for name, a, b in (("samples", kept[1], values), ("noise", kept[2], noise)):
            print(f"  {name} differ by {(a.cpu() - b.cpu()).norm() / b.norm():.1e}")
    else:
        torch.save([k.cpu() for k in kept], file)
