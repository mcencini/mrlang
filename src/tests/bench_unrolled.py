"""One training step of a 3-D unrolled network: the time and the peak memory of plain
PyTorch, of PyTorch with checkpoints set by hand, and of mrlang.

    python src/tests/bench_unrolled.py [cpu|cuda] how=plain|steps|careful|mrlang|again
        [n=64] [coils=4] [iters=8] [cg=10] [patch=32] [bf16=1] [memory=8G] [card=8G]
        [batch=N] [last=0|1] [maps=24|host] [profile=1] [blame=1]
        [save=FILE] [like=FILE]

The network is MoDL's: ``iters`` times a linear solve by ``cg`` steps of conjugate
gradients and a UNet, here in ADMM without relaxation, with the same weights in every
iteration.  The encoding is a volume of ``n^3`` with coil maps and random k-space
samples, kept in single precision.

- ``plain``: PyTorch's operations, everything recorded.
- ``steps``: the same with ``torch.utils.checkpoint`` around every iteration.
- ``careful``: also around every linear solve and every patch in it.
- ``mrlang``: ``mr.Unrolled`` as it comes, or with ``memory=``.
- ``again``: ``mr.Unrolled(checkpoint=True)``.

The gradient of a linear solve is that of its steps in PyTorch, and that of the solution
in mrlang: the two agree where ``cg`` is enough (``save=`` keeps the gradients, and
``like=`` compares with a file).  ``card=8G`` leaves that much of a card;
``blame=1`` prints what is on it where that is too little; ``maps=24`` keeps the coil
maps as k-space kernels of that size, ``maps=host`` leaves them in host memory (mrlang
alone).  One variant a process;
memory as in ``bench_iteration.py``, above what is held before the step.
"""

import sys
import time

import mrlang as mr
import torch
from bench_iteration import CARD, MIB, Meter
from card_memory import Taken
from mrlang import _coils
from mrlang._stream import _bytes
from torch.utils.checkpoint import checkpoint

given = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
device = "cuda" if CARD else "cpu"
how = given.get("how", "mrlang")
n, coils, iters, cg, patch = (
    int(given.get(name, value))
    for name, value in dict(n=64, coils=4, iters=8, cg=10, patch=32).items()
)
RHO = 0.5


def problem():
    """Coil maps, the samples' places, and an image."""
    g = torch.Generator().manual_seed(0)
    r = torch.linspace(-1, 1, n)
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    maps = torch.empty(coils, n, n, n, dtype=torch.complex64)
    for c in range(coils):
        at = 2 * torch.pi * torch.tensor(c / coils)
        far = z**2 / 2 + (y - at.sin()) ** 2 + (x - at.cos()) ** 2
        maps[c] = torch.polar((-far / 1.5).exp(), y * at.cos() + x)
    maps /= maps.abs().square().sum(0).sqrt()
    keep = torch.rand(1, n, n, generator=g) < 0.4
    image = torch.zeros(n, n, n)
    for _ in range(12):
        at, size = 0.6 * (2 * torch.rand(3, generator=g) - 1), 0.4 * torch.rand(1, generator=g)  # fmt: skip # noqa: E501
        inside = (z - at[0]) ** 2 + (y - at[1]) ** 2 + (x - at[2]) ** 2 < size**2
        image += inside * 0.3
    image = torch.polar(image, 0.5 * x)
    if given.get("maps") != "host":
        maps = maps.to(device)
    return maps, keep.float().to(device), image.to(device)


class Plain(torch.nn.Module):
    """The same network, written with PyTorch alone."""

    def __init__(self, net) -> None:
        super().__init__()
        self.net = net

    def normal(self, x):
        k = torch.fft.fftn(self.maps * x, dim=(-3, -2, -1), norm="ortho")
        images = torch.fft.ifftn(self.mask * k, dim=(-3, -2, -1), norm="ortho")
        return (self.maps.conj() * images).sum(0)

    def solve(self, b, x):
        """Conjugate gradients for ``(N + rho) x = b``."""

        def system(v):
            return self.normal(v) + RHO * v

        r = b - system(x)
        p, size = r, torch.vdot(r.ravel(), r.ravel()).real
        for _ in range(cg):
            q = system(p)
            a = size / torch.vdot(p.ravel(), q.ravel()).real
            x, r = x + a * p, r - a * q
            last, size = size, torch.vdot(r.ravel(), r.ravel()).real
            p = r + size / last * p
        return x

    def one(self, block):
        planes = torch.stack([block.real, block.imag])[None]
        with torch.autocast(device, torch.bfloat16, enabled="bf16" in given):
            made = self.net(planes)[0].float()
        return torch.complex(made[0], made[1])

    def denoise(self, x):
        careful = how == "careful" and torch.is_grad_enabled()
        slabs = []
        for slab in x.split(patch, 0):
            rows = []
            for row in slab.split(patch, 1):
                some = row.split(patch, 2)
                if careful:
                    some = [checkpoint(self.one, v, use_reentrant=False) for v in some]
                else:
                    some = [self.one(v) for v in some]
                rows.append(torch.cat(some, 2))
            slabs.append(torch.cat(rows, 1))
        return torch.cat(slabs, 0)

    def step(self, b, x, z, u, last):
        rhs = b + RHO * (z - u)
        if how == "careful":
            x = checkpoint(self.solve, rhs, x, use_reentrant=False)
        else:
            x = self.solve(rhs, x)
        w = x + u
        if last:  # what follows does not change the image
            return x, z, u
        z = self.denoise(w)
        return x, z, w - z

    def forward(self, maps, mask, b):
        self.maps, self.mask = maps, mask
        x = z = u = torch.zeros_like(b)
        for k in range(iters):
            last = k == iters - 1
            if how == "plain":
                x, z, u = self.step(b, x, z, u, last)
            else:
                x, z, u = checkpoint(self.step, b, x, z, u, last, use_reentrant=False)
        return x


def smaller_card() -> list:
    """What takes the rest of the card, as if it had ``card=`` and no more."""
    if "card" not in given:
        return []
    whole = torch.cuda.mem_get_info()[1]
    return [Taken(whole - _bytes(given["card"]))]


def blame(*_, least: float = 64.0) -> None:
    """The arrays on the card now, in MiB, and the lines of mrlang that made them."""
    for part in torch.cuda.memory._snapshot()["segments"]:
        for block in part["blocks"]:
            size = block["size"] / MIB
            if size < least:
                continue
            frames = [f for f in block.get("frames", ()) if "mrlang/" in f["filename"]]
            at = " < ".join(
                f"{f['filename'].rsplit('/', 1)[-1]}:{f['line']} {f['name']}"
                for f in frames[:6]
            )
            print(f"{size:8.0f} {block['state']:<18} {at}")


def main() -> None:
    if "blame" in given:
        torch.cuda.memory._record_memory_history(context="alloc", stacks="python")
        # While it fails: once it has, the solver's vectors are given back.
        torch._C._cuda_attach_out_of_memory_observer(blame)
    rest = smaller_card()
    before = (torch.cuda.mem_get_info() if CARD else (0, 0))[0] / MIB
    maps, mask, image = problem()
    torch.manual_seed(0)
    net = mr.nets.UNet(2).to(device)
    shape = (n, n, n)
    if (
        given.get("maps", "host") != "host"
    ):  # as k-space kernels of that size: mrlang alone
        size = min(int(given["maps"]), n)
        maps = _coils.read_maps(maps, size, shape)
        C = _coils.coils_of(maps, shape)
    else:
        C = mr.Coils(maps, shape)
    A = (
        mr.Sampling(mask, C.oshape)
        @ mr.FFT(C.oshape, axes=(-3, -2, -1), centred=False)
        @ C
    )
    N, b = A.N, A.N(image)
    if "blame" in given:
        print(N.plan(torch.device("cuda", 0)))
    if how in ("mrlang", "again"):
        dtype = {"dtype": torch.bfloat16} if "bf16" in given else {"dtype": None}
        if "batch" in given:
            dtype["batch"] = int(given["batch"])
        if "last" in given:
            dtype["channels_last"] = given["last"] == "1"
        D = mr.Denoiser(net, patch, device=device, randshift=False, scale=None, **dtype)
        block = mr.ADMMBlock(mr.priors.ImplicitPrior(D), rho=RHO, alpha=1.0, cg_iters=cg, cg_tol=0.0)  # fmt: skip # noqa: E501
        more = {"memory": given["memory"]} if "memory" in given else {}
        model = mr.Unrolled(block, iters, checkpoint=how == "again", **more)

        def run():
            return model(N, b)

    else:
        plain = Plain(net)

        def run():
            return plain(maps, mask, b)

    meter, rows = Meter(), []
    ready = before - torch.cuda.mem_get_info()[0] / MIB if CARD else 0.0
    for _ in range(int(given.get("repeats", 2))):
        net.zero_grad(set_to_none=True)
        _, held = meter.cut()
        start = time.perf_counter()
        x = run()
        loss = (x - image).abs().square().sum()
        middle = time.perf_counter()
        kept = meter.now()
        loss.backward()
        if CARD:
            torch.cuda.synchronize()
        end = time.perf_counter()
        high, _ = meter.cut()
        rows.append((middle - start, end - middle, kept - held, high - held))
        value = float(loss.detach())
        del x, loss
    meter.stop()
    del rest
    forward, back = (min(r[k] for r in rows) for k in (0, 1))
    kept, high = (max(r[k] for r in rows) for k in (2, 3))
    if CARD:
        print(f"held before the step {ready:.0f} MiB, of a card with {before:.0f} free")
    print(f"| {how} | n={n} ({n**3 * 8 / MIB:.0f} MiB an image) | {forward:.1f} + {back:.1f} s | kept {kept:.0f} | peak {high:.0f} MiB | loss {value:.7g} |", flush=True)  # fmt: skip # noqa: E501
    grads = [p.grad.detach().cpu() for p in net.parameters()]
    if "profile" in given:
        kinds = torch.profiler.ProfilerActivity
        with torch.profiler.profile(activities=[kinds.CPU, kinds.CUDA]) as seen:
            (run() - image).abs().square().sum().backward()
        for by in ("self_cpu_time_total", "self_device_time_total"):
            print(seen.key_averages().table(sort_by=by, row_limit=14, max_name_column_width=40))  # fmt: skip # noqa: E501
    if "save" in given:
        torch.save(grads, given["save"])
    if "like" in given:
        want = torch.load(given["like"])
        off = sum((a - b).norm() ** 2 for a, b in zip(grads, want, strict=True))
        print(f"gradients differ by {float((off / sum(b.norm() ** 2 for b in want)).sqrt()):.1e}")  # fmt: skip # noqa: E501


if __name__ == "__main__":
    main()
