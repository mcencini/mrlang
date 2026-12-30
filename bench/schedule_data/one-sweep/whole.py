"""Whole primal-dual solves with (generalized) total variation on a card, for two builds.
python whole.py OUT.pt [OTHER.pt] [--back]    (made inputs, some three minutes)

--back: solves with their implicit gradient by b, whose loop has as many turns.
ms an iteration (solves of 45 and 5 iterations, median of 5), peak above what was there in
images, and with the other build's file the largest difference of the images."""
import statistics, sys, time
import mrlang as mr, torch

back = "--back" in sys.argv
if back: sys.argv.remove("--back")
print(mr.__file__)
P, c, dev, kept = mr.priors, torch.complex64, "cuda" if torch.cuda.is_available() else "cpu", {}
other = torch.load(sys.argv[2]) if len(sys.argv) > 2 else {}
SIZES = [(256,) * 3, (192,) * 3, (64, 256, 256), (128,) * 3, (96,) * 3, (200, 180, 150), (170, 130, 330), (30, 65, 65)]
if dev == "cpu": SIZES = [(12, 13, 14)]
SLICES = [(1, 256, 256), (8, 256, 256), (64, 256, 256), (200, 320, 320), (20, 200, 180)]  # differences in a slice only
if dev == "cpu": SLICES = [(3, 13, 14)]
for size, axes in [(s, (0, 1, 2)) for s in SIZES] + [(s, (1, 2)) for s in SLICES]:
    g = torch.Generator(dev).manual_seed(1)
    maps = torch.randn(4, *size, dtype=c, device=dev, generator=g)
    maps /= maps.abs().square().sum(0).sqrt()
    A = mr.Sense(maps, mask=(torch.rand(size[:-1], device=dev, generator=g) < 0.4).float()[..., None].expand(size))
    x = torch.randn(size, dtype=c, device=dev, generator=g).cumsum(0).cumsum(1).cumsum(2)
    b = A.N(x / x.abs().max())
    image = x.numel() * 8
    for name in "TotalVariation", "TotalGeneralizedVariation":
        prior = getattr(P, name)(axes, 0.01)
        def solve(iters):
            if dev == "cuda": torch.cuda.synchronize()
            t = time.perf_counter()
            given = b.clone().requires_grad_(back)
            out = mr.pridu(A.N, given, prior, iters=iters, step=0.9)
            if back:
                (out.conj() * x).real.sum().backward()
                out = given.grad
            if dev == "cuda": torch.cuda.synchronize()
            return time.perf_counter() - t, out
        solve(5), solve(45)
        ms = [(solve(45)[0] - solve(5)[0]) / 40 * 1e3 for _ in range(5)]
        peak = 0
        if dev == "cuda":
            before = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
        got = solve(45)[1]
        if dev == "cuda": peak = (torch.cuda.max_memory_allocated() - before) / image
        key = f"{name} {size}" + (" slices" if len(axes) == 2 else ""); kept[key] = got.cpu(); off = ""
        if key in other: off = f"off {float((kept[key] - other[key]).norm() / other[key].norm()):.1e}"
        print(f"{key:48} {statistics.median(ms):8.3f} ms ({min(ms):.3f} to {max(ms):.3f})  peak {peak:5.1f} images {off}", flush=True)
torch.save(kept, sys.argv[1])
