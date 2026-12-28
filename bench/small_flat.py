"""Small flat images, where a launch's own cost shows: A, A.H, N and CG.

    python bench/small_flat.py KEEP

The first call of every operator is timed too, as it loads the kernels."""

import sys
import time

import mrlang as mr
import torch
from on_card import DEVICE, kept, measured, wait

keep = sys.argv[1]
first = True
for n, coils in [(64, 4), (128, 8), (192, 8), (256, 8), (256, 32), (512, 8)]:
    for frames in (1, 16):
        g = torch.Generator().manual_seed(n + coils + frames)
        lead = () if frames == 1 else (frames,)
        maps = torch.randn(coils, n, n, dtype=torch.complex64, generator=g).to(DEVICE)
        mask = (torch.rand(*lead, n, 1, generator=g) < 0.4).float().to(DEVICE)
        A = mr.Sense(maps, mask=mask, **({"basis": (None,)} if lead else {}))
        x = torch.randn(A.ishape, dtype=torch.complex64, generator=g).to(DEVICE)
        said = f"{n}x{n}, {coils} coils, {frames} frames"
        wait()
        begun = time.perf_counter()
        A.N(x)
        wait()
        start = f"first call {1e3 * (time.perf_counter() - begun):.0f} ms"
        y = A(x)
        solve = lambda: mr.cg(A.N, y0, lam=0.05, iters=20)  # noqa: E731
        y0 = A.H(y)
        off = kept(keep, said, (y, y0, A.N(x), solve()))
        text = [f"A {measured(lambda: A(x))}", f"A.H {measured(lambda: A.H(y))}"]
        text += [f"N {measured(lambda: A.N(x))}", f"CG 20 {measured(solve)}"]
        print(f"{said} {A.ishape}->{A.oshape} | {start} | " + " | ".join(text) + f" | off {off}", flush=True)
