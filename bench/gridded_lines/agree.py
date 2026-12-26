"""Gridded products by our passes and by cuFFT, in one process: how far apart, ms and
MiB, at both upsamplings, with and without a basis, and images of unequal edges."""

import sys

sys.argv = ["x", "case=radial", "n=128"]
import bench_nufft_stages as S  # noqa: E402
import mrlang as mr  # noqa: E402
import torch  # noqa: E402
from card_memory import peak  # noqa: E402

tune = S.nufft_library("cuda").mrlang_cuda_nufft_tune
new = dict(dtype=torch.complex64, device="cuda")
print("| image | rank | upsampling | way | product | ms | MiB | from cuFFT |")
print("| --- | --- | --- | --- | --- | --- | --- | --- |")
for shape in ((96, 160, 128), (192, 192, 192), (256, 256, 256)):
    for rank in (0, 3):
        for up in (1.25, 2.0):
            torch.manual_seed(0)
            coils, frames, count = 3, 40, 40000
            traj = torch.rand(frames, count, 3, device="cuda") - 0.5
            traj *= torch.tensor(shape[::-1], device="cuda")
            basis = torch.randn(rank, frames, device="cuda") if rank else None
            image = (rank, *shape) if rank else shape
            maps = torch.randn(coils, *shape, **new)
            how = dict(basis=basis, toeplitz=False, upsampling=up)
            A = mr.NUFFT(traj, (coils, *image), **how) @ mr.Coils(maps, image)
            x = torch.randn(image, **new)
            tune(S.LINES, 0)
            y = A(x)
            b = A.H(y)
            for way in (0, 1):
                tune(S.LINES, way)
                for name, f, want in (
                    ("forward", lambda: A(x), y),
                    ("adjoint", lambda: A.H(y), b),
                ):
                    ms = S.timed(f, 8)
                    off = float((f() - want).norm() / want.norm())
                    top = peak(f)[1]
                    way_is = "ours" if way else "cuFFT"
                    row = (shape, rank, up, way_is, name, f"{ms:.2f}", f"{top:.0f}")
                    print("|", " | ".join(map(str, row)), f"| {off:.1e} |", flush=True)
            del A, x, y, b, maps, traj
            torch.cuda.empty_cache()
