"""Gridded products by our passes and by cuFFT, in one process: how far apart, ms and
MiB."""

import sys

sys.argv = ["x", "case=radial", "n=128"]
import bench_nufft_stages as S  # noqa: E402
import mrlang as mr  # noqa: E402
import torch  # noqa: E402
from card_memory import peak  # noqa: E402

tune = S.nufft_library("cuda").mrlang_cuda_nufft_tune
new = dict(dtype=torch.complex64, device="cuda")
print("| image | rank | upsampling | way | product | MiB PyTorch counts | MiB of the card |")
print("| --- | --- | --- | --- | --- | --- | --- |")


def case(shape, rank, up, coils=3, frames=40, count=40000):
    torch.manual_seed(0)
    traj = torch.rand(frames, count, 3, device="cuda") - 0.5
    traj *= torch.tensor(shape[::-1], device="cuda")
    basis = torch.randn(rank, frames, device="cuda") if rank else None
    image = (rank, *shape) if rank else shape
    maps = torch.randn(coils, *shape, **new)
    how = dict(basis=basis, toeplitz=False, upsampling=up)
    A = mr.NUFFT(traj, (coils, *image), **how) @ mr.Coils(maps, image)
    x = torch.randn(image, **new)
    y = A(x)
    for way in (1, 0, 0, 1, 1, 0):
        tune(S.LINES, way)
        for name, f in (("forward", lambda: A(x)), ("adjoint", lambda: A.H(y))):
            f()
            counted, card = peak(f)
            row = (shape, rank, up, "ours" if way else "cuFFT", name)
            row += (f"{counted:.1f}", f"{card:.0f}")
            print("|", " | ".join(map(str, row)), "|", flush=True)


case((96, 160, 128), 0, 1.25)
torch.cuda.empty_cache()
case((192, 192, 192), 3, 2.0)
