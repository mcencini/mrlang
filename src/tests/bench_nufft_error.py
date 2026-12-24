"""How far each non-uniform FFT is from a direct sum: relative errors by device,
and on a card by the way its samples are spread (bench_nufft_stages.py).

    python src/tests/bench_nufft_error.py
"""

import math

import mrlang as mr
import torch
from mrlang._runtime import nufft_library

CARD = torch.cuda.is_available()
tune = getattr(nufft_library("cuda"), "mrlang_cuda_nufft_tune", None) if CARD else None
WAYS = [("cpu", None)] + [("cuda", s) for s in ((0, 2) if tune else (None,))] * CARD
SETTINGS = [(t, 1.25) for t in (1e-2, 1e-3, 5e-4, 1e-4)]
SETTINGS += [(t, 2.0) for t in (1e-3, 1e-4, 1e-5, 1e-6)]

g = torch.Generator().manual_seed(0)
for n in ((64, 64), (24, 24, 24)):
    k = (torch.rand(4000, len(n), generator=g) - 0.5) * n[0]
    axes = [torch.arange(m).double() - m // 2 for m in n]
    r = torch.stack(torch.meshgrid(*axes, indexing="ij")).flatten(1)
    E = torch.exp(-2j * math.pi / n[0] * (k.flip(-1).double() @ r))
    E /= math.sqrt(math.prod(n))
    x = torch.randn(n, dtype=torch.complex64, generator=g)
    y = torch.randn(4000, dtype=torch.complex64, generator=g)
    a, b = E @ x.flatten().to(E.dtype), (E.mH @ y.to(E.dtype)).reshape(n)
    for device, spreader in WAYS:
        if spreader is not None:
            tune(0, spreader)
        name = {None: device, 0: "cuda, whole numbers", 2: "cuda, method 2"}[spreader]
        for t, u in SETTINGS:
            A = mr.NUFFT(k.to(device), n, tolerance=t, upsampling=u)
            p, q = A(x.to(device)).cpu(), A.H(y.to(device)).cpu()
            p, q = (p - a).norm() / a.norm(), (q - b).norm() / b.norm()
            print(
                f"{n} {name}, asked {t:.0e} at {u}: "
                f"forward {float(p):.1e}, adjoint {float(q):.1e}",
                flush=True,
            )
