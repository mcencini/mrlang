# ruff: noqa: B023, E501, F821, UP038
"""What the first compiled call on a card costs in a fresh process: the driver
compiles the PTX of each kernel when it is first launched."""

import time

import mrlang_sense as ms
import torch
from test_sense import problem

x, _, maps, mask = (t.cuda() for t in problem((8, 256, 256)))
torch.fft.fft2(maps)  # PyTorch's own first-use costs (context, cuFFT) stay out
torch.cuda.synchronize()
ms.VARIANT = "even"
for label in ("first", "second", "third"):
    t = time.perf_counter()
    ms.normal(x, maps, mask)
    torch.cuda.synchronize()
    print(
        f"{label} call of the normal operator: {(time.perf_counter() - t) * 1e3:8.3f} ms"
    )
