"""Why a gradient now and then stops with `RuntimeError: unordered_map::at`.

PyTorch alone, no mrlang.  The gradient of a write into a slice (CopySlices) adds
an entry to `exec_info_`, a table of the call, without a lock
(torch/csrc/autograd/functions/tensor.cpp, update_exec_info).  Every device has its
own thread, and the CPU's thread reads the same table for each of its steps
(engine.cpp, `exec_info_.at(func)`).  A read while the table grows finds nothing,
and the error is that one or "... not have been used in the graph".

Here the card writes slices while the CPU works through a long chain; `cat` makes
the same result without writing into slices.

    python bench/autograd_map_at.py 300
"""

import collections
import sys

import torch


def once(way: str, steps: int, pieces: int = 200) -> None:
    x = torch.randn(pieces, 64, device="cuda", requires_grad=True)
    level = torch.ones((), requires_grad=True)
    if way == "slices":
        out = torch.zeros_like(x)
        for i in range(pieces):
            out[i][:32] = x[i, :32] * 2
    else:
        out = torch.cat([x[i, :32] * 2 for i in range(pieces)])
    chain = level
    for _ in range(steps):
        chain = chain * 1.0
    loss = out.square().sum() + chain.to("cuda")
    torch.autograd.grad(loss, [x, level])


print(torch.__version__, torch.cuda.get_device_name())
rounds = int(sys.argv[1])
for way in ("slices", "cat"):
    failed = collections.Counter()
    for i in range(rounds):
        try:
            once(way, 500 + 37 * (i % 100))
        except RuntimeError as error:
            failed[str(error).splitlines()[0]] += 1
    print(f"{way}: {failed.total()} of {rounds} failed", dict(failed), flush=True)
