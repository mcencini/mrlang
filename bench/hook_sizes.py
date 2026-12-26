"""How far apart gradients of the same ADMM layers are, call by call; the 4th to 6th
call under a hook that holds what is saved.  Run from src/tests."""
import contextlib
import sys

sys.path.insert(0, ".")
import torch
import mrlang as mr
from mrlang import priors as P
from test_blocks import well_posed


def go(where, net_on, dtype, native):
    torch.manual_seed(0)
    A, b = well_posed(where, (8, 16, 12))
    net = torch.nn.Conv3d(2, 2, 3, padding=1)
    how = {"channels": 0, "randshift": False, "scale": None, "dtype": dtype}
    how.update({"device": net_on} if net_on else {})
    D = mr.Denoiser(net, 8, **how)
    block = mr.ADMMBlock(P.ImplicitPrior(D), cg_iters=4)
    block.native = native
    L = mr.Unrolled(block, 4)
    given = [b.requires_grad_(), *(v.requires_grad_() for v in L.parameters())]
    print(f"image {where}, network {net_on or 'default'} ({D.device}), {dtype}, native {native}")
    first = None
    for held in (0, 0, 0, 1, 1, 1, 0):
        hook = torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t)
        with hook if held else contextlib.nullcontext():
            loss = L(A.N, b).abs().square().sum()
        g = torch.autograd.grad(loss, given)
        first = first or g
        far = ((p - q).norm() / q.norm() for p, q in zip(g, first))
        print("  hook" if held else "  none", *(f"{float(v):.1e}" for v in far), flush=True)


for case in [
    ("cpu", None, None, True),
    ("cpu", None, None, False),
    ("cpu", "cpu", None, True),
    ("cuda", "cuda", None, True),
    ("cuda", "cuda", None, False),
    ("cuda", "cuda", torch.float64, True),
]:
    try:
        go(*case)
    except Exception as e:  # the other cases still tell something
        print("  failed:", type(e).__name__, str(e)[:200], flush=True)
