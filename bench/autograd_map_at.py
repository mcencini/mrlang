# ruff: noqa: B023, E402, E501, F821, UP038
"""Does PyTorch alone raise `RuntimeError: unordered_map::at` in a gradient?

Seen twice in about 20 runs of test_denoiser.py on a card (docs/design/denoisers.md).
No mrlang here: only what that test records.  python bench/autograd_map_at.py 3000
"""

import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cudnn.allow_tf32 = False


class Block(nn.Module):
    def __init__(s, c=8, k=6):
        super().__init__()
        s.head = nn.Conv3d(2, c, 3, padding=1)
        s.n1 = nn.GroupNorm(4, c)
        s.n2 = nn.GroupNorm(2, c)
        s.c1 = nn.Conv3d(c, c, 3, padding=1)
        s.film = nn.Linear(k, 2 * c)
        s.tail = nn.Conv3d(c, 2, 3, padding=1)

    def forward(s, x, sigma):
        e = s.film(sigma[:, None] * torch.arange(1, 7, device=x.device))
        a, b = e[..., None, None, None].chunk(2, 1)
        h = s.c1(F.silu(s.n1(s.head(x))))
        return s.tail(F.silu(s.n2(h) * (1 + a) + b) + h)


DEV = "cuda" if torch.cuda.is_available() else "cpu"
bad = 0
for i in range(int(sys.argv[1])):
    net = Block().to(DEV)
    x = torch.randn(2, 12, 10, 8, dtype=torch.complex64, device=DEV, requires_grad=True)
    sigma = torch.tensor(0.3, requires_grad=True)
    level = sigma.reshape(-1).expand(2)
    out = torch.zeros_like(x)
    for z in range(0, 12, 6):
        for y in range(0, 10, 5):
            for n in range(2):
                p = torch.zeros(1, 6, 5, 8, dtype=torch.complex64, device=DEV)
                p[0] = x[n, z : z + 6, y : y + 5]
                q = net(
                    torch.stack([p.real, p.imag], 1),
                    level[torch.as_tensor([n])].to(DEV),
                )
                out[n, z : z + 6, y : y + 5] = torch.complex(q[:, 0], q[:, 1])[0]
    loss = (out - 1).abs().square().sum()
    try:
        torch.autograd.grad(loss, [x, sigma, *net.parameters()])
    except RuntimeError as e:
        bad += 1
        print(i, e, flush=True)
print("failures:", bad, "of", i + 1, torch.__version__)
