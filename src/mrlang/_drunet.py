"""DRUNet: Zhang et al.'s plug-and-play denoiser, for 2-D or 3-D complex images.

The network of https://github.com/cszn/DPIR as deepinverse has it in 3-D
(``deepinv/models/drunet.py``), with the parameter names of both, so weights
trained with either load here.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

__all__ = ["DRUNet"]


class _Block(nn.Module):
    """``x + conv(relu(conv(x)))``."""

    def __init__(self, conv, width: int) -> None:
        super().__init__()
        self.res = nn.Sequential(
            conv(width, width, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            conv(width, width, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return self.res(x).add_(x)  # no derivative needs the convolution's result


class DRUNet(nn.Module):
    """A UNet of residual blocks without norms or biases, told the noise level as
    one more channel.

    Without biases it scales with its input: ``net(a x, a sigma) = a net(x, sigma)``,
    so any ``scale`` of ``mr.Denoiser`` gives the same result where ``sigma`` is
    relative to it.

    ``DRUNet(2)`` with the other defaults fits the weights of
    https://huggingface.co/deepinv/drunet_3d_denoise_complex (386 MB)::

        net = mr.nets.DRUNet(2)
        net.load_state_dict(torch.load("drunet_3d_denoise_complex.pth"))
        D = mr.Denoiser(net, patch=64)

    They are not part of mrlang: their page states no licence.

    Parameters
    ----------
    channels
        Of the image: 2 for the real and imaginary part.
    widths
        Channels of the four levels, or of any other number of them.
    blocks
        Residual blocks per level, on the way down and again on the way up.
    spatial : 2 or 3
    """

    def __init__(
        self,
        channels: int = 2,
        widths: Sequence[int] = (64, 128, 256, 512),
        blocks: int = 4,
        *,
        spatial: int = 3,
    ) -> None:
        super().__init__()
        if spatial not in (2, 3):
            raise ValueError(f"spatial is 2 or 3, not {spatial}")
        if len(widths) < 2:
            raise ValueError("a DRUNet has at least two levels")
        conv = nn.Conv2d if spatial == 2 else nn.Conv3d
        join = nn.ConvTranspose2d if spatial == 2 else nn.ConvTranspose3d
        self.levels = len(widths) - 1

        def several(width):
            return [_Block(conv, width) for _ in range(blocks)]

        self.m_head = conv(channels + 1, widths[0], 3, padding=1, bias=False)
        for i in range(self.levels):
            fine, coarse = widths[i], widths[i + 1]
            down = conv(fine, coarse, 2, stride=2, bias=False)
            up = join(coarse, fine, 2, stride=2, bias=False)
            self.add_module(f"m_down{i + 1}", nn.Sequential(*several(fine), down))
            self.add_module(f"m_up{i + 1}", nn.Sequential(up, *several(fine)))
        self.m_body = nn.Sequential(*several(widths[-1]))
        self.m_tail = conv(widths[0], channels, 3, padding=1, bias=False)
        for m in self.modules():
            if isinstance(m, conv | join):
                nn.init.orthogonal_(m.weight, gain=0.2)

    def forward(self, x: torch.Tensor, sigma) -> torch.Tensor:
        """``x``: real, ``(n, channels, *spatial)``.  ``sigma``: one noise level, one
        per item, or a map ``(n, 1, *spatial)``."""
        n, _, *extent = x.shape
        sigma = torch.as_tensor(sigma, dtype=x.dtype, device=x.device)
        if sigma.dim() < x.dim():
            sigma = sigma.reshape(-1, 1, *[1] * len(extent))
        h = torch.cat([x, sigma.expand(n, 1, *extent)], 1)
        multiple = 2**self.levels
        missing = [-e % multiple for e in extent]
        if any(missing):
            h = F.pad(h, [p for m in reversed(missing) for p in (0, m)], "replicate")
        h = self.m_head(h)
        skips = [h]
        for i in range(self.levels):
            h = self.get_submodule(f"m_down{i + 1}")(h)
            skips.append(h)
        h = self.m_body(h)
        for i in reversed(range(self.levels)):
            h = self.get_submodule(f"m_up{i + 1}")(h + skips.pop())
        h = self.m_tail(h + skips.pop())
        return h[(..., *(slice(e) for e in extent))] if any(missing) else h
