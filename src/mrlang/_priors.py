"""Sparsifying transforms and proximal operators for priors.

The wavelet transform is compiled (one kernel for all levels and axes); the
locally-low-rank threshold is PyTorch code.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ._linop import Dwt, _Compose
from ._torchop import TorchOp

# Orthogonal scaling filters (Daubechies), low-pass analysis coefficients.
_FILTERS = {
    "haar": [0.7071067811865476, 0.7071067811865476],
    "db2": [
        0.48296291314469025,
        0.836516303737469,
        0.22414386804185735,
        -0.12940952255092145,
    ],
    "db4": [
        0.23037781330885523,
        0.7148465705525415,
        0.6308807679295904,
        -0.02798376941698385,
        -0.18703481171888114,
        0.030841381835986965,
        0.032883011666982945,
        -0.010597401784997278,
    ],
}


def _bank(name: str, like: torch.Tensor) -> torch.Tensor:
    h = torch.tensor(_FILTERS[name], dtype=like.dtype, device=like.device)
    g = h.flip(0).clone()
    g[1::2] *= -1  # g[j] = (-1)^j h[L-1-j]
    return torch.stack([h, g])[:, None]  # (2, 1, L)


def _analysis(x: torch.Tensor, axis: int, bank: torch.Tensor) -> torch.Tensor:
    """One periodic, orthogonal analysis step along ``axis`` of a real
    tensor: the first half of the result is low-pass, the second high-pass."""
    x = torch.movedim(x, axis, -1)
    shape = x.shape
    n, L = shape[-1], bank.shape[-1]
    flat = x.reshape(-1, 1, n)
    if L > 2:
        flat = torch.cat([flat, flat[..., : L - 2]], -1)
    out = torch.nn.functional.conv1d(flat, bank, stride=2)  # (B, 2, n/2)
    return torch.movedim(out.reshape(*shape[:-1], n), -1, axis)


def _synthesis(c: torch.Tensor, axis: int, bank: torch.Tensor) -> torch.Tensor:
    """The transpose (and inverse) of ``_analysis``."""
    c = torch.movedim(c, axis, -1)
    shape = c.shape
    n, L = shape[-1], bank.shape[-1]
    out = torch.nn.functional.conv_transpose1d(
        c.reshape(-1, 2, n // 2), bank, stride=2
    )  # (B, 1, n + L - 2)
    if L > 2:
        out = out[..., :n] + torch.nn.functional.pad(
            out[..., n:], (0, 2 * n - out.shape[-1])
        )
    return torch.movedim(out.reshape(shape), -1, axis)


class TorchWavelet(TorchOp):
    """The same transform as ``Wavelet`` written with PyTorch convolutions;
    kept as the reference the compiled one is tested against."""

    _label = "PyTorch wavelet, not fused"

    def __init__(
        self,
        shape: Sequence[int],
        axes: Sequence[int] | None = None,
        levels: int = 3,
        wavelet: str = "db4",
    ) -> None:
        shape = tuple(shape)
        rank = len(shape)
        self.axes = tuple(
            sorted(a % rank for a in (range(rank) if axes is None else axes))
        )
        if wavelet not in _FILTERS:
            raise ValueError(
                f"wavelet {wavelet!r}: expected one of {', '.join(_FILTERS)}"
            )
        for a in self.axes:
            if shape[a] % (2**levels):
                raise ValueError(
                    f"size {shape[a]} along axis {a} is not divisible by 2**{levels}"
                )
        self.levels, self.wavelet = levels, wavelet
        super().__init__(
            self._forward_impl, shape, shape, adjoint=self._adjoint_impl, name="Wavelet"
        )

    def _blocks(self):
        for level in range(self.levels):
            yield tuple(
                slice(0, self.ishape[d] >> level) if d in self.axes else slice(None)
                for d in range(len(self.ishape))
            )

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.view_as_real(
            x.to(torch.complex64)
        ).clone()  # trailing (re, im) rides along
        bank = _bank(self.wavelet, out)
        for block in self._blocks():
            part = out[block]
            for a in self.axes:
                part = _analysis(part, a, bank)
            out[block] = part
        return torch.view_as_complex(out)

    def _adjoint_impl(self, c: torch.Tensor) -> torch.Tensor:
        out = torch.view_as_real(c.to(torch.complex64)).clone()
        bank = _bank(self.wavelet, out)
        for block in reversed(list(self._blocks())):
            part = out[block]
            for a in reversed(self.axes):
                part = _synthesis(part, a, bank)
            out[block] = part
        return torch.view_as_complex(out)


class Wavelet(_Compose):
    """Orthogonal periodic wavelet transform over ``axes``; the coefficients
    have the shape of the input, coarsest scale first along each axis.

    Compiled: all levels and axes are one kernel, and the filters are data,
    so every wavelet of every length shares it.  Its adjoint is its inverse,
    so with a sparsity prior on the coefficients ``fista`` and ``admm`` apply
    directly.  Every transformed size must be divisible by ``2 ** levels``.
    """

    def __init__(
        self,
        shape: Sequence[int],
        axes: Sequence[int] | None = None,
        levels: int = 3,
        wavelet: str = "db4",
    ) -> None:
        shape = tuple(shape)
        rank = len(shape)
        self.axes = tuple(
            sorted(a % rank for a in (range(rank) if axes is None else axes))
        )
        if wavelet not in _FILTERS:
            raise ValueError(
                f"wavelet {wavelet!r}: expected one of {', '.join(_FILTERS)}"
            )
        for a in self.axes:
            if shape[a] % (2**levels):
                raise ValueError(
                    f"size {shape[a]} along axis {a} is not divisible by 2**{levels}"
                )
        self.levels, self.wavelet = levels, wavelet
        bank = _bank(wavelet, torch.zeros(1))[:, 0].contiguous()
        steps, shared = [], {}
        for level in range(levels):
            extents = tuple(
                n >> level if d in self.axes else n for d, n in enumerate(shape)
            )
            steps += [Dwt(shape, a, extents, bank, shared) for a in self.axes]
        super().__init__(list(reversed(steps)))  # the last factor acts first


def low_rank_threshold(x: torch.Tensor, t: float, block: int = 8) -> torch.Tensor:
    """The proximal operator of the locally-low-rank prior for an image
    series ``(frames, y, x)``: each ``block`` by ``block`` patch, as a matrix
    of frames by pixels, has its singular values shrunk by ``t``.  Sizes must
    be divisible by ``block``.  Returns a new tensor."""
    f, ny, nx = x.shape
    if ny % block or nx % block:
        raise ValueError(
            f"image size {(ny, nx)} is not divisible by the block size {block}"
        )
    patches = x.reshape(f, ny // block, block, nx // block, block).permute(
        1, 3, 0, 2, 4
    )
    mats = patches.reshape(ny // block, nx // block, f, block * block)
    u, s, vh = torch.linalg.svd(mats, full_matrices=False)
    s = (s - t).clamp_(min=0)
    mats = (u * s[..., None, :].to(u.dtype)) @ vh
    out = mats.reshape(ny // block, nx // block, f, block, block).permute(2, 0, 3, 1, 4)
    return out.reshape(f, ny, nx).contiguous()
