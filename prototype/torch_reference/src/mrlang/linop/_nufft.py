# ruff: noqa: B023, E501, F821, UP038
"""Non-uniform FFT.

The reference kernel is written with ordinary PyTorch tensor operations
only (pad, FFT, index_select, index_add), so it runs on any device PyTorch
supports.  Faster device-specific kernels can be registered under the
``"nufft"`` kernel name in :mod:`mrlang.runtime` and selected with
``backend=``.

Method: oversampled gridding with the "exponential of semicircle" kernel
of Barnett, Magland and af Klinteberg (FINUFFT, SIAM J. Sci. Comput. 2019).
The kernel needs only ``exp`` and ``sqrt``.  The deapodisation weights are
obtained by numerical quadrature of the kernel in float64 at plan time.
"""

from __future__ import annotations

import math

import torch

from ._base import Linop, _as_shape
from ._indexing import gather_last, scatter_add_last

__all__ = ["NUFFT"]


def _es_beta(width: int, oversamp: float) -> float:
    return 0.97 * math.pi * width * (1.0 - 1.0 / (2.0 * oversamp))


def _es_kernel(t: torch.Tensor, width: int, beta: float) -> torch.Tensor:
    """Kernel evaluated at distances ``t`` (grid units); zero for |t| >= width/2."""
    z = 1.0 - (2.0 * t / width) ** 2
    inside = z > 0
    z = torch.where(inside, z, torch.zeros_like(z))
    return torch.where(
        inside, torch.exp(beta * (torch.sqrt(z) - 1.0)), torch.zeros_like(z)
    )


def _deapodization(n: int, grid: int, width: int, beta: float) -> torch.Tensor:
    """``1 / phi_hat`` on the ``n`` centred image positions (float64, CPU)."""
    nodes = 64 * width
    t = (torch.arange(nodes, dtype=torch.float64) + 0.5) / nodes * width - width / 2
    phi = _es_kernel(t, width, beta)
    m = torch.arange(n, dtype=torch.float64) - n // 2
    phase = 2.0 * math.pi * t[None, :] * m[:, None] / grid
    phi_hat = (phi[None, :] * torch.cos(phase)).sum(-1) * (width / nodes)
    return 1.0 / phi_hat


class NUFFT(Linop):
    """Non-uniform FFT from an image to arbitrary k-space positions.

    Parameters
    ----------
    coords : torch.Tensor
        Real tensor of shape ``(*kshape, ndim)``: sample positions in cycles
        per field of view, so axis ``i`` spans ``[-shape[i] / 2, shape[i] / 2)``.
        ``coords[..., i]`` belongs to image axis ``i`` of ``shape``.
    shape : sequence of int
        Image shape (1, 2 or 3 axes).
    oversamp : float
        Grid oversampling factor.
    width : int
        Kernel width in grid points.  Accuracy is roughly ``10**(1 - width)``
        at ``oversamp=2``.
    backend : str
        ``"torch"`` for the portable reference kernel, or the name of a
        kernel registered with :func:`mrlang.runtime.register_kernel`.
        ``"auto"`` picks the best registered kernel for the device of
        ``coords``.

    Notes
    -----
    The forward transform is

    ``y[m] = prod(shape)**-0.5 * sum_n x[n] * exp(-2j*pi * k[m] . (n - shape//2) / shape)``

    and the adjoint is its exact conjugate transpose, including the
    gridding approximation.
    """

    opname = "nufft"

    def __new__(cls, coords, shape, oversamp=2.0, width=6, backend="auto", **kwargs):
        if cls is NUFFT and backend != "torch":
            from mrlang import runtime

            coords = torch.as_tensor(coords)
            factory = runtime.select_kernel("nufft", coords.device, backend)
            if factory is not None:
                return factory(coords, shape, oversamp=oversamp, width=width, **kwargs)
        return super().__new__(cls)

    def __init__(
        self,
        coords: torch.Tensor,
        shape,
        oversamp: float = 2.0,
        width: int = 6,
        backend: str = "auto",
        max_chunk: int = 1 << 22,
    ):
        coords = torch.as_tensor(coords)
        if coords.is_complex() or not coords.is_floating_point():
            raise TypeError("coords must be a real floating point tensor")
        shape = _as_shape(shape)
        ndim = len(shape)
        if ndim not in (1, 2, 3):
            raise ValueError("NUFFT supports 1, 2 or 3 image axes")
        if coords.shape[-1] != ndim:
            raise ValueError(
                f"coords has {coords.shape[-1]} components, expected {ndim} "
                f"for image shape {shape}"
            )
        kshape = tuple(coords.shape[:-1])
        super().__init__(shape, kshape)

        self.oversamp = float(oversamp)
        self.width = int(width)
        self.max_chunk = int(max_chunk)
        self.backend = "torch"
        self.grid = tuple(2 * math.ceil(self.oversamp * n / 2) for n in shape)
        for g in self.grid:
            if g < 2 * self.width:
                raise ValueError("image axis too small for this kernel width")
        beta = _es_beta(self.width, self.oversamp)

        device, rdtype = coords.device, coords.dtype
        pts = coords.reshape(-1, ndim)
        self.nsamples = pts.shape[0]

        # Per-axis interpolation tables, (M, width) each.
        offsets = torch.arange(self.width, device=device)
        index, weight, apod = [], [], []
        for d, (n, g) in enumerate(zip(shape, self.grid, strict=False)):
            u = pts[:, d] * (g / n) + g // 2
            j0 = torch.ceil(u - self.width / 2).to(torch.long)
            j = j0[:, None] + offsets[None, :]
            weight.append(_es_kernel(u[:, None] - j.to(rdtype), self.width, beta))
            index.append(torch.remainder(j, g))
            apod.append(
                _deapodization(n, g, self.width, beta).to(device=device, dtype=rdtype)
            )
        self.index = index
        self.weight = weight
        self.apod = apod
        self._scale = 1.0 / math.sqrt(math.prod(shape))

    def _attrs(self):
        return {
            "samples": self.nsamples,
            "grid": self.grid,
            "width": self.width,
            "backend": self.backend,
        }

    # ------------------------------------------------------------------
    def _tables(self, start: int, stop: int):
        """Flat grid indices and weights for samples ``start:stop``."""
        ndim = len(self.grid)
        flat = self.index[0][start:stop]
        wts = self.weight[0][start:stop]
        for d in range(1, ndim):
            flat = flat[..., None] * self.grid[d] + self.index[d][start:stop].reshape(
                (stop - start,) + (1,) * d + (self.width,)
            )
            wts = wts[..., None] * self.weight[d][start:stop].reshape(
                (stop - start,) + (1,) * d + (self.width,)
            )
        return flat.reshape(-1), wts.reshape(stop - start, -1)

    def _chunks(self, nbatch: int):
        per_sample = self.width ** len(self.grid) * max(nbatch, 1)
        step = max(1, self.max_chunk // per_sample)
        for start in range(0, self.nsamples, step):
            yield start, min(start + step, self.nsamples)

    def _pad(self, x):
        pad = []
        for n, g in zip(reversed(self.ishape), reversed(self.grid), strict=False):
            lo = g // 2 - n // 2
            pad += [lo, g - n - lo]
        return torch.nn.functional.pad(x, pad)

    def _crop(self, x):
        idx = [Ellipsis]
        for n, g in zip(self.ishape, self.grid, strict=False):
            lo = g // 2 - n // 2
            idx.append(slice(lo, lo + n))
        return x[tuple(idx)]

    def _apodize(self, x):
        ndim = len(self.ishape)
        for d, a in enumerate(self.apod):
            x = x * a.reshape((-1,) + (1,) * (ndim - 1 - d))
        return x

    # ------------------------------------------------------------------
    def _apply(self, x):
        ndim = len(self.ishape)
        axes = tuple(range(-ndim, 0))
        batch = x.shape[: x.ndim - ndim]
        if not x.is_complex():
            x = torch.complex(x, torch.zeros_like(x))
        x = self._pad(self._apodize(x) * self._scale)
        x = torch.fft.fftshift(
            torch.fft.fftn(torch.fft.ifftshift(x, dim=axes), dim=axes), dim=axes
        )
        flat_grid = x.reshape(-1, math.prod(self.grid))
        out = []
        for start, stop in self._chunks(flat_grid.shape[0]):
            flat, wts = self._tables(start, stop)
            vals = gather_last(flat_grid, flat).reshape(
                flat_grid.shape[0], stop - start, -1
            )
            out.append((vals * wts).sum(-1))
        return torch.cat(out, dim=-1).reshape(batch + self.oshape)

    def _adjoint(self, y):
        ndim = len(self.ishape)
        axes = tuple(range(-ndim, 0))
        batch = y.shape[: y.ndim - len(self.oshape)]
        if not y.is_complex():
            y = torch.complex(y, torch.zeros_like(y))
        y = y.reshape(-1, self.nsamples)
        flat_grid = torch.zeros(
            (y.shape[0], math.prod(self.grid)), dtype=y.dtype, device=y.device
        )
        for start, stop in self._chunks(y.shape[0]):
            flat, wts = self._tables(start, stop)
            vals = (y[:, start:stop, None] * wts).reshape(y.shape[0], -1)
            flat_grid = scatter_add_last(flat_grid, flat, vals)
        x = flat_grid.reshape((-1,) + self.grid)
        x = torch.fft.fftshift(
            torch.fft.ifftn(torch.fft.ifftshift(x, dim=axes), dim=axes, norm="forward"),
            dim=axes,
        )
        x = self._apodize(self._crop(x)) * self._scale
        return x.reshape(batch + self.ishape)
