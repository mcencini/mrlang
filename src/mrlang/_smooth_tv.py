"""A masked smooth TV energy for SmoothPrior, using generated CPU stencils."""

from __future__ import annotations

import torch

from ._differences import _AllValid, _spacing
from ._face_flux import _faces
from ._vector_differences import GridDifferences


class SmoothTV(torch.nn.Module):
    """Sum sqrt(sigma² + sum_k w_k |D_k x|²) - sigma over active sites.

    Grid axes are in array order. A forward face needs two active endpoints.
    Real and imaginary channels share one norm. Use nn.Parameter for learned
    face weights or voxel spacing and pass positive sigma to SmoothPrior.
    """

    def __init__(self, weights, *, spacing, boundary, active=None):
        super().__init__()
        self.boundary = tuple(boundary)
        self.register_buffer("active", active)
        for name, value in (("weights", weights), ("spacing", spacing)):
            if isinstance(value, torch.nn.Parameter):
                self.register_parameter(name, value)
            else:
                value = torch.as_tensor(
                    value,
                    dtype=(
                        self.weights.dtype
                        if name == "spacing" and not isinstance(value, torch.Tensor)
                        else None
                    ),
                )
                if value.requires_grad:
                    raise TypeError("use nn.Parameter for trainable grid data")
                self.register_buffer(name, value)

    def _parts(self, x, sigma):
        rank = len(self.boundary)
        if not rank or x.ndim != rank + 2 or not x.numel() or x.shape[1] not in (1, 2):
            raise ValueError("expected nonempty (images, 1 or 2, *grid) planes")
        if x.dtype not in (torch.float32, torch.float64):
            raise TypeError("need real float32 or float64 planes")
        h = _spacing(self.spacing, rank, x.dtype)
        if not isinstance(sigma, torch.Tensor):
            sigma = x.new_tensor(sigma)
        if sigma.ndim or sigma.dtype != x.dtype or sigma.device != x.device:
            raise TypeError("need a scalar smoothing level matching the image")
        s2 = sigma.square()
        if not bool(
            _AllValid.apply(
                (sigma > 0) & torch.isfinite(s2) & (s2 >= torch.finfo(x.dtype).tiny)
            )
        ):
            raise ValueError("need positive smoothing with normal-range square")
        spatial, active, enabled, w = _faces(
            x[0, 0], self.weights, range(rank), h, self.boundary, self.active
        )
        if not bool(_AllValid.apply(torch.isfinite(w) & (w >= 0))):
            raise ValueError("need finite nonnegative weights on active faces")
        grid = GridDifferences(
            range(2, x.ndim),
            spacing=torch.cat((h.new_ones(2), h)),
            boundary=("clamp", "clamp", *spatial.boundary),
            scheme="forward",
        )
        g = grid.gradient(torch.where(active, x, 0))
        g = torch.where(enabled[:, None, None], g, 0)
        w = w[:, None, None]
        q = (w * g.square()).sum((0, 2))
        return grid, g, w, q, (q + s2).sqrt(), sigma

    def energy(self, x, sigma):
        _, _, _, q, norm, level = self._parts(x, sigma)
        # Rationalize the difference to retain weak edges at high smoothing.
        return (q / (norm + level)).flatten(1).sum(1)

    def gradient(self, x, sigma):
        grid, g, w, _, norm, _ = self._parts(x, sigma)
        return grid.gradient(w * g / norm[None, :, None], adjoint=True)
