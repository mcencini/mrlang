"""Bridge from signal models to nonlinear operators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from ._base import Nlop

__all__ = ["SignalModel"]


class SignalModel(Nlop):
    """Voxel-wise signal model as an operator on stacked parameter maps.

    Maps real parameter maps ``(len(params), *spatial)`` to the signal
    evolution ``(frames, *spatial)``.

    Parameters
    ----------
    model : mrlang.signal.Model
        Any signal model; it is called as ``model(**tissue)``.
    params : sequence of str
        Names of the unknown tissue parameters, in the order they are
        stacked along the first axis, e.g. ``("M0", "T1")``.
    spatial : sequence of int
        Spatial shape of the maps.
    fixed : mapping, optional
        Known tissue parameters passed to the model unchanged
        (numbers or maps of shape ``spatial``).
    scale : mapping, optional
        Per-parameter scale: the operator input is ``value / scale``.  Use
        it so that all unknowns are of order one (e.g. ``{"T1": 1000.0}``),
        which Gauss-Newton solvers need.
    """

    opname = "signal_model"

    def __init__(
        self,
        model,
        params: Sequence[str],
        spatial: Sequence[int],
        fixed: Mapping | None = None,
        scale: Mapping | None = None,
    ):
        self.model = model
        self.params = tuple(params)
        self.fixed = dict(fixed or {})
        scale = dict(scale or {})
        unknown = set(scale) - set(self.params)
        if unknown:
            raise ValueError(
                f"scale given for parameters that are not unknowns: {sorted(unknown)}"
            )
        self.scale = [float(scale.get(p, 1.0)) for p in self.params]
        spatial = tuple(int(s) for s in spatial)
        super().__init__((len(self.params),) + spatial, (model.nframes,) + spatial)

    def tissue(self, x: torch.Tensor) -> dict:
        """Physical parameter maps for the operator input ``x``."""
        out = dict(self.fixed)
        for i, (name, s) in enumerate(zip(self.params, self.scale, strict=False)):
            out[name] = x[i] * s
        return out

    def _apply(self, x):
        signal = self.model(**self.tissue(x))  # (*spatial, frames)
        return torch.movedim(signal, -1, 0)
