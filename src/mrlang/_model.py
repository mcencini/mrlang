"""Nonlinear signal models (BlochSim and others) in front of compiled encoding.

A signal model maps real parameter maps ``(*spatial, channels)`` to a complex
contrast series per voxel.  What mrlang relies on, and what BlochSim's
``ModelOperator`` provides, is:

* it is voxel-diagonal, so it composes with any per-voxel schedule;
* its output axis is the frame axis, which is put first here, where encoding
  operators expect coils and frames;
* its Jacobian is available as products ``J d`` and ``Re(J^H v)`` without
  being formed.

The model runs through its own kernels (BlochSim's CPU and CUDA ones); the
encoding around it runs through mrlang's compiled kernels, and the normal
operator of the encoding is one fused kernel reused by every Gauss-Newton
step.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from ._linop import LinearOperator
from ._solvers import cg
from ._torchop import TorchOp


class SignalModel:
    """A voxelwise signal model: ``x (*spatial, channels) -> (contrasts, *spatial)``.

    ``model`` is a BlochSim ``ModelOperator``, or any callable with the same
    layout (parameters last on the way in, contrasts last on the way out).
    Its ``A_jvp(x, d)`` and ``A_vjp(x, v)`` are used when present; otherwise
    the Jacobian products come from PyTorch's automatic differentiation.
    """

    def __init__(self, model: Callable[[torch.Tensor], torch.Tensor]) -> None:
        self.model = model

    def _frames_first(self, y: torch.Tensor) -> torch.Tensor:
        return torch.movedim(y, -1, 0).to(torch.complex64).contiguous()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self._frames_first(self.model(x))

    def linearize(self, x: torch.Tensor) -> LinearOperator:
        """The Jacobian at ``x`` as an operator from real parameter updates
        ``(*spatial, channels)`` to ``(contrasts, *spatial)``; its adjoint is
        ``Re(J^H v)``, the adjoint for real parameters."""
        model = self.model
        x = x.detach()
        with torch.no_grad():
            oshape = tuple(self(x).shape)

        if hasattr(model, "A_jvp") and hasattr(model, "A_vjp"):

            def forward(d):
                return self._frames_first(model.A_jvp(x, d.real.to(x.dtype)))

            def adjoint(v):
                return model.A_vjp(x, torch.movedim(v, 0, -1)).real.to(x.dtype)

        else:

            def forward(d):
                return self._frames_first(
                    torch.func.jvp(model, (x,), (d.real.to(x.dtype),))[1]
                )

            def adjoint(v):
                with torch.enable_grad():
                    p = x.clone().requires_grad_(True)
                    out = model(p)
                    w = torch.movedim(v, 0, -1).to(out.dtype)
                    # d/dp of Re<w, out> is Re(J^H w).
                    (grad,) = torch.autograd.grad((w.conj() * out).real.sum(), p)
                return grad

        return TorchOp(
            forward, tuple(x.shape), oshape, adjoint=adjoint, name="Jacobian"
        )


def gauss_newton(
    model: SignalModel,
    E: LinearOperator,
    y: torch.Tensor,
    x0: torch.Tensor,
    *,
    iters: int = 10,
    cg_iters: int = 10,
    lam: float = 0.0,
    callback: Callable | None = None,
) -> torch.Tensor:
    """Fit parameter maps through an encoding: ``min_x ||E M(x) - y||^2 +
    lam ||x - x0||^2`` by regularised Gauss-Newton.

    Each step solves ``(J^H E^H E J + lam) d = J^H E^H (y - E M(x)) - lam (x - x0)``
    by conjugate gradients.  ``E.N`` is the encoding's compiled normal
    operator (for a NUFFT, the gridding-free Toeplitz kernel) and is the same
    kernel in every step; only the Jacobian is rebound.
    """
    x = x0.clone()
    EN, EH = E.N, E.H
    b = EH(y)  # E^H y, once
    for i in range(iters):
        signal = model(x)
        J = model.linearize(x)
        rhs = J.H(b - EN(signal))
        if lam:
            rhs.sub_(x - x0, alpha=lam)

        def normal(d: torch.Tensor, J: LinearOperator = J) -> torch.Tensor:
            return J.H(EN(J(d)))

        d = cg(normal, rhs, lam=lam, iters=cg_iters)
        x = x + d.to(x.dtype)
        if callback is not None:
            callback(i, x)
    return x


def varpro(
    model: SignalModel,
    images: torch.Tensor,
    x0: torch.Tensor,
    *,
    iters: int = 10,
    cg_iters: int = 10,
    lam: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit parameter maps to an image series with the complex amplitude
    solved in closed form (variable projection).

    ``images`` is ``(contrasts, *spatial)`` and ``model`` predicts the series
    for unit amplitude (for BlochSim, a ``ModelOperator`` with
    ``amplitude=False``).  A signal model is linear in its amplitude, so for
    any parameters the best amplitude per voxel is ``a = <s, y> / <s, s>``;
    only the remaining parameters are iterated on, by Gauss-Newton on the
    projected residual (Kaufman's approximation of its Jacobian).  Proton
    density and receive phase never enter the iteration and need no starting
    value.  Returns the parameters and the amplitude map.
    """
    y = images.to(torch.complex64)
    x = x0.clone()
    tiny = torch.finfo(torch.float32).tiny

    def amplitude(s: torch.Tensor) -> torch.Tensor:
        return (s.conj() * y).sum(0) / (s.abs() ** 2).sum(0).clamp_(min=tiny)

    for _ in range(iters):
        s = model(x)  # (contrasts, *spatial)
        norm = (s.abs() ** 2).sum(0).clamp_(min=tiny)
        a = (s.conj() * y).sum(0) / norm
        J = model.linearize(x)

        def project(v: torch.Tensor, s=s, norm=norm) -> torch.Tensor:
            return v - s * ((s.conj() * v).sum(0) / norm)

        # Each voxel's step does not depend on the size of its amplitude, so
        # the system is written for a unit-modulus amplitude: voxels with
        # weak signal then converge as fast as the others.
        size = a.abs().clamp_(min=tiny)
        unit = a / size

        def jac(d: torch.Tensor, J=J, unit=unit, project=project) -> torch.Tensor:
            return project(unit * J(d))

        def jac_h(v: torch.Tensor, J=J, unit=unit, project=project) -> torch.Tensor:
            return J.H(unit.conj() * project(v))

        rhs = jac_h((y - a * s) / size)
        if lam:
            rhs.sub_(x - x0, alpha=lam)
        d = cg(lambda v: jac_h(jac(v)), rhs, lam=lam, iters=cg_iters)
        x = x + d.to(x.dtype)
    return x, amplitude(model(x))
