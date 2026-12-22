"""Voxelwise signal models written elsewhere, and fitting.

``SignalModel`` takes a model from BlochSim or written in PyTorch and makes it
a ``NonlinearOperator`` like the compiled ones (``mr.FSE``, ``mr.MRF``).  What
mrlang relies on is that a model is voxel-diagonal: its derivative is one
small matrix per voxel.  Those matrices are computed once per linearization
and applied by a compiled kernel, so that iterations on the linearized problem
do not run the model again and the whole Gauss-Newton operator, encoding
included, fuses.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from ._linop import LinearOperator, Mix, RealPart
from ._nlop import NonlinearOperator, _Chain, _Linear, derivative
from ._sequences import SequenceModel, jacobian_room
from ._solvers import _dot, cg
from ._torchop import TorchOp


class SignalModel(NonlinearOperator):
    """A voxelwise signal model: ``x (*spatial, channels) -> (contrasts, *spatial)``.

    ``model`` is a BlochSim ``ModelOperator``, or any callable with the same
    layout (real parameters last on the way in, contrasts last on the way
    out) in which each voxel's output depends on that voxel's parameters only.
    The operator takes any ``spatial`` shape.

    Derivatives use the model's ``jacobian(x)`` or ``A_jvp(x, d)`` and
    ``A_vjp(x, v)`` when it has them, and PyTorch's automatic differentiation
    otherwise.
    """

    ishape = oshape = None  # any spatial shape

    def __init__(self, model: Callable[[torch.Tensor], torch.Tensor]) -> None:
        self.model = model
        self._contrasts: int | None = None

    def _check(self, x: torch.Tensor) -> None:
        pass

    def _frames_first(self, y: torch.Tensor) -> torch.Tensor:
        return torch.movedim(y, -1, 0).to(torch.complex64).contiguous()

    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        return self._frames_first(self.model(x))

    def _dense(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The images, and the matrices ``(contrasts, channels, *spatial)``."""
        y = self._evaluate(x)
        if hasattr(self.model, "jacobian"):
            J = self.model.jacobian(x)  # (*spatial, channels, contrasts)
            return y, torch.movedim(J, (-1, -2), (0, 1)).to(torch.complex64)
        columns = []
        for k in range(x.shape[-1]):
            # Every voxel at once along one parameter: voxels do not mix.
            d = torch.zeros_like(x)
            d[..., k] = 1.0
            if hasattr(self.model, "A_jvp"):
                columns.append(self._frames_first(self.model.A_jvp(x, d)))
            else:
                columns.append(
                    self._frames_first(torch.func.jvp(self.model, (x,), (d,))[1])
                )
        return y, torch.stack(columns, 1)

    def _evaluate_and_linearize(self, x: torch.Tensor):
        x = x.detach()
        with torch.no_grad():
            spatial, channels = tuple(x.shape[:-1]), x.shape[-1]
            if self._contrasts is None:
                self._contrasts = self._evaluate(x).shape[0]
            if 8 * self._contrasts * x.numel() > jacobian_room(x.device):
                y = self._evaluate(x)
                return y, self._per_application(x, tuple(y.shape))
            y, J = self._dense(x)
        first = (channels, *spatial)
        # The compiled kernels want the channels first.
        turn = TorchOp(
            lambda d: torch.movedim(d, -1, 0).to(torch.complex64).contiguous(),
            tuple(x.shape),
            first,
            adjoint=lambda v: torch.movedim(v, 0, -1).real.contiguous(),
            name="Channels first",
        )
        return y, Mix(J.contiguous(), first, axis=0) @ RealPart(first, channels) @ turn

    def linearize(self, x: torch.Tensor) -> LinearOperator:
        """The derivative at ``x``, from real parameter updates ``(*spatial,
        channels)`` to ``(contrasts, *spatial)``; its adjoint is ``Re(J^H v)``."""
        return self._evaluate_and_linearize(x)[1]

    def _per_application(self, x: torch.Tensor, oshape: tuple) -> LinearOperator:
        model, jvp, vjp = self.model, None, None
        if hasattr(model, "A_jvp") and hasattr(model, "A_vjp"):

            def jvp(x, d):
                return self._frames_first(model.A_jvp(x, d))

            def vjp(x, v):
                return model.A_vjp(x, torch.movedim(v, 0, -1)).real.to(x.dtype)

        return derivative(
            self._evaluate, x, tuple(x.shape), oshape, jvp, vjp, repr(self)
        )

    def _describe(self, device: str) -> list[str]:
        return [f"{self!r}  [the model's own code, not compiled by mrlang]"]

    def __repr__(self) -> str:
        name = getattr(self.model, "__name__", type(self.model).__name__)
        return f"SignalModel({name})"


def gauss_newton(
    F: NonlinearOperator,
    *data: torch.Tensor,
    iters: int = 10,
    cg_iters: int = 10,
    lam: float = 0.0,
    damping: float = 1e-2,
    callback: Callable | None = None,
) -> torch.Tensor:
    """``gauss_newton(F, y, x0)``: solve ``min_x ||F(x) - y||^2 + lam ||x - x0||^2``
    by regularised Gauss-Newton.

    ``F`` is any nonlinear operator, typically ``E @ M`` with an encoding
    ``E`` and a signal model ``M``.  Then each step solves ``(J^H E^H E J +
    lam) d = J^H E^H (y - E M(x)) - lam (x - x0)`` by conjugate gradients, in
    the image domain: ``E^H y`` is computed once and ``E.N`` (for a NUFFT, the
    gridding-free kernel) is reused by every step.  With a compiled model the
    operator on the left is one fused kernel.

    Steps are damped (Levenberg-Marquardt): a step that would raise the misfit
    is not taken, and the next one is shorter.  ``damping`` is the first
    damping relative to the size of the operator; 0 takes every step in full.

    ``gauss_newton(M, E, y, x0)`` is the same as ``gauss_newton(E @ M, y, x0)``.
    """
    if len(data) == 3:
        E, y, x0 = data
        F = E @ F
    else:
        y, x0 = data
    E, inner = None, F
    if isinstance(F, _Chain) and isinstance(F.stages[-1], _Linear):
        E = F.stages[-1].op
        rest = F.stages[:-1]
        inner = rest[0] if len(rest) == 1 else _Chain(rest)
    b = E.H(y) if E is not None else y
    energy = float(_dot(y, y))

    def at(x):
        """Cost, right-hand side and derivative.  The misfit needs no other
        application: ||E s - y||^2 = <s, E^H E s - 2 E^H y> + ||y||^2."""
        s, J = inner._evaluate_and_linearize(x)
        Ns = E.N(s) if E is not None else s
        cost = float(_dot(s, Ns) - 2 * _dot(s, b)) + energy
        rhs = J.H(b - Ns)
        if lam:
            away = x - x0
            rhs.sub_(away, alpha=lam)
            cost += lam * float(_dot(away, away))
        return cost, rhs, J

    x = x0.clone()
    cost, rhs, J = at(x)
    mu = None
    for i in range(iters):
        normal = J.N if E is None else J.H @ E.N @ J
        if mu is None:  # relative to the size of the operator
            size = float(_dot(rhs, normal(rhs)) / _dot(rhs, rhs).clamp_(min=1e-38))
            mu = damping * size
        d = cg(normal, rhs, lam=lam + mu, iters=cg_iters)
        new = x + d.to(x.dtype)
        tried = at(new)
        # The misfit is a difference of large numbers: allow for rounding.
        if damping == 0 or tried[0] <= cost + 1e-6 * energy:
            x, (cost, rhs, J) = new, tried
            mu *= 0.2
        else:
            mu *= 10.0
        if callback is not None:
            callback(i, x)
    return x


def varpro(
    model: NonlinearOperator,
    images: torch.Tensor,
    x0: torch.Tensor,
    *,
    iters: int = 10,
    lam: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit a signal model to an image series, voxel by voxel, with the complex
    amplitude solved in closed form (variable projection).

    ``images`` is ``(contrasts, *spatial)``.  ``model`` is a compiled sequence
    model, whose amplitude entry in ``x0`` is ignored, or a ``SignalModel``
    predicting the series for unit amplitude (for BlochSim, a
    ``ModelOperator`` with ``amplitude=False``).  A signal is linear in its
    amplitude, so for any parameters the best one per voxel is ``a = <s, y> /
    <s, s>``; only the other parameters are iterated on.

    Each voxel's step is a small system solved directly, with a damping of
    its own that grows when a step does not reduce the misfit (Levenberg and
    Marquardt), so a voxel with a poor start does not disturb the others.
    ``lam`` adds ``lam ||x - x0||^2``, relative to a signal of unit norm.
    Returns the parameters and the amplitude map.
    """
    compiled = isinstance(model, SequenceModel)
    spatial = images.shape[1:]
    y = images.to(torch.complex64).reshape(images.shape[0], -1)
    if compiled:
        x = x0[:-1].real.reshape(x0.shape[0] - 1, -1).clone()
        step = model._chunk(x.device)
    else:
        x = torch.movedim(x0, -1, 0).reshape(x0.shape[-1], -1).clone()
        step = y.shape[1]

    a = torch.empty(y.shape[1], dtype=torch.complex64, device=y.device)
    for v in range(0, y.shape[1], step):
        c = slice(v, v + step)

        def dense(p: torch.Tensor, c=c):
            if compiled:
                one = torch.ones_like(p[:1])
                J = model._simulate(torch.cat([p, one]).to(y.dtype), True, c, True)
                return J[:, -1], J[:, :-1]
            q = torch.movedim(p.reshape(-1, *spatial), 0, -1)
            s, J = model._dense(q)
            return s.flatten(1), J.flatten(2)

        x[:, c], a[c] = _fit(dense, y[:, c], x[:, c], iters, lam)
    if compiled:
        out = torch.cat([x.to(torch.complex64), a[None]])
        return out.reshape(x0.shape), a.reshape(spatial)
    return torch.movedim(x.reshape(-1, *spatial), 0, -1), a.reshape(spatial)


def _fit(dense, y, x0, iters: int, lam: float):
    """Levenberg-Marquardt over ``(parameters, voxels)``, all voxels at once."""
    tiny = torch.finfo(torch.float32).tiny
    size = torch.linalg.vector_norm(y, dim=0).clamp_(min=tiny)
    y = y / size  # misfits are then comparable between voxels

    def project(s, J):
        """Misfit, gradient and Gauss-Newton matrix with the amplitude
        eliminated (Kaufman's approximation of the derivative)."""
        n2 = s.abs().square().sum(0).clamp_(min=tiny)
        a = (s.conj() * y).sum(0) / n2
        r = y - a * s
        G = a * (J - s[:, None] * ((s.conj()[:, None] * J).sum(0) / n2))
        g = torch.einsum("rkv,rv->kv", G.conj(), r).real
        H = torch.einsum("rkv,rjv->vkj", G.conj(), G).real
        return a, r.abs().square().sum(0), g, H

    x = x0.clone()
    a, cost, g, H = project(*dense(x))
    mu = torch.full_like(cost, 1e-3)
    for _ in range(iters):
        diagonal = torch.diagonal(H, dim1=1, dim2=2)
        damped = H + torch.diag_embed(diagonal * mu[:, None] + lam + 1e-12)
        rhs = g - lam * (x - x0)
        d, info = torch.linalg.solve_ex(damped, rhs.T[..., None])
        d = torch.where(info[:, None] == 0, d[..., 0], 0.0).T
        new = x + d
        a1, cost1, g1, H1 = project(*dense(new))
        total = cost1 + lam * (new - x0).square().sum(0)
        better = total <= cost + lam * (x - x0).square().sum(0)
        x = torch.where(better, new, x)
        a, cost = torch.where(better, a1, a), torch.where(better, cost1, cost)
        g = torch.where(better, g1, g)
        H = torch.where(better[:, None, None], H1, H)
        mu = torch.where(better, mu * 0.2, mu * 5.0).clamp_(1e-7, 1e4)
    return x, a * size
