"""One iteration of each proximal solver, as a PyTorch module.

``state = block.start(normal, b, x0)`` begins a run, ``state = block(state,
normal)`` takes one step, and ``block.output(state)`` is the image.
``mr.Unrolled`` stacks several, or repeats one, for an unrolled network; by hand
that is::

    block = mr.ADMMBlock(mr.priors.ImplicitPrior(network), rho=0.5)
    block.rho.requires_grad_()
    state = block.start(A.N, A.H(y))
    for _ in range(8):
        state = block(state, A.N)
    x = block.output(state)

A step is differentiated as written, through every iteration taken, unlike
``mr.fista`` and ``mr.admm``, whose gradient is that of the converged solution.
The exception is the linear system inside an ADMM step: its gradient is that
of its solution, one more solve, as in bartorch and BART.  A step is made of
compiled operators, proximal steps and solves, each with its own gradient.

Step sizes and penalties are parameters that stay fixed until
``requires_grad_()`` is called.  The blocks, their states and the order of the
operations are those of bartorch's ``optim/_blocks.py``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import torch
from torch import nn

from ._autograd import recorded
from ._linop import LinearOperator
from ._precond import bind
from ._solvers import _check_untransformed, _inner, _penalised, _steps, max_eig

__all__ = ["ISTBlock", "FISTABlock", "ADMMBlock"]


def _setting(value) -> nn.Parameter:
    """A frozen parameter, in double so that it reads back as it was given."""
    value = torch.as_tensor(value, dtype=torch.float64).clone()
    return nn.Parameter(value, requires_grad=False)


def _value(p: torch.Tensor):
    """A number while the setting is frozen, a float32 scalar once learned."""
    return p.float() if p.requires_grad else float(p)


def _at(prior, k: int):
    """The prior in iteration ``k``, where that makes a difference."""
    return prior._at(k) if hasattr(prior, "_at") else prior


class _Block(nn.Module):
    def _learn(self, priors) -> None:
        """Make what the priors learn part of this module: weights and noise
        levels that are parameters, and denoisers that are modules."""
        settings = [getattr(p, n, None) for p in priors for n in ("weight", "sigma")]
        self.weights = nn.ParameterList(
            [s for s in settings if isinstance(s, nn.Parameter)]
        )
        inside = [getattr(p, "denoiser", p) for p in priors]
        self.modules_inside = nn.ModuleList(
            [m for m in inside if isinstance(m, nn.Module)]
        )


class ISTBlock(_Block):
    """One step of iterative soft thresholding, BART's ``ist``: the proximal
    step, then ``x <- z - step (N z - b)``.  ``output`` applies the proximal
    step once more.

    ``step`` is used as given, or, with ``eigen=True``, divided by the
    largest eigenvalue of ``normal``, estimated in ``start``.
    """

    @dataclasses.dataclass(frozen=True)
    class State:
        x: torch.Tensor
        b: torch.Tensor
        divisor: float = 1.0
        k: int = 0

    def __init__(self, prior, *, step: float = 0.95, eigen: bool = False) -> None:
        super().__init__()
        self.prior = prior
        self.step = _setting(step)
        self.eigen = bool(eigen)
        self._learn([prior])

    def start(self, normal, b: torch.Tensor, x0: torch.Tensor | None = None) -> State:
        _check_untransformed(self.prior, tuple(b.shape))
        x = torch.zeros_like(b) if x0 is None else x0
        return self.State(x, b, max_eig(normal, b.detach()) if self.eigen else 1.0)

    def _tau(self, state: State, k: int):
        return _value(self.step) / state.divisor

    def _prox(self, v: torch.Tensor, step, k: int) -> torch.Tensor:
        # A state is never changed, and a proximal step may work in place.
        prior = _at(self.prior, k)
        prox = getattr(prior, "prox", prior)
        return prox(v if recorded(v, step) else v.clone(), step)

    def forward(self, state: State, normal) -> State:
        tau = self._tau(state, state.k)
        z = self._prox(state.x, tau, state.k)
        x = z - tau * (normal(z) - state.b)
        return dataclasses.replace(state, x=x, k=state.k + 1)

    def output(self, state: State) -> torch.Tensor:
        k = max(state.k - 1, 0)
        return self._prox(state.x, self._tau(state, k), k)


class FISTABlock(ISTBlock):
    """``ISTBlock`` with momentum between the proximal and the gradient step,
    BART's ``fista``: ``t <- (p + sqrt(q + r t^2)) / 2`` for ``pqr``.
    ``hogwild`` halves the step after 10 iterations, 20 more, 40 more, ..."""

    @dataclasses.dataclass(frozen=True)
    class State(ISTBlock.State):
        previous: torch.Tensor | None = None
        t: float = 1.0

    def __init__(
        self,
        prior,
        *,
        step: float = 0.95,
        eigen: bool = False,
        hogwild: bool = False,
        pqr: tuple[float, float, float] = (1.0, 1.0, 4.0),
    ) -> None:
        super().__init__(prior, step=step, eigen=eigen)
        self.hogwild, self.pqr = bool(hogwild), tuple(map(float, pqr))

    def start(self, normal, b: torch.Tensor, x0: torch.Tensor | None = None) -> State:
        state = super().start(normal, b, x0)
        return dataclasses.replace(state, previous=state.x)

    def _tau(self, state: State, k: int):
        tau = super()._tau(state, k)
        return tau * _steps(1.0, k + 1, 1.0, True)[k][0] if self.hogwild else tau

    def forward(self, state: State, normal) -> State:
        tau = self._tau(state, state.k)
        z = self._prox(state.x, tau, state.k)
        p, q, r = self.pqr
        t = (p + (q + r * state.t**2) ** 0.5) / 2.0
        x = z + (state.t - 1.0) / t * (z - state.previous)
        x = x - tau * (normal(x) - state.b)
        return dataclasses.replace(state, x=x, previous=z, t=t, k=state.k + 1)


class ADMMBlock(_Block):
    """One step of ADMM, BART's ``admm``: a linear solve for the image, then
    the proximal step and the dual update of every prior.

    ``rho`` is one value or one per iteration (the last is repeated);
    ``alpha`` the over-relaxation; ``cg_iters`` and ``cg_tol`` those of the
    linear solve, which starts from the previous image; ``precond`` its
    preconditioner, as for ``mr.admm``.  The start gets no gradient of its
    own.
    """

    @dataclasses.dataclass(frozen=True)
    class State:
        x: torch.Tensor
        b: torch.Tensor
        z: tuple[torch.Tensor, ...]
        u: tuple[torch.Tensor, ...]
        transforms: tuple[LinearOperator | None, ...]
        rho: float | torch.Tensor | None = None
        k: int = 0
        precond: object = None

    def __init__(
        self,
        priors,
        *,
        rho: float | Sequence[float] = 0.5,
        alpha: float = 1.6,
        cg_iters: int | None = None,
        cg_tol: float = 1e-5,
        precond=None,
    ) -> None:
        super().__init__()
        self.priors = [priors] if hasattr(priors, "prox") else list(priors)
        self.rho, self.alpha = _setting(rho), _setting(alpha)
        if self.rho.dim() > 1 or not self.rho.numel() or bool((self.rho <= 0).any()):
            raise ValueError("rho is a positive value, or a sequence of them")
        self.cg_iters, self.cg_tol = _inner(cg_iters, precond), float(cg_tol)
        self.precond = precond
        self._learn(self.priors)

    def start(self, normal, b: torch.Tensor, x0: torch.Tensor | None = None) -> State:
        G = tuple(p.transform(tuple(b.shape)) for p in self.priors)
        shapes = [b.shape if g is None else g.oshape for g in G]
        z = tuple(torch.zeros(s, dtype=b.dtype, device=b.device) for s in shapes)
        x = torch.zeros_like(b) if x0 is None else x0
        return self.State(x, b, z, z, G, precond=bind(self.precond, G, b))

    def _rho(self, k: int):
        if not self.rho.dim():
            return _value(self.rho)
        at = self.rho[min(k, len(self.rho) - 1)]
        return at.float() if self.rho.requires_grad else float(at)

    def forward(self, state: State, normal) -> State:
        G, rho, alpha = state.transforms, self._rho(state.k), _value(self.alpha)
        u = state.u
        if self.rho.dim() and state.rho is not None:
            u = [(state.rho / rho) * v for v in u]  # they carry 1 / rho
        spread = 0.0
        for g, zj, uj in zip(G, state.z, u, strict=True):
            d = zj - uj
            spread = spread + (d if g is None else g.H(d))
        settings = {"iters": self.cg_iters, "tol": self.cg_tol, "check": 1}
        rhs = state.b + rho * spread
        x = _penalised(normal, rhs, G, rho, state.x, settings, state.precond)

        z, duals = [], []
        for g, p, zj, uj in zip(G, self.priors, state.z, u, strict=True):
            w = x if g is None else g(x)
            w = alpha * w + (1.0 - alpha) * zj + uj
            new = _at(p, state.k).prox(w if recorded(w, rho) else w.clone(), 1.0 / rho)
            z.append(new)
            duals.append(w - new)
        return dataclasses.replace(
            state, x=x, z=tuple(z), u=tuple(duals), rho=rho, k=state.k + 1
        )

    def output(self, state: State) -> torch.Tensor:
        return state.x
