"""An objective made of mrlang's own parts."""

from __future__ import annotations

import torch

from ._linop import LinearOperator
from ._nlop import NonlinearOperator

__all__ = ["Misfit"]


class Misfit:
    """``1/2 ||F(x) - y||^2 + lam/2 ||x||^2 + g(x)``, one real number.

    ``F`` is a linear or nonlinear operator (an encoding, a signal model, ``E @ M``)
    and ``g`` a prior with an energy and a gradient, ``mr.priors.SmoothPrior``.  It is a
    function of ``x`` like any other to PyTorch, also as a part of a larger loss.  By
    itself it is one that ``mr.adam`` can read::

        x = mr.adam(mr.Misfit(A, y), x0, step=0.02, prior=mr.priors.NonNegative())

    For a linear ``F`` and complex ``x`` the whole descent then runs in C++, in the
    image domain: ``b = A.H(y)`` is formed once, every step takes one ``A.N``, and the
    update is made with its last pass.  For a nonlinear one the gradient is ``J^H E^H
    (E M(x) - y)``, from the model's own derivative.  PyTorch records nothing.
    """

    def __init__(
        self,
        F: LinearOperator | NonlinearOperator,
        y: torch.Tensor,
        *,
        lam: float = 0.0,
        prior=None,
    ) -> None:
        if prior is not None and not hasattr(prior, "_both"):
            raise TypeError(
                f"{type(prior).__name__} has no gradient: use mr.fista or mr.admm, or "
                "mr.priors.SmoothPrior"
            )
        self.F, self.y, self.lam, self.prior = F, y, float(lam), prior
        self._problem = self._energy = self._J = None

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        r = self.F(x if self._real_too() or x.is_complex() else x + 0j) - self.y
        value = 0.5 * _size(r)
        if self.lam:
            value = value + 0.5 * self.lam * _size(x)
        return value if self.prior is None else value + self.prior(x)

    def _real_too(self) -> bool:
        return not isinstance(self.F, LinearOperator)

    @property
    def energy(self) -> float:
        """``1/2 ||y||^2``, what the terms in the image domain leave out."""
        if self._energy is None:
            self._energy = 0.5 * float(_size(self.y.detach()))
        return self._energy

    def _slope(self, x: torch.Tensor, valued: bool):
        """The value, if asked for, and the gradient, with nothing recorded."""
        if isinstance(self.F, LinearOperator):
            if self._problem is None:
                self._problem = self.F.H(self.y.detach())
            z = x if x.is_complex() else x + 0j
            g = self.F.N(z)
            misfit = _inner(z, g) / 2 - _inner(z, self._problem) if valued else 0.0
            g = g - self._problem
        else:
            misfit, g = self._model_slope(x, valued)
        g = g.to(x.dtype) if x.is_complex() or not g.is_complex() else g.real
        value = misfit + self.energy if valued else 0.0
        if self.lam:
            value += 0.5 * self.lam * float(_size(x)) if valued else 0.0
            g = g.add(x, alpha=self.lam)
        if self.prior is not None:
            more, slant = self.prior._both(x)
            value, g = value + float(more), g + slant
        return value, g

    def _model_slope(self, x: torch.Tensor, valued: bool):
        from ._model import _Problem

        if self._problem is None:
            self._problem = _Problem(self.F, self.y.detach())
        p = self._problem
        if p.framed is not None and not valued:  # an image at a time
            g, _, _ = p.step(x)
            return 0.0, g.neg_()
        s, self._J = p.inner._solver_linearization(x, self._J)
        r = s if p.E is None else p.E.N(s)
        misfit = _inner(s, r) / 2 - _inner(s, p.b) if valued else 0.0
        return misfit, self._J.H(r - p.b)


def _size(v: torch.Tensor) -> torch.Tensor:
    if v.is_complex():
        v = torch.view_as_real(v)
    return v.square().sum()


def _inner(a: torch.Tensor, b: torch.Tensor) -> float:
    """In double precision: a small misfit is the difference of large numbers."""
    from ._smooth import _dot

    return _dot(a, b)
