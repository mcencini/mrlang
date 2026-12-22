"""Solvers for linear models."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch

from mrlang import compiler
from mrlang.linop._base import Linop
from mrlang.linop._basic import Identity
from mrlang.priors import Denoiser, Prior

__all__ = ["CG", "FISTA", "ADMM", "PnPADMM", "max_eig"]


def _rdot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Real inner product ``Re <a, b>``."""
    if a.is_complex():
        return (a.real * b.real + a.imag * b.imag).sum()
    return (a * b).sum()


def _prepare(A: Linop):
    """Compile the model and its normal operator once."""
    A = compiler.compile(A)
    return A, compiler.compile(A.source.N)


def max_eig(N, x0: torch.Tensor, iters: int = 30) -> float:
    """Largest eigenvalue of the Hermitian operator ``N`` by power iteration.

    Parameters
    ----------
    N : Linop or callable
    x0 : torch.Tensor
        Start vector; it fixes shape, dtype and device.  Use a random one.
    """
    x = x0 / torch.sqrt(_rdot(x0, x0))
    eig = 0.0
    with torch.no_grad():
        for _ in range(iters):
            x = N(x)
            eig = math.sqrt(float(_rdot(x, x)))
            if eig == 0.0:
                return 0.0
            x = x / eig
    return eig


def _cg(
    N: Callable, b: torch.Tensor, x: torch.Tensor, maxiter: int, tol: float
) -> torch.Tensor:
    r = b - N(x)
    p = r
    rs = _rdot(r, r)
    stop = (tol**2) * float(_rdot(b, b)) if tol > 0 else -1.0
    for _ in range(maxiter):
        if float(rs) <= stop or float(rs) == 0.0:
            break
        Np = N(p)
        alpha = rs / _rdot(p, Np)
        x = x + alpha * p
        r = r - alpha * Np
        rs_new = _rdot(r, r)
        p = r + (rs_new / rs) * p
        rs = rs_new
    return x


class CG:
    """Conjugate gradient on the normal equations.

    Solves ``min_x ||A x - y||^2 + lam * ||x||^2``, i.e.
    ``(A.H A + lam I) x = A.H y``.

    Parameters
    ----------
    maxiter : int
    lam : float
        Tikhonov weight.
    tol : float
        Stop when the residual norm falls below ``tol * ||A.H y||``.
    """

    def __init__(self, maxiter: int = 30, lam: float = 0.0, tol: float = 0.0):
        self.maxiter = int(maxiter)
        self.lam = float(lam)
        self.tol = float(tol)

    def __call__(self, y: torch.Tensor, A: Linop, x0: torch.Tensor | None = None):
        A, N = _prepare(A)
        b = A.adjoint(y)
        return self.solve(N, b, x0)

    def solve(self, N, b: torch.Tensor, x0: torch.Tensor | None = None) -> torch.Tensor:
        """Solve ``(N + lam I) x = b`` for a Hermitian positive operator ``N``."""
        lam = self.lam
        op = (lambda v: N(v) + lam * v) if lam else N
        x = torch.zeros_like(b) if x0 is None else x0
        return _cg(op, b, x, self.maxiter, self.tol)


class FISTA:
    """Accelerated proximal gradient for ``0.5 * ||A x - y||^2 + lam * g(T x)``.

    Parameters
    ----------
    prior : Prior
        Its transform ``T`` must be absent or unitary (``L1``, ``L2``,
        ``Wavelet``, ``NonNegative``, ``Denoiser``).  Use :class:`ADMM` for
        total variation.
    maxiter : int
    step : float, optional
        Gradient step.  Defaults to ``1 / max_eig(A.H A)``, estimated by
        power iteration.
    callback : callable, optional
        Called as ``callback(iteration, x)``.
    """

    def __init__(
        self,
        prior: Prior,
        maxiter: int = 100,
        step: float | None = None,
        callback: Callable | None = None,
    ):
        self.prior = prior
        self.maxiter = int(maxiter)
        self.step = step
        self.callback = callback

    def __call__(self, y: torch.Tensor, A: Linop, x0: torch.Tensor | None = None):
        A, N = _prepare(A)
        b = A.adjoint(y)
        T = self.prior.transform(A.ishape)
        if T is not None and not T.unitary:
            raise ValueError(
                f"FISTA needs a prior with a unitary transform; {self.prior!r} "
                "has a general one. Use optim.ADMM instead."
            )
        step = self.step
        if step is None:
            gen = torch.Generator().manual_seed(0)
            v = (
                torch.randn(b.shape, generator=gen, dtype=b.real.dtype)
                .to(b.device)
                .to(b.dtype)
            )
            eig = max_eig(N, v)
            step = 1.0 / eig if eig > 0 else 1.0

        def prox(v):
            if T is None:
                return self.prior.prox(v, step)
            return T.adjoint(self.prior.prox(T.apply(v), step))

        x = torch.zeros_like(b) if x0 is None else x0
        z, t = x, 1.0
        for k in range(self.maxiter):
            x_new = prox(z - step * (N(z) - b))
            t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            z = x_new + ((t - 1.0) / t_new) * (x_new - x)
            x, t = x_new, t_new
            if self.callback is not None:
                self.callback(k, x)
        return x


class ADMM:
    """ADMM for ``0.5 * ||A x - y||^2 + sum_i lam_i * g_i(T_i x)``.

    Each prior gets its own split variable ``z_i = T_i x``; the ``x`` update
    solves ``(A.H A + rho * sum_i T_i.H T_i) x = A.H y + rho * sum_i T_i.H (z_i - u_i)``
    with a few conjugate gradient steps.

    Parameters
    ----------
    priors : Prior or sequence of Prior
    rho : float
        Penalty parameter.
    maxiter : int
        Outer iterations.
    cg_iter : int
        Conjugate gradient steps per outer iteration (warm started).
    callback : callable, optional
        Called as ``callback(iteration, x)``.
    """

    def __init__(
        self,
        priors: Prior | Sequence[Prior],
        rho: float = 1.0,
        maxiter: int = 30,
        cg_iter: int = 10,
        callback: Callable | None = None,
    ):
        self.priors = [priors] if isinstance(priors, Prior) else list(priors)
        self.rho = float(rho)
        self.maxiter = int(maxiter)
        self.cg_iter = int(cg_iter)
        self.callback = callback

    def __call__(self, y: torch.Tensor, A: Linop, x0: torch.Tensor | None = None):
        A, N = _prepare(A)
        rho = self.rho
        b = A.adjoint(y)
        Ts = []
        for p in self.priors:
            T = p.transform(A.ishape)
            Ts.append(Identity(A.ishape) if T is None else T)
        # T.H T is the identity for unitary transforms; count those instead
        # of applying them.
        n_unitary = sum(1 for T in Ts if T.unitary)
        general = [compiler.compile(T.N) for T in Ts if not T.unitary]

        def lhs(v):
            out = N(v) + (rho * n_unitary) * v
            for G in general:
                out = out + rho * G(v)
            return out

        x = torch.zeros_like(b) if x0 is None else x0
        zs = [T.apply(x) for T in Ts]
        us = [torch.zeros_like(z) for z in zs]
        for k in range(self.maxiter):
            rhs = b
            for T, z, u in zip(Ts, zs, us, strict=False):
                rhs = rhs + rho * T.adjoint(z - u)
            x = _cg(lhs, rhs, x, self.cg_iter, 0.0)
            for i, (T, p) in enumerate(zip(Ts, self.priors, strict=False)):
                Tx = T.apply(x)
                zs[i] = p.prox(Tx + us[i], 1.0 / rho)
                us[i] = us[i] + Tx - zs[i]
            if self.callback is not None:
                self.callback(k, x)
        return x


class PnPADMM(ADMM):
    """Plug-and-play ADMM: a denoiser replaces the proximal step.

    Parameters
    ----------
    denoiser : callable or Denoiser
        ``denoiser(x)`` returning a tensor like ``x``.
    rho, maxiter, cg_iter, callback
        As in :class:`ADMM`.

    With a general denoiser this is a heuristic fixed-point iteration; no
    objective is minimised and convergence is not guaranteed.
    """

    def __init__(
        self,
        denoiser,
        rho: float = 1.0,
        maxiter: int = 20,
        cg_iter: int = 10,
        callback=None,
    ):
        prior = denoiser if isinstance(denoiser, Denoiser) else Denoiser(denoiser)
        super().__init__(
            prior, rho=rho, maxiter=maxiter, cg_iter=cg_iter, callback=callback
        )
