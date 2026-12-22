"""Iterative solvers on compiled operators.

Operator applications are compiled kernels; the vector updates are in-place
PyTorch operations on the same device.  Scalars stay on the device: nothing
here reads a value back per iteration (which would make a GPU wait), except
the stopping tests, which run only when a tolerance is asked for (in ``cg``
and ``fista`` every ``check`` iterations), and ADMM's residuals.

``cg``, ``max_eig``, ``fista`` and ``admm`` follow ``conjgrad``, ``power``,
``fista`` (BART ``src/iter/italgos.c``) and ``admm`` (``src/iter/admm.c``), with
the defaults of ``src/iter/iter.c``; the names of the options are bartorch's.
src/tests/test_against_bartorch.py compares the iterates.
"""

from __future__ import annotations

import ctypes
import math
from collections.abc import Callable, Sequence

import torch
import torch.autograd.forward_ad as fwAD
from torch.autograd.function import once_differentiable

from . import _stream
from ._linop import LinearOperator
from ._native import Program
from ._runtime import runtime, solver_library

Operator = Callable[[torch.Tensor], torch.Tensor]


def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.vdot(a.flatten(), b.flatten()).real


def _ratio(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a / b, and zero where b is zero (a converged system), on the device."""
    return torch.where(b > 0, a / b, torch.zeros_like(a))


def cg(
    normal: Operator,
    b: torch.Tensor,
    *,
    lam: float | torch.Tensor = 0.0,
    x0: torch.Tensor | None = None,
    iters: int = 30,
    tol: float = 0.0,
    check: int = 5,
) -> torch.Tensor:
    """Conjugate gradients for ``(N + lam I) x = b`` with ``N`` Hermitian
    positive semi-definite, typically ``A.N`` and ``b = A.H(y)``.

    Stops after ``iters`` iterations or, tested every ``check`` iterations,
    when the residual norm falls below ``tol`` times the norm of ``b``.  At
    least one step is always taken.  Besides ``x`` it holds three vectors of
    the size of ``b``.

    The loop is C++ (``runtime/solvers.h``); operators without a compiled form
    are called back in Python.  The result is differentiable in ``b``, in
    ``lam``, and in what a function ``normal`` depends on.  The gradient is
    that of the solution of the system, not of the iterations: it takes one
    more solve with the same settings, stores no iterates, and is as accurate
    as the two solves have converged.  ``x0`` gets no gradient, and there are
    no second derivatives.
    """
    moves = torch.is_grad_enabled() and not isinstance(normal, LinearOperator)
    given = float(lam.detach()) if isinstance(lam, torch.Tensor) else float(lam)
    settings = {"iters": iters, "tol": tol, "check": check}
    with torch.no_grad():
        x = _cg(normal, b, given, x0, **settings)
    if not (moves or _tracked(b) or _tracked(lam)):
        return x
    # dx = (N + lam)^-1 (db - dN x - dlam x): the residual at the solution
    # carries every dependence, and the solve is applied to its derivative.
    source = b
    if _tracked(lam):
        source = source - lam * x
    if moves:
        image = normal(x)
        if _tracked(image):
            source = source - image
    if not _tracked(source):
        return x
    return _Solution.apply(source, x, normal, given, settings)


def _tracked(v) -> bool:
    """Whether a derivative is asked for, backward or forward."""
    if not isinstance(v, torch.Tensor):
        return False
    return v.requires_grad or fwAD.unpack_dual(v).tangent is not None


class _Solution(torch.autograd.Function):
    """``x``, the solution of ``K x = b`` found already, as a function of the
    residual ``source``, whose derivatives are those of ``b - K x`` at fixed
    ``x``.  Forward and backward mode are one solve with ``K`` each: it is its
    own adjoint.  (As in bartorch ``optim/_autograd.py`` and ``_Resolvent`` in
    ``optim/_blocks.py``, after BART ``src/nlops/norm_inv.c``.)"""

    @staticmethod
    def forward(ctx, source, x, normal, lam, settings):
        ctx.solve = lambda g: cg(normal, g, lam=lam, **settings)
        ctx.real = not source.is_complex()
        return x.view_as(x)

    @staticmethod
    @once_differentiable  # x is held fixed above, so no second derivative
    def backward(ctx, g):
        w = ctx.solve(g.resolve_conj().contiguous())
        return (w.real if ctx.real else w), None, None, None, None

    @staticmethod
    def jvp(ctx, source, *_):
        return ctx.solve(source.contiguous())


def _cg(normal, b, lam, x0, iters, tol, check) -> torch.Tensor:
    with _stream.reserve(b, 4):  # x, r, p and q
        lib = solver_library(b.device.type) if b.dtype == torch.complex64 else None
        if lib is None:
            return _cg_in_python(normal, b, lam, x0, iters, tol, check)
        x = torch.zeros_like(b, memory_format=torch.contiguous_format)
        if x0 is not None:
            x.copy_(x0)
        r = b.detach().clone(memory_format=torch.contiguous_format)
        program = Program(normal, [x, r, torch.empty_like(r), torch.empty_like(r)])
        stop = -1.0
        if tol > 0:
            stop = (tol * float(torch.linalg.vector_norm(b))) ** 2
        c = program.struct()
        args = (ctypes.byref(c), x.numel(), int(x0 is not None))
        args += (lam, stop, iters, max(check, 1))
        if b.device.type == "cpu":
            program.finish(lib.mrlang_cpu_cg(*args, torch.get_num_threads()))
        else:
            with torch.cuda.device(b.device):
                runtime("cuda").mrlang_cuda_clear_error()
                scalars = torch.empty(768, dtype=torch.float64, device=b.device)
                stream = torch.cuda.current_stream().cuda_stream
                program.finish(lib.mrlang_cuda_cg(*args, scalars.data_ptr(), stream))
        return x


def _cg_in_python(normal, b, lam, x0, iters, tol, check):
    """The same loop in PyTorch: for double precision, and for devices without
    the native module."""
    if x0 is None:
        x = torch.zeros_like(b)
        r = b.clone()
    else:
        x = x0.clone()
        r = b - normal(x)
        if lam:
            r.sub_(x, alpha=lam)
    p = r.clone()
    rs = _dot(r, r)
    stop = (tol * torch.linalg.vector_norm(b)) ** 2 if tol > 0 else None
    for i in range(iters):
        q = normal(p)
        if lam:
            q.add_(p, alpha=lam)
        alpha = _ratio(rs, _dot(p, q))
        x.addcmul_(p, alpha)
        r.addcmul_(q, -alpha)
        del q
        rs_new = _dot(r, r)
        # After the step, as in BART: a warm start always moves at least once,
        # which ADMM needs to keep going.
        if stop is not None and (i + 1) % check == 0 and bool(rs_new <= stop):
            break
        p.mul_(_ratio(rs_new, rs)).add_(r)
        rs = rs_new
    return x


def max_eig(
    normal: Operator, like: torch.Tensor, iters: int = 30, seed: int = 0
) -> float:
    """The largest eigenvalue of a Hermitian positive semi-definite operator,
    by power iteration from a random vector shaped like ``like``.  The step
    of a proximal gradient method is one over it."""
    g = torch.Generator().manual_seed(seed)
    x = (
        torch.randn(like.shape, dtype=torch.float32, generator=g)
        .to(like.device)
        .to(like.dtype)
    )
    with _stream.reserve(like, 2):  # the vector and its image
        value = torch.linalg.vector_norm(x)
        for _ in range(iters):
            x.div_(value)
            x = normal(x)
            value = torch.linalg.vector_norm(x)
    return float(value)


def soft_threshold(
    x: torch.Tensor, t: float, joint_axes: tuple[int, ...] = ()
) -> torch.Tensor:
    """In place: shrink the magnitude of every (complex) entry by ``t``; the
    proximal operator of ``t * ||x||_1``.  Entries along ``joint_axes`` share
    one magnitude, their 2-norm, and are shrunk together."""
    if t <= 0:
        return x
    if joint_axes:
        size = torch.linalg.vector_norm(x, dim=joint_axes, keepdim=True)
    else:
        size = x.abs()
    # max(|x| - t, 0) / |x|  =  1 - t / max(|x|, t), on one real temporary.
    scale = size.clamp_(min=t).reciprocal_().mul_(-t).add_(1.0)
    return x.mul_(scale)


def _nothing_to_solve(b: torch.Tensor) -> bool:
    """BART's ``checkeps``: True for data that is zero, where the start is
    returned as it is; an error for data that is not finite."""
    size = float(torch.linalg.vector_norm(b))
    if not math.isfinite(size):
        raise ValueError("the right-hand side has infinite or undefined values")
    return size == 0.0


def _prox_of(prior, shape) -> Callable[[torch.Tensor, float], torch.Tensor]:
    """The proximal function of a prior on the image itself, or a proximal
    function as it is."""
    if not hasattr(prior, "prox"):
        return prior
    if prior.transform(shape) is not None:
        raise ValueError(
            f"{prior!r} acts on a transform of the image, which proximal gradient steps "  # noqa: E501
            "cannot use: solve with mr.admm"
        )
    return prior.prox


def fista(
    normal: Operator,
    b: torch.Tensor,
    prior,
    *,
    step: float | None = None,
    x0: torch.Tensor | None = None,
    iters: int = 50,
    tol: float = 0.0,
    check: int = 5,
    continuation: float = 1.0,
    pqr: tuple[float, float, float] = (1.0, 1.0, 4.0),
    hogwild: bool = False,
    monitor: Callable[[int, torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """Accelerated proximal gradient for ``min_x 1/2 ||A x - y||^2 + g(x)``,
    given ``normal = A.N``, ``b = A.H(y)`` and ``g``: a prior from
    ``mr.priors``, or a function ``prox(v, step)`` that returns
    ``argmin_x g(x) + ||x - v||^2 / (2 step)`` and may work in place.

    ``step`` defaults to 0.95 over the largest eigenvalue of ``normal``; the
    margin is there because power iteration approaches it from below.

    - ``tol``: stop when ``||b - A.N z||`` falls below ``tol * ||b||``, tested
      every ``check`` iterations.
    - ``continuation``: the prior's weight falls geometrically to about this
      fraction of itself over the iterations (1 keeps it).
    - ``pqr``: the momentum, ``t <- (p + sqrt(q + r t^2)) / 2``.
      ``(1/20, 1/2, 4)`` is BART's ``ravine_mod``.
    - ``hogwild``: halve the step after 10 iterations, 20 more, 40 more, ...
    - ``monitor(i, x)`` is called after every iteration; it must not change
      ``x``.
    """
    if not 0.0 < continuation <= 1.0:
        raise ValueError("continuation is a fraction, above 0 and at most 1")
    prox = _prox_of(prior, tuple(b.shape))
    if _nothing_to_solve(b):
        return torch.zeros_like(b) if x0 is None else x0.clone()
    with _stream.reserve(b, 4):  # x, z, the gradient and the prox's temporary
        if step is None:
            step = 0.95 / max_eig(normal, b)
        x = torch.zeros_like(b) if x0 is None else x0.clone()
        stop = tol * float(torch.linalg.vector_norm(b)) if tol > 0 else None
        steps = _steps(step, iters, continuation, hogwild)
        if steps and x0 is not None:  # BART's first prox; a zero start stays zero
            x = prox(x, steps[0][1])
        return _fista(normal, b, prox, x, steps, stop, check, pqr, monitor)


def _steps(step, iters, continuation, hogwild) -> list[tuple[float, float]]:
    """The step and the prox's step of every iteration: ``iter2_fista``'s
    ``continuation`` closure, evaluated ahead."""
    out, seen, period = [], 0, 10
    for i in range(iters):
        seen += 1
        if hogwild and seen == period:
            seen, period, step = 0, 2 * period, step / 2
        out.append((step, step * continuation ** (i / iters)))
    return out


def _fista(normal, b, prox, x, steps, stop, check, pqr, monitor):
    p, q, r = pqr

    def longer(t: float) -> float:
        return (p + math.sqrt(q + r * t * t)) / 2.0

    # BART's loop is prox, momentum, gradient, and one more prox at the end.
    # This is the same sequence, cut before the gradient: the first prox has
    # acted on the start, and the first momentum has the weight zero.
    z = x.clone()
    t = longer(1.0)
    for i, (step, _) in enumerate(steps):
        residual = normal(z)
        residual.sub_(b)
        # The prox that follows belongs to the next iteration, if there is one.
        shrink = steps[min(i + 1, len(steps) - 1)][1]
        if stop is not None and i % check == 0:
            if float(torch.linalg.vector_norm(residual)) < stop:
                return prox(z, steps[i][1])
        z.sub_(residual, alpha=step)
        del residual
        new = prox(z, shrink)  # z's storage, updated in place or replaced
        if monitor is not None:
            monitor(i, new)
        t_next = longer(t)
        momentum = (t - 1.0) / t_next
        # z <- new + momentum (new - x);  x <- new, with two vectors in play.
        x.mul_(-momentum).add_(new, alpha=1.0 + momentum)
        x, z = new, x
        t = t_next
    return x


def admm(
    normal: Operator,
    b: torch.Tensor,
    priors,
    *,
    rho: float | Sequence[float] = 0.5,
    iters: int = 30,
    cg_iters: int = 10,
    cg_tol: float = 1e-4,
    x0: torch.Tensor | None = None,
    alpha: float = 1.6,
    abstol: float = 0.0,
    reltol: float = 0.0,
    dynamic_rho: bool = False,
    dynamic_tau: bool = False,
    relative_norm: bool = False,
    mu: float = 3.0,
    tau_max: float = 20.0,
    hogwild: bool = False,
    monitor: Callable[[int, torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """ADMM for ``min_x 1/2 ||A x - y||^2 + sum_j g_j(G_j x)`` with
    ``normal = A.N`` and ``b = A.H(y)``.

    ``priors`` is one prior from ``mr.priors``, or several.  Any object with
    ``prox(v, step)`` and ``transform(shape)`` (None for the identity) works.

    Each iteration solves ``(A^H A + rho sum_j G_j^H G_j) x = b + rho sum_j
    G_j^H (z_j - u_j)`` by at most ``cg_iters`` warm-started
    conjugate-gradient steps (fewer once the residual is below ``cg_tol``
    times the right-hand side; BART's 1e-3 left a 48-spoke radial image at 5.6 %
    error where 1e-4 reached 1.4 %), then updates each ``z_j`` by its prox and the
    scaled dual ``u_j``.  ``A.N`` and ``G_j.N`` are compiled kernels; an
    identity costs none.  Per prior it holds two arrays of the size of
    ``G_j x``.  ``iters`` counts these outer iterations; ``maxiter`` of BART
    and bartorch is a budget of conjugate-gradient steps instead.

    - ``rho``: one value, or one per iteration (the last is repeated).
    - ``alpha``: over-relaxation; 1 is plain ADMM.
    - ``abstol``, ``reltol``: stop when the primal and the dual residual are
      both below their tolerance.  Both zero: never.
    - ``dynamic_rho``: multiply ``rho`` by a factor tau = 2 when the primal
      residual exceeds ``mu`` times the dual one, divide it in the opposite
      case.  ``relative_norm`` compares each relative to its scale;
      ``dynamic_tau`` takes tau from the residuals, up to ``tau_max``.
    - ``hogwild``: double ``rho`` after iteration 1, 3, 7, 15, ...
    - ``monitor(i, x)`` is called after every iteration; it must not change
      ``x``.

    The residuals cost two more adjoints ``G_j^H`` per iteration and are only
    computed for ``abstol``, ``reltol`` or ``dynamic_rho``.
    """
    priors = [priors] if hasattr(priors, "prox") else list(priors)
    if not priors:
        raise ValueError("admm needs at least one prior; without one, use cg")
    rhos = [float(r) for r in rho] if isinstance(rho, Sequence) else [float(rho)]
    if not rhos or min(rhos) <= 0:
        raise ValueError("rho must be positive")
    if hogwild and dynamic_rho:
        raise ValueError("hogwild and dynamic_rho both change rho: choose one")
    if len(rhos) > 1 and (hogwild or dynamic_rho):
        raise ValueError("rho follows its schedule or changes by itself, not both")
    if dynamic_tau and not dynamic_rho:
        raise ValueError("dynamic_tau sets the factor of dynamic_rho: ask for both")
    if _nothing_to_solve(b):
        return torch.zeros_like(b) if x0 is None else x0.clone()

    balance = _Balance(
        abstol, reltol, dynamic_rho, dynamic_tau, relative_norm, mu, tau_max
    )
    G = [p.transform(tuple(b.shape)) for p in priors]
    # x and the right-hand side; z and u of every prior; v, one at a time.
    sizes = [b.numel() if g is None else math.prod(g.oshape) for g in G]
    vectors = 2 + (2 * sum(sizes) + max(sizes)) / max(b.numel(), 1)
    if balance.wanted:  # G x and the change of z, one at a time; two sums
        vectors += 2 + 2 * max(sizes) / max(b.numel(), 1)
    with _stream.reserve(b, vectors):
        x = None if x0 is None else x0.clone()
        inner = {"iters": cg_iters, "tol": cg_tol, "check": 1}
        return _admm(
            normal,
            b,
            priors,
            G,
            rhos,
            iters,
            inner,
            x,
            alpha,
            balance,
            hogwild,
            monitor,
        )


class _Balance:
    """The residuals of ADMM: when to stop, and how to change ``rho``."""

    def __init__(self, abstol, reltol, move, dynamic_tau, relative, mu, tau_max):
        self.abstol, self.reltol = abstol, reltol
        self.move, self.dynamic_tau, self.relative = move, dynamic_tau, relative
        self.mu, self.tau_max, self.tau = mu, tau_max, 2.0
        self.wanted = bool(move or abstol > 0 or reltol > 0)

    def __call__(self, primal, dual, primal_scale, dual_scale, m, n):
        """Whether to stop, and the factor for ``rho``.  ``m`` and ``n`` are
        the numbers of real values in the splits and in the image."""
        done = (
            primal < self.abstol * math.sqrt(m) + self.reltol * primal_scale
            and dual < self.abstol * math.sqrt(n) + self.reltol * dual_scale
        )
        if done or not self.move:
            return done, 1.0
        if self.dynamic_tau:
            t = math.sqrt(primal / dual) if dual > 0 else math.inf
            t = max(t, 1.0 / t) if t > 0 else math.inf
            self.tau = min(t, self.tau_max)
        if self.relative:
            primal = primal / primal_scale if primal_scale > 0 else 0.0
            dual = dual / dual_scale if dual_scale > 0 else 0.0
        if primal > self.mu * dual:
            return done, self.tau
        if dual > self.mu * primal:
            return done, 1.0 / self.tau
        return done, 1.0


def _admm(
    normal, b, priors, G, rhos, iters, inner, x, alpha, balance, hogwild, monitor
):
    rho = rhos[0]
    identities = sum(g is None for g in G)

    def system(v: torch.Tensor) -> torch.Tensor:
        out = normal(v)
        if identities:
            out.add_(v, alpha=rho * identities)
        for g in G:
            if g is not None:
                out.add_(g.N(v), alpha=rho)
        return out

    def transformed(g, x: torch.Tensor) -> torch.Tensor:
        return x.clone() if g is None else g(x)

    def back(g, v: torch.Tensor) -> torch.Tensor:
        return v if g is None else g.H(v)

    def norm(v: torch.Tensor) -> torch.Tensor:
        return torch.linalg.vector_norm(v)

    z, u = [], []
    if x is None:
        x = torch.zeros_like(b)
        for g in G:
            z.append(transformed(g, x))
            u.append(torch.zeros_like(z[-1]))
    else:  # `do_warmstart`
        for g, p in zip(G, priors, strict=True):
            v = transformed(g, x)
            z.append(p.prox(v.clone(), 1.0 / rho))
            u.append(v.sub_(z[-1]))
    real = 2 if b.is_complex() else 1
    m, n = real * sum(v.numel() for v in z), real * b.numel()

    for i in range(iters):
        wanted = rhos[min(i, len(rhos) - 1)] if len(rhos) > 1 else rho
        if wanted != rho:  # the scaled duals carry 1 / rho
            for uj in u:
                uj.mul_(rho / wanted)
            rho = wanted

        rhs = b.clone()
        for g, zj, uj in zip(G, z, u, strict=True):
            d = zj.sub_(uj)  # in z's storage, and undone after the use
            rhs.add_(back(g, d), alpha=rho)
            zj.add_(uj)
        x = cg(system, rhs, x0=x, **inner)
        del rhs

        if balance.wanted:
            change, duals = torch.zeros_like(b), torch.zeros_like(b)
            r2 = x2 = z2 = 0.0
        for j, (g, p) in enumerate(zip(G, priors, strict=True)):
            v = transformed(g, x)
            if balance.wanted:
                r = v.clone()
                x2 = x2 + norm(r) ** 2
            if alpha != 1.0:
                v.mul_(alpha).add_(z[j], alpha=1.0 - alpha)
            v.add_(u[j])  # G x, relaxed, + u
            if not balance.wanted:
                z[j] = p.prox(z[j].copy_(v), 1.0 / rho)
                u[j] = v.sub_(z[j])
                continue
            old, z[j] = z[j], p.prox(v.clone(), 1.0 / rho)
            u[j] = v.sub_(z[j])
            r2 = r2 + norm(r.sub_(z[j])) ** 2
            z2 = z2 + norm(z[j]) ** 2
            del r
            change.add_(back(g, old.neg_().add_(z[j])))
            del old
            duals.add_(back(g, u[j]))
        if monitor is not None:
            monitor(i, x)

        factor = 1.0
        if balance.wanted:
            # One read from the device for all of them.
            sums = torch.stack([r2, torch.maximum(x2, z2)]).sqrt()
            ends = torch.stack([norm(change), norm(duals)]).mul_(rho)
            del change, duals
            primal, scale, dual, dual_scale = torch.cat([sums, ends]).tolist()
            done, factor = balance(primal, dual, scale, dual_scale, m, n)
            if done:
                break
        if hogwild and (i + 2) & (i + 1) == 0:  # after 1, 3, 7, ... iterations
            factor = 2.0
        if factor != 1.0:
            rho *= factor
            for uj in u:
                uj.mul_(1.0 / factor)
    return x
