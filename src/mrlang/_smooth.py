"""Reconstruction with a smooth regularizer that has an energy and a gradient.

``nmapg`` is Li and Lin's nonmonotone accelerated proximal gradient (NeurIPS 2015,
supplement, algorithm 4) as written in ``evaluation/nmAPG3d.py`` of
https://github.com/Shamachrist7/wcrr-noncartesian-3d-mri (MIT), where it runs WCRR.
Different here: the data enter through the normal operator, applied once per
iteration, since that of a combination of images is the combination of theirs; the
original applies the encoding or its adjoint four times.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch.autograd import forward_ad as fwAD

from . import _loops, _native, _stream
from ._autograd import Once, apart, images_only, learning, plain, recorded
from ._carried import WITHIN
from ._real import Pairs, Smooth, is_real
from ._runtime import solver_library

__all__ = ["nmapg"]

_AT_ONCE = 1 << 22  # entries of a sum that go to double precision together


def _real(x: torch.Tensor) -> torch.Tensor:
    return torch.view_as_real(x) if x.is_complex() else x


def _dot(a: torch.Tensor, b: torch.Tensor) -> float:
    """``Re <a, b>``, summed in double precision: the line search compares energies
    that agree in their first six digits."""
    a, b = _real(a).reshape(-1), _real(b).reshape(-1)
    parts = zip(a.split(_AT_ONCE), b.split(_AT_ONCE), strict=True)
    return float(sum((p * q).sum(dtype=torch.float64) for p, q in parts))


def _changes(a, a_old, b, b_old) -> tuple[float, float]:
    """``|a - a_old|^2`` and ``Re <a - a_old, b - b_old>``, a part at a time."""
    size = along = 0.0
    parts = [_real(v).reshape(-1).split(_AT_ONCE) for v in (a, a_old, b, b_old)]
    for p, p_old, q, q_old in zip(*parts, strict=True):
        d = p - p_old
        size = size + (d * d).sum(dtype=torch.float64)
        along = along + d.mul_(q - q_old).sum(dtype=torch.float64)
    return float(size), float(along)


def _mix(a, x, b, y, c, z) -> torch.Tensor:
    return torch.mul(x, a).add_(y, alpha=b).add_(z, alpha=c)


@apart
def nmapg(
    normal,
    b: torch.Tensor,
    prior,
    *,
    x0: torch.Tensor | None = None,
    iters: int = 200,
    tol: float = 1e-4,
    step: float | None = None,
    monitor: Callable[[int, torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """Accelerated gradient descent with a line search for
    ``min_x 1/2 ||A x - y||^2 + g(x)``, given ``normal = A.N``, ``b = A.H(y)`` and a
    prior ``g`` with an energy and a gradient: ``mr.priors.SmoothPrior``.

    It needs no step size: ``step`` is only the first one tried.  It stops when an
    iteration changes ``x`` by less than ``tol`` of its norm.  ``g`` need not be
    convex.  ``monitor(i, x)`` is called after every iteration and must not change
    ``x``.

    The result is differentiable backward in ``b``, in the prior's parameters and
    weight, and in what ``normal`` depends on, as that of the converged solution: one
    linear system with the second derivative of the energy, no iterates stored.

    Arrays the size of ``x``: 10 and the gradient, next to what ``normal`` and the
    prior take.
    """
    if not hasattr(prior, "_both"):
        raise TypeError(
            f"{type(prior).__name__} has no gradient: use mr.fista or mr.admm, or "
            "mr.priors.SmoothPrior"
        )
    if not torch.any(b):
        return torch.zeros_like(b) if x0 is None else x0.clone()
    with _stream.reserve(b, 11), torch.no_grad():
        x = _nmapg(normal, b, prior, x0, iters, tol, step, monitor)
    if not torch.is_grad_enabled():
        return x
    return _implicit(x, normal, b, prior, iters)


def _nmapg(normal, b, prior, x0, iters, tol, step, monitor, delta=0.1):
    """``normal`` may be a number ``c``: then the data term is ``c/2 ||x - b||^2``, and
    no products are held beside the images, nor a copy of the start.  This is the
    reference for the loop in C++ (runtime/smooth.h), and serves real images."""
    if is_real(b) and solver_library(b.device.type, b.dtype == torch.float64):
        pairs = Pairs(b)
        given = normal if isinstance(normal, float) else pairs.function(normal)
        start = None if x0 is None else pairs.join(x0)
        watch = monitor and (lambda i, z: monitor(i, pairs.split(z)))
        given = given, pairs.join(b), Smooth(prior, pairs), start, iters, tol, step
        return pairs.split(_native.smooth(*given, watch))
    if _native.library(b) is not None:
        given = normal, b, prior, x0, iters, tol, step, monitor
        return _native.smooth(*given)
    rho, eta = 0.9, 0.8
    c0 = normal if isinstance(normal, float) else None
    x = b if x0 is None else x0
    x = x if c0 else x.clone()  # never written into

    def product(x):
        return None if c0 else normal(x)

    def quadratic(x, Nx):
        """The data term, less what does not depend on ``x``."""
        if c0:
            return c0 * (0.5 * _dot(x, x) - _dot(x, b))
        return 0.5 * _dot(x, Nx) - _dot(x, b)

    def mixed(a, p, b, q, c, r):
        return None if p is None else _mix(a, p, b, q, c, r)

    Nx = product(x)
    if c0:
        step = 1.0 / c0
    elif step is None:  # no more than one over the largest eigenvalue would allow
        step = math.sqrt(_dot(x, x) / max(_dot(Nx, Nx), 1e-300))
    least = 1e-3 / step
    L = 1.0 / step

    def energy(x, Nx):
        return quadratic(x, Nx) + float(prior(x))

    def slope(x, Nx, into):
        """The energy and the gradient, which may take the place of ``Nx``."""
        value, g = prior._both(x)
        value = quadratic(x, Nx) + float(value)
        if c0:
            return value, g.add_(x, alpha=c0).sub_(b, alpha=c0)
        return value, torch.add(Nx, g, out=into).sub_(b)

    def descend(start, g, L, bound):
        """The first ``start - g / L`` low enough, ``L`` rising."""
        size = _dot(g, g)
        for _ in range(150):
            z = Nz = None  # before there are two
            z = torch.add(start, g, alpha=-1.0 / L)
            Nz = product(z)
            value, moved = energy(z, Nz), size / L**2
            if value <= bound - delta * moved:
                break
            L /= rho
        return z, Nz, value, moved, L

    old, Nold, z, Nz = x, Nx, x, Nx
    y_old = g_old = None
    t, t_old, q, c = 1.0, 0.0, 1.0, energy(x, Nx)

    def curvature(point, g):
        """Barzilai and Borwein's."""
        size, along = _changes(g, g_old, point, y_old)
        return max(size / max(abs(along), 1e-300), least)

    # What is not needed any more goes before the next step makes something.
    for i in range(iters):
        a, m = t_old / t, (t_old - 1) / t
        y = _mix(1 - a + m, x, a, z, -m, old)
        g = mixed(1 - a + m, Nx, a, Nz, -m, Nold)
        old, Nold, z, Nz = x, Nx, None, None
        value, g = slope(y, g, into=g)
        if i:
            L = curvature(y, g)
        z, Nz, low, moved, L = descend(y, g, L, max(value, c))
        reached = low
        if low >= c - delta * moved:  # not good enough: also from x itself
            _, gx = slope(old, Nold, into=None)
            if i:
                L = curvature(old, gx)
            y_old = g_old = None
            v, Nv, value, _, L = descend(old, gx, L, c + 1e-4 * abs(c))
            x, Nx = (v, Nv) if value <= low else (z, Nz)
            reached = min(value, low)
            del v, Nv, gx
        else:
            x, Nx = z, Nz
        t_old, t = t, (math.sqrt(4 * t * t + 1) + 1) / 2
        q_old, q = q, eta * q + 1
        c = (eta * q_old * c + reached) / q
        y_old, g_old = y, g
        if monitor is not None:
            monitor(i, x)
        if i and _changes(x, old, x, old)[0] < tol**2 * _dot(x, x):
            break
    return x


def _implicit(x, normal, b, prior, iters: int) -> torch.Tensor:
    """``x``, the minimizer, with the derivative of one: of the residual
    ``N x - b + dg(x)`` with ``x`` held, through ``(N + d2g)^-1``."""
    residual = normal(x) - b + prior.gradient(x)
    if not residual.requires_grad:
        return x
    point = x.detach().requires_grad_()
    with torch.enable_grad():
        slope = prior.gradient(point)
    bend = _bending(slope, point)
    residual.register_hook(lambda w: _inverse(bend, normal, w, iters))
    return x - (residual - residual.detach())


def _bending(slope, point):
    """The derivative of ``slope``, a function of ``point``, times an image, added to an
    array."""

    def bend(p, into):
        into.add_(torch.autograd.grad(slope, point, p, retain_graph=True)[0])

    return bend


class _Upwards(Exception):
    """A direction along which the energy does not curve up."""


class _Bowl:
    """``N + d2g`` for conjugate gradients, which end where it is not positive."""

    def __init__(self, bend, normal) -> None:
        self.bend, self.normal = bend, normal

    def __call__(self, p, out):
        if isinstance(self.normal, float):  # a multiple, with no array for it
            torch.mul(p, self.normal, out=out)
        else:
            out.copy_(self.normal(p))
        self.bend(p, out)
        if _dot(p, out) <= 0:
            raise _Upwards
        return out

    def program_in(self, pool):
        """For the loop in C++, whose solution so far is what counts at the end."""
        self.solution = pool.buffers[0]
        made = _native.Program(self, pool)
        made.direct.add(0)  # it is given its output
        return made


def _inverses(bend, c: float, w, iters: int, spatial: int, tol: float = 1e-5):
    """``_inverse`` where the second derivative takes each image by itself, that of
    image ``k`` being ``bend(k)``: one after another, in the memory for one.  What is
    left of all together is within ``tol``, so a faint image takes fewer steps.  The
    result is on the host where a card has no room for it."""
    tol, w = max(tol, WITHIN.get()), w.resolve_conj()
    flat = w.reshape(-1, *w.shape[-spatial:])
    if len(flat) == 1:
        return _inverse(bend(0), c, w, iters, tol)
    sizes = [_norm(v) for v in flat]
    left = tol * math.hypot(*sizes) / math.sqrt(len(flat))
    away = _stream.apart(w, 1 + 4 / len(flat), w.device, [1]) > 0
    out = _native._room(w, w.device, w.shape, apart=away)
    for k, (v, into) in enumerate(zip(flat, out.view(flat.shape), strict=True)):
        if sizes[k] == 0:
            into.zero_()
        else:
            some = min(max(tol, left / sizes[k]), 0.1)
            into.copy_(_inverse(bend(k), c, v, iters, some))
    return _stream.fetched(out, w.device) if away else out


def _inverse(bend, normal, w, iters: int, tol: float = 1e-5):
    """``(N + d2g)^-1 w`` by conjugate gradients, ``N`` a function or a number, with the
    second derivative ``bend`` of ``g``.  That is linear over real numbers only, so the
    dot products are real.  A network leaves its weights' gradients out here.  In a
    gradient that is a sum of ever smaller terms, no more digits are taken than are
    asked for.  The result, which a step only adds to, waits on the host where a card
    has no room for it."""
    tol, system = max(tol, WITHIN.get()), _Bowl(bend, normal)
    with torch.no_grad(), images_only():
        if is_real(w) and solver_library(w.device.type, w.dtype == torch.float64):
            pairs = Pairs(w)

            def bent(p, into):
                bend(pairs.split(p), pairs.split(into))

            if not isinstance(normal, float):
                normal = pairs.function(normal)
            u = _inverse(bent, normal, pairs.join(w), iters, tol)
            return pairs.split(u)
        if _native.library(w) is None:
            return _inverse_in_python(system, w, iters, tol)
        apart = _stream.apart(w, 4, w.device, [1])
        try:
            u = _loops.cg(system, w, 0.0, None, iters, tol, 1, apart=apart)
        except _Upwards as end:
            u = system.solution
            end.__traceback__ = None  # it holds the arrays, and they hold it
        return u if u.device == w.device else _stream.fetched(u, w.device)


def _inverse_in_python(system, w, iters: int, tol: float):
    """The same in PyTorch: the reference, and for real images."""
    u, r, p, Ap = torch.zeros_like(w), w.clone(), w.clone(), torch.empty_like(w)
    size = first = _dot(r, r)
    for _ in range(iters):
        try:
            system(p, Ap)
        except _Upwards:
            break
        step = size / _dot(p, Ap)
        u.add_(p, alpha=step)
        r.add_(Ap, alpha=-step)
        size, last = _dot(r, r), size
        if size <= tol**2 * first:
            break
        p.mul_(size / last).add_(r)
    return u


class _Proximal(Once):
    """``z``, the minimizer of ``g(z) + |z - v|^2 / (2 step)``, with its gradient by
    ``v``, ``step`` and what ``g`` learns.  It keeps ``z`` alone, in host memory where
    that is a large one of a card, and takes the gradient of ``g`` there again."""

    @staticmethod
    def forward(ctx, prior, iters, z, v, step, *learned):
        ctx.prior, ctx.iters, ctx.step, ctx.device = prior, iters, float(step), z.device
        ctx.like = step.new_empty(()) if isinstance(step, torch.Tensor) else None
        ctx.aside = _stream.aside(z)
        # What is learned too, so that PyTorch notices if it has changed by then.
        ctx.save_for_backward(None if ctx.aside is not None else z, *learned)
        return z.view_as(z)

    @staticmethod
    def backward(ctx, w):
        z, *learned = ctx.saved_tensors
        c, wants = 1.0 / ctx.step, list(ctx.needs_input_grad[3:])
        if not learning():
            wants[1:] = [False] * (len(wants) - 1)
        some = [t for t, on in zip(learned, wants[2:], strict=True) if on]
        there = ctx.aside if z is None else z  # planes of it cross as they are needed
        made, by_step = (), None
        # z - v = -step dg(z), of which ``step`` moves the solution.
        if bend := ctx.prior._bending(there, ctx.device):
            u = _inverses(bend, c, w, ctx.iters, ctx.prior.spatial)
            if any(wants[1:]):
                with torch.enable_grad():
                    value = ctx.prior._along(there, u.detach(), ctx.device)
                by_step = -c * float(value) if wants[1] else None
                made = torch.autograd.grad(value, some) if some else ()
        else:
            here = _stream.fetched(there, ctx.device) if z is None else z
            point = here.detach().requires_grad_()
            with torch.enable_grad():
                slope = ctx.prior.gradient(point)
            slant = slope.detach() if wants[1] else None
            slope = torch.autograd.graph.get_gradient_edge(slope)
            u = _inverse(_bending(slope, point), c, w, ctx.iters)
            by_step = -c * _dot(u, slant) if wants[1] else None
            made = torch.autograd.grad(slope, some, u) if some else ()
        made = iter(made)
        by_step = None if by_step is None else ctx.like.new_tensor(by_step)
        return (
            *(None, None, None, u.mul_(c) if wants[0] else None, by_step),
            *(next(made).neg() if on else None for on in wants[2:]),
        )


def _norm(x) -> float:
    return math.sqrt(_dot(x, x))


def _descend(prior, v, c, bounds, iters, tol, start=None):
    """The minimizer of ``g(z) + c/2 |z - v|^2`` where the second derivative of ``g`` is
    known to lie within ``bounds`` and the sum is convex, to ``tol`` of its norm: steps
    along the gradient of Barzilai and Borwein's lengths, one gradient each and no
    energy.  Arrays the size of ``v``: 3, and one for a moment.

    ``v`` is a good start, since ``z`` is ``v`` less a small multiple of a gradient, and
    so is the first step, ``1 / c``.  ADMM's image is a better ``start``.  The gradient
    of the sum, over the least second derivative, is no less than the distance to the
    minimizer: that ends it, or that the last five steps were all that short, as
    ``nmapg`` ends.  In C++ too, as above."""
    low, high = c + bounds[0], c + bounds[1]
    if is_real(v) and solver_library(v.device.type, v.dtype == torch.float64):
        pairs = Pairs(v)
        given = c, pairs.join(v), Smooth(prior, pairs)
        start = None if start is None else pairs.join(start)
        return pairs.split(
            _native.smooth(*given, start, iters, tol, bounds=(low, high))
        )
    if _native.library(v) is not None:
        return _native.smooth(c, v, prior, start, iters, tol, bounds=(low, high))
    z = (v if start is None else start).clone()
    short = 0  # how many short steps in a row
    step, r, size = 1.0 / c, None, math.inf
    for _ in range(iters):
        new = prior._both(z)[1]
        if r is not None or start is not None:  # else z is v
            new.add_(z, alpha=c).sub_(v, alpha=c)
        last, size = size, _norm(new)
        enough = tol * _norm(z)
        if size <= low * enough or short == 5:
            break
        if size > 2 * last and step > 1 / high:  # too far: part of the way back
            size, new, shorter = last, None, max(step / 4, 1 / high)
            z.add_(r, alpha=step - shorter)
            step = shorter
            continue
        if r is not None:
            along = -_dot(r, new) + last * last  # of r and r - new
            change = size * size + 2 * along - last * last
            step *= along / change if along > 0 and change > 0 else 0.0
            step = min(max(step, 1 / high), 1 / low)
        r, new = new, None
        z.add_(r, alpha=-step)
        short = short + 1 if step * size <= enough else 0
    return z


def proximal(prior, v, step, iters: int = 100, tol: float = 1e-4) -> torch.Tensor:
    """``argmin_z g(z) + ||z - v||^2 / (2 step)``."""
    if isinstance(step, torch.Tensor):
        step = step if recorded(step) else float(step)

    def scaled(p):
        return p / step

    if not torch.any(v):
        return v
    c, weight = 1.0 / plain(step), plain(prior.weight)
    bounds = getattr(prior.net, "curvature", None)
    bounds = None if bounds is None else [weight * b for b in bounds()]
    with torch.no_grad():
        if bounds is not None and c + bounds[0] > 0:
            start = _native.nearby(prior, v)
            z = _descend(prior, v, c, bounds, iters, tol, start)
        else:  # which ends where its steps are short: from nearby, too early
            z = _nmapg(c, v, prior, None, iters, tol, None, None)
    if not torch.is_grad_enabled():
        return z
    learned = [prior.weight, prior.sigma, *prior.net.parameters()]
    learned = [t for t in learned if isinstance(t, torch.Tensor) and recorded(t)]
    if not (learned or recorded(v, step)):
        return z
    if fwAD._current_level < 0 and all(
        isinstance(t, torch.nn.Parameter) for t in prior.net.parameters()
    ):
        return _Proximal.apply(prior, iters, z, v, step, *learned)
    # Weights that ``torch.func.functional_call`` put there are gone by then.
    return _implicit(z, scaled, v / step, prior, iters)
