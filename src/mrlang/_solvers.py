"""Iterative solvers on compiled operators.

The loops are C++ (``runtime/solvers.h``, through ``_native``): they call
compiled kernels directly and come back to Python only for what has no
compiled form, which ``solver_plan`` lists.  Scalars stay on the device:
nothing reads a value back per iteration (which would make a GPU wait),
except the stopping tests, which run only when a tolerance is asked for (in
``cg`` and ``fista`` every ``check`` iterations), and ADMM's residuals.  The
same loops in PyTorch serve devices without the module, and test it.

All of them are differentiable, by one more run of the same solver
(``_autograd`` has the rules); that assumes they have converged.  For a few
fixed iterations, as in unrolled networks, use the steps of ``_blocks``.

``cg``, ``fista`` and ``admm`` follow ``conjgrad``, ``fista`` (BART
``src/iter/italgos.c``) and ``admm`` (``src/iter/admm.c``), with
the defaults of ``src/iter/iter.c``; the names of the options are bartorch's.
src/tests/test_against_bartorch.py compares the iterates.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence

import torch

from . import (
    _call,
    _each,
    _items,
    _layout,
    _loops,
    _native,
    _origin,
    _places,
    _precond,
    _stream,
)
from ._apply import _leading
from ._autograd import (
    Linearized,
    ProximalSolution,
    ShiftedSolution,
    Solution,
    WeightedSolution,
    apart,
    live,
    plain,
    recorded,
    tracked,
)
from ._carried import WITHIN
from ._field import Strained
from ._linop import Gradient, LinearOperator, real_images
from ._norms import above
from ._real import Pairs, halved, in_complex, is_real, norm
from ._rewrite import _plain
from ._runtime import solver_library

Operator = Callable[[torch.Tensor], torch.Tensor]


def _above_rounding(tol: float, b: torch.Tensor, units: float = 1.0) -> float:
    """The tolerance of a linear solve, at least so many units in the last place of
    ``b``."""
    kept = b.dtype if b.dtype.is_floating_point or b.dtype.is_complex else torch.float32
    return max(float(tol), units * torch.finfo(kept).eps)


#: What rounding leaves of the residual where nothing regularizes a system, in units in
#: the last place: ``ROUNDING`` in runtime/common/passes.h.  Going on may be harmful.
_NOISE = 4.0


def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.vdot(a.flatten(), b.flatten()).real


def _ratio(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a / b, and zero once either has underflowed (a converged system), on the
    device.  As ``ratio`` in runtime/common/passes.h."""
    least = torch.finfo(a.dtype).tiny / torch.finfo(a.dtype).eps
    return torch.where((a > least) & (b > least), a / b, torch.zeros_like(a))


def _in_turns(solver):
    """``solver``, sharing the card (``_stream.sharing``) where it takes turns with a
    prior from outside, or where a gradient will be asked for."""

    @functools.wraps(solver)
    def run(normal, b, *args, **how):
        priors = args[0] if args else how.get("priors", how.get("prior", ()))
        priors = priors if isinstance(priors, list | tuple) else [priors]
        # Batched duals cannot be unpacked to inspect tangent presence.
        # Conservatively share during transforms, including forward-only AD.
        recorded = torch._C._are_functorch_transforms_active() or (
            torch.is_grad_enabled()
            and (_moves(normal) or any(map(tracked, (b, *args, *how.values()))))
        )
        with _stream.sharing(recorded or not all(map(_library_prior, priors))):
            return solver(normal, b, *args, **how)

    return run


@apart
@_in_turns
def cg(
    normal: Operator,
    b: torch.Tensor,
    *,
    lam: float | torch.Tensor = 0.0,
    x0: torch.Tensor | None = None,
    iters: int = 30,
    tol: float = 0.0,
    check: int = 5,
    precond=None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Conjugate gradients for ``(N + lam I) x = b`` with ``N`` Hermitian
    positive semi-definite, typically ``A.N`` and ``b = A.H(y)``.

    Stops after ``iters`` iterations or, tested every ``check`` iterations,
    when the residual norm falls below ``tol`` times the norm of ``b``, or below
    what rounding leaves of it: steps after that one add nothing, and where the
    system is singular they grow without bound.  At least one step is always taken.
    Besides ``x`` it holds three vectors of the size of ``b``.

    ``b`` may have more axes in front than ``N`` takes, such as the frames of
    a time series: every entry is solved for by itself, in the working memory of
    one.

    ``precond`` is a preconditioner, ``mr.Circulant(A)`` or any positive
    definite operator near the inverse of ``N + lam I``, up to a factor.  It
    changes how fast the solution is reached, not the solution, and gets no
    gradient.  One vector more is held.

    ``device`` is where the solve runs, by default where ``b`` is; the
    solution returns to where ``b`` is.  With ``b`` in host memory and
    ``device="cuda"`` only ``x`` and the vectors of the loop are on the card.
    On a card that is short of memory (see ``mr.memory``) ``x``, and then the
    residual, stay in page-locked host memory instead, where the card reaches
    them: each step then moves them across, and the operator never waits for
    more than that.  The numbers are the same.

    The loop is C++ (``runtime/solvers.h``); operators without a compiled form
    are called back in Python.  The result is differentiable in ``b``, in
    ``lam``, and in what ``normal`` depends on (coil maps, a trajectory, ...).
    The gradient is that of the solution of the system, not of the
    iterations: it takes one more solve with the same settings, stores no
    iterates, and is as accurate as the two solves have converged.
    ``x0`` gets no gradient. With a positive real scalar ``lam``, second
    derivatives in ``b`` and ``lam`` are available for fixed linear operators.
    For complex images on the solve device, this also covers learned
    full-precision Multiply, Diagonal, Coils, Matrices and Mix weights in
    recorded sums, products and blocks. Packed Mix requires a real diagonal and
    expands stored locations and triangles for differentiation. Leading
    batch axes share the weights.
    Recording the gradient keeps intermediate factor images for every entry.
    These derivatives assume converged solves. Other trainable operators,
    callable normals and unshifted systems support first derivatives only.

    For float32 or complex64 CPU or CUDA right hand sides, torch.func.grad and
    torch.func.jvp support the positive-shift systems above with default
    x0 and device, optionally with a fixed linear preconditioner.
    vmap supports independent right hand sides and scalar shifts sharing
    a single operator and preconditioner. Each transformed primal or
    sensitivity solve uses an extra normal application per image to check
    its relative residual against the larger of the solve tolerance and
    32 single-precision epsilons. Failure raises RuntimeError. Use cg_steps
    to differentiate a prescribed number of iterations.
    """
    if torch._C._are_functorch_transforms_active():
        from ._func_cg import transformed

        if x0 is not None or device is not None:
            raise NotImplementedError("torch.func CG requires default start and device")
        return transformed(
            normal, b, lam, iters=iters, tol=tol, check=check, precond=precond
        )
    # no_grad does not disable forward AD. Use the same implicit tangent
    # rule, dropping any reverse graph before returning to the caller.
    fw = torch.autograd.forward_ad
    if (
        not torch.is_grad_enabled()
        and fw._current_level >= 0
        and fw._is_fwd_grad_enabled()
        and isinstance(normal, LinearOperator)
    ):
        with torch.enable_grad():
            result = cg(
                normal,
                b,
                lam=lam,
                x0=x0,
                iters=iters,
                tol=tol,
                check=check,
                precond=precond,
                device=device,
            )
        return result.clone()
    given = plain(lam)
    tol = _above_rounding(tol, b, 1.0 if given else _NOISE)
    moves = torch.is_grad_enabled() and _moves(normal)
    # Bound for where it is applied: the shape alone, no copy of b.
    like = b if device is None else b.new_empty(1, device=device).expand(b.shape)
    if isinstance(normal, LinearOperator) and _leading(normal, b) is not None:
        like = like.reshape(-1, *normal.ishape)[0]  # entry by entry (_cg)
    precond = _precond.bind(precond, (), like)
    settings = {"iters": iters, "tol": tol, "check": check, "precond": precond}
    settings["device"] = device
    with torch.no_grad():
        noise = _above_rounding(0, b, _NOISE) / tol
        x = _cg(normal, b, given, x0, **settings, noise=noise)
    if not torch.is_grad_enabled():
        return x
    if not moves and 0 < given < math.inf and (tracked(b) or tracked(lam)):
        shift = lam if isinstance(lam, torch.Tensor) else None
        if shift is None or (shift.ndim == 0 and shift.is_floating_point()):

            def shifted(g, value):
                how = settings | {"tol": max(tol, WITHIN.get())}
                return cg(normal, g, lam=given if value is None else value, **how)

            return ShiftedSolution.apply(b, shift, x, shifted)

    # dx = (N + lam)^-1 (db - dN x - dlam x): the residual at the solution
    # carries every dependence, and the solve is applied to its derivative.
    source = _source(normal, b, x, moves, device)
    if tracked(lam):
        source = source - lam * x
    if not tracked(source):
        return x
    real = None if given else real_images(normal)

    def solve(g):
        how = settings | {"tol": max(tol, WITHIN.get())}
        return cg(normal, g if real is None else real(g), lam=given, **how)

    if (
        moves
        and isinstance(normal, LinearOperator)
        and 0 < given < math.inf
        and b.is_complex()
        and (tuple(b.shape) == normal.ishape or _leading(normal, b) is not None)
        and (device is None or torch.device(device) == b.device)
        and (
            not isinstance(lam, torch.Tensor)
            or (lam.ndim == 0 and lam.is_floating_point())
        )
    ):
        apply, weights = _weighted_normal(normal)
        if apply is not None and weights:

            def adjoint(g):
                how = settings | {"tol": max(tol, WITHIN.get())}
                return cg(normal, g, lam=lam, **how)

            shift = lam if isinstance(lam, torch.Tensor) else None
            return WeightedSolution.apply(source, b, shift, x, adjoint, apply, *weights)
    return Solution.apply(source, x, solve)


def square(normal) -> None:
    """Refuses an encoding where its normal operator belongs: the solvers' arrays are
    of one size, and its samples do not fit there."""
    if isinstance(normal, LinearOperator) and normal.ishape != normal.oshape:
        raise ValueError(
            f"solvers take the normal operator, A.N with A.H(y): this one makes "
            f"{tuple(normal.oshape)} from {tuple(normal.ishape)}"
        )
    if isinstance(normal, LinearOperator):
        _origin.renew(normal)


def _fitted(normal, b: torch.Tensor):
    """``normal`` as it applies to images like ``b``.  With more axes in front
    than its own (frames, repetitions) it runs over their entries, as when it is
    called; the solvers' loops know an operator by one entry's size."""
    square(normal)
    if not isinstance(normal, LinearOperator) or tuple(b.shape) == normal.ishape:
        return normal
    if _leading(normal, b) is None:
        raise ValueError(
            f"the normal operator takes images of {normal.ishape}, alone or with "
            f"more axes in front, not {tuple(b.shape)}"
        )
    return lambda x: normal(x)


def _penalised(normal, b, G, rho, x0, settings, precond=None) -> torch.Tensor:
    """ADMM's linear system, ``(N + rho sum_j G_j^H G_j) x = b``, differentiable
    in ``b``, in ``rho`` and in what a function ``normal`` depends on."""
    moves = torch.is_grad_enabled() and _moves(normal)
    value, identities = plain(rho), sum(g is None for g in G)
    terms = [g.N for g in G if g is not None]
    if isinstance(normal, LinearOperator):
        system = normal
        for term in terms:
            system = system + value * term
    else:

        def system(v):
            return sum((value * term(v) for term in terms), start=normal(v))

    def solve(g, start=None):
        with torch.no_grad(), _stream.sharing():
            at = None if precond is None else _At(precond, value)
            return _cg(system, g, value * identities, start, **settings, precond=at)

    x = solve(b, x0)
    if not torch.is_grad_enabled():
        return x
    source = _source(normal, b, x, moves)
    if tracked(rho):
        source = source - rho * sum((t(x) for t in terms), start=identities * x)
    if not tracked(source):
        return x
    real = None if identities else real_images(normal)
    return Solution.apply(
        source, x, solve if real is None else lambda g: solve(real(g))
    )


def _moves(normal) -> bool:
    """Whether a derivative may reach something ``normal`` is made of."""
    return not isinstance(normal, LinearOperator) or live(normal)


def _reaches(normal, b, priors) -> bool:
    """Whether a derivative may be asked for of a solve with these."""
    return tracked(b) or _moves(normal) or not all(map(_fixed, priors))


def _weighted_normal(normal):
    """Expose the learned multipliers of a recorded sum or product as inputs.

    Distinguish each occurrence, including both sides of C.H @ K @ C.
    Autograd accumulates their partials onto shared tensors. Fixed factors
    keep using their ordinary operator calls.
    """
    from ._algebra import _Block, _part
    from ._linop import Coils, Diagonal, Matrices, Mix, Multiply, _Adjoint

    weights = []

    def visit(op):
        if not live(op):
            return lambda x, values: op(x)
        kind, parts = op.__dict__.get("_written", (None, ()))
        if kind == "sum":
            terms = [(a, visit(t)) for a, t in parts]
            if any(f is None for _, f in terms):
                return None
            return lambda x, values: sum(a * f(x, values) for a, f in terms)
        if kind == "product":
            factors = [visit(t) for t in reversed(parts)]
            if None in factors:
                return None

            def product(x, values):
                for f in factors:
                    x = f(x, values)
                return x

            return product
        if kind is not None:
            return None
        if type(op) is _Block:
            terms = [(a, visit(t)) for a, t in op.terms]
            if any(f is None for _, f in terms):
                return None

            def block(x, values):
                # Native blocks write into views. Assemble differentiable
                # outputs functionally so nested transforms can batch them.
                ys = [
                    a * f(_part(x, op.iaxis, op.inew, part), values)
                    for (a, f), part in zip(terms, op._iparts, strict=True)
                ]
                if op.oaxis is None:
                    return sum(ys)
                join = torch.stack if op.onew else torch.cat
                return join(ys, dim=op.oaxis)

            return block
        adjoint = isinstance(op, _Adjoint)
        factor = op.op if adjoint else op
        if type(factor) not in (Matrices, Mix) and (
            type(factor) not in (Multiply, Diagonal, Coils) or factor.pairs
        ):
            return None
        weight = factor.__dict__.get("_live")
        if weight is None or factor.weights.dtype == torch.bfloat16:
            return None
        index = len(weights)
        weights.append(weight)
        return lambda x, values: factor._weighted(x, adjoint, values[index])

    apply = visit(normal)
    if apply is None:
        return None, ()

    def evaluate(x, values):
        if tuple(x.shape) == normal.ishape:
            return apply(x, values)
        # Keep the factor axes local to each image, especially for matrices
        # and adjoint coil sums. Each entry contributes to the same partial.
        flat = x.reshape(-1, *normal.ishape)
        return torch.stack([apply(v, values) for v in flat]).reshape_as(x)

    return evaluate, weights


def _source(normal, b, x, moves: bool, device=None) -> torch.Tensor:
    """``b``, less what ``normal(x)`` adds to its derivatives at fixed x."""
    if moves:
        image = normal(x if device is None else x.to(device))
        if tracked(image):
            return b - image.to(b.device)
    return b


class _At:
    """A preconditioner for the terms of ADMM at one ``rho``."""

    def __init__(self, bound, rho: float) -> None:
        self.bound, self.rho, self.op = bound, rho, bound.op

    def set(self, _rho: float, lam: float) -> None:
        self.bound.set(self.rho, lam)


def _cg(
    normal,
    b,
    lam,
    x0,
    iters,
    tol,
    check,
    precond=None,
    device=None,
    noise=0.0,
    *,
    ordered=None,
) -> torch.Tensor:
    """``noise`` is what rounding leaves of the residual, as a share of ``tol``: of a
    part of the image, whose tolerance is made from the whole, it is that of the whole.
    """
    device = b.device if device is None else _stream._device(torch.device(device))
    stack = _places.images(normal, [], b)
    if stack is None:
        normal = _fitted(normal, b)
    one, count, x0 = _places.first(stack, b, x0)
    here = _where(b) == device == b.device
    if precond is None and stack is None and here:
        x = _cg_of_pairs(normal, b, lam, x0, iters, tol, check, noise)
        if x is not None:
            return x
    if precond is None and not _is_real(normal):
        at = _where(b) if device == b.device else device
        iteration = functools.partial(_loops.place_linear, x0 is not None, iters)
        parts = _places.plan(normal, [], one, at, iters * count, 4, iteration=iteration)
        if parts is not None:

            def run(N, b, _, x0, launch):
                placed = _loops.on_parts(parts, iteration)
                _loops.cg(
                    N,
                    b,
                    lam,
                    x0,
                    iters,
                    tol,
                    check,
                    launch=launch,
                    noise=noise,
                    placed=placed,
                )

            def part(N, b, _, x0, tol):
                return _cg(N, b, lam, x0, iters, tol, check, noise=noise)

            return _each.over(parts, "cg", run, part, b, stack, x0, tol)
        laid = _layout.plan(normal, [], one, device, iters * count)
        if laid is not None:

            layout = _loops.ordered(laid[0], one, [])

            def turned(N, _, b, x0):
                return _cg(
                    N,
                    b,
                    lam,
                    x0,
                    iters,
                    tol,
                    check,
                    device=device,
                    noise=noise,
                    ordered=layout,
                )

            if stack is None:
                return _layout.solved(laid, turned, b, x0)
            each = functools.partial(_layout.solved, laid, turned)
            return _places.each(each, [], stack, x0).view(b.shape)
    if stack is not None:
        # Images that have nothing to do with one another, each with the steps
        # that suit it, in the working memory of one.
        def alone(b, x0):
            return _cg(normal, b, lam, x0, iters, tol, check, precond, device, noise)

        return _places.each(alone, [], stack, x0).view(b.shape)
    # x, r, p and q, and z.
    vectors = 4 + _stream.to_come(b, normal)
    args = (normal, b, lam, x0, iters, tol, check, precond)
    if is_real(b) and solver_library(device.type, b.dtype == torch.float64):
        if isinstance(normal, LinearOperator):  # the solution is complex
            x0 = None if x0 is None else x0 + 0j
            more = lam, x0, iters, tol, check, precond, device, noise
            return _cg(normal, b + 0j, *more)
        if precond is None:
            pairs = Pairs(b)
            given = pairs.function(normal), pairs.join(b), lam
            start = None if x0 is None else pairs.join(x0)
            x = _cg(*given, start, iters, tol, check, None, device, noise)
            return pairs.split(x)
    if _native.library(b, device) is None:
        with _stream.reserve(b, vectors, device):
            if device == b.device:
                return _cg_in_python(*args, noise=noise)
            args = (normal, b.to(device), lam, _to(x0, device), *args[4:])
            return _cg_in_python(*args, noise=noise).to(b.device)
    # The preconditioner reads r, so r is not apart from it.
    parts = [1] * (2 if precond is None else 1)
    apart = _stream.apart(b, vectors, device, parts, _stream.needed(normal, device))
    with _stream.reserve(b, vectors - apart, device):
        placed = None
        if ordered is not None and precond is None and tuple(b.shape) == ordered.image:
            placed = iteration(ordered, ordered.size)
        x = _loops.cg(*args, device=device, apart=apart, noise=noise, placed=placed)
    return _native.home(x, b.device)


#: Where solves for real images go in pairs whatever the encoding.  Processors go a few
#: places at a time instead, but for filters in k-space.
PAIRED = ("cuda",)


def _halved(normal, device):
    """``normal`` on the pairs of an image that is known to be real, or None."""
    return halved(normal, device, filters=device.type not in PAIRED)


def _dropping(N):
    """The product inside ``N``, which is that on the pairs of a real image, for
    conjugate gradients on the whole image that drop the imaginary part as they read it
    (``Program::is_real`` in runtime/solvers.h).  So the product needs no pass before it
    and none behind, and its last store takes sums of the solver's.  None where there is
    a phase, or a kernel of its own for pairs."""
    inside = N.__dict__.get("_inside")
    if inside is None:
        return None
    # A mark of its own, as the operator serves complex images too; and the plans and
    # trials of that operator.
    made = object.__new__(type(inside))
    made.__dict__ = inside.__dict__ | {"_is_real": True}
    made._keeps = inside._kept
    return made


def _without_constraint(normal, prior, b, x0):
    """``normal`` for FISTA, without the passes of its own that keep a real image real
    where the loop can do that (``_dropping``)."""
    if b.device.type not in PAIRED or b.dtype != torch.complex64:
        return normal
    if not _stays_real(prior) or (N := _halved(normal, b.device)) is None:
        return normal
    if any(bool(v.imag.any()) for v in (b, x0) if v is not None):
        return normal
    return _dropping(N) or normal


def _is_real(normal) -> bool:
    return getattr(normal, "_is_real", False)


def _stays_real(prior) -> bool:
    """Whether the prior's step, and what it looks at, are real for a real image."""
    from . import priors as P

    known = P.TotalVariation, P.TotalGeneralizedVariation, P.Wavelet
    return type(prior) in (*known, P.L1, P.L2, P.NonNegative, P.RealAbove)


def _whole_or_pairs(priors, balance, b) -> bool:
    """Whether ADMM for a real image goes whole: on pairs the product takes two volumes
    beside arrays of half the size.  So that is all that pairs save: half the duals,
    for two passes more in every product (A40, 192^3, 8 coils, total variation: 40 ms an
    iteration for 32, 284 MiB for 298).  Not where a budget is set by hand."""
    duals = 0.0
    for p in priors:
        G = p.transform(tuple(b.shape))
        n = b.numel() if G is None else math.prod(G.oshape)
        duals += n / (2 if _native.halved(p, G, balance, b, True) else 1)
    by_hand = _stream._SETTINGS.get().budget is not None
    return not by_hand and duals <= 2 * b.numel()


def _in_pairs(normal, b, x0, priors, balance, auto: bool, device):
    """ADMM's operator, right-hand side and start for an image that is known to be real,
    on its pairs with the way back to that image, or whole (``_dropping``) and None; or
    None for others."""
    if b.device != device or b.dtype != torch.complex64:
        return None
    if _native.library(b, device) is None or (auto and _precond.held(normal, b)):
        return None
    N = _halved(normal, device)
    if N is None:
        return None
    given = x0[0] if isinstance(x0, list) else x0  # in a list: ours to use up
    if any(bool(v.imag.any()) for v in (b, given) if v is not None):
        return None
    like = b.new_empty(1).expand(N.ishape)
    paired = all(
        _native.in_pairs(p, p.transform(N.ishape), balance, like) for p in priors
    )
    if all(map(_stays_real, priors)) and (
        not paired or _whole_or_pairs(priors, balance, b)
    ):
        whole = _dropping(N)
        if whole is not None:
            return whole, b, x0, None
    if not paired:
        return None
    pairs = Pairs(b.real)
    start = None
    if given is not None:
        start = [pairs.join(given.real).view(N.ishape)]
        if isinstance(x0, list):
            x0.clear()

    def image(x):
        return _complex_of(pairs, x, b)

    return N, pairs.join(b.real).view(N.ishape), start, image


def _turned_real(normal, b, x0, priors, how: dict, device):
    """``admm`` for an image that is known to be real, with the axes in the order that
    the planes of its kernel lie in on a card, which other solves take as well; the
    pairs are those along the last axis of that order.  None where it does not turn."""
    if (
        device.type not in PAIRED
        or b.device != device
        or _halved(normal, device) is None
    ):
        return None
    given = x0[0] if isinstance(x0, list) else x0
    with _layout.Lending(priors, [b, given], None) as lend:
        products = how["iters"] * _inner(how["cg_iters"], None, 0.0, None)["iters"]
        laid = _layout.plan(normal, priors, b, device, products, lend=lend)
        if laid is None:
            return None
        order, moved = laid
        start = None if given is None else order.there(given)
        if isinstance(x0, list):  # ours to use up
            x0.clear()
            start = [start]
        return order.back(admm(order.normal, order.there(b), moved, x0=start, **how))


def _complex_of(pairs: Pairs, x: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """The image in the pairs ``x``, complex as ``like``."""
    out = torch.zeros_like(like, memory_format=torch.contiguous_format)
    out.real.copy_(pairs.split(x.view(-1)))
    return out


def _cg_of_pairs(normal, b, lam, x0, *more) -> torch.Tensor | None:
    """``_cg`` for an image that is known to be real, with arrays of half the size;
    None for others."""
    if b.dtype != torch.complex64:
        return None
    N = _halved(normal, b.device)
    if N is None or any(bool(v.imag.any()) for v in (b, x0) if v is not None):
        return None
    whole = None if _native.library(b, b.device) is None else _dropping(N)
    if whole is not None:  # four volumes either way
        iters, tol, check, noise = more
        return _cg(whole, b, lam, x0, iters, tol, check, noise=noise)
    pairs = Pairs(b.real)
    start = None if x0 is None else pairs.join(x0.real).view(N.ishape)
    iters, tol, check, noise = more
    given = pairs.join(b.real).view(N.ishape), lam, start, iters, tol, check
    return _complex_of(pairs, _cg(N, *given, noise=noise), b)


def _where(b: torch.Tensor) -> torch.device:
    """Where the operators run: ``mr.memory(device=...)``, or where ``b`` is."""
    asked = _stream._SETTINGS.get().device
    return b.device if asked is None else torch.device(asked)


def _to(x: torch.Tensor | None, device) -> torch.Tensor | None:
    return None if x is None else x.to(device)


def _cg_in_python(
    normal,
    b,
    lam,
    x0,
    iters,
    tol,
    check,
    precond=None,
    drop=0.0,
    noise=0.0,
    *,
    consume=False,
):
    """The same loop in PyTorch: for devices without the native module."""
    if consume:
        _loops._check_donation(b, x0, precond, b.device, 0)
    if x0 is None:
        x = torch.zeros_like(b)
        # A private correction can donate b. The stopping threshold
        # below reads its original norm before the first update.
        r = b if consume else b.clone()
    else:
        x = x0.clone()
        r = b - normal(x)
        if lam:
            r.sub_(x, alpha=lam)
    if precond is not None:
        precond.set(0.0, lam)
    z = r if precond is None else precond.op(r)
    p = z.clone()
    rs = _dot(r, z)
    # Nothing regularizes it: further steps are rounding, and may be long.
    least = 0.0 if lam else _above_rounding(noise * tol, b, _NOISE) ** 2 * _dot(b, b)
    stop = (tol * torch.linalg.vector_norm(b)) ** 2 if tol > 0 else None
    if drop:
        left = drop**2 * _dot(r, r)
        stop = left if stop is None else torch.maximum(stop, left)
    for i in range(iters):
        q = normal(p)
        if lam:
            q.add_(p, alpha=lam)
        alpha = _ratio(rs, _dot(p, q))
        x.addcmul_(p, alpha)
        r.addcmul_(q, -alpha)
        del q
        size = _dot(r, r)
        # After the step, as in BART: a warm start always moves at least once,
        # which ADMM needs to keep going.
        if stop is not None and (i + 1) % check == 0 and bool(size <= stop):
            break
        if bool(size <= least):
            break
        z = r if precond is None else precond.op(r)
        rs_new = size if precond is None else _dot(r, z)
        p.mul_(_ratio(rs_new, rs)).add_(z)
        rs = rs_new
    return x


def solver_plan(normal: Operator, priors, like: torch.Tensor) -> str:
    """What ``cg`` (``priors=None``), ``fista`` or ``admm`` will run for data
    like ``like``: which operators and proximal steps the C++ loop calls
    directly, and for which it comes back to Python, and why."""
    if priors is None:
        priors = []
    elif hasattr(priors, "prox") or callable(priors):
        priors = [priors]
    with _stream.reserve(like, 2 + 2 * len(priors) + 2), torch.no_grad():
        return _native.describe(_fitted(normal, like), priors, like)


#: Products with the operator that ``max_eig`` takes for a step size.
EIG_ITERS = 12


@apart
def kept(normal, key: tuple, make: Callable[[], float]) -> float:
    """What ``make`` finds out about ``normal`` in a dozen products, for the next solve
    with it: another ``b``, weight or prior, or the solve of a gradient."""
    if not isinstance(normal, LinearOperator) or live(normal):
        return make()
    held = [vars(_plain(f)[0]) for f in normal._factors()]
    if any(f.get("_refilled", False) for f in held):
        return make()  # its weights are those of another part by then
    # PyTorch counts what was written into a tensor: these are weights as they were.
    # A product may add some that it made of them: only those from before count.
    now = {
        (i, name): 0 if v.is_inference() else v._version
        for i, f in enumerate(held)
        for name, v in f.items()
        if isinstance(v, torch.Tensor)
    }
    found = normal._kept.setdefault("eigenvalues", {})
    value, then = found.get(key, (None, {}))
    if value is None or not then.items() <= now.items():
        value, _ = found[key] = make(), now
    return value


def max_eig(
    normal: Operator, like: torch.Tensor, iters: int = EIG_ITERS, seed: int = 0
) -> float:
    """The largest eigenvalue of a Hermitian positive semi-definite operator,
    by Lanczos' method from a random vector shaped like ``like``: the scalars
    of ``iters`` steps of conjugate gradients.  The step of a proximal
    gradient method is one over it.  Like power iteration (BART's
    ``estimate_maxeigenval``) it stays below, but 12 products come closer
    than 30 of that (at most 1.4 % below against 3.7 % over Cartesian, radial
    and subspace encodings)."""
    return _top(normal, like, iters, seed)


def top(normal: Operator, like: torch.Tensor) -> float:
    """What a step size is one over: ``max_eig``, or, if the weights of ``normal`` tell
    one, a number that is not below the largest eigenvalue and at most ``CLOSE`` times
    it.  Then two or three products mostly do in place of a dozen."""
    return _top(normal, like, most=above(normal))


#: As in runtime/solvers.h.
CLOSE = 1.05


def _start(like: torch.Tensor, seed: int = 0, most: float = 0.0) -> torch.Tensor:
    """What the search begins with: noise, and with a bound the smooth image too that
    comes close to it wherever the centre was sampled."""
    r = _native.noise(like, seed)
    return r.mul_(0.3).add_(1.0) if most > 0 else r


def _top(normal, like, iters: int = EIG_ITERS, seed: int = 0, most: float = 0.0):
    if is_real(like) and isinstance(normal, LinearOperator):
        like = like + 0j  # what it makes of a real image may be complex
    r = _start(like, seed, most)
    normal = _fitted(normal, like)
    with _stream.reserve(like, 3), torch.no_grad():
        if is_real(like):
            pairs = Pairs(like)
            few = pairs.join(r)
            if _native.library(few) is not None:
                return _native.lanczos(pairs.function(normal), few, iters, most)
        if _native.library(like) is not None:
            return _native.lanczos(normal, r, iters, most)
        r = normal(r).contiguous()  # nothing that the operator takes to zero
        p, old, kept = r.clone(), float(_dot(r, r)), 0.0
        diagonal, beside, first = [], [], old
        for _ in range(max(iters, 2) - 1):
            q = normal(p)
            pq = float(_dot(p, q))
            if not (pq > 0 and old > 0):
                break
            r.sub_(q, alpha=old / pq)
            fresh = float(_dot(r, r))
            beta, over = fresh / old, pq / old
            diagonal.append(over + kept)
            if most > 0 and CLOSE * _tridiagonal(diagonal, beside) >= most:
                return most
            beside.append(math.sqrt(beta) * over)
            kept, old = beta * over, fresh
            if fresh < 1e-10 * first:  # solved: what follows is rounding
                break
            p.mul_(beta).add_(r)
    return _tridiagonal(diagonal, beside[:-1]) if diagonal else 0.0


def _tridiagonal(diagonal: list[float], beside: list[float]) -> float:
    """The largest eigenvalue of a small matrix."""
    T = torch.diag(torch.tensor(diagonal, dtype=torch.float64))
    e = torch.tensor(beside, dtype=torch.float64)
    T += torch.diag(e, 1) + torch.diag(e, -1)
    return float(torch.linalg.eigvalsh(T)[-1])


def _largest(parts, normal) -> float:
    """``top`` of a solve with ``normal`` taken apart: the largest over its parts."""
    most = above(normal)
    start = functools.partial(_start, most=most)
    found = _each.largest(parts, EIG_ITERS, start, most)
    if found is None:
        found = parts.largest(functools.partial(_top, most=most))
    return found


def soft_threshold(
    x: torch.Tensor,
    t: float,
    joint_axes: tuple[int, ...] = (),
    where: torch.Tensor | None = None,
) -> torch.Tensor:
    """Shrink the magnitude of every (complex) entry by ``t``: the proximal
    operator of ``t * ||x||_1``.  Entries along ``joint_axes`` share one
    magnitude, their 2-norm, and are shrunk together.  ``where``: factors from 0 to 1
    that broadcast with ``x``, for a threshold that differs from place to place.
    Works in place unless recording a gradient or propagating a tangent.
    At a positive threshold, zero groups have zero first and second
    derivatives. The threshold boundary itself is nonsmooth."""
    if t <= 0:
        return x
    # no_grad leaves forward AD enabled. The native in-place kernel
    # updates only the primal and would leave the input tangent unchanged.
    fw = torch.autograd.forward_ad
    dual = fw._current_level >= 0 and any(
        fw.unpack_dual(v).tangent is not None
        for v in (x, t, where)
        if isinstance(v, torch.Tensor)
    )
    if recorded(x, t, where) or dual:
        t = torch.as_tensor(t, dtype=x.real.dtype, device=x.device)
        if joint_axes:
            # At zero the norm has singular curvature, but shrinkage
            # with a positive threshold is locally constant. Keep the
            # zero group out of the norm's backward graph entirely.
            zero = (x == 0).all(dim=joint_axes, keepdim=True)
            size = torch.linalg.vector_norm(
                x.masked_fill(zero, 1), dim=joint_axes, keepdim=True
            ).masked_fill(zero, 0)
        else:
            size = x.abs()
        if where is not None:
            t = t * where.to(x.device, x.real.dtype)
        least = torch.finfo(size.dtype).tiny
        return x * (1.0 - t / torch.maximum(size, t).clamp(min=least))
    if _native.shrink(x, t, joint_axes, where):
        return x
    if joint_axes:
        size = torch.linalg.vector_norm(x, dim=joint_axes, keepdim=True)
    else:
        size = x.abs()
    if where is not None:
        t = t * where.to(x.device, size.dtype)
        least = torch.finfo(size.dtype).tiny
        return x.mul_(1.0 - t / torch.maximum(size, t).clamp_(min=least))
    # max(|x| - t, 0) / |x|  =  1 - t / max(|x|, t), on one real temporary.
    scale = size.clamp_(min=t).reciprocal_().mul_(-t).add_(1.0)
    # t (1 / t) is one but for its rounding.  What is below t becomes zero all the same:
    # a derivative that keeps the result alone knows it by that (``priors.Tangent``).
    least = 2 * torch.finfo(scale.dtype).eps
    return x.mul_(torch.nn.functional.threshold_(scale, least, 0.0))


def _nothing_to_solve(b: torch.Tensor) -> bool:
    """BART's ``checkeps``: True for data that is zero, where the start is
    returned as it is; an error for data that is not finite."""
    size = norm(b.detach())
    if not math.isfinite(size):
        raise ValueError("the right-hand side has infinite or undefined values")
    return size == 0.0


def _counted(prior):
    """``prior`` for one run, where its step changes with the iteration."""
    return prior._counted() if hasattr(prior, "_counted") else prior


def _one_prior(prior, who: str, several: str) -> None:
    if isinstance(prior, list | tuple):
        raise TypeError(
            f"{who} takes one prior: for several use mr.priors.Average, the mean of "
            f"their steps, or {several} for their sum"
        )


def _check_untransformed(prior, shape) -> None:
    """Proximal gradient steps take a prior on the image itself."""
    if hasattr(prior, "prox") and prior.transform(shape) is not None:
        raise ValueError(
            f"{prior!r} acts on a transform of the image, which proximal gradient steps "  # noqa: E501
            "cannot use: solve with mr.admm"
        )


@apart
@in_complex
@_in_turns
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
    pqr: tuple[float, float, float] | str | None = None,
    hogwild: bool = False,
    monitor: Callable[[int, torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """Accelerated proximal gradient for ``min_x 1/2 ||A x - y||^2 + g(x)``,
    given ``normal = A.N``, ``b = A.H(y)`` and ``g``: a prior from
    ``mr.priors``, or a function ``prox(v, step)`` that returns
    ``argmin_x g(x) + ||x - v||^2 / (2 step)`` and may work in place.

    There is no ``precond``: it would change what the proximal step has to
    solve.  ``admm`` takes one, for the same problem.

    ``step`` defaults to 0.95 over the largest eigenvalue of ``normal``; the
    margin is there because ``max_eig`` approaches it from below.

    - ``tol``: stop when ``||b - A.N z||`` falls below ``tol * ||b||``, tested
      every ``check`` iterations.
    - ``continuation``: the prior's weight falls geometrically to about this
      fraction of itself over the iterations (1 keeps it).
    - ``pqr``: the momentum.  Three numbers are FISTA's, ``t <- (p + sqrt(q + r
      t^2)) / 2``: ``(1, 1, 4)`` as published and in BART, ``(1/20, 1/2, 4)``
      BART's ``ravine_mod``.  "optimized" is that of the proximal optimized
      gradient method (Kim and Fessler 2018), with a limit: the same solution,
      products and memory, in fewer steps.  It diverges from a ``step`` 10 % above
      one over the largest eigenvalue on, FISTA from 33 %, and its proximal steps
      are up to 2.6 times as long.  So it is the default where ``step`` is found
      here and the prior is one whose proximal step is exact for every length:
      not a function, a network or ``Normalized``.  (That of ``Wavelet`` with
      BART's edges is not quite: there the image changes by 0.3 to 0.8 %, as it
      does with FISTA for a step 0.4 times as long.)  FISTA's is the default there,
      with ``hogwild``, and where a derivative is asked for.
    - ``hogwild``: halve the step after 10 iterations, 20 more, 40 more, ...
    - ``monitor(i, x)`` is called after every iteration; it must not change
      ``x``.

    The result is differentiable, backward and forward, in ``b``, in a
    prior's weight, and in what ``normal`` (coil maps, a trajectory, ...) or a
    prior of one's own depends on.  The gradient is that of the converged
    solution and takes one more run of as many iterations; no iterates are
    stored.  A prior with random shifts draws new ones for that run, and the
    gradient varies with them as the image does.  Where the run does not converge
    the backward pass raises an error.  For the gradient
    of a few iterations as they were run, use ``mr.FISTABlock``.  While
    gradients are enabled, a function is applied once more at the solution, to
    see whether it depends on something that needs one.
    """
    if not 0.0 < continuation <= 1.0:
        raise ValueError("continuation is a fraction, above 0 and at most 1")
    _one_prior(prior, "mr.fista", "mr.admm or mr.pridu")
    _check_untransformed(prior, tuple(b.shape))
    if _nothing_to_solve(b):
        return torch.zeros_like(b) if x0 is None else x0.clone()
    if pqr is None:
        fast = step is None and not hogwild and _proximal(prior)
        fast = fast and not (torch.is_grad_enabled() and _reaches(normal, b, [prior]))
        pqr = "optimized" if fast else (1.0, 1.0, 4.0)
    elif isinstance(pqr, str) and pqr != "optimized":
        raise ValueError('pqr is three numbers or "optimized"')
    recording, known = torch.is_grad_enabled(), normal
    stack = None if monitor else _places.images(normal, [prior], b)
    if stack is None:
        normal = _fitted(normal, b)
    one, count, start = _places.first(stack, b, x0)
    times, parts = iters * count + (0 if step is not None else EIG_ITERS), None
    if monitor is None:
        iteration = None
        if not tol and one.device.type in ("cpu", "cuda"):
            iteration = functools.partial(
                _loops.place_gradient, prior, start is not None, pqr
            )
        parts = _places.plan(
            normal, [prior], one, _where(b), times, 4, turns=True, iteration=iteration
        )
    # x, z, the gradient and the prox's temporary
    like = parts.like if parts else one
    vectors = 4 + _stream.to_come(like, normal)
    lending = _layout.Lending([prior], [b, x0], monitor)
    with _stream.reserve(like, vectors), torch.no_grad(), lending as lend:
        laid = None
        if parts is None:
            laid = _layout.plan(normal, [prior], one, None, times, lend=lend)
        if laid is None:
            same = normal
            if parts is None and not (recording and _reaches(normal, b, [prior])):
                same = _layout.rounded(normal, [prior], one.device)
            order, given = None, (same, one, prior, monitor)
        else:
            order, (p,) = laid
            given = order.normal, order.there(one), p, order.watch(monitor)
        N, c, p, watch = given
        if step is None:
            size = None if parts is None else (type(parts).__name__, parts.size)
            key = "fista", size, tuple(c.shape), c.dtype, c.device, laid is None
            step = 0.95 / kept(
                known,
                key,
                lambda: (
                    _largest(parts, normal) if parts else _top(N, c, most=above(normal))
                ),
            )
        steps = _steps(step, iters, continuation, hogwild)
        how = {"check": check, "pqr": pqr, "monitor": watch}
        if order is not None and monitor is None and not tol:
            how["ordered"] = _loops.ordered(order, one, [p])

        def run(N, c, priors, start, tol):
            if type(parts) is _items.Items:  # may be taken apart further
                more = dict(step=step, tol=tol, continuation=continuation)
                more |= dict(hogwild=hogwild, x0=start, check=check, pqr=pqr)
                return fista(N, c, priors[0], iters=iters, **more)
            return _run_fista(N, c, _counted(priors[0]), start, steps, tol, **how)

        if parts is not None:

            def made(N, b, priors, x0, launch):
                p = _counted(priors[0])
                placed = _loops.on_parts(parts, iteration)
                _loops.fista(
                    N, b, p, x0, steps, tol, check, pqr, None, launch, placed=placed
                )

            x = _each.over(parts, "fista", made, run, b, stack, start, tol)
        else:

            def whole(b, x0):
                if order is None:
                    return run(N, b, [p], x0, tol)
                return order.back(run(N, order.there(b), [p], order.there(x0), tol))

            if stack is None:
                x = whole(b, start)
            else:
                x = _places.each(whole, [p], stack, start)
    x = x if stack is None else x.view(b.shape)
    if not recording or not steps or not _reaches(normal, b, [prior]):
        return x
    normal = _fitted(normal, b)
    last = steps[-1][1] / steps[-1][0]  # what continuation made of the weight
    return _fista_solution(x, normal, b, prior, step, step * last, iters, pqr)


def _run_fista(
    normal,
    b,
    prior,
    x0,
    steps,
    tol=0.0,
    check=5,
    pqr=None,
    monitor=None,
    restart=0,
    *,
    ordered=None,
):
    laid = _layout.plan(normal, [prior], b, None, len(steps))
    if laid is not None:
        layout = _loops.ordered(laid[0], b, [prior])

        def turned(N, priors, b, x0, watch=None):
            given = N, b, priors[0], x0, steps, tol, check, pqr
            return _run_fista(*given, watch, restart, ordered=layout)

        return _layout.solved(laid, turned, b, x0, monitor=monitor)
    if _native.library(b) is not None and _call.extension() is not None:
        N = _without_constraint(normal, prior, b, x0)
        given = N, b, prior, x0, steps, tol, check, pqr, monitor
        placed = None
        if (
            ordered is not None
            and not (tol or restart or monitor)
            and tuple(b.shape) == ordered.image
        ):
            placed = _loops.place_gradient(
                prior, x0 is not None, pqr, ordered, ordered.size
            )
        return _loops.fista(*given, restart=restart, placed=placed)[0]
    prox = getattr(prior, "prox", prior)
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    stop = tol * norm(b) if tol > 0 else None
    if steps and x0 is not None:  # BART's first prox; a zero start stays zero
        x = prox(x, steps[0][1])
    return _fista(normal, b, prox, x, steps, stop, check, pqr, monitor, restart)


def _proximal(prior) -> bool:
    """Whether the proximal steps of any length belong to one function: not those
    of a function or a network, which may not look at the length."""
    from . import priors as P

    if type(prior) is P.Parts:
        return all(p is None or _proximal(p) for _, p in prior.parts)
    if type(prior) in (P.LocallyLowRank, P.LocallySparse):
        return prior.window is None
    known = (P.L1, P.L2, P.Wavelet, P.NonNegative, P.RealAbove, P.Box, P.Ball)
    return type(prior) in known


def _library_prior(prior) -> bool:
    """Whether everything a derivative can reach is a tensor the prior has, or one
    of the priors it is made of."""
    from .priors import Prior

    known = type(prior).__module__ == Prior.__module__
    several = getattr(prior, "priors", ())
    return (
        known and not hasattr(prior, "denoiser") and all(map(_library_prior, several))
    )


def _fixed(prior) -> bool:
    """Whether no derivative is asked for by what the prior is made of, and that is
    known: a function or a network may hold anything."""

    def still(v) -> bool:
        if isinstance(v, tuple | list):
            return all(map(still, v))
        return _fixed(v) if hasattr(v, "prox") else not tracked(v)

    return _library_prior(prior) and all(map(still, vars(prior).values()))


def _linear_prox(prior, prox, point, step=None):
    """The derivative of a proximal step at ``point``, twice: what a solver
    takes in its place for the gradient, and for forward mode.  ``step``: that of a
    soft threshold, which is applied to ``point`` in place and kept in halves."""
    from . import priors as P

    if type(prior) in (P.L1, P.TotalVariation):
        joint = prior.joint_axes
        if type(prior) is P.TotalVariation:
            joint = prior._joint(point.dim())
        where = prior._on_device(point.device).where
        point = point.detach().contiguous()
        if step is not None:
            t = plain(prior.weight) * step
            point = soft_threshold(point, t, joint, where)
        native = P.Tangent(point, plain(prior.weight), joint, where, step)
        return native, native
    if type(prior) is P.TotalGeneralizedVariation:
        point = point.detach().contiguous()
        steps = [
            (len(v), _linear_prox(p, None, v, step)[0])
            for v, p in prior._parts(point.shape)._each(point)
        ]
        native = P.Parts(*steps)
        return native, native
    single = point.dtype == torch.complex64
    slopes = (*P.STEPS, P.L1)
    if single and type(prior) is P.Average and {*map(type, prior.priors)} <= {*slopes}:
        # At one point, all of them: each step is as much longer in its derivative.
        point = point.detach().contiguous()
        each = [_linear_prox(p, None, point) for p in prior.priors]
        return tuple(P.Average(*(pair[k] for pair in each)) for k in (0, 1))
    if single and type(prior) in P.STEPS:
        point = point.detach().contiguous()
        back = P.Slope(prior, point)
        same = prior._self_adjoint(point.shape)
        return back, back if same else P.Slope(prior, point, ahead=True)
    known = _library_prior(prior)
    symmetric = known and prior._self_adjoint(point.shape)

    def found():
        return Linearized(prox, point, symmetric=symmetric, again=known)

    if _draws(prior):  # another shift each time, as in the solve
        return (
            lambda w, _=None: found().adjoint(w)
        ), lambda v, _=None: found().tangent(v)
    once = found()
    return once.adjoint, once.tangent


def _added(g, x, out):
    """``out + g(x)`` for finite differences or another transform, in place."""
    if not isinstance(g, Gradient | Strained):
        return out.add_(g(x))
    # A direction at a time: for all of them there would be a second split.
    for y, a, s in zip(out, g.axes, g.scales, strict=False):
        y.add_(torch.roll(x, -1, a), alpha=s).sub_(x, alpha=s)
    return out


def _light(point) -> bool:
    """Whether a derivative keeps what it needs of this split in halves, as the steps
    of a tape do (``_tape._lighter``)."""
    known = point.dtype == torch.complex64 and _native.library(point) is not None
    return known and _native.halves()


def _applied(prox) -> Callable:
    """A proximal step, a prior or a function, as a function."""
    return getattr(prox, "prox", prox)


def _draws(prior) -> bool:
    return hasattr(prior, "_draws") and prior._draws()


def _differentiated(prior, shape):
    """The prior whose proximal step is differentiated at the solution, and whether
    its steps, not being those of one convex function, may keep the linear solve from
    converging.

    A prior that draws shifts does so in the linear solve too.  What the solver
    approaches is a fixed point of the mean over all shifts.  At one shift the image is
    no fixed point, and there ``D (I - s N)`` has eigenvalues above 1: the gradient of
    40 steps with a wavelet was 1.3 times its own size off, that of 150 up to 400 times
    (docs/design/solvers.md)."""
    if _draws(prior):
        return prior._drawing(), True
    if hasattr(prior, "_steady"):
        prior = prior._steady()
    return prior, not (_library_prior(prior) and prior._self_adjoint(shape))


#: Where the steps of a solve are drawn, its momentum starts again when the image moves
#: by less in so many of them than in as many before.
RESTART = 10
#: A linear solve has not converged where of its right-hand side more is left than this,
#: with 1 at the start.  Where the steps are drawn the last one's shift stays in what is
#: left: up to 4.4 in 487 solves with right gradients.
LEFT, LEFT_DRAWN = 2.0, 10.0


def _solved(runs, left, drawn):
    """The first of ``runs`` that converges by what is ``left`` of its right-hand side,
    or the best of them."""
    best, least = None, math.inf
    for run in runs:
        y = run()
        now = left(y)
        if now < least:  # not a number is not
            best, least = y, now
        if now <= (LEFT_DRAWN if drawn else 1.0):
            break
    if least > (LEFT_DRAWN if drawn else LEFT):
        raise RuntimeError(
            "the gradient of this solve cannot be found: its linear system does not "
            f"converge ({least:.1e} times the right-hand side is left).  The solve "
            "itself may not have converged: take more steps or a smaller one, a prior "
            "whose proximal step is that of a convex function (for mr.priors.Wavelet "
            'edges="periodic"), or an unrolled network (mr.Unrolled)'
        )
    return best


def _parameters(prior, prox, point):
    """The proximal step at a fixed ``point``, where it depends on something
    that is differentiated; None otherwise."""
    if _fixed(prior):
        return None
    p = prox(point().clone())
    return p if tracked(p) else None


def _fista_solution(x, normal, b, prior, step, shrink, iters, pqr):
    """``x`` with the derivatives of FISTA's fixed point (``_autograd``)."""
    from . import priors as P

    if pqr == "optimized":
        # Its proximal steps are of another length each, and the derivative of one
        # is known for one length.
        pqr = (1.0, 1.0, 4.0)
    prior, watched = _differentiated(prior, tuple(x.shape))
    prox = getattr(prior, "prox", prior)
    moves = _moves(normal)
    source = _source(normal, b, x, moves)
    x = x.detach()

    @torch.no_grad()
    def point():
        return x - step * (normal(x) - b.detach())

    def at(v):
        return prox(v, shrink)

    p = _parameters(prior, at, point)
    if p is None and not tracked(source):
        return x
    version = x._version
    if type(prior) is P.L1 and iters and p is None:
        # What its last step returned is the image: no other array is kept.
        placed = prior._on_device(x.device)
        how = placed.joint_axes, placed.where, shrink, False
        back = ahead = P.Tangent(x.contiguous(), plain(prior.weight), *how)
    else:
        back, ahead = _linear_prox(prior, at, point())
    steps = [(step, shrink)] * iters
    slow = 1.0, 1.0, 0.0  # no momentum

    def unchanged():
        if x._version != version:
            raise RuntimeError(
                "the image that mr.fista returned was changed in place, and its "
                "gradient needs it as it was: change a clone"
            )

    def solve(b, linear):
        """``y = linear(y - step (N y - b))``."""
        if not watched:
            return _run_fista(normal, b, linear, None, steps, pqr=pqr)

        def run(pqr):
            restart = RESTART if _draws(prior) else 0
            return _run_fista(normal, b, linear, None, steps, pqr=pqr, restart=restart)

        at = _applied(linear)
        size = norm(at(step * b, shrink))

        def left(y):
            v = normal(y).sub_(b).mul_(-step).add_(y)
            off = norm(at(v, shrink) - y)
            return off / size if size > 0 else 0.0 if off == 0 else math.inf

        return _solved([lambda: run(pqr), lambda: run(slow)], left, _draws(prior))

    @torch.no_grad()
    def adjoint(g):
        # y = D^T (y - s (N y - g)), and w = g + y / s - N y is the gradient
        # of the proximal step's value.
        unchanged()
        with _stream.reserve(g, 4):
            y = solve(g, back)
        if p is None:
            return y, ()
        return y, (normal(y).neg_().add_(g).add_(y, alpha=1 / step),)

    @torch.no_grad()
    def tangent(db, dp):
        unchanged()
        moved = dp[0] if dp else None

        def linear(v, t):
            return _applied(ahead)(v, t) + moved

        db = torch.zeros_like(x) if db is None else db.contiguous()
        with _stream.reserve(x, 4):
            return solve(db, ahead if moved is None else linear)

    return ProximalSolution.apply(
        x, adjoint, tangent, source, *([] if p is None else [p])
    )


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


def _leaps(steps):
    """``Leaps`` in runtime/solvers.h, for every step and one more."""
    t = gamma = 1.0
    for i, (step, _) in enumerate([*steps, steps[-1]]):
        longer = (1 + math.sqrt(1 + 4 * t * t)) / 2
        of_new, of_x = (t - 1) / longer, 0.65 * t / longer
        of_old = of_new * step / gamma
        gamma = step * (1 + of_new + of_x)
        t = min(longer, max(10.0, 10 + (i - 19) / 8))
        yield of_new, of_x, of_old, gamma / step


def _pogm(normal, b, prox, x, steps, stop, check, monitor):
    """``Leaps`` in runtime/common/schedule.h, and its reference."""
    if not steps:
        return x
    leaps, u = list(_leaps(steps)), torch.zeros_like(x)
    for i, (step, _) in enumerate(steps):
        w = normal(x)
        w.sub_(b)
        close = stop is not None and i % check == 0
        close = close and norm(w) < stop
        w.mul_(-step).add_(x)
        of_new, of_x, of_old, stretch = leaps[i]
        x.mul_(-of_x - of_old).add_(u).add_(w, alpha=1 + of_new + of_x)
        of_new, _, of_old, _ = leaps[i + 1]
        torch.add(w.mul_(-of_new), x, alpha=of_old, out=u)
        del w
        x = prox(x, stretch * steps[min(i + 1, len(steps) - 1)][1])
        if monitor is not None:
            monitor(i, x)
        if close:
            break
    return x


def _fista(normal, b, prox, x, steps, stop, check, pqr, monitor, restart=0):
    """``restart``: the momentum starts again where the image moves by less in so many
    steps than in as many before them; 0: never."""
    if pqr == "optimized":
        return _pogm(normal, b, prox, x, steps, stop, check, monitor)
    p, q, r = pqr

    def longer(t: float) -> float:
        return (p + math.sqrt(q + r * t * t)) / 2.0

    # BART's loop is prox, momentum, gradient, and one more prox at the end.
    # This is the same sequence, cut before the gradient: the first prox has
    # acted on the start, and the first momentum has the weight zero.
    z = x.clone()
    t, moved = longer(1.0), []
    for i, (step, _) in enumerate(steps):
        residual = normal(z)
        residual.sub_(b)
        # The prox that follows belongs to the next iteration, if there is one.
        shrink = steps[min(i + 1, len(steps) - 1)][1]
        close = stop is not None and i % check == 0
        close = close and norm(residual) < stop
        z.sub_(residual, alpha=step)
        del residual
        new = prox(z, shrink)  # z's storage, updated in place or replaced
        if monitor is not None:
            monitor(i, new)
        if close:
            return new
        if restart:
            moved.append(norm(new - x))
            before, now = moved[-2 * restart : -restart], moved[-restart:]
            if len(before) == restart and sum(now) < sum(before):
                t, moved = 1.0, []
        t_next = longer(t)
        momentum = (t - 1.0) / t_next
        # z <- new + momentum (new - x);  x <- new, with two vectors in play.
        x.mul_(-momentum).add_(new, alpha=1.0 + momentum)
        x, z = new, x
        t = t_next
    return x


@apart
@in_complex
@_in_turns
def admm(
    normal: Operator,
    b: torch.Tensor,
    priors,
    *,
    rho: float | Sequence[float] | None = None,
    iters: int = 30,
    cg_iters: int | None = None,
    cg_tol: float | None = None,
    cg_drop: float | None = None,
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
    precond="auto",
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """ADMM for ``min_x 1/2 ||A x - y||^2 + sum_j g_j(G_j x)`` with
    ``normal = A.N`` and ``b = A.H(y)``.

    ``priors`` is one prior from ``mr.priors``, or several.  Any object with
    ``prox(v, step)`` and ``transform(shape)`` (None for the identity) works.

    Each iteration solves ``(A^H A + rho sum_j G_j^H G_j) x = b + rho sum_j
    G_j^H (z_j - u_j)`` by at most ``cg_iters`` (10) warm-started
    conjugate-gradient steps, which end once the residual has fallen to
    ``cg_drop`` (0.3) times what the warm start left: a few iterations more than
    with exact solves reach the same distance from the solution, for a third to
    two thirds of the products with ``A.N``.  They also end once it is below ``cg_tol``
    times the right-hand side.  That is 1e-7 here, for rounding alone: a warm
    start is soon close, and a loose tolerance then stalls (after 40 iterations
    a 48-spoke radial image was 2 % from the solution with 1e-4).  Whoever sets
    ``cg_iters`` or ``cg_tol`` gets these alone, unless ``cg_drop`` is set too;
    without it the defaults are 1e-5, and 2 steps with a preconditioner, as in
    ``mr.ADMMBlock``.  Then ADMM updates each ``z_j`` by its prox and the scaled
    dual ``u_j``.  ``A.N`` and ``G_j.N`` are compiled kernels; an identity costs
    none, and the finite differences of total variation are taken inside the
    solver's own passes.
    Per prior it holds two arrays of the size of ``G_j x``, and only one,
    ``z_j + u_j``, for ``L1``, ``L2``, ``NonNegative`` and ``TotalVariation``
    where no residuals are computed.  The field of
    ``TotalGeneralizedVariation`` is part of the unknown: held once, it takes a
    step before and one after each linear solve for the image, instead of
    joining it as in BART.  Of an ``InfimalConvolution`` the second image follows
    from the first, and takes no part in the linear solve either.
    ``iters`` counts these outer iterations; ``maxiter`` of BART
    and bartorch is a budget of conjugate-gradient steps instead.

    - ``rho``: one value, or one per iteration (the last is repeated).  Any gives
      the same solution, after very different numbers of iterations: often ten
      times as many for one that is thirty times too large.  Without one the
      thresholds of the priors are made a seventh of the image's size, and for low rank
      a tenth.  That size is found by five steps of conjugate gradients, and without
      ``x0`` the solve starts from their image.  Of several priors each behind finite
      differences has its own, and those on the image share theirs.  It is 0.5, as in
      BART, for priors without a threshold.
    - ``alpha``: over-relaxation; 1 is plain ADMM.
    - ``abstol``, ``reltol``: stop when the primal and the dual residual are
      both below their tolerance.  Both zero: never.
    - ``dynamic_rho``: multiply ``rho`` by a factor tau = 2 when the primal
      residual exceeds ``mu`` times the dual one, divide it in the opposite
      case.  ``relative_norm`` compares each relative to its scale;
      ``dynamic_tau`` takes tau from the residuals, up to ``tau_max``.
    - ``hogwild``: double ``rho`` after iteration 1, 3, 7, 15, ...
    - ``precond``: a preconditioner for the linear solves, which leaves the
      solution as it is.  By default it is ``mr.Circulant``, made here from ``A.N``
      for one solve, where that saves time: for data off the grid and for the
      coefficients of a basis, from ten iterations on, with one ``rho``, if it takes
      less than an eighth of the memory that is free.  None: never.  ``mr.Circulant(A)``
      made once serves many solves and any ``rho``.  Another positive definite
      operator is used as it is, whatever ``rho``.
    - ``monitor(i, x)`` is called after every iteration; it must not change
      ``x``.
    - ``device``: where it runs, by default where ``b`` is, to where the image
      returns.  With ``b`` in host memory and ``device="cuda"`` it stays there
      (under ``torch.no_grad()``).

    On a card that is short of memory (see ``mr.memory``) the duals, the splits,
    the image and the residual stay in page-locked host memory, as many as are
    needed, where the card reaches them.  Then the search direction and its
    image under the operator are all the card holds, and their memory is free
    while a prior that is called back runs.  It gets its argument on the card, or
    in host memory if it says so (``ImplicitPrior(from_host=True)``; a
    ``mr.Denoiser`` does).  Splits behind a transform other than total
    variation's, and everything where residuals are computed, stay on the card.

    The residuals cost one more adjoint ``G_j^H`` per iteration and are only
    computed for ``abstol``, ``reltol`` or ``dynamic_rho``.

    The result is differentiable, backward and forward, in ``b``, in a
    prior's weight, and in what ``normal`` (coil maps, a trajectory, ...) or a
    prior of one's own depends on.  The gradient is that of the converged
    solution and takes one more run of as many iterations; no iterates are
    stored.  A prior with random shifts draws new ones for that run, and the
    gradient varies with them as the image does.  Where the run does not converge
    the backward pass raises an error.  For the gradient
    of a few iterations as they were run, use ``mr.ADMMBlock``.  Under
    ``torch.no_grad()`` a prior is applied once less, since the image does not
    depend on its last step: that counts when it is a network.
    """
    priors = [priors] if hasattr(priors, "prox") else list(priors)
    if not priors:
        raise ValueError("admm needs at least one prior; without one, use cg")
    rhos = [0.5] if rho is None else rho if isinstance(rho, Sequence) else [rho]
    rhos = [float(r) for r in rhos]
    if not rhos or min(rhos) <= 0:
        raise ValueError("rho must be positive")
    if hogwild and dynamic_rho:
        raise ValueError("hogwild and dynamic_rho both change rho: choose one")
    if len(rhos) > 1 and (hogwild or dynamic_rho):
        raise ValueError("rho follows its schedule or changes by itself, not both")
    if dynamic_tau and not dynamic_rho:
        raise ValueError("dynamic_tau sets the factor of dynamic_rho: ask for both")
    if cg_drop is None:
        cg_drop = 0.3 if cg_iters is None and cg_tol is None else 0.0
    if not 0 <= cg_drop < 1:
        raise ValueError("cg_drop is a fraction, or 0 for none")
    # A given number of steps means those of plain conjugate gradients.
    auto = isinstance(precond, str) and precond == "auto"
    given_precond, precond = precond, None if auto else precond
    auto = auto and cg_drop > 0
    if _nothing_to_solve(b):
        return torch.zeros_like(b) if x0 is None else x0.clone()
    solve = _inner(cg_iters, cg_tol, cg_drop, precond)
    solve["tol"] = _above_rounding(solve["tol"], b)
    recording = torch.is_grad_enabled() and _reaches(normal, b, priors)
    device = _stream._device(b.device if device is None else torch.device(device))
    if rho is None:
        rho, priors, start = _fit(_fitted(normal, b), b, priors, device)
        rhos = [rho]
        plain = iters and not any(hasattr(p, "convolved") for p in priors)
        if x0 is None and start and plain:
            x0 = start  # of nobody else: the image takes its place
        start = None
    balance = _Balance(
        abstol, reltol, dynamic_rho, dynamic_tau, relative_norm, mu, tau_max
    )
    stack = None
    if not (recording or balance.wanted or monitor):
        stack = _places.images(normal, priors, b)
    if stack is None:
        normal = _fitted(normal, b)
    if any(hasattr(p, "convolved") for p in priors):
        if abstol or reltol or dynamic_rho or (torch.is_grad_enabled() and monitor):
            raise ValueError(
                "infimal convolution has no residuals: leave abstol, reltol and "
                "dynamic_rho out, and monitor where gradients are recorded"
            )
        if hogwild:  # doubled after iteration 1, 3, 7, 15, ...
            rhos = [rhos[0] * 2.0 ** (i.bit_length() - 1) for i in range(1, iters + 1)]
        how = dict(rho=rhos if len(rhos) > 1 else rhos[0], alpha=alpha)
        fixed = _inner(cg_iters, cg_tol, 0.0, precond)
        how |= dict(cg_iters=fixed["iters"], cg_tol=fixed["tol"], precond=precond)
        given = b.to(device), _to(x0, device)
        return _in_steps(normal, *given, priors, iters, monitor, how).to(b.device)
    if recording and device != b.device:
        # The derivative is taken there too: at the priors' arguments.
        given = dict(rho=rho, iters=iters, cg_iters=cg_iters, cg_tol=cg_tol)
        given |= dict(cg_drop=cg_drop)
        given |= dict(alpha=alpha, abstol=abstol, reltol=reltol, mu=mu)
        given |= dict(dynamic_rho=dynamic_rho, dynamic_tau=dynamic_tau)
        given |= dict(relative_norm=relative_norm, tau_max=tau_max, hogwild=hogwild)
        given |= dict(x0=_to(_own(x0), device), monitor=monitor, precond=given_precond)
        return admm(normal, b.to(device), priors, **given).to(b.device)

    if not (recording or balance.wanted or monitor):
        how = dict(rho=rho, iters=iters, cg_iters=cg_iters, cg_tol=cg_tol)
        how |= dict(cg_drop=cg_drop, alpha=alpha, hogwild=hogwild)
        one, count, start = _places.first(stack, b, x0)
        parts = None
        if (
            not precond and getattr(normal, "_around", None) is None
        ):  # not turned for this
            times = count * iters * solve["iters"]
            at = _where(b) if device == b.device else device
            held = 4 + 2 * len(priors)
            parts = _places.plan(normal, priors, one, at, times, held, turns=True)
        if parts is not None:

            from . import _splits  # made on top of the solvers

            def run(N, b, priors, x0, launch):
                G = [p.transform(tuple(b.shape)) for p in priors]
                given = N, b, [_counted(p) for p in priors], G, rhos, iters, solve, x0
                more = {"image_only": True, "launch": launch, "partition": parts}
                _splits.admm(*given, alpha, balance, hogwild, None, **more)

            shape = tuple(parts.like.shape)
            fields = any(type(p.transform(shape)) is Strained for p in parts.priors)
            run = None if fields else run

            def part(N, b, priors, x0, _):
                return admm(N, b, priors, x0=x0, precond=None, **how)

            return _each.over(parts, "admm", run, part, b, stack, start)
        if stack is not None:

            def alone(b, x0):
                more = {"x0": x0, "precond": precond, "device": device}
                return admm(normal, b, priors, **more, **how)

            return _places.each(alone, priors, stack, start).view(b.shape)
    split = None
    if not (recording or balance.wanted or monitor or precond is not None):
        given = how | {"rho": rhos, "precond": given_precond}
        held = auto and _precond.held(normal, b)
        turned = None if held else _turned_real(normal, b, x0, priors, given, device)
        if turned is not None:
            return turned
        real = _in_pairs(normal, b, x0, priors, balance, auto, device)
        if real is not None:
            normal, b, x0, split = real
    G = [p.transform(tuple(b.shape)) for p in priors]
    # x, the residual of the linear system, and z and u of every prior or their
    # sum; then what the linear solve and the priors take turns to use.
    sizes = [b.numel() if g is None else math.prod(g.oshape) for g in G]
    fields = [g for g in G if type(g) is Strained]
    if fields and balance.wanted:
        raise ValueError(
            "total generalized variation has no residuals: leave abstol, reltol "
            "and dynamic_rho out"
        )
    native, paired = _native.library(b, device) is not None, split is not None
    rough = not recording and iters <= _native.ROUGH
    held = [
        n * (1 if native and _native.one_array(p, g, balance, b, paired) else 2)
        for n, p, g in zip(sizes, priors, G, strict=True)
    ]
    linear = [
        n for n, m, g in zip(sizes, held, G, strict=True) if g is not None and m != n
    ]
    if native:
        given = balance, b, rough, paired
        held = [
            m / 2 if _native.halved(p, g, *given) else m
            for m, p, g in zip(held, priors, G, strict=True)
        ]
    unit = max(b.numel(), 1)
    vectors = 2 + sum(held) / unit + sum(len(g.axes) for g in fields)
    vectors += 3 if linear else 2
    if balance.wanted:  # G^H z and G^H u; and G x, in the shared memory
        vectors += 2 + max(0, max(linear, default=0) / unit - 3)
    vectors += _stream.to_come(b, normal)
    if isinstance(x0, list) and b.device == device:
        vectors -= 1  # x is there already
    # A prior looks across the readout, or the duals are asked for: the linear
    # solves are still a problem of its own for every place (runtime/parts.h).
    few = None
    known = _is_real(normal)
    each = native and split is None and precond is None and not known
    if each and all(g is None for g in G):
        turns = iters * solve["iters"]
        few = _places.plan(normal, [], b, device, turns, 4)
        if few is None and any(
            _layout.moved(p, range(b.dim())) is None for p in priors
        ):
            few = _places.within(normal, [], b, device or b.device, turns)
    if few is not None:
        vectors += 4 * few.size / few.count - 1
    elif auto and not known and len(rhos) == 1 and not (hogwild or dynamic_rho):
        precond = _precond.chosen(normal, b, device, iters)
    like = b.new_empty(1, device=device).expand(b.shape)
    images = [g.gradient if type(g) is Strained else g for g in G]
    precond = _precond.bind(precond, images, like)
    how = {"iters": iters, "inner": solve, "alpha": alpha, "precond": precond}
    _, parts = _native.movable(priors, G, balance, x0, precond, b, rough, paired)
    if not native:
        parts = []
    need = -1 if precond is not None else _stream.needed(normal, device)
    apart = _stream.apart(b, vectors, device, parts, need)
    vectors -= sum(parts[:apart])
    where = {"device": device, "apart": apart, "places": few}
    with _stream.reserve(b, vectors, device), torch.no_grad():
        counted = [_counted(p) for p in priors]
        given = normal, b, counted, G, rhos, x0, balance, hogwild, monitor
        where["paired"] = paired
        x, u, rho = _run_admm(
            *given, **how, **where, image_only=not recording, rounds=not recording
        )
    x = _native.home(x, b.device)
    if split is not None:
        return split(x)
    if not recording or not iters:
        return x
    return _admm_solution(x, u, rho, normal, b, priors, G, vectors, how)


def _in_steps(normal, b, x0, priors, iters: int, monitor, how: dict) -> torch.Tensor:
    """``admm`` as the steps of ``ADMMBlock``, for what the loop in C++ does not
    know: the gradient is that of their fixed point."""
    from ._blocks import ADMMBlock
    from ._fixed_point import FixedPoint
    from ._unrolled import Unrolled

    if not iters:
        return torch.zeros_like(b) if x0 is None else x0.clone()
    block = ADMMBlock(priors, **how)
    if torch.is_grad_enabled() and _reaches(normal, b, priors):
        return FixedPoint(block, iters, 0.0)(normal, b, x0)
    if monitor is None:
        turns = iters * how["cg_iters"]
        given = how["precond"] is not None  # made for the axes as they are
        laid = None if given else _layout.plan(normal, priors, b, None, turns)
        if laid is not None:

            def turned(N, priors, b, x0):
                return Unrolled(ADMMBlock(priors, **how), iters)(N, b, x0)

            return _layout.solved(laid, turned, b, x0)
        return Unrolled(block, iters)(normal, b, x0)
    state = block.start(normal, b, x0)
    for i in range(iters):
        state = block(state, normal, last=i == iters - 1)
        monitor(i, state.x)
    return state.x


def _run_admm(
    normal,
    b,
    priors,
    G,
    rhos,
    x0=None,
    balance=None,
    hogwild=False,
    monitor=None,
    *,
    iters,
    inner,
    alpha,
    precond=None,
    image_only=False,
    device=None,
    apart=0,
    places=None,
    paired=False,
    rounds=False,
    ordered=None,
):
    """The image, the scaled duals and the last ``rho``; with ``image_only``
    the duals are those before the last step of the priors, which is left out.
    ``rounds``: the coil maps may be rounded (``_layout.rounded``)."""
    from . import _splits  # made on top of the solvers

    balance = balance or _Balance(0.0, 0.0, False, False, False, 3.0, 20.0)
    device = b.device if device is None else device
    whole = not paired and not _is_real(normal)
    if precond is None and not apart and places is None and whole:
        products = iters * inner["iters"]
        own = isinstance(x0, list)  # its only holder, who lets go of it here
        with _layout.Lending(priors, [b, None if own else x0], monitor) as lend:
            laid = _layout.plan(normal, priors, b, device, products, lend=lend)
            if laid is not None:
                order, moved = laid
                image = tuple(b.shape[a] for a in order.order)
                there = [p.transform(image) for p in moved]
                start = [order.there(x0.pop())] if own else order.there(x0)
                x, u, rho = _run_admm(
                    *(order.normal, order.there(b), moved, there, rhos, start),
                    *(balance, hogwild, order.watch(monitor)),
                    **{"iters": iters, "inner": inner, "alpha": alpha},
                    **{"image_only": image_only, "device": device},
                    ordered=(
                        _loops.ordered(order, b, moved)
                        if image_only and monitor is None
                        else None
                    ),
                )
                if not image_only:
                    pairs = zip(u, G, there, strict=True)
                    u = [order.back_split(v, g, h) for v, g, h in pairs]
                return order.back(x), u, rho
        if rounds:
            normal = _layout.rounded(normal, priors, device)
    run = _splits.admm
    more = {"device": device, "apart": apart, "places": places, "paired": paired}
    if ordered is not None:
        more["ordered"] = ordered
    fields = [(p, g) for p, g in zip(priors, G, strict=True) if type(g) is Strained]
    native = all(_native.one_array(p, g, balance, b) for p, g in fields)
    if not native or _native.library(b, device) is None:
        run, more, b, x0 = _admm, {}, b.to(device), _to(_own(x0), device)
    x, u, rho = run(
        normal,
        b,
        priors,
        G,
        rhos,
        iters,
        inner,
        x0,
        alpha,
        balance,
        hogwild,
        monitor,
        precond,
        image_only,
        **more,
    )
    return x, u if image_only else [v.to(device) for v in u], rho


#: Of the image's size, the thresholds of the priors at the ``rho`` of ``_fitting_rho``.
THRESHOLD = 0.14


def _own(x0):
    """A start, out of the list that hands over one that nobody else holds."""
    return x0.pop() if isinstance(x0, list) else x0


def _fit(normal, b, priors, device):
    """ADMM's ``rho`` where nobody gives one, and the ``priors``, of which those behind
    finite differences come with others: ``s G`` with a weight that is ``s`` times
    smaller is the same prior, with a ``rho`` that is ``s^2`` times larger.  So every
    prior has nearly the one that fits it; those on the image share theirs.  Last, in a
    list, the image that was made to find it, if one was: a start for the solve."""
    found, start = _rhos(normal, b, priors, device)
    several = sum(r is not None for r in found) > 1
    free = [several and hasattr(p, "_rescaled") for p in priors]
    fixed = [r for r, f in zip(found, free, strict=True) if not f]
    rho = _mean(fixed if any(r is not None for r in fixed) else found)
    priors = [
        p._rescaled(math.sqrt(r / rho)) if f and r is not None else p
        for p, r, f in zip(priors, found, free, strict=True)
    ]
    return rho, priors, start


def _mean(rhos) -> float:
    logs = [math.log(r) for r in rhos if r is not None]
    return math.exp(math.fsum(logs) / len(logs)) if logs else 0.5


def _fitting_rho(normal, b, priors, device) -> float:
    """One ``rho`` for all ``priors``."""
    return _mean(_rhos(normal, b, priors, device)[0])


@torch.no_grad()
def _rhos(normal, b, priors, device) -> tuple[list[float | None], list]:
    """The ``rho`` that fits each prior, or None, and in a list the image it was found
    with.  With twice the image and twice the
    weight the iterations are the same ones, and so it follows their ratio.  The size
    is that after five conjugate-gradient steps: with a basis and data off the grid
    the first one is ten times too small.  It is taken there where there is something:
    ``sqrt(sum |x|^4 / sum |x|^2)`` does not depend on how much of the image is
    empty.  Images that the prior looks at one by one, such as the coefficients of a
    basis, may be of very different sizes: their mean counts."""
    shape = tuple(b.shape)
    found = [getattr(p, "_strength", lambda _: None)(shape) for p in priors]
    made: list[float | None] = [None] * len(priors)
    if not any(found):
        return made, []
    b = b.detach()
    v = cg(normal, b, iters=5, device=device)
    most = v.abs().max()
    if not most > 0:
        return made, []
    square = (v / most).abs().square_()
    for i, (strength, prior) in enumerate(zip(found, priors, strict=True)):
        if not strength:
            continue
        seen = prior._looks_along(shape)
        sizes = _ratio(square.square().sum(seen), square.sum(seen)).sqrt_()
        image = float(most) * float(sizes.mean())
        if image > 0:
            made[i] = strength / (THRESHOLD * image)
    return made, [v]


def _inner(cg_iters: int | None, cg_tol: float | None, cg_drop: float, precond):
    """When ADMM's linear solves end."""
    if cg_iters is None:
        cg_iters = 10 if cg_drop or precond is None else 2
    if cg_tol is None:
        cg_tol = 1e-7 if cg_drop else 1e-5
    settings = {"iters": int(cg_iters), "tol": float(cg_tol), "check": 1}
    return settings | ({"drop": float(cg_drop)} if cg_drop else {})


def _admm_solution(x, u, rho, normal, b, priors, G, vectors, how):
    """``x`` with the derivatives of ADMM's fixed point (``_autograd``)."""
    from . import _tape

    moves = _moves(normal)
    source = _source(normal, b, x, moves)
    x = x.detach()
    parts, p, watched = [], [], False
    for g, prior, dual in zip(G, priors, u, strict=True):
        shape = tuple(x.shape) if g is None else tuple(g.oshape)
        prior, may_not = _differentiated(prior, shape)
        watched = watched or may_not

        def at(v, prox=prior.prox):
            return prox(v, 1.0 / rho)

        # In the dual's array, which nothing else reads.
        made = []

        def point(g=g, dual=dual, made=made):
            if not made:
                with torch.no_grad():
                    # Of a field the solver has added its part.
                    made.append(dual.add_(x) if g is None else _added(g, x, dual))
            return made[0]

        p.append(_parameters(prior, at, point))
        parts.append((prior, at, point))
    given = [i for i, v in enumerate(p) if v is not None]
    if not given and not tracked(source):
        return x
    # Below it halves save nothing that counts, and cost digits of the derivative.
    large = x.numel() * x.element_size() >= _tape._HALVED
    linear = []
    for g, (prior, at, point), v in zip(G, parts, p, strict=True):
        # Of the size of one array; no gradient of the step's weight reads it again.
        alone = v is None and type(g) in (Gradient, Strained)
        step = 1.0 / rho if large and alone and _light(point()) else None
        linear.append(_linear_prox(prior, at, point(), step))
    u.clear()  # the caller's list: a point in halves lets go of the whole one
    parts = [prior for prior, *_ in parts]
    real = None if any(g is None for g in G) else real_images(normal)

    def checked(b, w, duals, size):
        """Whether ``N w + rho sum_j G_j^H u_j = b``, as at the end of ADMM."""
        off = normal(w).sub_(b)
        for g, u in zip(G, duals, strict=True):
            off.add_(u if g is None else g.H(u), alpha=rho)
        off = norm(off)
        drawn = any(map(_draws, parts))
        _solved([lambda: w], lambda _: off / size if size > 0 else 0.0, drawn)

    @torch.no_grad()
    def adjoint(g):
        if real is not None:
            g = real(g)
        with _stream.reserve(g, vectors):
            back = [pair[0] for pair in linear]
            # Nobody reads the duals then: the loop may hold them in halves.
            only = {"image_only": large and not (watched or given)}
            w, duals, _ = _run_admm(normal, g, back, G, [rho], **how, **only)
            if watched:
                checked(g, w, duals, norm(g))
        # The gradient of prox j's value is rho (G_j w + u_j), its argument.
        return w, [
            (duals[i] + (w if G[i] is None else G[i](w))).mul_(rho) for i in given
        ]

    @torch.no_grad()
    def tangent(db, dp):
        moved = dict(zip(given, dp, strict=True))

        def ahead(i):
            step = linear[i][1]
            if moved.get(i) is None:
                return step
            return lambda v, t: _applied(step)(v, t) + moved[i]

        db = torch.zeros_like(x) if db is None else db.contiguous()
        with _stream.reserve(x, vectors):
            steps = [ahead(i) for i in range(len(G))]
            only = {"image_only": large and not watched}
            w, duals, _ = _run_admm(normal, db, steps, G, [rho], **how, **only)
            if watched:
                size = norm(db)
                for i, v in moved.items():
                    if v is not None:
                        v = v if G[i] is None else G[i].H(v)
                        size += rho * norm(v)
                checked(db, w, duals, size)
            return w

    return ProximalSolution.apply(x, adjoint, tangent, source, *[p[i] for i in given])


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
    normal,
    b,
    priors,
    G,
    rhos,
    iters,
    inner,
    x0,
    alpha,
    balance,
    hogwild,
    monitor,
    precond=None,
    image_only=False,
):
    """The same loop in PyTorch, as `_cg_in_python`."""
    rho = rhos[0]
    x = None if x0 is None else x0.clone()
    prox = [getattr(p, "prox", p) for p in priors]
    identities = sum(g is None for g in G)

    def system(v: torch.Tensor) -> torch.Tensor:
        out = normal(v)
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

    def field(g) -> torch.Tensor | None:
        shape = type(g) is Strained and (len(g.axes), *b.shape)
        return b.new_zeros(shape) if shape else None

    def move(back: bool) -> None:
        for g, zj, uj, v in zip(G, z, u, fields, strict=True):
            if v is not None:
                g.move(v, x, zj - uj, back)

    z, u, fields = [], [], []
    if x is None:
        x = torch.zeros_like(b)
        for g in G:
            z.append(transformed(g, x))
            u.append(torch.zeros_like(z[-1]))
            fields.append(field(g))
    else:  # `do_warmstart`
        for g, p in zip(G, prox, strict=True):
            v = transformed(g, x)
            z.append(p(v.clone(), 1.0 / rho))
            u.append(v.sub_(z[-1]))
            fields.append(field(g))
    real = 2 if b.is_complex() else 1
    m, n = real * sum(v.numel() for v in z), real * b.numel()

    for i in range(iters):
        wanted = rhos[min(i, len(rhos) - 1)] if len(rhos) > 1 else rho
        if wanted != rho:  # the scaled duals carry 1 / rho
            for uj in u:
                uj.mul_(rho / wanted)
            rho = wanted

        rhs = b.clone()
        move(False)
        for g, zj, uj, v in zip(G, z, u, fields, strict=True):
            d = zj.sub_(uj)  # in z's storage, and undone after the use
            if v is not None:
                d = d[: len(v)] - v
            rhs.add_(back(g, d), alpha=rho)
            zj.add_(uj)
        at = None if precond is None else _At(precond, rho)
        steps = _cg_in_python if inner.get("drop") else _cg
        x = steps(system, rhs, rho * identities, x, **inner, precond=at)
        del rhs
        if image_only and i + 1 == iters and not balance.wanted:
            if monitor is not None:
                monitor(i, x)
            break

        move(True)
        if balance.wanted:
            change, duals = torch.zeros_like(b), torch.zeros_like(b)
            r2 = x2 = z2 = 0.0
        for j, (g, p) in enumerate(zip(G, prox, strict=True)):
            v = transformed(g, x)
            if fields[j] is not None:
                g.add(fields[j], v)
            if balance.wanted:
                r = v.clone()
                x2 = x2 + norm(r) ** 2
            if alpha != 1.0:
                v.mul_(alpha).add_(z[j], alpha=1.0 - alpha)
            v.add_(u[j])  # G x, relaxed, + u
            if not balance.wanted:
                z[j] = p(z[j].copy_(v), 1.0 / rho)
                u[j] = v.sub_(z[j])
                continue
            old, z[j] = z[j], p(v.clone(), 1.0 / rho)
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
    if not image_only:
        for g, uj, v in zip(G, u, fields, strict=True):
            if v is not None:
                g.add(v, uj)
    return x, u, rho
