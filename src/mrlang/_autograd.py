"""Derivatives of the solvers: which rule applies, and the rules.

A *solver* (``cg``, ``fista``, ``admm``) is differentiated implicitly: the
gradient is that of the solution, whatever the loop did to reach it.  It
takes one more run of the same solver, stores no iterates, and is as good as
the two runs have converged.  A *step* (``mr.ISTBlock``, ``mr.FISTABlock``,
``mr.ADMMBlock``) is differentiated as written, which is what an unrolled
network with a few fixed iterations needs.

The operators' own rule is that a linear map is its own derivative and its
adjoint the gradient.  For the solutions:

- ``K x = b``: ``dx = K^-1 (db - dK x)``, and ``K`` is its own adjoint (BART
  ``src/nlops/norm_inv.c``; bartorch ``_Solve`` and ``_Resolvent``).
- ``x = P(x - s (N x - b))``, FISTA's fixed point: with ``D`` the derivative of
  the proximal step ``P`` there, ``dx = D (dx - s (N dx - db))``.  That is the
  fixed point of FISTA again, with ``D`` in the place of ``P``; so is the
  adjoint, with ``D^T``.
- ADMM's fixed point, ``N x + rho sum_j G_j^H u_j = b`` with ``G_j x = P_j(G_j x
  + u_j)``: likewise ADMM with ``D_j`` in the place of ``P_j``.

bartorch's ``FixedPoint`` iterates the vector-Jacobian product of a plain step
instead.  The forms above reach the same gradient with the accelerated,
compiled loops.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import math
import sys

import torch
import torch.autograd.forward_ad as fwAD

from ._carried import Carried


def tracked(v) -> bool:
    """Whether a derivative is asked for, backward or forward."""
    if not isinstance(v, torch.Tensor):
        return False
    return v.requires_grad or fwAD.unpack_dual(v).tangent is not None


def recorded(*values) -> bool:
    """Whether an operation on these has to be recorded."""
    return torch.is_grad_enabled() and any(tracked(v) for v in values)


class _Edge(torch.autograd.Function):
    """Nothing, made from ``each``: edges to where they come from that do not hold
    their values."""

    @staticmethod
    def forward(ctx, *each):
        return each[0].new_empty(())

    @staticmethod
    def backward(ctx, _):
        raise AssertionError("only _Refuse leads here")


class _Refuse(torch.autograd.Function):
    """``out``, a gradient that is not to be differentiated."""

    @staticmethod
    def forward(ctx, out, name, *edges):
        ctx.name = name
        return out.view_as(out)

    @staticmethod
    def backward(ctx, *_):
        raise RuntimeError(
            f"mrlang: {ctx.name} has a first derivative only, and a second one was "
            "asked for. Leave create_graph=False, or detach its gradient."
        )


def linear_map(g: torch.Tensor, x: torch.Tensor) -> bool:
    """Whether ``g``, the gradient by ``x`` of a function of it, recorded with
    ``create_graph``, is one that does not change with ``x`` and can be differentiated
    by the rest: neither ``x`` nor a function of ours led to it."""
    start = torch.autograd.graph.get_gradient_edge(x).node
    names = {f"{one.__name__}Backward" for one in (_Refuse, _Transposed)}
    seen, rest = set(), [g.grad_fn]
    while rest:
        node = rest.pop()
        if node is None or node in seen:
            continue
        if node == start or node.name() in names:
            return False
        seen.add(node)
        rest += [before for before, _ in node.next_functions]
    return True


_TRANSPOSING = Carried("transposing", default=False)


@contextlib.contextmanager
def transposing():
    """While a gradient is recorded as the linear map that it is of what it is asked
    along, to be transposed itself: the gradient of ``<J^T w, v>`` for ``w`` is
    ``J v``.  Functions of ours give their derivative (``jvp``) for that."""
    token = _TRANSPOSING.set(True)
    try:
        yield
    finally:
        _TRANSPOSING.reset(token)


def transposed() -> bool:
    """Whether what is being recorded is a gradient for its transpose alone, along
    zeros: all of its arrays are zero."""
    return _TRANSPOSING.get() and torch.is_grad_enabled()


class _Transposed(torch.autograd.Function):
    """The gradient of ``node``, a :class:`Once`, along zeros: zeros, whose own
    gradient is the derivative ``node`` has in forward mode.  Nothing is solved here,
    and what stands in for the zeros takes no memory."""

    @staticmethod
    def forward(ctx, node, name, rule, *along):
        ctx.node, ctx.name, ctx.rule = node, name, rule
        ctx.asked = [w is not None for w in along]
        one = next(w for w in along if w is not None)
        ctx.set_materialize_grads(not rule.absent)
        return tuple(
            (None if like is None else one.new_zeros((), dtype=like[1]).expand(like[0]))
            for like in node.shaped
        )

    @staticmethod
    def backward(ctx, *moved):
        try:
            out = ctx.rule.jvp(ctx.node, *moved)
        except NotImplementedError as e:
            raise NotImplementedError(
                f"mrlang: {ctx.name} has a gradient, but no derivative in forward mode"
                + (f" ({e})" if str(e) else "")
            ) from e
        out = out if isinstance(out, tuple) else (out,)
        # Not of outputs that nothing reads.
        some = (v if on else None for v, on in zip(out, ctx.asked, strict=True))
        return None, None, None, *some


class Once(torch.autograd.Function):
    """A function whose gradient cannot be differentiated, and which says so.

    PyTorch's ``once_differentiable`` does not in ``torch.autograd.grad``: its node that
    raises has no edge to the inputs, so that it is not on the way to them, is left
    out, and the second derivative comes out wrong without a word.  Here the
    gradient has an edge to every input."""

    #: Whether ``jvp`` takes None for what does not change, instead of zeros.
    absent = False

    def __init_subclass__(cls, **keywords) -> None:
        super().__init_subclass__(**keywords)
        forward, backward = cls.forward, cls.backward

        @functools.wraps(forward)
        def first(ctx, *given):
            asks = [t for t in given if isinstance(t, torch.Tensor) and t.requires_grad]
            ctx.edges, ctx.shaped = (), ()
            if asks:
                ctx.shaped = tuple(
                    (
                        (t.shape, t.dtype)
                        if isinstance(t, torch.Tensor) and t.requires_grad
                        else None
                    )
                    for t in given
                )
                with torch.enable_grad(), fwAD._set_fwd_grad_enabled(False):
                    ctx.edges = (_Edge.apply(*asks),)
            return forward(ctx, *given)

        @functools.wraps(backward)
        def back(ctx, *grads):
            if not torch.is_grad_enabled():
                return backward(ctx, *grads)
            name = f"{cls.__module__.rpartition('.')[2]}.{cls.__name__}"
            if _TRANSPOSING.get():
                return _Transposed.apply(ctx, name, cls, *grads)
            with torch.no_grad():
                out = backward(ctx, *grads)
            edges = [*(g for g in grads if g is not None), *ctx.edges]
            return tuple(
                _Refuse.apply(v, name, *edges) if isinstance(v, torch.Tensor) else v
                for v in (out if isinstance(out, tuple) else (out,))
            )

        cls.forward, cls.backward = staticmethod(first), staticmethod(back)


_IMAGES_ONLY = Carried("images_only", default=False)


@contextlib.contextmanager
def images_only():
    """``torch.autograd.grad`` by arrays of a solver and by nothing that is learned.
    PyTorch tells a function written in Python what its inputs need in general, not
    what is asked this time, so a network would make its weights' gradients too."""
    token = _IMAGES_ONLY.set(True)
    try:
        yield
    finally:
        _IMAGES_ONLY.reset(token)


_UNSEEN = contextvars.ContextVar("mrlang_unseen", default=False)


@contextlib.contextmanager
def unseen(on: bool):
    """Around a function whose result only mrlang's own code sees, so that a gradient
    on its way back may be written into once it is read."""
    token = _UNSEEN.set(on)
    try:
        yield
    finally:
        _UNSEEN.reset(token)


def is_unseen() -> bool:
    return _UNSEEN.get()


def learning() -> bool:
    """Whether a backward pass has to give the gradients of weights and settings."""
    return not _IMAGES_ONLY.get()


def plain(v) -> float:
    """A setting as a number."""
    return float(v.detach()) if isinstance(v, torch.Tensor) else float(v)


def constant(v: torch.Tensor) -> torch.Tensor:
    """The values, without what is recorded about them."""
    return fwAD.unpack_dual(v).primal.detach()


def apart(forward):
    """For a solver, or the ``forward`` of a module that runs kernels of ours:
    ``torch.compile`` around it leaves it, and what it calls, as it is.  The
    compiler would look into the network while its steps are being fused.  It costs
    a look-up until something loads that part of PyTorch, as the first use does."""
    outside = None

    def alone(*args, **keywords):
        from ._traced import plain

        args = map(plain, args)
        return forward(*args, **{k: plain(v) for k, v in keywords.items()})

    @functools.wraps(forward)
    def run(*args, **keywords):
        nonlocal outside
        if "torch._dynamo" not in sys.modules:
            return forward(*args, **keywords)
        if outside is None:
            outside = torch.compiler.disable(alone)
        return outside(*args, **keywords)

    return run


def no_gradient(what: str, **arrays) -> None:
    """For arrays that ``what`` is computed from in a way that is not recorded: an
    error where one of them is learned, rather than a gradient that is missing."""
    for name, value in arrays.items():
        if recorded(value):
            raise NotImplementedError(
                f"{what} passes no gradient to its {name}: give it {name}.detach(), "
                "or make it under torch.no_grad()"
            )


def outside_transforms():
    """Where a library is told about samples: what is computed there is no part of
    what ``torch.func``'s transforms around it follow, and has an address."""
    return torch._C._DisableFuncTorch()


def plain_tensor(v: torch.Tensor) -> torch.Tensor:
    """The tensor with an address under what ``torch.func``'s transforms wrap
    around it, for what a library keeps of it (sample positions)."""
    inside = torch._C._functorch
    while inside.is_gradtrackingtensor(v):
        v = inside.get_unwrapped(v)
    return v


def _contiguous(g: torch.Tensor) -> torch.Tensor:
    return g.resolve_conj().contiguous()


def _sharing():
    """A gradient's solve has the card with all that the network kept."""
    from ._stream import sharing  # which imports this module

    return sharing()


def _has_tangent(*values):
    return any(
        t is not None and fwAD.unpack_dual(t).tangent is not None for t in values
    )


class ShiftedSolution(torch.autograd.Function):
    """Implicit derivatives of a fixed Hermitian normal plus a positive shift.

    Save the returned solution, not its detached input, so that differentiating
    -Re<w,x> reaches both x and the adjoint solution w. Neither solve is unrolled.
    """

    @staticmethod
    def forward(ctx, b, shift, x, solve):
        ctx.solve, ctx.real = solve, not b.is_complex()
        out = x.view_as(x)
        ctx.save_for_backward(out if ctx.needs_input_grad[1] else None, shift)
        ctx.save_for_forward(out, shift)
        return out

    @staticmethod
    def backward(ctx, g):
        x, shift = ctx.saved_tensors
        tangent = not torch.is_grad_enabled() and _has_tangent(g, shift)
        with _sharing(), torch.set_grad_enabled(torch.is_grad_enabled() or tangent):
            w = ctx.solve(_contiguous(g), shift)
        if tangent:
            w = w.clone()  # keep forward AD without retaining the reverse graph
        slope = None
        if x is not None:
            slope = -(w.conj() * x).real.sum().to(shift)
        return (w.real if ctx.real else w), slope, None, None

    @staticmethod
    def jvp(ctx, db, ds, *_):
        x, shift = ctx.saved_tensors
        rhs = db if ds is None else db - ds * x
        with _sharing():
            return ctx.solve(_contiguous(rhs), shift)


class WeightedSolution(torch.autograd.Function):
    """A shifted solve whose normal depends on trainable multipliers.

    Ordinary backward uses the original residual at fixed x. When
    recording backward, take partials with respect to independent views
    of the weights. This holds x fixed for the first partial while leaving
    both x and the adjoint solution w attached for the next derivative.
    """

    @staticmethod
    def forward(ctx, source, b, shift, x, solve, apply, *weights):
        ctx.solve, ctx.evaluate = solve, apply
        out = x.view_as(x)
        ctx.save_for_backward(out, shift, *weights)
        ctx.save_for_forward(out, *weights)
        return out

    @staticmethod
    def backward(ctx, g):
        x, shift, *weights = ctx.saved_tensors
        record = torch.is_grad_enabled()
        if not record and not _has_tangent(g, x, shift, *weights):
            with _sharing():
                w = ctx.solve(_contiguous(g))
            return (w,) + (None,) * (5 + len(weights))
        # A forward tangent can cross an ordinary reverse sweep. In this
        # case we still need the implicit derivative of the adjoint solve.
        with _sharing(), torch.enable_grad():
            w = ctx.solve(_contiguous(g))
            values = [v.view_as(v) for v in weights]
            active = [v for v in values if v.requires_grad]
            partials = [None] * len(weights)
            if active:
                image = ctx.evaluate(x, values)
                grads = iter(
                    torch.autograd.grad(image, active, -w, create_graph=record)
                )
                partials = [next(grads) if v.requires_grad else None for v in values]
        slope = None
        if ctx.needs_input_grad[2]:
            slope = -(w.conj() * x).real.sum().to(shift)
        if not record:
            w = w.clone()  # drop the reverse graph while keeping the tangent
        return None, w, slope, None, None, None, *partials

    @staticmethod
    def jvp(ctx, source, db, ds, _x, _solve, _apply, *dw):
        x, *weights = ctx.saved_tensors
        with _sharing():
            if not torch.is_grad_enabled() or not any(ctx.needs_input_grad):
                return ctx.solve(_contiguous(source))
            # The incoming residual tangent used a detached solution. Rebuild
            # dK x at the saved output so reverse mode can also reach x.
            _, change = torch.autograd.functional.jvp(
                lambda *values: ctx.evaluate(x, values),
                tuple(weights),
                dw,
                create_graph=True,
            )
            rhs = db - change
            if ds is not None:
                rhs = rhs - ds * x
            return ctx.solve(_contiguous(rhs))


class Solution(Once):
    """``x``, the solution of ``K x = b`` found already, as a function of the
    residual ``source``, whose derivatives are those of ``b - K x`` at fixed
    ``x``.  Forward and backward mode are one solve with ``K`` each."""

    @staticmethod
    def forward(ctx, source, x, solve):
        ctx.solve, ctx.real = solve, not source.is_complex()
        return x.view_as(x)

    @staticmethod
    # x is held fixed above, so no second derivative
    def backward(ctx, g):
        with _sharing():
            w = ctx.solve(_contiguous(g))
        return (w.real if ctx.real else w), None, None

    @staticmethod
    def jvp(ctx, source, *_):
        with _sharing():
            return ctx.solve(_contiguous(source))


class ProximalSolution(Once):
    """``x``, a solution of a problem with priors found already.  ``source``
    carries the derivatives of ``b - N x`` at fixed ``x``, and every ``p`` those
    of a proximal step at a fixed argument, with respect to its parameters.

    ``adjoint(g)`` returns the gradients of the source and of every ``p``;
    ``tangent(source, p)`` the derivative of ``x``."""

    @staticmethod
    def forward(ctx, x, adjoint, tangent, source, *p):
        ctx.adjoint, ctx.tangent, ctx.count = adjoint, tangent, len(p)
        ctx.set_materialize_grads(False)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        if g is None:
            return (None,) * (4 + ctx.count)
        with _sharing():
            w, p = ctx.adjoint(_contiguous(g))
        return None, None, None, w, *p

    @staticmethod
    def jvp(ctx, _x, _a, _t, source, *p):
        with _sharing():
            return ctx.tangent(source, p)


LINEAR = contextvars.ContextVar("mrlang.linear", default=False)
"""Whether a proximal step is recorded for its derivative and that one's transpose,
the derivative along something; a step whose backward pass has none then takes
another way."""


class Linearized:
    """The derivative of a proximal step at a point, by automatic
    differentiation: ``adjoint`` for the gradient, ``tangent`` for forward
    mode.  They are the same for the proximal step of a convex function,
    which is a gradient itself (``symmetric``).  ``again``: for ``tangent``, the step
    is recorded once more, with ``LINEAR`` set."""

    def __init__(
        self, prox, point: torch.Tensor, symmetric: bool = False, again: bool = False
    ) -> None:
        with torch.enable_grad():
            self.point = point.detach().clone().requires_grad_()
            # A proximal step may work in place, which a leaf does not allow.
            self.value = prox(self.point.view_as(self.point))
        self.symmetric = symmetric
        self.prox = prox if again and not symmetric else None

    def adjoint(self, w: torch.Tensor, _step=None) -> torch.Tensor:
        if not self.value.requires_grad:  # a constant
            return torch.zeros_like(self.point)
        (out,) = torch.autograd.grad(self.value, self.point, w, retain_graph=True)
        return out

    def tangent(self, v: torch.Tensor, _step=None) -> torch.Tensor:
        if self.symmetric:
            return self.adjoint(v)
        if self.prox is not None:
            token = LINEAR.set(True)
            try:
                self.__init__(self.prox, self.point)
            finally:
                LINEAR.reset(token)
        # The adjoint is linear in w: its own gradient is the derivative.
        if not self.value.requires_grad:
            return torch.zeros_like(v)
        with torch.enable_grad():
            w = torch.zeros_like(self.value, requires_grad=True)
            (back,) = torch.autograd.grad(self.value, self.point, w, create_graph=True)
            (out,) = torch.autograd.grad(back, w, v)
        return out


# --- operators whose weights are differentiated ----------------------------------


def live(op) -> bool:
    """Whether a derivative can reach something ``op`` is made of: the
    operator was built from a tensor that requires one."""
    if "_live" in op.__dict__ or "_written" in op.__dict__:
        return True
    kept = op._kept
    if "ready" in kept or "still" in kept:  # asked before, here or by _apply.apply
        return False
    parts = getattr(op, "factors", None) or [t for _, t in getattr(op, "terms", ())]
    inner = op.__dict__.get("op")
    for p in parts if inner is None else (*parts, inner):
        if live(p):
            return True
    kept["still"] = True
    return False


#: Of one operator alone, not of another with the same description.
_OWN = "_pair", "_origin"


def remember(op, kind: str, parts: list):
    """Keep with ``op`` the ``"product"`` or ``"sum"`` it was written as,
    where that has live parts.  Kernels run on what it was simplified to
    (``C^H C`` as one array, a Toeplitz function), which no longer knows them."""
    ops = [t for _, t in parts] if kind == "sum" else parts
    if any(live(p) for p in ops) and not any(p.__dict__ is op.__dict__ for p in ops):
        # Simplified, it may be what one of the parts keeps (its normal operator),
        # which must not lead back to them: a description of its own.
        new = object.__new__(type(op))
        new.__dict__.update({k: v for k, v in op.__dict__.items() if k not in _OWN})
        new._written = kind, parts
        return new
    return op


def remember_adjoint(adjoint, op):
    """What ``op`` was written as, for its adjoint."""
    if "_written" in op.__dict__:
        kind, parts = op._written
        if kind == "field":
            still, *given, turned = parts
            return _with_field(still.H, [*given, not turned])
        if kind == "sum":
            parts = [(complex(a).conjugate(), t.H) for a, t in parts]
        else:
            parts = [t.H for t in reversed(parts)]
        adjoint = remember(adjoint, kind, parts)
    return adjoint


def _with_field(still, given: list):
    """``still``, an encoding off resonance or its adjoint, as a function of the field
    map: its kernels, with ``_ByField`` after them."""
    new = object.__new__(type(still))
    new.__dict__.update({k: v for k, v in still.__dict__.items() if k not in _OWN})
    new._written = "field", [still, *given]
    return new


def by_field(op) -> bool:
    """Whether ``op`` is an encoding whose field map is learned, a step of its own."""
    return op.__dict__.get("_written", (None,))[0] == "field"


def off_resonance(still, field: torch.Tensor, times: torch.Tensor):
    """The encoding ``still`` of an image with the phase ``exp(2 pi i field times)``,
    made for the values of ``field``, with a gradient to it."""
    return _with_field(still, [field, constant(times), False])


class _ByField(Once):
    """``out = A x``, or ``A^H x`` where ``turned``, as a function of the field map
    ``f`` in Hz that ``A`` was made for.  With ``T`` what multiplies a sample at time
    ``t`` by ``2 pi i t``, ``dA x = T A (df x)`` whatever kernel applies ``A``: a
    gradient takes one more run of it.  ``out`` has its own derivatives by the rest."""

    absent = True

    @staticmethod
    def forward(ctx, out, field, x, A, times, turned: bool):
        ctx.A, ctx.turned = A, turned
        ctx.save_for_backward(x, times)
        ctx.save_for_forward(x, times)
        ctx.set_materialize_grads(False)
        return out.view_as(out)

    @staticmethod
    def _run(A, v: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return A(_contiguous(v))

    @classmethod
    def backward(cls, ctx, g):
        if g is None or not ctx.needs_input_grad[1]:
            return g, None, None, None, None, None
        x, times = ctx.saved_tensors
        # Re <g, T A (df x)>, or Re <g, df A^H T^H x>.
        back = ctx.A if ctx.turned else ctx.A.H
        image, samples = (g, x) if ctx.turned else (x, g)
        seen = cls._run(back, samples * (-2j * math.pi * times))
        return g, (image.conj() * seen).real, None, None, None, None

    @classmethod
    def jvp(cls, ctx, out, df, *_):
        if df is None:
            return out
        x, times = ctx.saved_tensors
        if ctx.turned:
            more = df * cls._run(ctx.A, x * (-2j * math.pi * times))
        else:
            more = cls._run(ctx.A, df * x) * (2j * math.pi * times)
        return more if out is None else out + more


def apply_live(op, x: torch.Tensor) -> torch.Tensor:
    """``op(x)`` recorded for derivatives with respect to the weights too.
    Every live factor is a step of its own; what is between them runs
    compiled."""
    if "_written" in op.__dict__:
        kind, parts = op._written
        if kind == "sum":
            out = [a * t(x) for a, t in parts]
            return sum(out[1:], start=out[0])
        if kind == "field":
            still, field, times, turned = parts
            field = field.expand(still.oshape if turned else still.ishape)
            return _ByField.apply(still(x), field, constant(x), still, times, turned)
        from ._live_maps import normals

        return _in_turn(normals(op, parts), x)
    if hasattr(op, "_apply_live"):
        return op._apply_live(x, False)
    inner = op.__dict__.get("op")
    if inner is not None:
        return inner._apply_live(x, True)
    if hasattr(op, "factors"):
        return _in_turn(op.factors, x)
    return op._apply_native(x, lambda t, v, out=None: t(v))


def _in_turn(factors, x: torch.Tensor) -> torch.Tensor:
    """The factors of a product one after the other, the last first; coil maps
    beside a non-uniform transform as the one step they are without derivatives."""
    from ._nufft import live_sense

    waiting = list(factors)
    while waiting:
        two = waiting[:-3:-1]
        both = None
        if len(two) == 2 and not any(map(by_field, two)):
            both = live_sense(*two, x)
        x = waiting[-1](x) if both is None else both
        del waiting[-1 if both is None else -2 :]
    return x


class Samples(torch.autograd.Function):
    """The non-uniform transform, differentiable in the trajectory as well:
    the derivative of ``exp(-2 pi i k . r / N)`` along ``k_d`` is a transform
    of the image times ``-2 pi i r_d / N_d``.  (BART and bartorch keep the
    trajectory constant.)  The gradient is made of the same steps, so that it
    can be differentiated again."""

    @staticmethod
    def forward(x, traj, op, adjoint: bool):
        return op._plain(x, adjoint)

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, traj, ctx.op, ctx.adjoint = inputs
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, traj)
        ctx.save_for_forward(x, traj)

    @staticmethod
    def backward(ctx, g):
        if g is None:
            return None, None, None, None
        op, (x, traj), adjoint = ctx.op, ctx.saved_tensors, ctx.adjoint
        dx = dk = None
        if ctx.needs_input_grad[0]:
            dx = Samples.apply(g, traj, op, not adjoint)
        if ctx.needs_input_grad[1]:
            # Re <g, dF x> forward; Re <g, dF^H y> = Re <dF g, y> adjoint.
            image, samples = (g, x) if adjoint else (x, g)
            parts = []
            for d in range(len(op.spatial)):
                moved = Samples.apply(image * op._ramp(d), traj, op, False)
                part = (samples.conj() * moved).real
                parts.append(part.reshape(-1, *op.samples).sum(0))
            dk = torch.stack(parts, -1).to(op.traj.dtype)
        return dx, dk, None, None

    @staticmethod
    def jvp(ctx, dx, dk, *_):
        # Record the transform in the tangent too. A subsequent reverse
        # sweep needs its dependence on the trajectory and the image.
        x, traj = ctx.saved_tensors
        op, out = ctx.op, None
        if dx is not None:
            out = Samples.apply(dx, traj, op, ctx.adjoint)
        if dk is not None:
            for d in range(len(op.spatial)):
                if ctx.adjoint:
                    part = (
                        Samples.apply(x * dk[..., d], traj, op, True)
                        * op._ramp(d).conj()
                    )
                else:
                    part = Samples.apply(x * op._ramp(d), traj, op, False) * dk[..., d]
                out = part if out is None else out + part
        return out
