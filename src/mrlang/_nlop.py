"""Nonlinear operators: evaluate, linearize, compose.

``F(x)`` evaluates, ``F.linearize(x)`` is the derivative at ``x`` as an
ordinary ``LinearOperator`` (``J(dx)`` and ``J.H(dy)`` are its two products,
``J.N`` the operator of a Gauss-Newton step), and ``A @ F``, ``F @ A``,
``F @ G`` and the sums ``F + G``, ``F - G``, ``c * F`` are nonlinear operators
again.  Because the derivative of ``A @ F`` is the product ``A @ J``, it is
planned like any product: when ``J`` is a compiled operator, ``(A @ J).N`` is
one fused kernel.

Inner products are real, ``Re <a, b>``: ``J.H`` is the adjoint with respect
to that one, which is what makes real parameters and complex data go together
and what PyTorch's gradients mean.
"""

from __future__ import annotations

import contextlib
import copy
import types
from collections.abc import Callable, Sequence

import torch

from ._autograd import Once, linear_map, live, tracked
from ._linop import LinearOperator, Mix, RealPart, _moved
from ._rounding import halves
from ._torchop import TorchOp


def written_over(J: LinearOperator | None, shape, dtype) -> torch.Tensor | None:
    """The matrices of ``J``, an earlier derivative that a solver has no more use for,
    to write the next one into: ``Mix(w) @ RealPart`` with ``w`` of ``shape`` and
    ``dtype``, and maybe more behind it.  None where it is not that."""
    if J is None or isinstance(J, TorchOp):
        return None
    f = J._factors()
    if len(f) < 2 or type(f[0]) is not Mix or type(f[1]) is not RealPart:
        return None
    w = f[0].weights
    return w if (tuple(w.shape), w.dtype) == (tuple(shape), dtype) else None


def refreshed(J: LinearOperator, scale: torch.Tensor | None) -> LinearOperator:
    """``J`` once other numbers are in the matrices of ``written_over``, with ``scale``
    in its ``RealPart``.  What a solver has planned for it stays good: planning anew
    took a third of a T1 fit's time, 16 of 50 ms a step."""
    mix, real = J._factors()[:2]
    if scale is not None:
        real.scale.copy_(scale)
    mix.weights[:0].zero_()  # what is derived from it sees that it changed
    return J


class NonlinearOperator:
    """A differentiable map from tensors of ``ishape`` to tensors of ``oshape``.

    A subclass gives ``_evaluate(x)`` and ``linearize(x)``, and may give
    ``_evaluate_and_linearize(x)`` when the two share work.  Evaluations are
    differentiable with respect to the input, in both of PyTorch's modes:
    ``J.H`` backward and ``J`` forward.
    """

    ishape: tuple[int, ...]
    oshape: tuple[int, ...]

    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def linearize(self, x: torch.Tensor) -> LinearOperator:
        """The derivative at ``x``.  It holds its point: later evaluations
        elsewhere do not change it."""
        raise NotImplementedError

    def _evaluate_and_linearize(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, LinearOperator]:
        return self._evaluate(x), self.linearize(x)

    def _relinearize(
        self, x: torch.Tensor, J: LinearOperator | None
    ) -> tuple[torch.Tensor, LinearOperator]:
        """The same in a solver's loop, which has no more use for ``J``, an
        earlier derivative: it may be written over and returned."""
        return self._evaluate_and_linearize(x)

    def _framed_linearization(self, x):
        """Keep a model's amplitude factor separate when a coil step needs it."""
        return self._solver_linearization(x, None)

    def _solver_linearization(self, x: torch.Tensor, J: LinearOperator | None):
        y, new = self._approximate(x, J) if halves() else self._relinearize(x, J)
        if new is not J and isinstance(new, LinearOperator):
            for f in new._factors():  # where the next one may be written
                if type(f) is Mix:
                    f._refilled = True
        return y, new

    def _approximate(self, x: torch.Tensor, J: LinearOperator | None):
        """``_relinearize`` for a solver's steps, where an operator may round
        its derivative to save memory."""
        return self._relinearize(x, J)

    #: The axes of the unknowns in front of those of space.
    _ahead = 1

    def _read_for(self, x: torch.Tensor) -> NonlinearOperator:
        """This model as it is now, for a fit of unknowns like ``x``."""
        return self

    def _voxels(self, axis: int, at: int, count: int) -> NonlinearOperator | None:
        """This model for ``count`` places from ``at`` on along ``axis`` of the image;
        None where it does not say that it works voxel by voxel."""
        return None

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self._check(x)
        if torch.is_grad_enabled() and self._learned():
            return self._recorded(x)
        return _Evaluate.apply(x, self)

    def _learned(self) -> bool:
        """Whether a gradient is asked for by something this is made of."""
        return any(map(_is_learned, vars(self).values()))

    def _recorded(self, x: torch.Tensor) -> torch.Tensor:
        """The evaluation, recorded by PyTorch for those derivatives too."""
        return self._evaluate(x)

    def _pulled(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor | None:
        """``J(x)^H v`` at a fixed ``x``, recorded for the gradients of ``v`` and of
        what this is made of; None where it changes with neither.  A model that is not
        linear in ``x`` counts as one whose ``J`` does not change: Gauss-Newton leaves
        out all of its second derivatives, and one without the others would be worse
        than none, as they cancel where a parameter only scales an unknown."""
        return self.linearize(x).H(v) if tracked(v) else None

    def _check(self, x: torch.Tensor) -> None:
        if tuple(x.shape) != tuple(self.ishape):
            raise ValueError(f"{self!r} applied to a tensor of shape {tuple(x.shape)}")

    # -- moving -------------------------------------------------------------------

    def to(
        self, device, non_blocking: bool = False, copy: bool = False
    ) -> NonlinearOperator:
        """This operator on ``device``, as for linear ones: itself if what it is
        made of is there already.  A callable's own tensors stay where they are."""
        return _moved(self, torch.device(device), non_blocking, copy)

    def cpu(self) -> NonlinearOperator:
        return self.to("cpu")

    def cuda(self, device=None) -> NonlinearOperator:
        return self.to("cuda" if device is None else device)

    def _moved(self, move) -> NonlinearOperator:
        new = object.__new__(type(self))
        new.__dict__ = {k: move(v) for k, v in self.__dict__.items()}
        return new

    # -- algebra ----------------------------------------------------------------

    def __matmul__(self, other) -> NonlinearOperator:
        return _chain(self, other)

    def __rmatmul__(self, other) -> NonlinearOperator:
        return _chain(other, self)

    def __add__(self, other) -> NonlinearOperator:
        return _sum([(1.0, self), (1.0, other)])

    def __radd__(self, other) -> NonlinearOperator:
        return _sum([(1.0, other), (1.0, self)])

    def __sub__(self, other) -> NonlinearOperator:
        return _sum([(1.0, self), (-1.0, other)])

    def __rsub__(self, other) -> NonlinearOperator:
        return _sum([(1.0, other), (-1.0, self)])

    def __mul__(self, scale) -> NonlinearOperator:
        if not isinstance(scale, int | float | complex):
            return NotImplemented
        if isinstance(self, _Chain) and isinstance(self.stages[-1], _Linear):
            # Into the encoding, which solvers then still find at the end.
            return _chain(scale * self.stages[-1].op, _Chain(self.stages[:-1]))
        return _Sum([(scale, self)])

    __rmul__ = __mul__

    def __neg__(self) -> NonlinearOperator:
        return _Sum([(-1.0, self)])

    def plan(self, device: str = "cpu") -> str:
        """How an evaluation runs, step by step."""
        return "\n".join(
            [f"{self!r}:"] + [f"  {line}" for line in self._describe(device)]
        )

    def _describe(self, device: str) -> list[str]:
        return [f"{self!r}  [PyTorch]"]

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__.lstrip('_')}"
            f"({tuple(self.ishape)} -> {tuple(self.oshape)})"
        )


def _is_learned(v) -> bool:
    if isinstance(v, torch.Tensor):
        return tracked(v)
    if isinstance(v, NonlinearOperator):
        return v._learned()
    if isinstance(v, LinearOperator):
        return live(v)
    if isinstance(v, torch.nn.Module):
        return any(p.requires_grad for p in v.parameters())
    if isinstance(v, dict):
        v = tuple(v.values())
    if callable(v):  # what a user's function reads, or the module it is one of
        inside = [getattr(v, "__self__", None), *_globals_of(v)]
        for cell in getattr(v, "__closure__", None) or ():
            with contextlib.suppress(ValueError):  # one that is not set yet
                inside.append(cell.cell_contents)
        simple = torch.Tensor, torch.nn.Module, list, tuple, dict
        v = [c for c in inside if isinstance(c, simple)]
    return isinstance(v, list | tuple) and any(map(_is_learned, v))


def _globals_of(f) -> list:
    """The variables of its module, or of a notebook, that a function may read."""
    f = getattr(f, "__func__", f)
    around, codes = getattr(f, "__globals__", {}), [getattr(f, "__code__", None)]
    found = []
    for code in codes:  # and of functions inside it
        if code is not None:
            found += [around[n] for n in code.co_names if n in around]
            codes += [c for c in code.co_consts if isinstance(c, types.CodeType)]
    return found


def _pulled_back(fn, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor | None:
    """``J^H v`` of a PyTorch function that is linear in ``x``, but for a constant,
    recorded for what it closes over; None for any other (``_pulled``)."""
    with torch.enable_grad():
        p = x.detach().clone().requires_grad_()
        out = fn(p)
        v = v.to(out.dtype) if out.is_complex() else v.real.to(out.dtype)
        (g,) = torch.autograd.grad(out, p, grad_outputs=v, create_graph=True)
    return g if g.requires_grad and linear_map(g, p) else None


class _Evaluate(Once):
    @staticmethod
    def forward(ctx, x, op):
        ctx.op, ctx.real, ctx.J = op, not x.is_complex(), None
        ctx.save_for_forward(x)
        if ctx.needs_input_grad[0]:
            # One pass gives both, and the backward pass then needs no other.
            y, ctx.J = op._evaluate_and_linearize(x.detach())
            return y
        return op._evaluate(x)

    @staticmethod
    def jvp(ctx, tangent, _):
        if ctx.J is None:
            ctx.J = ctx.op.linearize(ctx.saved_tensors[0].detach())
        return ctx.J(tangent)

    @staticmethod
    def backward(ctx, grad):
        g = ctx.J.H(grad)
        return g.real if ctx.real and g.is_complex() else g, None


def narrowed(
    model: NonlinearOperator, axis: int, count: int, maps: dict | None = None
) -> NonlinearOperator:
    """A copy of ``model`` for ``count`` places along ``axis`` of the image, with the
    attributes ``maps`` in place of its own."""
    few = copy.copy(model)
    for name in ("ishape", "oshape"):
        shape = list(getattr(model, name))
        shape[1 + axis] = count
        setattr(few, name, tuple(shape))
    vars(few).update(maps or {})
    return few


class _Linear(NonlinearOperator):
    """A linear operator among nonlinear ones: its derivative is itself."""

    def __init__(self, op: LinearOperator) -> None:
        self.op = op
        self.ishape, self.oshape = tuple(op.ishape), tuple(op.oshape)

    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)

    def linearize(self, x: torch.Tensor) -> LinearOperator:
        return self.op

    def _pulled(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor | None:
        return self.op.H(v) if tracked(v) or self._learned() else None

    def _describe(self, device: str) -> list[str]:
        return self.op.plan(device).splitlines()

    def __repr__(self) -> str:
        return repr(self.op)


def as_nonlinear(op) -> NonlinearOperator:
    if isinstance(op, NonlinearOperator):
        return op
    if isinstance(op, LinearOperator):
        return _Linear(op)
    raise TypeError(f"{type(op).__name__} is not an operator")


def _operand(op) -> bool:
    return isinstance(op, NonlinearOperator | LinearOperator)


def _chain(outer, inner):
    if not (_operand(outer) and _operand(inner)):
        return NotImplemented
    stages: list[NonlinearOperator] = []  # in order of application
    for op in (inner, outer):
        for s in op.stages if isinstance(op, _Chain) else [as_nonlinear(op)]:
            if stages and isinstance(s, _Linear) and isinstance(stages[-1], _Linear):
                stages[-1] = _Linear(s.op @ stages[-1].op)  # planned as one
            else:
                stages.append(s)
    return stages[0] if len(stages) == 1 else _Chain(stages)


class _Chain(NonlinearOperator):
    def __init__(self, stages: list[NonlinearOperator]) -> None:
        for first, then in zip(stages, stages[1:], strict=False):
            # A model that takes any shape of voxels is checked when it runs.
            if None not in (first.oshape, then.ishape) and tuple(first.oshape) != tuple(
                then.ishape
            ):
                raise ValueError(
                    f"cannot compose {then!r} with {first!r}: "
                    f"{tuple(first.oshape)} is not {tuple(then.ishape)}"
                )
        self.stages = stages
        self.ishape, self.oshape = stages[0].ishape, stages[-1].oshape

    def _check(self, x: torch.Tensor) -> None:
        self.stages[0]._check(x)

    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        for s in self.stages:
            x = s._evaluate(x)
        return x

    def _recorded(self, x: torch.Tensor) -> torch.Tensor:
        for s in self.stages:
            x = s(x)
        return x

    def _evaluate_and_linearize(self, x):
        J = None
        for s in self.stages:
            x, D = s._evaluate_and_linearize(x)
            J = D if J is None else D @ J
        return x, J

    def _framed_linearization(self, x):
        J = None
        for s in self.stages:
            x, D = s._framed_linearization(x)
            J = D if J is None else D @ J
        return x, J

    def _approximate(self, x: torch.Tensor, J: LinearOperator | None):
        J = None
        for s in self.stages:
            x, D = s._approximate(x, None)
            J = D if J is None else D @ J
        return x, J

    def linearize(self, x: torch.Tensor) -> LinearOperator:
        J = None
        for i, s in enumerate(self.stages):
            if i + 1 < len(self.stages):
                x, D = s._evaluate_and_linearize(x)
            else:  # the last value is not needed
                D = s.linearize(x)
            J = D if J is None else D @ J
        return J

    def _pulled(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor | None:
        # Every stage at the point it has now, which counts as fixed too.
        points = [x]
        with torch.no_grad():
            for s in self.stages[:-1]:
                points.append(s._evaluate(points[-1]))
        for i in reversed(range(len(self.stages))):
            s = self.stages[i]
            new = s._pulled(points[i], v)
            if new is None:
                if not any(first._learned() for first in self.stages[:i]):
                    return None
                new = s.linearize(points[i]).H(v)
            v = new
        return v

    def _describe(self, device: str) -> list[str]:
        return [line for s in self.stages for line in s._describe(device)]

    def __repr__(self) -> str:
        return " @ ".join(repr(s) for s in reversed(self.stages))


def _sum(terms):
    if not all(_operand(op) for _, op in terms):
        return NotImplemented
    flat = []
    for c, op in terms:
        if isinstance(op, _Sum):
            flat.extend((c * d, o) for d, o in op.terms)
        else:
            flat.append((c, as_nonlinear(op)))
    return _Sum(flat)


class _Sum(NonlinearOperator):
    """``sum_i c_i F_i(x)``."""

    def __init__(self, terms: list[tuple[complex, NonlinearOperator]]) -> None:
        self.terms = terms
        first = terms[0][1]
        for _, op in terms[1:]:
            if (op.ishape, op.oshape) != (first.ishape, first.oshape):
                raise ValueError(f"cannot add {first!r} and {op!r}")
        self.ishape, self.oshape = first.ishape, first.oshape

    def _check(self, x: torch.Tensor) -> None:
        self.terms[0][1]._check(x)

    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        return _combine([(c, op._evaluate(x)) for c, op in self.terms])

    def _recorded(self, x: torch.Tensor) -> torch.Tensor:
        return sum(c * op(x) for c, op in self.terms)

    def _evaluate_and_linearize(self, x):
        both = [(c, *op._evaluate_and_linearize(x)) for c, op in self.terms]
        y = _combine([(c, v) for c, v, _ in both])
        return y, _sum_of_linear([(c, J) for c, _, J in both])

    def linearize(self, x: torch.Tensor) -> LinearOperator:
        return _sum_of_linear([(c, op.linearize(x)) for c, op in self.terms])

    def _pulled(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor | None:
        parts = [(c.conjugate(), op._pulled(x, v)) for c, op in self.terms]
        parts = [c * g for c, g in parts if g is not None]
        return sum(parts) if parts else None

    def _describe(self, device: str) -> list[str]:
        return [line for _, op in self.terms for line in op._describe(device)]

    def __repr__(self) -> str:
        return (
            "("
            + " + ".join(
                repr(op) if c == 1 else f"{c:g} * {op!r}" for c, op in self.terms
            )
            + ")"
        )


def _combine(terms: list[tuple[complex, torch.Tensor]]) -> torch.Tensor:
    out = None
    for c, v in terms:
        if out is None:
            out = v * c if c != 1 else v.clone()
        else:
            out = out.add_(v, alpha=c)
    return out


def _sum_of_linear(terms: list[tuple[complex, LinearOperator]]) -> LinearOperator:
    if len(terms) == 1 and terms[0][0] == 1:
        return terms[0][1]
    first = terms[0][1]
    return TorchOp(
        lambda d: _combine([(c, J(d)) for c, J in terms]),
        first.ishape,
        first.oshape,
        adjoint=lambda v: _combine([(c.conjugate(), J.H(v)) for c, J in terms]),
        name="Sum of derivatives",
    )


class TorchFunction(NonlinearOperator):
    """A nonlinear operator written in PyTorch, for prototyping.

    ``fn`` maps a tensor of ``ishape`` to one of ``oshape`` and is
    differentiable by PyTorch, real or complex on either side.  It composes
    with compiled operators, which stay fused among themselves; the products
    with its derivative come from automatic differentiation, or from
    ``jvp(x, dx)`` and ``vjp(x, dy)`` when they are given.
    """

    def __init__(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        ishape: Sequence[int],
        oshape: Sequence[int],
        jvp: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        vjp: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        name: str | None = None,
    ) -> None:
        self.fn, self._jvp, self._vjp = fn, jvp, vjp
        self.ishape, self.oshape = tuple(ishape), tuple(oshape)
        self.name = name or getattr(fn, "__name__", type(fn).__name__)

    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(x)

    def linearize(self, x: torch.Tensor) -> LinearOperator:
        x = x.detach()
        return derivative(
            self.fn, x, self.ishape, self.oshape, self._jvp, self._vjp, self.name
        )

    def _pulled(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor | None:
        if self._learned() and self._vjp is None:
            found = _pulled_back(self.fn, x, v)
            if found is not None:
                return found
        return super()._pulled(x, v)

    def __repr__(self) -> str:
        return f"{self.name}({self.ishape} -> {self.oshape})"


def derivative(
    fn, x, ishape, oshape, jvp=None, vjp=None, name="function"
) -> LinearOperator:
    """The derivative of a PyTorch function at ``x`` as an operator."""

    def tangent(d: torch.Tensor) -> torch.Tensor:
        return d.to(x.dtype) if x.is_complex() else d.real.to(x.dtype)

    def forward(d):
        if jvp is not None:
            return jvp(x, tangent(d))
        return torch.func.jvp(fn, (x,), (tangent(d),))[1]

    def adjoint(v):
        if vjp is not None:
            return vjp(x, v)
        with torch.enable_grad():
            p = x.clone().requires_grad_(True)
            out = fn(p)
            v = v.to(out.dtype) if out.is_complex() else v.real.to(out.dtype)
            (g,) = torch.autograd.grad(out, p, grad_outputs=v)
        return g

    return TorchOp(forward, ishape, oshape, adjoint=adjoint, name=f"Jacobian of {name}")
