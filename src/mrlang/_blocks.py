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
of its solution, one more solve, as in bartorch and BART.  ``mr.FixedPoint``
runs a block until nothing moves and has the gradient of that point.

Step sizes and penalties are parameters that stay fixed until
``requires_grad_()`` is called.  The blocks, their states and the order of the
operations are those of bartorch's ``optim/_blocks.py``.

A block writes its step once, as operations on a tape (``_tape.py``), which runs
them in C++ together with their gradient.  A solver of one's own is a
``ProximalBlock`` too: see there.
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Sequence

import torch
from torch import nn

from . import _keeping, _places, _tape
from ._autograd import apart, live, tracked
from ._field import Strained
from ._linop import LinearOperator
from ._precond import bind, chosen, held
from ._solvers import (
    _check_untransformed,
    _inner,
    _library_prior,
    _one_prior,
    _steps,
    kept,
    square,
    top,
)
from ._solvers import _fixed as _fixed_prior
from ._tape import LinearSolve

__all__ = ["LinearSolve", "ProximalBlock", "ISTBlock", "FISTABlock", "ADMMBlock"]


def _plans():
    """What a run has compiled, handed on from state to state and freed with
    the last."""
    return dataclasses.field(
        default_factory=dict, kw_only=True, repr=False, compare=False
    )


class ProximalBlock(nn.Module):
    """One iteration of a proximal solver, as a module: the base of
    ``mr.ISTBlock``, ``mr.FISTABlock`` and ``mr.ADMMBlock``.

    A solver of one's own gives ``start``, which makes a frozen dataclass of
    what an iteration hands to the next, and ``iterate``, which describes one
    on a tape ``t`` and returns the fields that change.  Proximal gradient steps
    with a relaxation::

        class Relaxed(mr.ProximalBlock):
            State = mr.ISTBlock.State

            def __init__(self, prior, step, relax):
                super().__init__([prior])
                self.size, self.relax = self.setting(step), self.setting(relax)

            def start(self, normal, b, x0=None):
                return self.State(torch.zeros_like(b) if x0 is None else x0, b)

            def iterate(self, t, s):
                tau, a = self.value(self.size), self.value(self.relax)
                w = t.sum((1.0, s.x), (-tau, t.normal(s.x)), (tau, s.b))
                z = t.prox(self.prior_at(0, s.k), w, tau)
                return {"x": t.sum((1.0 - a, s.x), (a, z))}

    It then runs in C++ and has its gradient, by everything that is an array
    of the state or a learned setting, without more to write.  The tape has:

    - ``t.normal(v)`` and ``t.apply(op, v)``;
    - ``t.sum((c, v), ...)``, for numbers or learned scalars ``c``;
    - ``t.prox(prior, v, step)``, and ``t.split(prior, v, step)``, which also
      returns ``v`` less the result;
    - ``t.solve(b, rho, linear, start)`` for ``(N + rho sum_j G_j^H G_j) x = b``
      with ``linear = mr.LinearSolve(G, iters, tol)`` kept in the state.

    Combinations that follow one another are one pass over the arrays.  A prior
    that is a network, or that C++ does not know, runs in PyTorch between them.
    ``block.native = False`` runs all of it in PyTorch, which has second
    derivatives too.
    """

    native = True

    def __init__(self, priors=()) -> None:
        super().__init__()
        self.priors = list(priors)
        # What the priors learn is part of this module: weights and noise
        # levels that are parameters, and denoisers that are modules.
        found = [
            (j, m, n, getattr(p, n, None))
            for j, prior in enumerate(self.priors)
            for m, p in enumerate(each_of(prior))
            for n in ("weight", "sigma")
        ]
        found = [f for f in found if isinstance(f[3], nn.Parameter)]
        self.weights = nn.ParameterList([f[3] for f in found])
        self._learned = [f[:3] for f in found]
        inside = [_inside(p) for prior in self.priors for p in each_of(prior)]
        self.modules_inside = nn.ModuleList(
            [m for m in inside if isinstance(m, nn.Module)]
        )

    @staticmethod
    def setting(value) -> nn.Parameter:
        """A parameter that stays fixed until ``requires_grad_()``, in double so
        that it reads back as it was given."""
        value = torch.as_tensor(value, dtype=torch.float64).clone()
        return nn.Parameter(value, requires_grad=False)

    @staticmethod
    def value(p: torch.Tensor):
        """A setting as a number while it is fixed, as a scalar once learned."""
        return p if p.requires_grad else float(p)

    def prior_at(self, j: int, k: int):
        """Prior ``j`` as it is in iteration ``k``."""
        each = self._with_weights(j)
        each = iter([p._at(k) if hasattr(p, "_at") else p for p in each])
        return _made_of(self.priors[j], each)

    def _with_weights(self, j: int) -> list:
        """``each_of`` prior ``j``, with the weights this module has now."""
        each = each_of(self.priors[j])
        for (i, m, name), value in zip(self._learned, self.weights, strict=True):
            # Not the same where ``torch.func.functional_call`` gave another.
            if i == j and getattr(each[m], name) is not value:
                each[m] = copy.copy(each[m])
                setattr(each[m], name, value)
        return each

    @property
    def stationary(self) -> bool:
        """Whether every step is the same map, which has a fixed point then."""
        each = [p for prior in self.priors for p in each_of(prior)]
        return not any(getattr(p, "step", False) is True for p in each)

    def settled(self) -> ProximalBlock:
        """This block with the step it settles at: no random shifts, and the last
        level of a prior that has a list of them."""
        other = copy.copy(self)
        other.priors = [
            p._steady() if hasattr(p, "_steady") else p for p in self.priors
        ]
        return other

    def _separate(self) -> bool:
        """Whether its priors may be others, one for each, on a part of the image."""
        return True

    def held(self, b: torch.Tensor) -> float:
        """How many arrays like the image ``b`` its steps hold."""
        return 4 + len(self.priors)

    def recorded(self, state, tol: float):
        """``state`` for the step whose gradient ``mr.FixedPoint`` iterates to
        ``tol``."""
        return state

    def start(self, normal, b: torch.Tensor, x0: torch.Tensor | None = None):
        """The state before the first iteration, for ``normal = A.N`` and ``b =
        A.H(y)``, from zero or from ``x0``."""
        raise NotImplementedError

    def iterate(self, t, state) -> dict:
        """One iteration on the tape ``t``: the fields of ``state`` it changes."""
        raise NotImplementedError

    def finish(self, t, state) -> dict:
        """The last iteration, after which only ``output`` is asked for: what
        ``iterate`` does, or less."""
        return self.iterate(t, state)

    def output(self, state) -> torch.Tensor:
        """The image of a state."""
        return state.x

    #: The arrays of a state that are zero where ``start`` was not given an image, and
    #: worth knowing as such: nothing is done to them (``Native.zeros``).
    _nothing: tuple[str, ...] = ()

    def zeros(self, state) -> list[torch.Tensor]:
        """``_nothing`` of a state that starts from zero."""
        return [getattr(state, name) for name in self._nothing]

    #: Whether steps may be one list with those before and after them: a list has at
    #: most one linear solve.
    _joins = False

    def _ending(self, t, state):
        """``output`` on the tape that the last step was described to."""
        return state.x

    def _follow(self, state) -> tuple[str, ...]:
        """The fields whose values make a step quicker, and change nothing at the
        fixed point: the others are all that a gradient or an acceleration needs."""
        return ()

    def _tape(self, state, normal):
        arrays = [getattr(state, f.name) for f in dataclasses.fields(state)]
        arrays += [v for a in arrays if isinstance(a, tuple) for v in a]
        plans = getattr(state, "plans", {})
        return _tape.tape(normal, state.b, plans, arrays, self.native)

    def operations(self, state, normal) -> list[_tape.Operation]:
        """What an iteration from ``state`` does, without doing it: the
        operations in their order, with the arrays they read and write.  A prior
        that PyTorch runs is one of them."""
        t = _tape.Listing(normal, state.b)
        return t.operations(state, self.iterate(t, state))

    @apart
    def forward(self, state, normal, last: bool = False):
        """The state after one more iteration; after the ``last``, only ``output``
        may read it."""
        square(normal)
        return self._advance(state, normal, last)

    #: What of a state a step may read after it has called a prior: these arrays
    #: are not written into by the next step.
    _lasting = ("b",)

    #: Whether ``iterate`` tells the tape how far the step went (``moved``).
    measures = False

    def _spends(self) -> bool:
        """Whether nobody sees the arrays between two steps: only mrlang's own code
        runs there, and no hook."""
        own = "mrlang._blocks", "mrlang._pridu"
        each = [p for prior in self.priors for p in each_of(prior)]
        seen = [self, *each, *map(_inside, each)]
        hooks = nn.modules.module
        return (
            type(self).__module__ in own
            and not hooks._global_forward_hooks
            and not hooks._global_forward_pre_hooks
            and all(_silent(p) for p in seen)
        )

    def _measured(self, state, normal) -> bool:
        """Whether ``_advance`` fills ``far``."""
        native = isinstance(self._tape(state, normal), _tape.Native)
        return self.measures and native and self._spends()

    def _advance(
        self, state, normal, last: bool, theirs=None, far=None, zeros=None, reads=None
    ):
        """``theirs``: given by who has all the steps and shows nobody a state
        between them, so its memory is the next step's, but for these arrays: what
        the caller gave to ``start``.  ``far``: a list of two numbers the tape adds
        to, see its ``moved``.  ``zeros``: the arrays of ``state`` that are zero, of
        which those of the new one are left.  ``reads``: the fields of the new state
        whose values somebody reads, if not all."""
        t = self._tape(state, normal)
        t.far = far
        if zeros:
            t.zeros = set(map(id, zeros))
        inner = theirs is not None and isinstance(t, _tape.Native)
        inner = inner and isinstance(normal, LinearOperator) and self._spends()
        t.inner = inner and not last
        if inner:
            fields = [getattr(state, f.name) for f in dataclasses.fields(state)]
            fields += [v for a in fields if isinstance(a, tuple) for v in a]
            arrays = [v for v in fields if isinstance(v, torch.Tensor) and v.dim()]
            lasting = [getattr(state, name) for name in self._lasting]
            kept = {id(v) for v in (*lasting, *theirs)}
            t.spent = {id(v) for v in arrays} - kept
        made = t.finish((self.finish if last else self.iterate)(t, state), reads)
        if "k" not in made and hasattr(state, "k"):
            made["k"] = state.k + 1
        state = dataclasses.replace(state, **made)
        if zeros:
            there = {id(getattr(state, f.name)) for f in dataclasses.fields(state)}
            zeros[:] = [v for v in zeros if id(v) in there]
        return state


def each_of(prior) -> list:
    """The priors of an average, or the one prior there is."""
    from .priors import Average  # made on top of the solvers

    if type(prior) is not Average:
        return [prior]
    return [q for p in prior.priors for q in each_of(p)]


def _made_of(prior, each):
    """``prior`` with the next ones of ``each`` in the place of ``each_of(prior)``."""
    from .priors import Average

    if type(prior) is not Average:
        return next(each)
    return Average(*(_made_of(p, each) for p in prior.priors))


def _inside(prior):
    """The network of a prior, or the prior itself, which may be one."""
    return getattr(prior, "denoiser", getattr(prior, "net", prior))


def given(block) -> list[torch.Tensor]:
    """What the steps of a block, or of several in turn, are functions of beside their
    images: its parameters, and every other tensor that its priors were given or that
    their functions read.  A weight may be what a network says, and no parameter."""
    from ._torchop import _tensors

    found = list(block.parameters())
    for one in getattr(block, "blocks", (block,)):
        for prior in (q for p in getattr(one, "priors", ()) for q in each_of(p)):
            held = list(vars(prior).values())
            if not _library_prior(prior):
                held += [getattr(type(prior), "prox", None), prior]
            found += _tensors(held)
    return list({id(t): t for t in found}.values())


def _learns(block) -> bool:
    """Whether a derivative may reach what the block is made of, its priors'
    tensors, functions and the priors in them included."""

    def asks(prior) -> bool:
        if isinstance(prior, LinearOperator):  # a projection (POCSBlock)
            return live(prior)
        if isinstance(_inside(prior), nn.Module):  # its parameters are the block's
            return any(tracked(v) for v in vars(prior).values())
        return not _fixed_prior(prior)

    own = any(p.requires_grad for p in block.parameters())
    given = getattr(block, "priors", ())
    return own or any(asks(p) for prior in given for p in each_of(prior))


#: A parameter of a block with more entries is an array, not a setting.
_FEW = 64


def _away(p) -> bool:
    return p.device.type != "cpu"


class _Read(torch.autograd.Function):
    """Parameters in host memory, by one copy, and their gradients back by one; None
    for what had no part in the result, as without the copy."""

    @staticmethod
    def forward(ctx, *each):
        ctx.set_materialize_grads(False)
        ctx.device = each[0].device
        return _moved(each, "cpu")

    @staticmethod
    def backward(ctx, *grads):
        back = iter(_moved([g for g in grads if g is not None], ctx.device))
        return tuple(None if g is None else next(back) for g in grads)


def _moved(each, device) -> tuple[torch.Tensor, ...]:
    if not each:
        return ()
    flat = torch.cat([p.detach().reshape(-1).double() for p in each]).to(device)
    pieces = flat.split([p.numel() for p in each])
    return tuple(
        v.reshape(p.shape).to(p.dtype) for p, v in zip(each, pieces, strict=True)
    )


def read_once(blocks) -> list:
    """The ``blocks`` for one run, with their settings and weights in host memory where
    those are on a card: one copy for all, through which gradients go back.  Read one by
    one, each step would wait for the one before it to end on the card."""

    def settings(block):
        own = [(block, n, p) for n, p in block._parameters.items() if p is not None]
        weights = block.weights
        own += [(weights, n, p) for n, p in weights._parameters.items() if not p.dim()]
        return [(m, n, p) for m, n, p in own if p.numel() <= _FEW and _away(p)]

    known = [isinstance(b, ProximalBlock) and b.native and _silent(b) for b in blocks]
    found = [settings(b) if on else [] for b, on in zip(blocks, known, strict=True)]
    each = {id(p): p for own in found for _, _, p in own if p.is_floating_point()}
    if not each or len({p.device for p in each.values()}) > 1:
        return list(blocks)
    read = zip(each.items(), _Read.apply(*each.values()), strict=True)
    here = {at: v if p.requires_grad else v.detach() for (at, p), v in read}
    out = []
    for block, own in zip(blocks, found, strict=True):
        if own:
            block, weights = copy.copy(block), copy.copy(block.weights)
            for module in (block, weights):
                module._parameters = {
                    n: here.get(id(p), p) for n, p in module._parameters.items()
                }
            block._modules = {**block._modules, "weights": weights}
            block.priors = [
                _made_of(prior, iter(block._with_weights(j)))
                for j, prior in enumerate(block.priors)
            ]
        out.append(block)
    return out


def _silent(module) -> bool:
    """A part of mrlang's without a hook, which keeps no array it was given."""
    if not type(module).__module__.startswith("mrlang."):
        return False
    return not isinstance(module, nn.Module) or not (
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks
    )


class ISTBlock(ProximalBlock):
    """One step of iterative soft thresholding, BART's ``ist``: the proximal
    step, then ``x <- z - step (N z - b)``.  ``output`` applies the proximal
    step once more.

    ``step`` is used as given, or, with ``eigen=True``, divided by the
    largest eigenvalue of ``normal``, estimated in ``start``.
    """

    #: The largest eigenvalue, where it is known: of the whole image, for a part.
    divisor: float | None = None

    @dataclasses.dataclass(frozen=True)
    class State:
        x: torch.Tensor
        b: torch.Tensor
        divisor: float = 1.0
        k: int = 0
        plans: dict = _plans()

    def __init__(self, prior, *, step: float = 0.95, eigen: bool = False) -> None:
        _one_prior(prior, type(self).__name__, "ADMMBlock or PRIDUBlock")
        super().__init__([prior])
        self.step = self.setting(step)
        self.eigen = bool(eigen)

    def start(self, normal, b: torch.Tensor, x0: torch.Tensor | None = None) -> State:
        _check_untransformed(self.priors[0], tuple(b.shape))
        x = torch.zeros_like(b) if x0 is None else x0
        if self.eigen and self.divisor is None:
            return self.State(x, b, self.largest(normal, b.detach()))
        return self.State(x, b, self.divisor if self.eigen else 1.0)

    def largest(self, normal, b: torch.Tensor) -> float:
        """The eigenvalue that divides the step."""
        key = "image", tuple(b.shape), b.dtype, b.device
        return kept(normal, key, lambda: top(normal, b))

    def _measures(self, b) -> tuple | None:
        """What ``largest`` depends on beside the operator, where that can be told."""
        return ()

    def _tau(self, state: State, k: int):
        return self.value(self.step) / state.divisor

    def iterate(self, t, s: State) -> dict:
        tau = self._tau(s, s.k)
        z = t.prox(self.prior_at(0, s.k), s.x, tau)
        return {"x": t.sum((1.0, z), (-tau, t.normal(z)), (tau, s.b))}

    _joins, _nothing = True, ("x",)

    def _ending(self, t, state: State):
        k = max(state.k - 1, 0)
        return t.prox(self.prior_at(0, k), state.x, self._tau(state, k))

    @apart
    def output(self, state: State) -> torch.Tensor:
        t = self._tape(state, None)
        return t.finish(self._ending(t, state))


class FISTABlock(ISTBlock):
    """``ISTBlock`` with momentum between the proximal and the gradient step,
    BART's ``fista``: ``t <- (p + sqrt(q + r t^2)) / 2`` for ``pqr``.
    ``hogwild`` halves the step after 10 iterations, 20 more, 40 more, ..."""

    stationary = False  # the momentum grows
    _nothing = "x", "previous"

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
        # Not the same array twice: that would be a list of its own for one step.
        return dataclasses.replace(state, previous=state.x.clone())

    def _tau(self, state: State, k: int):
        tau = super()._tau(state, k)
        return tau * _steps(1.0, k + 1, 1.0, True)[k][0] if self.hogwild else tau

    def iterate(self, t, s: State) -> dict:
        tau = self._tau(s, s.k)
        z = t.prox(self.prior_at(0, s.k), s.x, tau)
        p, q, r = self.pqr
        longer = (p + (q + r * s.t**2) ** 0.5) / 2.0
        m = (s.t - 1.0) / longer
        v = t.sum((1.0 + m, z), (-m, s.previous))
        x = t.sum((1.0, v), (-tau, t.normal(v)), (tau, s.b))
        return {"x": x, "previous": z, "t": longer}


_ENOUGH = 3e-4


class ADMMBlock(ProximalBlock):
    """One step of ADMM, BART's ``admm``: a linear solve for the image, then
    the proximal step and the dual update of every prior.

    ``rho`` is one value or one per iteration (the last is repeated);
    ``alpha`` the over-relaxation; ``cg_iters`` and ``cg_tol`` those of the
    linear solve, which starts from the previous image; ``precond`` its
    preconditioner, as for ``mr.admm``.  By default this is made from ``A.N`` for
    data off the grid and for a basis, where the memory allows, kept with ``A.N``,
    and adapted to ``rho`` wherever that changes; such a solve ends at a residual
    of 3e-4, the others at 1e-5 or after ten steps.  Layers with a fixed number
    of steps, ``cg_iters`` with ``cg_tol=0``, get none, as it would save no time.
    The start gets no gradient of its own.
    """

    @dataclasses.dataclass(frozen=True)
    class State:
        x: torch.Tensor
        b: torch.Tensor
        #: of a prior whose proximal step C++ knows: what goes into that, z + u.
        #: The next step takes z and u from it, which costs less than to keep both
        w: tuple[torch.Tensor, ...]
        #: of the other priors, such as networks
        z: tuple[torch.Tensor, ...]
        u: tuple[torch.Tensor, ...]
        linear: LinearSolve
        #: b - (N + rho sum_j G_j^H G_j) x: the next solve starts with one
        #: ``A^H A`` less, as in ``mr.admm``.  None: it does not
        e: torch.Tensor | None = None
        #: for each ``w`` which prior it is of, that prior and the rho of the step
        after: tuple = ()
        rho: float | torch.Tensor | None = None
        #: of total generalized variation, one a prior that has it
        fields: tuple[torch.Tensor, ...] = ()
        #: of infimal convolutions with a field, their second image
        second: tuple[torch.Tensor, ...] = ()
        k: int = 0
        plans: dict = _plans()

    measures = True
    _alone = False
    #: Whether every step is described as one whose rho may be new, see ``_splits``.
    _varies = False

    def __init__(
        self,
        priors,
        *,
        rho: float | Sequence[float] = 0.5,
        alpha: float = 1.6,
        cg_iters: int | None = None,
        cg_tol: float | None = None,
        precond="auto",
    ) -> None:
        given = [priors] if hasattr(priors, "prox") else list(priors)
        inside = [getattr(p, "convolved", (p,)) for p in given]
        super().__init__([p for some in inside for p in some])
        #: The infimal convolutions, and how many of ``priors`` each of these is.
        self.given = [
            (None if len(some) == 1 else p, len(some))
            for p, some in zip(given, inside, strict=True)
        ]
        self.rho, self.alpha = self.setting(rho), self.setting(alpha)
        if self.rho.dim() > 1 or not self.rho.numel() or bool((self.rho <= 0).any()):
            raise ValueError("rho is a positive value, or a sequence of them")
        if isinstance(precond, str) and precond != "auto":
            raise ValueError('precond is an operator, None or "auto"')
        # So many steps whatever they reach: a preconditioner would save none.
        counted = cg_iters is not None and cg_tol == 0
        self._auto = isinstance(precond, str) and not counted
        self.precond = None if isinstance(precond, str) else precond
        solve = _inner(cg_iters, cg_tol, 0.0, self.precond)
        self.cg_iters, self.cg_tol = solve["iters"], solve["tol"]
        #: Where a solve with a preconditioner of our own ends: about as near as ten
        #: plain steps come (docs/design/solvers.md).
        self._enough = _ENOUGH if cg_tol is None else self.cg_tol

    @property
    def stationary(self) -> bool:
        return self.rho.numel() == 1 and super().stationary

    def start(self, normal, b: torch.Tensor, x0: torch.Tensor | None = None) -> State:
        given, own = [], iter(self.priors)
        for convolved, count in self.given:
            some = [next(own) for _ in range(count)]
            one = some[0] if convolved is None else convolved
            given.append(one.transform(tuple(b.shape)))
        G = LinearSolve(given).transforms
        shapes = [tuple(b.shape if g is None else g.oshape) for g in G]
        one = [self._one(p, s) for p, s in zip(self.priors, shapes, strict=True)]
        w, z, u = (
            tuple(b.new_zeros(s) for s, o in zip(shapes, one, strict=True) if o == on)
            for on in (True, False, False)  # apart: every step is the same list
        )
        after = tuple(
            (j, self.prior_at(j, 0), self._rho(0)) for j, o in enumerate(one) if o
        )
        # Of total generalized variation, whose steps are those of ``mr.admm``.
        v = tuple(
            b.new_zeros((len(g.axes), *b.shape)) for g in G if type(g) is Strained
        )
        x = torch.zeros_like(b) if x0 is None else x0
        precond, tol = self.precond, self.cg_tol
        if self._auto and self._tuned(normal, b, G):
            precond = chosen(normal, b, b.device, once=False)
            if precond is not None:
                tol, plan = self._enough, _keeping.current()
                if plan is not None:  # the rest is for the network
                    plan.memory -= held(normal, b, once=False)
        precond = bind(precond, LinearSolve(given).G, b)
        linear = LinearSolve(given, self.cg_iters, tol, precond)
        second = tuple(torch.zeros_like(b) for g in linear.pairs.values() if _field(g))
        with torch.no_grad():
            e = b.detach()
            if x0 is not None:
                rho = float(self.rho.reshape(-1)[0])
                e = _tape.Plain(normal).left(e, x0.detach(), rho, linear)
        return self.State(x, b, w, z, u, linear, e, after, fields=v, second=second)

    def _tuned(self, normal, b, G) -> bool:
        """Whether a preconditioner may help: not where the solve is one of its own
        for every place along an axis, nor where it would take much of the memory a
        training step is given."""
        if not isinstance(normal, LinearOperator):
            return False
        plan = _keeping.current()
        if plan is not None and held(normal, b, once=False) > plan.memory // 8:
            return False
        return _places.within(normal, G, b, b.device, self.cg_iters) is None

    def recorded(self, state: State, tol: float) -> State:
        # A step of the gradient starts its solve from zero, and has to finish it: as
        # far as the numbers go, beyond which more steps change nothing.
        a = state.linear
        tol = min(a.tol, 0.1 * tol) if a.tol > 0 else 0.1 * tol  # 0: so many steps
        tol = max(tol, 10 * torch.finfo(state.b.dtype).eps)
        linear = LinearSolve(a.given, max(a.iters, 200), tol, a.precond)
        return dataclasses.replace(state, linear=linear)

    def _separate(self) -> bool:
        whole = all(convolved is None for convolved, _ in self.given)
        return whole and self.precond is None

    def _rho(self, k: int):
        if not self.rho.dim():
            return self.value(self.rho)
        at = self.rho[min(k, len(self.rho) - 1)]
        return at if self.rho.requires_grad else float(at)

    def settled(self) -> ADMMBlock:
        # Of its state only the fixed point is wanted, not the image of a network:
        # z + u alone is enough, and one array less in every place of a gradient.
        other = super().settled()
        other._alone = True
        # Its gradient solves to the end, which no preconditioner of ours shortens.
        other._auto = False
        return other

    def _follow(self, state: State) -> tuple[str, ...]:
        # Where the next solve starts and what is left there; a field moves from the
        # image too.
        G = state.linear.transforms
        more = state.linear.pairs or any(type(g) is Strained for g in G)
        return () if more else ("x", "e")

    def _one(self, prior, shape) -> bool:
        """Whether a state has one array of a prior, see ``State.w``."""
        return self._alone or _tape.compiled(prior, shape) is not None

    def finish(self, t, s: State) -> dict:
        # The priors' step after the last solve does not change the image.
        return {"x": self._solve(t, s)[0]}

    def iterate(self, t, s: State) -> dict:
        x, e, rho, duals, fields, images = self._solve(t, s)
        alpha, moved = self.value(self.alpha), iter(fields)
        made = {"x": x, "e": e, "rho": rho}
        w, z, u, after, behind = [], [], [], [], []
        given = []  # to all the priors first: then nobody reads the old duals
        for g, (old, dual), at in zip(s.linear.transforms, duals, images, strict=True):
            if type(g) is Strained:
                # The field again, now behind the image and the other way.
                v = self._move(t, g, at, next(moved), (old, dual), True)
                behind.append(v)
                image = t.lift(g, at, v)
            else:
                image = at if g is None else t.apply(g, at)
            if isinstance(alpha, float):
                rest = _gathered((1.0 - alpha, old), *dual)
            else:  # the gradient of alpha is one array then, image - z
                rest = [*_gathered((1.0, old), *dual), ((-1.0, alpha), old)]
            given.append(t.sum((alpha, image), *rest))
            # All the state follows from z + u, which moves by alpha (image - z).
            far = [(alpha, image), (-alpha, old)]
            t.moved(far, given[-1])
        for j in range(len(given)):
            new, given[j] = given[j], None
            prior = self.prior_at(j, s.k)
            if self._one(prior, new.shape):
                w.append(new)
                after.append((j, prior, rho))
            else:
                near = images[j] if s.linear.transforms[j] is None else None
                two = t.split(prior, new, 1.0 / rho, near)
                for to, v in zip((z, u), two, strict=True):
                    to.append(v)
            del new
        made |= {"w": tuple(w), "z": tuple(z), "u": tuple(u), "after": tuple(after)}
        if s.second:
            pairs = s.linear.pairs.items()
            made["second"] = tuple(images[j + 1] for j, g in pairs if _field(g))
        return made | {"fields": tuple(behind)} if behind else made

    def _duals(self, t, s: State, scale) -> list:
        """For every prior ``z``, and ``scale u`` as the terms of a sum."""
        found, two = [], zip(s.z, s.u, strict=True)
        one = {j: (w, *how) for w, (j, *how) in zip(s.w, s.after, strict=True)}
        for j in range(len(s.linear.transforms)):
            if j in one:  # by the state: the step may have been another block's
                w, prior, rho = one[j]
                near = s.x if s.linear.transforms[j] is None else None
                z = t.prox(prior, w, 1.0 / rho, near)
                less = -scale if isinstance(scale, float) else (-1.0, scale)
                found.append((z, [(scale, w), (less, z)]))
            else:
                z, u = next(two)
                found.append((z, [(scale, u)]))
        return found

    def _solve(self, t, s: State):
        """The image, what is left of its equation, ``rho``, the duals as
        ``_duals`` has them, the fields, and what the transform of each prior
        applies to: the image, or a part of it (see ``_infimal.Pair``)."""
        G, rho = s.linear.transforms, self._rho(s.k)
        # The duals carry 1 / rho of the step before: one of several here, or that
        # of another block.
        same = s.rho is None or s.rho is rho or _fixed(s.rho, rho) and s.rho == rho
        same = same and not self._varies
        scale, e = 1.0 if same else s.rho / rho, s.e
        if e is not None and not same:
            if not torch.is_grad_enabled():
                images = [s.x if g is None else t.pull(g, s.x) for g in s.linear.G]
                e = t.sum((1.0, e), *((s.rho - rho, v) for v in images))
                del images
            else:
                with torch.no_grad():
                    for g in s.linear.G:
                        e = e + (s.rho - rho) * (s.x if g is None else g.N(s.x))
        rhs, fields, duals = [], [], self._duals(t, s, scale)
        pairs, second, before = s.linear.pairs, iter(s.second), {}
        for j, g in pairs.items():
            if _field(g):
                z = next(second)
                before |= {j: t.sum((1.0, s.x), (-1.0, z)), j + 1: z}
        inside, pulled = {*pairs, *(j + 1 for j in pairs)}, {}
        for j, (g, (z, dual)) in enumerate(zip(G, duals, strict=True)):
            if type(g) is Strained:
                at = before.get(j, s.x)
                v = self._move(t, g, at, s.fields[len(fields)], (z, dual), False)
                fields.append(v)
                rest = t.sum(*_below(z, dual), (-1.0, t.lift(g, None, v)))
                pull = t.drop(g, rest)
            elif g is not None or j in inside:
                pull = t.sum(*_below(z, dual))
                pull = pull if g is None else t.apply(g.H, pull)
            if j in inside:
                pulled[j] = pull
            elif g is not None:
                rhs.append((rho, pull))
            else:
                # By numbers times one scalar, whose gradient is one array then.
                if isinstance(scale, float):
                    rhs += [((c, rho), v) for c, v in _below(z, dual)]
                else:
                    rhs.append((rho, z))
                    for c, v in dual:
                        factor = c[0] if isinstance(c, tuple) else 1.0
                        rhs.append(((-factor, s.rho), v))
        for j, pair in pairs.items():
            first = pulled.pop(j)
            pulled[j] = t.sum((1.0, pulled.pop(j + 1)), (-1.0, first))
            rhs += [(rho, first), (rho, t.apply(pair.share, pulled[j]))]
        if e is None:
            x = t.solve(t.sum((1.0, s.b), *rhs), rho, s.linear, s.x)
        else:
            x, e = t.resume(s.b, rhs, rho, s.linear, s.x, e)
        images = [x] * len(G)
        for j, pair in pairs.items():  # the second image, from its own equation
            g = pair.first
            g = g.gradient if type(g) is Strained else g
            own = x if g is None else t.apply(g.H, t.apply(g, x))
            z = t.apply(pair.rest, t.sum((1.0, pulled[j]), (1.0, own)))
            images[j], images[j + 1] = t.sum((1.0, x), (-1.0, z)), z
        return x, e, rho, duals, fields, images

    @staticmethod
    def _move(t, g: Strained, x, v, split, back: bool):
        """``Strained.move``: a field nearer to its best place for an image."""
        rest = t.sum(*_below(*split), (-1.0, t.lift(g, x, v)))
        return t.sum((1.0, v), (1.0, t.sweep(g, t.drop(g, rest, True), back)))


def _field(pair) -> bool:
    return Strained in (type(pair.first), type(pair.second))


def _fixed(*values) -> bool:
    return all(isinstance(v, float) for v in values)


def _gathered(*terms) -> list:
    """Terms of a sum, those of one array with numbers before it as one."""
    out: list = []
    for c, v in terms:
        for i, (d, w) in enumerate(out):
            if w is v and isinstance(c, float) and isinstance(d, float):
                out[i] = (c + d, v)
                break
        else:
            out.append((c, v))
    return [(c, v) for c, v in out if not (_tape.fixed(c) and c == 0.0)]


def _below(z, dual) -> list:
    """The terms of ``z - scale u``."""

    def less(c):
        if isinstance(c, float):
            return -c
        return (-c[0], c[1]) if isinstance(c, tuple) else (-1.0, c)

    return _gathered((1.0, z), *((less(c), v) for c, v in dual))
