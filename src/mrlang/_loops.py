"""The solvers as lists of operations (runtime/common/list.h), as the steps of
unrolled networks are.

A list says what one iteration does.  C++ finds its passes and the place of every
array, runs it again and again (runtime/layers.h), and has the scalars of each turn
from runtime/common/schedule.h.
"""

from __future__ import annotations

import ctypes
import math
from typing import NamedTuple

import torch

from . import _call, _native
from ._native import Pool, ProxStep, _Program

RUN, SUM, SOLVE, STEP, LEAP = 0, 1, 7, 16, 18
AHEAD, LATER, ONCE, AFTER = -1, -2, -3, -4  # ``When`` in runtime/common/ops.h
#: The arrays of proximal gradient steps: the image, the rest of the state, b, what the
#: product makes and, in the same memory, what the prior works in.
X, Z, B, G, ROOM = range(5)


def _entry(function) -> int:
    """Where a callback begins.  (``ctypes.cast`` would leave a cycle, and with it the
    arrays that the callback refers to.)"""
    return ctypes.c_void_p.from_buffer(function).value


class Loop:
    """A list that is a solver, on the arrays of ``pool``: its places are the first
    of them."""

    def __init__(
        self,
        pool: Pool,
        made,
        program: _Program,
        prox: ProxStep | None = None,
        system: _native.System | None = None,
    ) -> None:
        self.pool, self.list, self.prox, self.system = pool, made, prox, system
        self._program = ctypes.pointer(program)
        self._called = None
        self.bind()
        if prox is not None and not prox.native:
            self._call({i: places for i, places in made.unused()})

    @property
    def normal(self):
        """The operator: another part of the problem may have one of its own."""
        return self._program

    @normal.setter
    def normal(self, program) -> None:
        self._program = program
        self.bind()

    def bind(self) -> None:
        """For the arrays as they are now."""
        program, system = self._program.contents, self.system
        program.buffers = self.pool.pointers()
        address, steps = ctypes.addressof(program), len(self.list.steps())
        if system is not None:
            system.normal = self._program
        self.address = self.list.bind(
            (address,) * len(self.list.programs()),
            None if system is None else ctypes.addressof(system),
            ctypes.addressof(program.buffers.contents),
            (ctypes.addressof(self.prox.struct()),) * steps if steps else (),
        )

    def _call(self, unused: dict) -> None:
        """The prior is called back, and has memory that nobody needs meanwhile."""
        pool, prior = self.pool, self.prox.prior

        def step(_turn: int, op: int, _near: int, z: int, t: float) -> int:
            def call() -> None:
                with pool.lent(unused[op][0]):
                    _native.called(prior, pool.at(z), t)

            return pool.guard(call)

        self._called = _native.CALLED(step)
        self.list.calls(_entry(self._called))

    def watch(self, monitor) -> None:
        pool = self.pool

        def shown(_context, i: int, buffer: int) -> int:
            return pool.guard(lambda: monitor(i, pool.at(buffer)))

        self._watch = _native.WATCH(shown)
        self.list.watch(_entry(self._watch))


def launched(_name: str, pool: Pool, loop: Loop) -> int:
    _native._launch("layer", pool, ctypes.c_void_p(loop.address))
    return loop.list.done()


def _check_donation(b, x0, precond, device, apart):
    # The caller transfers exclusive ownership of a fresh correction
    # residual. Storage layout checks alone cannot prove exclusivity.
    if (
        x0 is not None
        or precond is not None
        or apart
        or b.device.type != "cpu"
        or device != b.device
        or b.dtype != torch.complex64
        or not b.is_contiguous()
        or b._base is not None
        or b.untyped_storage().nbytes() != b.nbytes
        or b.requires_grad
        or b.is_conj()
        or b.is_neg()
    ):
        raise ValueError("need a private contiguous CPU correction residual")


def cg(
    normal,
    b,
    lam,
    x0,
    iters,
    tol,
    check,
    precond=None,
    device=None,
    apart=0,
    launch=launched,
    noise=0.0,
    *,
    consume=False,
    placed=None,
) -> torch.Tensor:
    """See ``_solvers.cg``.  Holds x, r, p and q; a preconditioner writes
    into q, which nobody reads between two products.

    ``apart`` of them, x and then r, are kept in page-locked host memory,
    which the passes of a card read and write where it is.  An operator never
    sees these two: x is touched once an iteration and r three times, always
    front to back.  bartorch has all four on one side (``CG(device=)``,
    src/bartorch/optim/_linear.py; mri2qmap-bartorch's ``--cg host``)."""
    device, started = b.device if device is None else device, x0 is not None
    if consume:
        _check_donation(b, x0, precond, device, apart)
        x, r, p, q = (b if i == 1 else _native._room(b, device) for i in range(4))
    else:
        x, r, p, q = (_native._room(b, device, apart=i < apart) for i in range(4))
        r.copy_(b.detach())
    x = x.copy_(x0) if started else x
    pool = Pool([x, r, p, q], device)
    program = _native._program(normal, pool)
    system = _native.System(None, None, 0, 0.0, lam, -1, -1)
    system.noise = noise
    if precond is not None:
        precond.set(0.0, lam)
        inverse = _native.Program(precond.op, pool)
        system.z = _native.CG_Q
        system.inverse = ctypes.pointer(inverse.struct())

    step = _linear(tuple(b.shape), started, iters) if placed is None else placed.step
    run = step.forward(
        None, (True,) * (1 + started), (True,)
    )  # b and x0 are r and x already
    run.linear_solve(lam, max(check, 1), started, bool(apart))
    loop = Loop(pool, run, program.struct(), system=system)
    run.begin(tol)
    try:
        launch("cg", pool, loop)
    finally:
        if apart:
            _native._settle(device)
    return x


def _linear(shape, started, iters, coupled=None):
    step = _call.extension().Step()
    given = [(1.0, -1, step.array(shape)) for _ in range(1 + started)]
    step.system(0, 1, (), 0.0, 0.0, iters, False)
    made = step.add(SOLVE, (given[-1],), 0, (1.0, 0), 0, shape, False)
    if started:
        step.start(given[0][-1])
    if coupled is not None:
        step.mixes(0, coupled)
    step.finish((made,), (), -1, False)
    return step


def place_linear(started, iters, flat, size, bound=None):
    """The existing independent CG runs, each with its own reductions."""
    if not _can_place(flat):
        return None
    step = _linear(tuple(flat.shape), started, iters, _coupled(flat))
    return _place(step, flat, size)


def gradient_steps(
    pool: Pool,
    program: _Program,
    prox: ProxStep,
    room,
    steps,
    check,
    started,
    pqr,
    restart,
    placed=None,
) -> Loop:
    """FISTA, or POGM with "optimized" as ``pqr``, on the arrays of ``pool``.  An
    iteration takes the momentum first, whose weights the last one has settled.
    ``room``: whether the prior has an array to work in."""
    if placed is None:
        shape = tuple(pool.buffers[X].shape)
        scratch = tuple(pool.buffers[ROOM].shape) if room else ()
        step = _gradient(shape, scratch, check, started, pqr, restart)
    else:
        step = placed.step
    run = step.repeated((X, Z), False, (), False, False)
    lengths, shrinks = (tuple(float(s[k]) for s in steps) for k in (0, 1))
    momentum = () if pqr == "optimized" else tuple(map(float, pqr))
    how = max(check, 1), started, momentum, restart
    run.gradient_steps(lengths, shrinks, *how)
    pool.moves = 2
    return Loop(pool, run, program, prox)


def _gradient(shape, room, check, started, pqr, restart, dependencies=None):
    """One list for whole images and for independent places, before layout."""
    step = _call.extension().Step()
    x, z, b = (step.array(shape) for _ in range(3))
    length, shrink, first = range(3)  # the scalars
    step.proximal(0, room, ())
    if dependencies is not None:
        for what, axes in enumerate(dependencies):
            step.mixes(what, axes)

    def add(kind, terms, what=-1, t=(1.0, -1), dual=False) -> int:
        return step.add(kind, terms, what, t, 0, shape, dual)

    if started:
        add(STEP, ((1.0, -1, x),), 0, (1.0, first))
        step.when(AHEAD, x)
    leaps = pqr == "optimized"
    at = x
    if not leaps:
        at = add(SUM, ((1.0, 3, x), (1.0, 4, z)))
        step.when(AFTER, -1)
    g = add(RUN, ((1.0, -1, at),), 1)
    if check:
        step.square(((1.0, -1, g), (-1.0, -1, b)), 0, check)
        step.square(((1.0, -1, b),), 1, ONCE)
    if leaps:
        terms = (1.0, 4, x), (1.0, 6, z), (1.0, length, g), (1.0, 5, b)
        w = add(LEAP, terms, t=(1.0, 3), dual=True)
        made = add(STEP, ((1.0, -1, w),), 0, (1.0, shrink)), w + 1
    else:
        w = add(SUM, ((1.0, -1, at), (-1.0, length, g), (1.0, length, b)))
        made = add(STEP, ((1.0, -1, w),), 0, (1.0, shrink)), x
        if restart:
            step.square(((1.0, -1, made[0]), (-1.0, -1, x)), 2, LATER)
    step.finish(made, (), -1, False)
    return step


def place_gradient(prior, started, pqr, flat, size, bound=None):
    """Apply the product's permutation to an iteration before binding any buffers."""
    from . import _layout, priors

    if not _simple(prior):
        return None
    rank = len(flat.shape)
    # For frames and nested parts, without()/moved() has checked all priors
    # and renumbered their axes already. Only the cut is known independent.
    axes, whole = (
        (_coupled(flat), False)
        if isinstance(flat, Domain)
        else _layout.looks(prior, rank)
    )
    if whole or not _can_place(flat):
        return None
    room = ()
    if type(prior) not in (priors.L1, priors.L2, priors.NonNegative):
        if not hasattr(_call.extension().Step, "by_parts"):
            return None
        if not isinstance(flat, Domain):
            image = (size, *flat.image[1:])
            flat = Domain(tuple(flat.shape), tuple(flat.order), size, image)
        local = bound[0] if bound is not None else prior
        room = _native.coefficients(local, flat.image) or ()
    step = _gradient(
        tuple(flat.shape), room, 0, started, pqr, 0, (axes, _coupled(flat))
    )
    return flat.apply(step, local=True) if room else _place(step, flat, size)


def _can_place(flat):
    return len(flat.shape) <= 4 and hasattr(_call.extension().Step, "by_places")


def _coupled(flat):
    all_axes = (1 << len(flat.shape)) - 1
    # Pure permutations do not require any axis to be independent.
    if isinstance(flat, Domain) and flat.size == flat.shape[flat.order[0]]:
        return all_axes
    return all_axes ^ (1 << flat.order[0])


def _place(step, flat, size):
    if isinstance(flat, Domain):
        return flat.apply(step)
    tile = step.by_places(tuple(flat.order), size)
    if tile is None:
        return None
    return Placed(step, *tile)


class Domain(NamedTuple):
    """Image at the list boundary, and the part that its handles were bound on."""

    shape: tuple[int, ...]
    order: tuple[int, ...]
    size: int
    image: tuple[int, ...]
    stride: tuple[int, ...] = ()
    at: int = 0

    def apply(self, step, local=False):
        tile = step.by_parts(self.order, self.size, self.stride, self.at, local)
        if tile is None or tile[0] != self.image:
            return None
        return Placed(step, *tile)

    def dependencies(self, step, handles):
        for i in range(handles):
            step.mixes(i, _coupled(self))


def _simple(prior):
    """These handles have no arrays besides their local image and scratch."""
    from . import priors as p

    return type(prior) in (
        p.L1,
        p.L2,
        p.NonNegative,
        p.TotalVariation,
        p.Wavelet,
        p.LocallyLowRank,
        p.LocallySparse,
    )


def ordered(order, b, priors):
    """The original domain when the solver only changes the axis order."""
    if b.device.type not in ("cpu", "cuda") or not hasattr(
        _call.extension().Step, "by_parts"
    ):
        return None
    if not all(map(_simple, priors)):
        return None
    axes = tuple(order.order)
    image = tuple(b.shape[a] for a in axes)
    d = Domain(tuple(b.shape), axes, image[0], image)
    return d if _can_place(d) else None


def partition(parts):
    """The innermost partition that will run this list, after _each selected it."""
    from . import _items, _layout

    if parts.device.type not in ("cpu", "cuda") or not hasattr(
        _call.extension().Step, "by_parts"
    ):
        return None, None
    if isinstance(parts, _items.Items):
        parts = parts.places or parts
    if not all(map(_simple, parts.priors)):
        return None, None
    image = tuple(parts.like.shape)
    if isinstance(parts, _items.Items):
        found = parts.found
        order = tuple(range(len(found.shape)))
        d = Domain(found.shape, order, parts.size, image, tuple(found.stride), found.at)
    elif type(parts.flat) in (_layout.Flat, _layout.Several):
        flat = parts.flat
        d = Domain(tuple(flat.shape), tuple(flat.order), parts.size, image)
    else:
        return None, None
    return (parts, d) if _can_place(d) else (None, None)


def on_parts(parts, iteration):
    from . import _items

    if not isinstance(parts, _items.Items):
        return parts.placed
    if iteration is not None:
        selected, domain = partition(parts)
        if domain is not None:
            selected.placed = iteration(domain, domain.size, selected.priors)
            return selected.placed
    return None


class Placed(NamedTuple):
    step: object
    image: tuple[int, ...]
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    near: tuple[int, ...]


def fista(
    normal,
    b,
    prior,
    x0,
    steps,
    tol,
    check,
    pqr,
    monitor,
    launch=launched,
    restart=0,
    *,
    placed=None,
) -> tuple[torch.Tensor, int]:
    """See ``_solvers.fista``.  Holds x, z, and one block for the gradient or, in turn,
    what the prior works in.  A prior that is called back has that block's memory
    meanwhile.  With "optimized" as ``pqr`` it is POGM.  ``restart``: see
    ``_solvers._fista``."""
    started = x0 is not None
    if not steps:
        return _native._start(b, x0), 0
    x = torch.empty(b.shape, dtype=b.dtype, device=b.device)
    x = x.copy_(x0) if started else x
    b = b.contiguous()
    pool = Pool([x, torch.empty_like(x), b, x])
    room = shares(prior, pool, x)
    program = _native._program(normal, pool)
    g = ProxStep(prior, b.shape, pool, len(steps) + 1, not started, room)
    how = max(check, 1) if tol > 0 else 0, started, pqr, restart
    loop = gradient_steps(
        pool, program.struct(), g, room >= 0, steps, *how, placed=placed
    )
    if monitor:
        loop.watch(monitor)
    loop.list.begin(tol)
    done = launch("fista", pool, loop)
    return pool.at(X), done


def applied(prior, v: torch.Tensor, step: float) -> torch.Tensor | None:
    """The proximal step of ``prior``, in the memory of ``v``: a list of this one
    operation.  Beside it there is what the prior works in, where one of PyTorch's
    operations holds an array for each of its results.  None where it is not C++."""
    shape = tuple(v.shape)
    whole = _native.coefficients(prior, shape)
    pool = Pool([v])
    room = pool.add(v.new_empty(whole)) if whole else -1
    prox = ProxStep(prior, shape, pool, coefficients=room)
    if not prox.native:
        return None
    one = _call.extension().Step()
    x = one.array(shape)
    one.proximal(0, whole or (), ())
    one.finish(
        (one.add(STEP, ((1.0, -1, x),), 0, (1.0, 0), 0, shape, False),), (), -1, False
    )
    run = one.forward(None, (True,), (True,))
    run.set((float(step),), 1.0)
    launched("prox", pool, Loop(pool, run, _native._Program(), prox))
    return pool.at(0)


def shares(prior, pool: Pool, like: torch.Tensor) -> int:
    """Gives ``pool`` the array of the gradient, whose memory a prior has in turn: the
    number of what that works in, or -1."""
    whole = _native.coefficients(prior, like.shape)
    shared = like.new_empty(max(like.numel(), math.prod(whole or (0,))))
    pool.buffers[G] = shared[: like.numel()].view(like.shape)
    return pool.add(shared[: math.prod(whole)].view(whole)) if whole else -1
