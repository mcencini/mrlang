"""Signal equations written in PyTorch, run many voxels at a time by the runtime
(runtime/formula.h), and their derivatives, which are never stored.

``read`` gives the equation as programs of steps, or None where PyTorch has to run the
function: ``_equation.py`` says what can be read.
"""

from __future__ import annotations

import copy
import ctypes
import functools
import math
import weakref

import torch

from . import _equation, _items, _stream
from ._autograd import Once
from ._linop import LinearOperator
from ._runtime import formula_library

#: What a program computes (`What` in runtime/formula.h).
SIGNAL, PRODUCT, ADJOINT, MATRIX, NORMAL = 1, 2, 4, 8, 16


class _Array(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("item", ctypes.c_int64),
        ("part", ctypes.c_int64),
        ("strides", ctypes.c_int64 * 4),
        ("adds", ctypes.c_int64),
    ]


class _Task(ctypes.Structure):
    _fields_ = [
        ("n", ctypes.c_int64 * 4),
        ("arrays", _Array * _equation.KNOWN),
        ("known", ctypes.POINTER(_Array)),
        ("apart", ctypes.POINTER(_Array)),
        ("tables", ctypes.c_void_p),
    ]


class _Table(ctypes.Structure):
    _fields_ = [
        *((n, ctypes.c_void_p) for n in "turns shift weight".split()),
        *((n, ctypes.c_int64) for n in ("turns_row", "turns_input")),
        *((n, ctypes.c_int64) for n in ("weight_row", "weight_output")),
        *((n, ctypes.c_int32) for n in "rows inputs outputs shape".split()),
    ]


def serves(x: torch.Tensor) -> bool:
    """Whether there are kernels for unknowns like ``x``."""
    fits = x.dtype == torch.float32 and 2 <= x.dim() <= 5 and x.numel() > 0
    return fits and formula_library(x.device.type) is not None


def read(model, x: torch.Tensor) -> Formula | None:
    """The equation ``model``, from ``(*voxels, unknowns)`` to ``(*voxels, contrasts)``,
    for unknowns like ``x``; None where PyTorch has to run it."""
    try:
        return _read(model, x)
    except Exception:  # what PyTorch or the user's code makes of a stand-in
        return None


def _read(model, x: torch.Tensor) -> Formula:
    nodes, outputs = _equation.read(model, x)
    made = Formula(nodes, outputs, x.shape[-1])
    most = _most(x.device.type, len(made.tables))
    for what in (PRODUCT, NORMAL) if most < math.inf else ():
        if made.program(what, 0, made.contrasts).sizes[2] > most:
            raise _equation.Unreadable("more registers than a card's kernel has")
    return made


def _packed_state(state, fixed, rows):
    shared = rows.reshape(-1, 1).expand(-1, state.shape[1])
    return torch.cat((state, fixed, shared)).mT


class _Transition(Once):
    """Retain the carry at a group boundary, never the expanded sample matrix."""

    @staticmethod
    def forward(ctx, formula, state, fixed, rows):
        ctx.formula = formula
        ctx.save_for_backward(state, fixed, rows)
        return formula.signal(_packed_state(state, fixed, rows)).real.contiguous()

    @staticmethod
    def backward(ctx, grad):
        state, fixed, rows = ctx.saved_tensors
        point = _packed_state(state, fixed, rows)
        columns = ctx.formula.adjoint(point, grad.to(torch.complex64)).mT
        a, b = len(state), len(state) + len(fixed)
        # Shared controls collect contributions from every independent point.
        shared = columns[b:].sum(-1, dtype=torch.float64).float().view_as(rows)
        return None, columns[:a], columns[a:b], shared


@functools.lru_cache(maxsize=16)
def _group_formula(step, states, points, columns, width, length, device):
    # Only for pure, static transitions. No references to actual sample,
    # site or state tensors may enter the cache.
    def model(row):
        current = row[..., :states]
        for i in range(length):
            at = columns + width * i
            current = step(current, row[..., states:columns], row[..., at : at + width])
            if (
                current.shape != row.shape[:-1] + (states,)
                or current.dtype != row.dtype
            ):
                raise ValueError("recurrence changed its state descriptor")
        return current

    example = torch.empty(
        1, columns + length * width, dtype=torch.float32, device=device
    ).expand(points, -1)
    nodes, outputs = _equation.read(model, example)
    if nodes.maps or nodes.tables:
        raise NotImplementedError("recurrence requires explicit inputs")
    return Formula(nodes, outputs, example.shape[-1])


def recurrence(step, initial, fixed, samples, *, group):
    """Compile a real, point-local transition over bounded groups of rows.

    The carry and fixed features have points last. Each sample row is
    shared across points. The transition receives all three with features
    last. The step must be a pure static function. Include every variable
    in these inputs, never in the closure.
    The compiler differentiates the whole group, including dependencies
    through intermediate states. Only the full group and a possible shorter
    tail need distinct programs. Like the sampled pulse, reverse mode is
    first-order.
    """
    from ._call import extension

    if group < 1:
        raise ValueError("invalid recurrence group")
    if any(
        t.ndim != 2 or t.dtype != torch.float32 or t.device != initial.device
        for t in (initial, fixed, samples)
    ):
        raise TypeError("expected FP32 recurrence matrices on one device")
    states, points = initial.shape
    count, width = samples.shape
    if not states or not width or fixed.shape[1] != points:
        raise ValueError("invalid recurrence dimensions")
    if not count or not points:
        return initial.clone()
    native = extension()
    if native is None or not serves(initial.mT):
        raise NotImplementedError("recurrence needs native list and formula modules")

    columns = states + fixed.shape[0]
    compiled = {}

    def advance(carry):
        first, state = carry
        stop = min(first + group, count)
        length = stop - first
        if length not in compiled:

            made = _group_formula(
                step, states, points, columns, width, length, initial.device
            )
            for what in (SIGNAL, ADJOINT):
                if made.program(what, 0, states).sizes[2] > _most(
                    initial.device.type, 0
                ):
                    raise NotImplementedError(
                        "recurrence exceeds the formula register limit"
                    )
            compiled[length] = made
        return stop, _Transition.apply(
            compiled[length], state, fixed, samples[first:stop]
        )

    return native.recurrence(
        (count + group - 1) // group, (0, initial), advance, advance
    )[1]


def _smooth(formula: Formula) -> None:
    # Require explicit coverage when new scalar opcodes are added.
    smooth = set(
        "const load add sub mul div atan2 pow exp log sqrt sin cos tanh erf".split()
    )
    ops = formula.table.view(torch.int32)[:, 0].unique().tolist()
    for op in ops:
        name = _equation.OPERATIONS[op]
        if name not in smooth:
            raise NotImplementedError(f"second-order signal equation excludes {name}")


def _trace_jvp(model, x, direction, *fixed):
    from torch.fx.experimental.proxy_tensor import make_fx

    def tangent(p, d, *args):
        # A first derivative can be constant. Keep the bound directions
        # as explicit graph inputs when differentiating it a second time.
        return torch.func.jvp(lambda z: model(z, *args), (p,), (d,), strict=not args)[1]

    # Differentiate fake arrays before naming the voxel operations.
    # Remove dead primal outputs and forward-AD layout queries.
    graph = make_fx(tangent, tracing_mode="fake", _allow_non_fake_inputs=True)(
        x, direction, *fixed
    )
    for node in graph.graph.nodes:
        if node.op != "call_function":
            continue
        if node.target == torch.ops.aten.detach.default or (
            torch.Tag.nondeterministic_seeded in getattr(node.target, "tags", ())
        ):
            raise NotImplementedError(f"cannot lower {node.target} in a signal JVP")
    graph.graph.eliminate_dead_code()
    graph.recompile()
    return graph


def directional(model, x, direction, jvp) -> tuple[Formula, Formula]:
    """Lower F(p) and F'(p)d with d bound as a voxel map. The ordinary formula
    writer then differentiates only p, in either direction of application."""
    try:
        primal = _read(model, x)
        _smooth(primal)
        rule = _trace_jvp(model, x, direction) if jvp is None else jvp

        def tangent(p):
            d = p.like(p.nodes.known(direction, p.voxels), None, p.shape, p.voxels)
            return rule(p, d)

        result = _read(tangent, x)
        _smooth(result)
    except (NotImplementedError, MemoryError, torch.OutOfMemoryError):
        raise
    except Exception as error:
        raise NotImplementedError(
            f"cannot lower second-order signal equation: {error}"
        ) from error
    if result.contrasts != primal.contrasts:
        raise ValueError("JVP and signal must have the same number of contrasts")
    return primal, result


def mixed_directional(model, x, u, v):
    """Compile F''(p)[u,v]. The adjoint includes the third derivative."""
    try:
        first = _trace_jvp(model, x, u)
        # The JVP of an affine signal does not read the point. Both
        # higher products vanish and need no constant image program.
        if not next(iter(first.graph.nodes)).users:
            return None
        rule = _trace_jvp(first, x, v, u)

        def tangent(p):
            def bind(d):
                return p.like(p.nodes.known(d, p.voxels), None, p.shape, p.voxels)

            return rule(p, bind(v), bind(u))

        result = _read(tangent, x)
        _smooth(result)
        return result
    except (NotImplementedError, MemoryError, torch.OutOfMemoryError):
        raise
    except Exception as error:
        raise NotImplementedError(
            f"cannot lower third-order signal equation: {error}"
        ) from error


#: Programs by the equation's nodes: a fit reads its function again at every step.
_PROGRAMS: dict = {}


class _Program:
    """Steps that ``runtime/formula_writer.h`` wrote, on the host, and on a card."""

    def __init__(self, of: Formula, what: int, first: int, count: int) -> None:
        lib, table, outputs = formula_library("cpu"), of.table, of.outputs
        self.at = lib.mrlang_cpu_formula_write(
            *(table.data_ptr(), len(table), outputs.data_ptr(), len(outputs)),
            *(of.unknowns, what, first, count, of.parts),
            *(of.table_sizes.data_ptr(), of.lists.data_ptr()),
        )
        if not self.at:
            raise MemoryError("a signal equation too long for its registers")
        weakref.finalize(self, lib.mrlang_cpu_formula_drop, self.at)
        self.sizes = (ctypes.c_int64 * 4)()
        self.sizes[3] = len(of.tables)
        lib.mrlang_cpu_formula_read(self.at, self.sizes, None, None)

    @functools.cached_property
    def tables(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The steps and the ports, for a card."""
        steps, ports, *_ = self.sizes
        held = torch.empty(steps, 4, dtype=torch.int32), torch.empty(ports, 3).int()
        read = formula_library("cpu").mrlang_cpu_formula_read
        read(self.at, self.sizes, *(t.data_ptr() for t in held))
        return held


class Formula:
    """A signal equation of one voxel, for all of them.  It holds its operations."""

    def __init__(
        self,
        nodes: _equation._Nodes,
        outputs: torch.Tensor,
        unknowns: int,
        parts: int = 1,
    ) -> None:
        self.table, self.outputs, self.maps = nodes.table(), outputs, nodes.maps
        self.unknowns, self.contrasts, self.parts = unknowns, len(outputs), parts
        self.tables, self.lists = nodes.tables, torch.tensor(nodes.lists).int()
        self.table_sizes = torch.tensor(
            [
                (*t.sizes()[1:], _equation.SHAPES.index(t.shape), t.sizes()[0])
                for t in self.tables
            ]
        ).int()
        held = self.table, outputs, self.lists, self.table_sizes
        #: Whether the images are, which only a table's step reads (`WIDE`).
        self.double = any(getattr(t, "double", False) for t in self.tables)
        self._key = (*(t.numpy().tobytes() for t in held), unknowns, parts)

    def narrowed(self, axis: int, at: int) -> Formula:
        """This for the voxels from ``at`` on along ``axis``."""
        few = copy.copy(self)
        few.maps = [(t, to + at * by[axis], by) for t, to, by in self.maps]
        return few

    def program(self, what: int, first: int, count: int) -> _Program:
        key = hash(self._key), what, first, count
        held = _PROGRAMS.get(key)
        if held is None or held[0] != self._key:
            if len(_PROGRAMS) >= 256:
                _PROGRAMS.clear()
            made = _Program(self, what, first, count)
            held = _PROGRAMS[key] = self._key, made
        return held[1]

    def _run(self, what: int, first: int, count: int, voxels, adds=False, **arrays):
        task = _Task()
        task.n[:] = (1,) * (4 - len(voxels)) + tuple(voxels)
        names, device = ("x", "d", "v", "y", "g", "J"), arrays["x"].device
        for name, t in arrays.items():
            if isinstance(t, tuple | list):  # an array of its own for every contrast
                apart = task.apart = (_Array * len(t))()
                for to, one in zip(apart, t, strict=True):
                    if one.device != device:
                        raise ValueError("formula images and point must share a device")
                    _single(one)
                    c = one.is_complex()
                    one = torch.view_as_real(one) if c else one
                    to.data, to.part = one.data_ptr(), int(c)
                    strides = one.stride()[: len(voxels)]
                    to.strides[:] = (0,) * (4 - len(voxels)) + tuple(strides)
                continue
            if t.device != device:
                raise ValueError("formula operands and point must share a device")
            to, c = task.arrays[names.index(name)], t.is_complex()
            t = torch.view_as_real(t) if c else t
            by = 2 if name == "x" and self.double else 1  # floats of a number
            if by == 1:
                _single(t)
            to.data, to.part = t.data_ptr(), by * int(c)
            if name in "xdg":
                strides = t.stride()[: len(voxels)]
                to.item = t.stride(len(voxels))
            elif name == "J":  # contrasts, unknowns, voxels
                to.item, strides = t.stride(1), t.stride()[2 : 2 + len(voxels)]
            else:
                to.item, strides = t.stride(0), t.stride()[1 : 1 + len(voxels)]
            to.item *= by
            to.strides[:] = (0,) * (4 - len(voxels)) + tuple(by * n for n in strides)
            to.adds = adds and name == "g"
        known = (_Array * max(1, len(self.maps)))()
        for to, (t, offset, strides) in zip(known, self.maps, strict=False):
            if t.device != device:
                raise ValueError("formula maps and point must share a device")
            to.data = t.data_ptr() + 4 * offset
            to.strides[:] = (0,) * (4 - len(voxels)) + tuple(strides[: len(voxels)])
        task.known = known
        if self.tables:
            tables = (_Table * len(self.tables))(
                *(_told(t, device) for t in self.tables)
            )
            task.tables = ctypes.cast(tables, ctypes.c_void_p)
        _start(device.type)(self.program(what, first, count), task, device)

    def signal(self, x, first: int = 0, count: int | None = None) -> torch.Tensor:
        """``(contrasts, *voxels)``, complex, of ``count`` contrasts from ``first``."""
        return self._images(SIGNAL, first, count, x=x)

    def product(self, x, d, first: int = 0, count: int | None = None) -> torch.Tensor:
        """The derivative at ``x`` times a change ``d`` of the unknowns."""
        return self._images(PRODUCT, first, count, x=x, d=d)

    def _images(self, what: int, first: int, count: int | None, **given):
        count = self.contrasts - first if count is None else count
        x = given["x"]
        shape = (count, *x.shape[:-1])
        y = torch.empty(shape, dtype=torch.complex64, device=x.device)
        # Real signals have no other part to write.
        if bool((self.outputs[first : first + count, 1] < 0).any()):
            y.zero_()
        self._run(what, first, count, x.shape[:-1], **given, y=y)
        return y

    def adjoint(self, x, v, first: int = 0, add_to: torch.Tensor | None = None):
        """``Re(J^H v)``, of the contrasts ``v`` from ``first`` on."""
        g = torch.empty_like(x) if add_to is None else add_to
        how = {"x": x, "v": v, "g": g, "adds": add_to is not None}
        self._run(ADJOINT, first, len(v), x.shape[:-1], **how)
        return g

    def matrix(self, x: torch.Tensor) -> torch.Tensor:
        """The derivative itself, ``(contrasts, unknowns, *voxels)``."""
        shape = (self.contrasts, self.unknowns, *x.shape[:-1])
        J = torch.empty(shape, dtype=torch.complex64, device=x.device)
        if bool((self.outputs[:, 1] < 0).any()):
            J.zero_()
        at = 0, self.contrasts, x.shape[:-1]
        registers = self.program(MATRIX, *at[:2]).sizes[2]
        if registers <= _most(x.device.type, len(self.tables)):
            self._run(MATRIX, *at, x=x, J=J)
            return J
        # A column at a time, whose program is one that `_read` has looked at.
        for k, one in enumerate(
            torch.eye(self.unknowns, dtype=torch.float32, device=x.device)
        ):
            self._run(PRODUCT, *at, x=x, d=one.expand(x.shape), y=J[:, k])
        return J


def _single(t: torch.Tensor) -> None:
    if t.dtype not in (torch.float32, torch.complex64):
        raise TypeError(f"the kernels take single precision, not {t.dtype}")


def _only_near(of: Formula) -> bool:
    """Whether all there is to give is the nearest row of a table to numbers as they
    lie, which a step reads itself."""
    ops = of.table.view(torch.int32)[:, 0]
    load, part = (_equation.OPERATIONS.index(name) for name in ("load", "part"))
    return (
        [getattr(t, "double", False) for t in of.tables] == [True]
        and len(of.outputs) == 1
        and int(of.outputs[0, 1]) < 0
        and int(ops[of.outputs[0, 0]]) == part
        and bool((ops[of.lists.long()] == load).all())
    )


class Along:
    """An equation of the numbers that lie along one axis of an image, which takes them
    last, as a function of images: ``equation(s)``, or ``equation(s, known)`` with
    ``known`` of the same voxels.  It is read once for every kind of image."""

    def __init__(self, equation, *, immutable_rows=None) -> None:
        self.equation, self._read, self._tables = equation, {}, []
        self._immutable_rows = immutable_rows

    def _formula(self, x: torch.Tensor, known: torch.Tensor | None) -> Formula:
        key = x.shape, x.dtype, x.device
        if known is None and key in self._read:
            return self._read[key]
        more = () if known is None else (known,)
        nodes, outputs = _equation.read(
            lambda s: self.equation(s, *more), x, immutable_rows=self._immutable_rows
        )
        made = Formula(nodes, outputs, x.shape[-1], 1 + x.is_complex())
        if nodes.double and not _only_near(made):
            raise NotImplementedError(
                "of images in double precision an equation gives which row is nearest"
            )
        self._tables = made.tables  # kept with what was made of them for a device
        if known is None:  # which is taken where it lies
            self._read[key] = made
        return made

    def run(
        self, what: int, x, axis: int, known=None, g=None, onto=None, **images
    ) -> None:
        """``x``, ``g`` and ``onto``: contiguous, with the numbers along ``axis``.
        ``images``: lists of what the outputs are, one after another, each ``(*voxels)``
        or some of them ahead of the voxels; of a signal those of ``onto`` come first.
        ``known``: ``(n, *voxels)``."""
        if not x.numel():
            return
        outer, inner = math.prod(x.shape[:axis]), math.prod(x.shape[axis + 1 :])
        K = x.shape[axis]

        def last(t):  # (outer, K, inner) with K last
            return t.view(outer, K, inner).movedim(1, -1)

        if known is not None:
            known = known.view(-1, outer, inner).movedim(0, -1)
        arrays = {
            name: [one for t in of for one in t.view(-1, outer, inner)]
            for name, of in images.items()
        }
        if onto is not None:
            first = onto.view(outer, K, inner).unbind(1)
            arrays["y"] = [*first, *arrays.get("y", ())]
        arrays |= {} if g is None else {"g": last(g)}
        x = last(x)
        made = self._formula(x, known)
        registers = made.program(what, 0, made.contrasts).sizes[2]
        if registers > _most(x.device.type, len(made.tables)):
            raise NotImplementedError(
                f"{K} numbers of every voxel are too many for a card: use a basis"
            )
        made._run(what, 0, made.contrasts, (outer, inner), x=x, **arrays)


class Derivative(LinearOperator):
    """The derivative of a signal equation at ``x``, worked out from the maps in every
    product: from changes ``(*voxels, unknowns)`` to ``(contrasts, *voxels)``."""

    _native = True
    _label = "a signal equation, worked out from its maps"
    toeplitz = False

    def __init__(self, formula: Formula, x: torch.Tensor, held, adjoint=False) -> None:
        self.formula, self.x, self._held, self.adjoint = formula, x, held, adjoint
        shapes = tuple(x.shape), (formula.contrasts, *x.shape[:-1])
        self.ishape, self.oshape = shapes[::-1] if adjoint else shapes

    def _reversed(self) -> LinearOperator:
        return Derivative(self.formula, self.x, self._held, not self.adjoint)

    def _apply_native(self, v: torch.Tensor) -> torch.Tensor:
        if self.adjoint:
            return self.formula.adjoint(self.x, _plain(v, torch.complex64))
        return self.formula.product(self.x, _plain(v, torch.float32))

    def matrices(self) -> LinearOperator:
        """The same with a matrix in every voxel, for who has to see them."""
        J = self._held(self.x)
        return J.H if self.adjoint else J

    def _name(self) -> str:
        return f"Signal equation{'.H' if self.adjoint else ''}"

    def __repr__(self) -> str:
        n = self.formula.unknowns, self.formula.contrasts
        return f"Derivative({n[0]} unknowns, {n[1]} contrasts)"


def _plain(v: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if v.is_complex() and not dtype.is_complex:
        v = v.real
    return v.to(dtype).resolve_conj().resolve_neg()


class Normal(LinearOperator):
    """``J^H N J`` of a signal equation, some contrasts at a time: only their images are
    held.  ``N``: of an encoding, which has the contrasts apart; None for images."""

    _native = True
    toeplitz = False

    #: Bytes of images worked on at once, by device.
    TOGETHER = {"cpu": 16 << 20, "cuda": 256 << 20}

    def __init__(self, J: Derivative, N: LinearOperator | None) -> None:
        self.J, self.encoding, self.items = J, N, None
        self.ishape = self.oshape = J.ishape
        if N is not None:
            self.items = _items.separate(N)

    @staticmethod
    def serves(J: LinearOperator, N: LinearOperator | None) -> bool:
        if not isinstance(J, Derivative) or J.adjoint:
            return False
        if N is None:
            return True
        found = _items.separate(N) if tuple(N.ishape) == J.oshape else None
        like = torch.empty(J.oshape, device="meta")
        return found is not None and (found.axes, found.shape, found.stride) == (
            (0,),
            J.oshape,
            like.stride(),
        )

    @property
    def H(self) -> LinearOperator:
        return self

    @property
    def _label(self) -> str:
        if self.items is None:
            return Derivative._label
        return f"{self._count()} of {self.items.count} contrasts at a time"

    @property
    def partly(self) -> bool:
        """Whether the images of all contrasts are never held together."""
        return self.items is not None and self._count() < self.items.count

    def _count(self) -> int:
        one = 8 * math.prod(self.J.x.shape[:-1])
        device = self.J.x.device
        room = min(self.TOGETHER.get(device.type, 0), _stream.available(device) // 8)
        return max(1, min(room // one, self.items.count))

    def _of(self, first: int, size: int) -> LinearOperator:
        """The encoding of some contrasts, kept with the whole one for the next step
        unless that would be a copy of its weights."""
        if self.items.copies:
            return self.items.one(first, size)
        kept = self.encoding._kept.setdefault("some contrasts", {})
        if (first, size) not in kept:
            kept[first, size] = self.items.one(first, size)
        return kept[first, size]

    def compare(
        self, b: torch.Tensor, gradient: bool, valued: bool
    ) -> tuple[torch.Tensor | None, float]:
        """``J^H (b - N s)`` for the signal ``s`` where ``J`` is taken and the images
        ``b = E^H y``, and ``<s, N s - 2 b>``, the misfit less ``|y|^2``: each if it is
        asked for.  Some contrasts at a time, as the product."""
        from ._smooth import _dot  # made on top of the solvers

        J, value, count = self.J, 0.0, self._count()
        g = torch.zeros_like(J.x) if gradient else None
        for t in range(0, self.items.count, count):
            n = min(count, self.items.count - t)
            s, some = J.formula.signal(J.x, t, n), b[t : t + n]
            made = self._through(t, s)
            if valued:
                value += _dot(s, made) - 2 * _dot(s, some)
            if gradient:
                J.formula.adjoint(J.x, some - made, t, add_to=g)
        return g, value

    def _through(self, first: int, images: torch.Tensor) -> torch.Tensor:
        """The encoding's normal operator on the ``images`` of some contrasts."""
        if self.items.whole:
            return self._of(first, len(images))(images)
        return torch.stack([self._of(first + i, 0)(v) for i, v in enumerate(images)])

    def _apply_native(self, d: torch.Tensor) -> torch.Tensor:
        J, given = self.J, d
        d = _plain(d, torch.float32)
        g = torch.empty_like(J.x) if self.items is None else torch.zeros_like(J.x)
        if self.items is None:
            how = {"x": J.x, "d": d, "g": g}
            J.formula._run(NORMAL, 0, J.formula.contrasts, J.x.shape[:-1], **how)
        else:
            count, all_of_them = self._count(), self.items.count
            for t in range(0, all_of_them, count):
                n = min(count, all_of_them - t)
                images = J.formula.product(J.x, d, t, n)
                if self.items.whole:
                    images = self._of(t, n)(images)
                else:
                    for i in range(n):
                        images[i] = self._of(t + i, 0)(images[i])
                J.formula.adjoint(J.x, images, t, add_to=g)
        return g.to(given.dtype)

    def _name(self) -> str:
        return "Normal operator of a signal equation"

    def __repr__(self) -> str:
        return f"Normal({self.J!r}, {self.encoding!r})"


def _by_input(device: torch.device) -> bool:
    """Whether kernels want some rows of a table for an input together."""
    return device.type == "cuda"


def _told(table, device: torch.device) -> _Table:
    by_input = _by_input(device)
    if not isinstance(table, _equation.Table):
        made = _Table(turns_row=0)
        if isinstance(table, _equation.Taken):
            of = table.on(device)
            made.turns_row = of.stride(0)
        else:
            of, made.turns_row = table.on(device, by_input)
        made.turns, made.shape = of.data_ptr(), _equation.SHAPES.index(table.shape)
        made.rows, made.inputs, made.outputs = table.sizes()
        return made
    of = table.on(device, by_input)
    _, inputs, outputs = table.sizes()
    apart = [(1, len(of[1])) if by_input else (n, 1) for n in (inputs, outputs)]
    return _Table(
        *(t.data_ptr() for t in of),
        *apart[0],
        *apart[1],
        *table.sizes(),
        _equation.SHAPES.index(table.shape),
    )


def room(program: _Program) -> int:
    """Bytes that a card's kernel needs for its steps, ports and tables."""
    steps, ports, _, tables = program.sizes
    return 16 * steps + 48 * ports + ctypes.sizeof(_Table) * tables


@functools.cache
def _start(kind: str):
    """``call(program, task, device)`` by the kernels for ``kind``."""
    lib = formula_library(kind)

    def on_host(program: _Program, task: _Task, device: torch.device) -> None:
        lib.mrlang_cpu_formula(program.at, ctypes.byref(task))

    def on_card(program: _Program, task: _Task, device: torch.device) -> None:
        steps, ports = program.tables
        held = torch.empty(room(program), dtype=torch.uint8, device=device)
        given = steps.data_ptr(), ports.data_ptr(), program.sizes, ctypes.byref(task)
        with torch.cuda.device(device):
            stream = torch.cuda.current_stream(device).cuda_stream
            failed = lib.mrlang_cuda_formula(*given, held.data_ptr(), stream)
        if failed:
            raise RuntimeError("a card's kernel for a signal equation failed")

    return on_host if kind == "cpu" else on_card


@functools.cache
def _most(kind: str, tables: int) -> float:
    """Registers of the longest program there are kernels for."""
    if kind == "cpu":
        return math.inf
    return formula_library(kind).mrlang_cuda_formula_most(tables)
