"""Reads a signal equation that is written in PyTorch as the arithmetic of one voxel.

``read`` runs the user's function once on a stand-in for the unknowns, which has their
shape and type but, in the place of numbers, the names of what was computed
(``_Named``).  Every voxel has the same names, so nothing here has the size of an image,
and arrays that the function closes over (b-values, echo times, known maps) are looked
at as they are.  What is left are the operations of one voxel, which
``runtime/formula_writer.h`` turns into programs; ``_formula.py`` runs them.

A function that does anything else is refused with ``Unreadable``: one that looks at the
values, mixes voxels or asks for a gradient by what it closes over.
"""

from __future__ import annotations

import functools
import hashlib
import math
import weakref

import torch

from ._runtime import formula_library

#: The operations of runtime/formula.h, in their order.
OPERATIONS = (
    "const load add sub mul div max min atan2 pow less equal select "
    "exp log sqrt sin cos tanh erf abs floor rows part"
).split()
_OP = {name: i for i, name in enumerate(OPERATIONS)}
KNOWN = 6  # the arrays before the known maps (`Name` there)
#: Nodes of an equation beyond which it is left to PyTorch: a network, not a formula.
MOST = 1 << 18
#: Rows from which on a matrix is a table, whose sums are one step of a program.
LONG = 32
#: The functions of a table's sums, and what else there is with a table (`Shape` in
#: runtime/formula.h).
SUMS = "cos tanh exp relu".split()
NEAR = "nearest", "nearest paired", "nearest complex"
SHAPES = [*SUMS, "taken", *NEAR, *(f"{shape}, double" for shape in NEAR)]
#: Rows that a register can name.
ROWS = 1 << 24


class Unreadable(Exception):
    """Something that is not the arithmetic of one voxel."""


class _Nodes:
    """The operations of an equation as they come, whole arrays of them at a time."""

    def __init__(self, sizes: tuple[int, ...], double: bool = False) -> None:
        self.sizes, self.count, self.rows, self.maps = sizes, 0, [], []
        self.double = double  # whether the images are
        self.immutable_rows: torch.Tensor | None = None
        self.places: dict = {}  # of the known maps, by where they lie
        self.tables: list[Table] = []
        self.lists: list[int] = []  # what each table's sums are of, one after another

    def add(self, op: str, *of, value=0.0) -> torch.Tensor:
        """Names of ``op`` of each entry of ``of``, names or whole numbers."""
        of = [torch.as_tensor(v) for v in of]
        value = torch.as_tensor(value, dtype=torch.float64)
        *of, value = torch.broadcast_tensors(*of, value)
        n = value.numel()
        if self.count + n > MOST:
            raise Unreadable("too long")
        of += [torch.tensor(-1).expand(value.shape)] * (3 - len(of))
        ints = [torch.full((n,), _OP[op]), *(v.reshape(-1) for v in of)]
        row = torch.empty(n, 3, dtype=torch.float64)
        row.view(torch.int32)[:, :4] = torch.stack(ints, 1).to(torch.int32)
        row[:, 2] = value.reshape(-1)
        self.rows.append(row)
        names = torch.arange(self.count, self.count + n).reshape(value.shape)
        self.count += n
        return names

    def known(self, t: torch.Tensor, dims) -> torch.Tensor:
        """Names of the entries of ``t`` that are the same for no two voxels: along
        ``dims`` lie the voxels, of the axes given there."""
        rest = [i for i, axes in enumerate(dims) if not axes]
        strides, view = [0] * 4, t
        for i, axes in enumerate(dims):
            apart = t.stride(i) if t.shape[i] > 1 else 0
            for axis in reversed(axes):  # several of them may be one here
                strides[axis] = apart
                apart *= self.sizes[axis]
            view = view if not axes else view.narrow(i, 0, 1)
        names = torch.empty(view.shape, dtype=torch.int64)
        flat = names.reshape(-1)
        entries = [0]  # how far each is from the first
        for i in rest:
            steps = [j * t.stride(i) for j in range(t.shape[i])]
            entries = [e + j for e in entries for j in steps]
        for k, offset in enumerate(entries):
            at = t.data_ptr() + 4 * offset, *strides
            if at not in self.places:
                self.places[at] = self.add("load", KNOWN + len(self.maps), 0, 0)
                self.maps.append((t, offset, strides))
            flat[k] = self.places[at]
        return flat.reshape(view.shape)

    def table(self) -> torch.Tensor:
        return torch.cat(self.rows)

    def summed(self, table: Table | Taken | Nearest, x: torch.Tensor) -> torch.Tensor:
        """Names of what ``table`` makes of the numbers ``x``."""
        table = _the_same(table)
        at = len(self.lists), len(self.tables)
        self.lists += x.reshape(-1).tolist()
        self.tables.append(table)
        rows = self.add("rows", at[1], at[0], 0)
        return self.add("part", rows, torch.arange(table.sizes()[2]))


#: Tables by their numbers: an equation may be read again at every step of a fit, and
#: what was made of them for a device is kept with them.
_TABLES: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


def _the_same(table):
    """A table like this one that is in use, or itself."""
    kept = hashlib.blake2b()
    for t in table.of():
        kept.update(t.contiguous().numpy())
    key = table.shape, *(t.shape for t in table.of()), kept.digest()
    return _TABLES.setdefault(key, table)


def _both(t: torch.Tensor) -> torch.Tensor:
    """The numbers of a table for a card: see :meth:`Table.on`."""
    rows = torch.nn.functional.pad(t, (0, -t.shape[1] % 4))
    return torch.cat([t.mT.reshape(-1), rows.reshape(-1), t.new_zeros(32)])


class Table:
    """``y = shape(x @ turns.T + shift) @ weight``, in double precision: `Table` in
    runtime/formula.h.  A cosine is of turns."""

    def __init__(self, turns, shift, shape: str, weight) -> None:
        self.turns, self.shift, self.shape, self.weight = turns, shift, shape, weight
        self._held: dict = {}

    def of(self) -> tuple[torch.Tensor, ...]:
        return self.turns, self.shift, self.weight

    def sizes(self) -> tuple[int, int, int]:
        """Rows, inputs, outputs."""
        return *self.turns.shape, self.weight.shape[1]

    def on(self, device: torch.device, by_input: bool) -> tuple[torch.Tensor, ...]:
        """Turns, shift and weight for the kernels: a row together, or ``by_input`` the
        rows' numbers for one input or output, a multiple of 32 rows, and
        behind them the same with a row together, as whole fours, and 32 zeros."""
        key = device, by_input
        if key not in self._held:
            of = self.of()
            if by_input:
                more = -len(self.shift) % 32
                of = (torch.cat([t, t.new_zeros(more, *t.shape[1:])]) for t in of)
                of = (_both(t) if t.dim() == 2 else t for t in of)
            self._held[key] = tuple(
                t.contiguous().to(device, torch.float32) for t in of
            )
        return self._held[key]


class Taken:
    """``y = numbers[i]``: a table whose rows are taken, TAKEN in runtime/formula.h."""

    shape = "taken"

    def __init__(self, numbers: torch.Tensor) -> None:
        self.numbers = numbers
        self._held: dict = {}

    def of(self) -> tuple[torch.Tensor, ...]:
        if self.numbers.is_complex():
            return (torch.view_as_real(self.numbers),)
        return (self.numbers,)

    def sizes(self) -> tuple[int, int, int]:
        return (
            len(self.numbers),
            1,
            self.numbers.shape[1] * (1 + self.numbers.is_complex()),
        )

    def on(self, device: torch.device) -> torch.Tensor:
        if device not in self._held:
            # Four numbers are one load for a card. Keep the same component
            # order as the search table, with all real parts first.
            rows, _, width = self.sizes()
            pad = -width % 4
            if self.numbers.is_complex() and device.type == "cpu":
                t = self.numbers.new_empty((rows, width + pad), dtype=torch.float32)
                t[:, : width // 2].copy_(self.numbers.real)
                t[:, width // 2 : width].copy_(self.numbers.imag)
                t[:, width:].zero_()
                self._held[device] = t
            else:
                raw = (
                    torch.cat((self.numbers.real, self.numbers.imag), 1)
                    if self.numbers.is_complex()
                    else self.numbers
                )
                t = torch.nn.functional.pad(raw, (0, pad))
                self._held[device] = t.contiguous().to(device, torch.float32)
        return self._held[device]


def _exact_rows(rows: torch.Tensor) -> torch.Tensor:
    """Keep widened singles as singles only if every double bit comes back."""
    narrow = rows.float()
    # Limit verification scratch even for a large dictionary. A later layout
    # may be prepared with denormal flushing enabled, so keep subnormals wide.
    count = max(1, (1 << 16) // max(1, rows.shape[1]))
    for first in range(0, len(rows), count):
        part = slice(first, first + count)
        small = narrow[part]
        if not torch.equal(
            small.double().view(torch.int64), rows[part].view(torch.int64)
        ):
            return rows
        magnitude = small.view(torch.int32) & 0x7FFFFFFF
        if ((magnitude > 0) & (magnitude < 0x800000)).any():
            return rows
    return narrow


class Nearest:
    """``i = argmax(|x @ rows.mH|)``: NEAREST in runtime/formula.h, for real ``x`` or
    ``paired``, a complex one.  ``double``: scored so, of numbers of the images."""

    #: 1: every row is looked at, -1: only those that may win, 0: whichever is faster.
    whole = 0

    def __init__(self, rows: torch.Tensor, paired: bool, double: bool) -> None:
        if len(rows) > ROWS:
            raise Unreadable("more rows than a float can name")
        self.complex, self.paired = rows.is_complex(), paired
        self.rows = torch.cat([rows.real, rows.imag], 1) if self.complex else rows
        self.double = double
        self.shape = NEAR[2 if self.complex else int(paired)]
        self.shape += ", double" * double
        self._held: dict = {}

    def of(self) -> tuple[torch.Tensor, ...]:
        return (self.rows,)

    def sizes(self) -> tuple[int, int, int]:
        count, n = self.rows.shape
        return count, n * (1 + (self.paired and not self.complex)), 1

    def on(self, device: torch.device, together: bool) -> tuple[torch.Tensor, int]:
        """The rows with their cones, a row's numbers ``together`` or not, and
        ``whole``."""
        key = device, together
        if key not in self._held:
            lib = formula_library("cpu")
            # The cone builder always consumes doubles, for either scoring type.
            rows = self.rows.contiguous().double()
            how = (*self.rows.shape, 1 + self.complex)
            how += together, self.double
            dtype = torch.float64 if self.double else torch.float32
            made = torch.empty(lib.mrlang_cpu_formula_cones_size(*how), dtype=dtype)
            given = rows.data_ptr(), *how, made.data_ptr()
            cones = lib.mrlang_cpu_formula_cones(*given)
            if not self.double and not self._held:
                try:
                    kept = _exact_rows(rows)
                    if kept.dtype == torch.float32:
                        self.rows = kept
                except torch.OutOfMemoryError:
                    # Optional retention must not invalidate an already built table.
                    pass
            self._held[key] = made.to(device), cones
        made, cones = self._held[key]
        return made, self.whole if cones else 1


class _Named(torch.Tensor):
    """An array whose entries have names.  ``voxels``: for every dimension the axes of
    the voxels that lie along it, none mostly; there the names have one entry.  A
    complex array has names of two parts."""

    @staticmethod
    def __new__(cls, nodes, re, im, shape, voxels, dtype, device):
        return torch.Tensor._make_wrapper_subclass(
            cls, tuple(shape), dtype=dtype, device=device, requires_grad=False
        )

    def __init__(self, nodes, re, im, shape, voxels, dtype, device) -> None:
        self.nodes, self._im, self.voxels = nodes, im, tuple(voxels)
        #: The names of the real parts, or how they are made (:class:`_Rows`), which may
        #: be how the imaginary ones are, too (:class:`_Scores`).
        self._re = re
        #: Whether no other array has the same numbers: they may be written over.
        self.alone = False

    def _one_by_one(self) -> None:
        size = [1 if v else n for n, v in zip(self.shape, self.voxels, strict=True)]
        if isinstance(self._re, _Rows):
            self._re = self._re.one_by_one(self.nodes).reshape(size)
        elif isinstance(self._re, _Scores):
            parts = self._re.one_by_one(self.nodes)
            parts = (None if p is None else p.reshape(size) for p in parts)
            self._re, self._im = parts

    @property
    def re(self) -> torch.Tensor:
        self._one_by_one()
        return self._re

    @re.setter
    def re(self, names: torch.Tensor) -> None:
        self._re = names

    @property
    def im(self) -> torch.Tensor | None:
        self._one_by_one()
        return self._im

    @im.setter
    def im(self, names: torch.Tensor | None) -> None:
        self._im = names

    def like(self, re, im, shape, voxels, dtype=None) -> _Named:
        if dtype is None:
            dtype = self.dtype
        return _Named(self.nodes, re, im, shape, voxels, dtype, self.device)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        # PyTorch would lay voxels and contrasts along one axis for these.
        whole = {"matmul": _matmul, "__matmul__": _matmul, "einsum": _einsum}
        whole["__rmatmul__"] = lambda a, b: _matmul(b, a)
        run = whole.get(getattr(func, "__name__", ""))
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **(kwargs or {})) if run is None else run(*args)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        name, kwargs = func.overloadpacket.__name__, kwargs or {}
        first = args[0] if args and isinstance(args[0], cls) else None
        written = name.endswith("_") and first is not None and first.alone
        run = _RULES.get(name[:-1] if written else name)
        if run is None or func.namespace != "aten":
            raise Unreadable(str(func))
        out = None if written else _along_rows(name, args, kwargs)
        out = run(func, *args, **kwargs) if out is None else out
        returned = func._schema.returns
        same = not written and any(r.alias_info is not None for r in returned)
        if written:  # nobody else looks at these numbers
            if (out.shape, out.voxels) != (first.shape, first.voxels):
                raise Unreadable("written into something of another shape")
            first.re = out.re
            first.im = out.im if first.dtype.is_complex else None
            return first
        for one in out if isinstance(out, list | tuple) else (out,):
            if isinstance(one, cls):
                one.alone = not same and one is not first
        if same and first is not None:
            first.alone = False
        return out


_RULES = {}


def _rule(*names: str):
    def keep(run):
        for name in names:
            _RULES[name] = run
        return run

    return keep


# --- products with a large matrix -----------------------------------------------------


class _Rows:
    """``shape(x @ turns.T + shift) * by``, one number for each row of ``turns``, not
    worked out: a product with another matrix makes a table of it."""

    def __init__(self, x, turns, shift, shape=None, by=None) -> None:
        self.x, self.turns, self.shift, self.shape, self.by = x, turns, shift, shape, by

    def one_by_one(self, n: _Nodes) -> torch.Tensor:
        x = self.x.reshape(1, -1).expand(self.turns.shape)
        made = _summed(n, n.add("mul", x, n.add("const", value=self.turns)), 1)
        made = n.add("add", made, n.add("const", value=self.shift))
        if self.shape == "relu":
            made = n.add("max", made, _const(n, 0.0))
        elif self.shape is not None:
            made = n.add(self.shape, made)
        if self.by is not None:
            made = n.add("mul", made, n.add("const", value=self.by))
        return made

    def scaled(self, by: torch.Tensor) -> _Rows:
        if self.shape is None:
            shift = self.shift * by
            return _Rows(self.x, self.turns * by.reshape(-1, 1), shift)
        by = by.expand(self.shift.shape) if self.by is None else self.by * by
        return _Rows(self.x, self.turns, self.shift, self.shape, by)

    def table(self, weight: torch.Tensor) -> Table:
        if self.by is not None:
            weight = self.by[:, None] * weight
        by = 1 / (2 * math.pi) if self.shape == "cos" else 1.0
        return Table(self.turns * by, self.shift * by, self.shape, weight)


class _Scores:
    """``x @ rows.mH`` of which one is complex, or its size, not worked out: the row
    with the largest one is a table's."""

    def __init__(self, x, rows: torch.Tensor, size: bool = False) -> None:
        self.x, self.rows, self.size = x, rows, size

    def one_by_one(self, n: _Nodes):
        x = tuple(None if p is None else p.reshape(1, -1) for p in self.x)
        by = self.rows.conj().resolve_conj()
        by = (by.real, by.imag) if by.is_complex() else (by, None)
        by = tuple(None if p is None else n.add("const", value=p) for p in by)
        made = tuple(None if p is None else _summed(n, p, 1) for p in _times(n, x, by))
        return (n.add("sqrt", _squares(n, made)), None) if self.size else made


def _matrix(v) -> torch.Tensor | None:
    """A matrix that the function closes over."""
    plain = isinstance(v, torch.Tensor) and not isinstance(v, _Named)
    if not plain or v.dim() != 2 or v.requires_grad:
        return None
    return _real(v.detach().cpu())


def _real(v: torch.Tensor) -> torch.Tensor:
    """In double precision, and real where it is so."""
    if v.is_complex():
        v = v.resolve_conj()
        return v.to(torch.complex128) if v.imag.any() else v.real.double()
    return v.resolve_neg().double()


def _with_table(a, b) -> _Named | None:
    """``a @ b`` where ``b`` has many columns, or many rows and ``a`` is a function of
    such a product; None for others."""
    m = _matrix(b)
    if m is None or not isinstance(a, _Named) or a.dim() < 2 or a.shape[-1] != len(m):
        return None
    shape = (*a.shape[:-1], m.shape[1])
    dtype = torch.promote_types(a.dtype, b.dtype)
    if isinstance(a._re, _Rows):
        if a._re.shape not in SUMS or m.is_complex():
            return None
        made = a.nodes.summed(a._re.table(m), a._re.x)
        made = made.reshape((1,) * (a.dim() - 1) + (-1,))
        return a.like(made, None, shape, a.voxels, dtype)
    one = not a.voxels[-1] and a.re.numel() == a.shape[-1]
    # Deploy compact rows via NEAREST even for tiny dictionaries. The
    # scalar expansion can underflow when squaring a small complex score.
    rows = a.nodes.immutable_rows
    compact = rows is not None and rows.dtype in (torch.float32, torch.complex64)
    if not one or m.shape[1] < (1 if a.nodes.double or compact else LONG):
        return None
    if a.im is not None or m.is_complex():
        im = None if a.im is None else a.im.expand(a.re.shape)
        made = _Scores((a.re, im), m.mH.resolve_conj())
        return a.like(made, None, shape, a.voxels, dtype)
    shift = torch.zeros(m.shape[1], dtype=torch.float64)
    return a.like(_Rows(a.re, m.mT, shift), None, shape, a.voxels, dtype)


def _shifted(less: bool, a: _Named, b: _Named) -> _Named | None:
    """A product and one more number of the voxel, added to all of it: the number
    is one more that the product is of."""
    first = isinstance(a._re, _Rows)
    rows, more = (a, b) if first else (b, a)
    r = rows._re
    if not isinstance(r, _Rows) or r.shape is not None or isinstance(more._re, _Rows):
        return None
    if more.im is not None or more.re.numel() != 1 or more.dim() != rows.dim():
        return None
    if more.shape[-1] != 1 or more.shape[:-1] != rows.shape[:-1]:
        return None
    if more.voxels[:-1] != rows.voxels[:-1]:
        return None
    of, by = (-1.0 if less and not first else 1.0), (-1.0 if less and first else 1.0)
    column = torch.full((len(r.shift), 1), by, dtype=torch.float64)
    made = _Rows(
        torch.cat([r.x.reshape(-1), more.re.reshape(-1)]),
        torch.cat([of * r.turns, column], 1),
        of * r.shift,
    )
    return rows.like(made, None, rows.shape, rows.voxels, _type_of(torch.add, a, b))


def _along_rows(name: str, args, kwargs) -> _Named | None:
    """What becomes of a product with a large matrix by one more operation, if it stays
    such a product or a function of it; None if its numbers are needed."""
    at = [i for i, v in enumerate(args[:2]) if isinstance(v, _Named)]
    if len(at) == 2 and name in ("add", "sub") and not kwargs:
        return _shifted(name == "sub", *args)
    if len(at) != 1 or kwargs or not isinstance(args[at[0]]._re, _Rows | _Scores):
        return None
    a, r = args[at[0]], args[at[0]]._re
    if isinstance(r, _Scores):
        if name != "abs" or r.size:
            return None
        made = _Scores(r.x, r.rows, True)
        return a.like(made, None, a.shape, a.voxels, a.dtype.to_real())
    if len(args) == 1:
        if name in ("alias", "detach"):
            return a.like(r, None, a.shape, a.voxels)
        if r.shape is not None or name not in ("sin", "abs", *SUMS):
            return None
        if name == "sin":  # a cosine, a quarter of a turn later
            r, name = _Rows(r.x, r.turns, r.shift - math.pi / 2), "cos"
        made = _Rows(r.x, r.turns, r.shift, name)
        return a.like(made, None, a.shape, a.voxels)
    other = args[1 - at[0]]
    if name in ("view", "_unsafe_view", "reshape") and isinstance(other, list | tuple):
        if not other or other[-1] != a.shape[-1]:
            return None
        names = [1 if axes else n for n, axes in zip(a.shape, a.voxels, strict=True)]
        like = a.like(torch.zeros(names).long(), None, a.shape, a.voxels)
        like = _RULES["view"](None, like, other)  # the same with the voxels' axes
        return a.like(r, None, like.shape, like.voxels)
    if len(args) != 2 or name not in ("mul", "div", "add", "sub"):
        return None
    if not isinstance(other, int | float | torch.Tensor):
        return None
    if isinstance(other, torch.Tensor):
        if other.is_complex() or other.requires_grad or other.dim() > 1:
            return None
        if other.dim() and len(other) not in (1, a.shape[-1]):
            return None
    v = torch.as_tensor(other).detach().cpu().double()
    dtype = _type_of(torch.add, *(args if at[0] == 0 else args[::-1]))
    if name == "mul":
        made = r.scaled(v)
    elif name == "div" and at[0] == 0:
        made = r.scaled(1 / v)
    elif name in ("add", "sub") and r.shape is None and (name == "add" or at[0] == 0):
        made = _Rows(r.x, r.turns, r.shift + (v if name == "add" else -v))
    else:
        return None
    return a.like(made, None, a.shape, a.voxels, dtype)


# --- arrays of any two kinds beside each other ---------------------------------------


def _together(*of):
    """The arrays and numbers of an operation as names that broadcast: their parts, the
    shape and the voxels of the result, and one of them to make it like."""
    first = next(v for v in of if isinstance(v, _Named))
    nodes = first.nodes
    shape = torch.broadcast_shapes(
        *(v.shape for v in of if isinstance(v, torch.Tensor))
    )
    voxels = [()] * len(shape)
    for v in of:
        if isinstance(v, _Named):
            if v.nodes is not nodes:
                raise Unreadable("two readings at once")
            for i, axes in enumerate(v.voxels, len(shape) - v.dim()):
                if axes and voxels[i] and voxels[i] != axes:
                    raise Unreadable("voxels beside other voxels")
                voxels[i] = voxels[i] or axes
    parts = []
    for v in of:
        if isinstance(v, _Named):
            for i, axes in enumerate(v.voxels, len(shape) - v.dim()):
                if voxels[i] and not axes and v.shape[i - len(shape)] != 1:
                    raise Unreadable("something else in every voxel")
            parts.append((v.re, v.im))
        else:
            parts.append(_constant(nodes, v, voxels))
    return first, parts, shape, voxels


def _constant(nodes: _Nodes, v, voxels):
    """Names for an array that the function closes over, or for a number."""
    if not isinstance(v, torch.Tensor):
        v = torch.tensor(
            v, dtype=torch.complex128 if isinstance(v, complex) else torch.float64
        )
    if v.requires_grad:
        raise Unreadable("a gradient by what the equation closes over")
    dims = voxels[len(voxels) - v.dim() :] if v.dim() else []
    v = v.detach().resolve_conj().resolve_neg()
    if any(axes and n > 1 for axes, n in zip(dims, v.shape, strict=True)):
        v = v.to(torch.complex64 if v.is_complex() else torch.float32)
        if v.is_complex():
            v = torch.view_as_real(v)
            return tuple(nodes.known(v[..., k], dims) for k in (0, 1))
        return nodes.known(v, dims), None
    v = v.cpu()
    if v.is_complex():
        return tuple(nodes.add("const", value=p) for p in (v.real, v.imag))
    return nodes.add("const", value=v), None


def _name_of(func) -> str:
    """Of an operation, or of the one that it is in place."""
    return func.overloadpacket.__name__.rstrip("_")


def _type_of(func, *args, **kwargs) -> torch.dtype:
    """The type of what PyTorch makes of these."""

    def small(v):
        if isinstance(v, torch.Tensor):
            return torch.empty((1,) * bool(v.dim()), dtype=v.dtype, device="meta")
        return v

    return func(*map(small, args), **kwargs).dtype


# --- sums, products and functions of single numbers ----------------------------------


def _zero(p, like):
    return like.nodes.add("const", value=0.0) if p is None else p


def _times(n: _Nodes, a, b):
    (ar, ai), (br, bi) = a, b
    if ai is None and bi is None:
        return n.add("mul", ar, br), None
    if ai is None or bi is None:
        (r, _), (cr, ci) = (a, b) if ai is None else (b, a)
        return n.add("mul", r, cr), n.add("mul", r, ci)
    return (
        n.add("sub", n.add("mul", ar, br), n.add("mul", ai, bi)),
        n.add("add", n.add("mul", ar, bi), n.add("mul", ai, br)),
    )


def _plus(n: _Nodes, a, b, op: str = "add"):
    (ar, ai), (br, bi) = a, b
    re = n.add(op, ar, br)
    if ai is None and bi is None:
        return re, None
    if bi is None:
        return re, ai + 0 * br
    if ai is None:
        return re, n.add(op, n.add("const", value=torch.zeros(ar.shape)), bi)
    return re, n.add(op, ai, bi)


def _squares(n: _Nodes, a):
    return n.add("add", n.add("mul", a[0], a[0]), n.add("mul", a[1], a[1]))


def _over(n: _Nodes, a, b):
    if b[1] is None:
        parts = [None if p is None else n.add("div", p, b[0]) for p in a]
        return tuple(parts)
    size = _squares(n, b)
    other = b[0], n.add("sub", n.add("const", value=0.0), b[1])
    return _over(n, _times(n, a, other), (size, None))


def _exponential(n: _Nodes, a):
    size = n.add("exp", a[0])
    if a[1] is None:
        return size, None
    turn = n.add("cos", a[1]), n.add("sin", a[1])
    return _times(n, (size, None), turn)


def _made(func, args, kwargs, first, made, shape, voxels):
    dtype = _type_of(func, *args, **kwargs)
    re, im = made
    if dtype.is_complex and im is None:
        im = first.nodes.add("const", value=torch.zeros(re.shape))
    # Names broadcast to what the result has beside the voxels.
    size = [1 if axes else m for m, axes in zip(shape, voxels, strict=True)]
    re, im = (None if p is None else p.expand(size) for p in (re, im))
    return first.like(re, im, shape, voxels, dtype)


@_rule("add", "sub", "rsub")
def _(func, a, b, *, alpha=1):
    name = _name_of(func)
    first, (p, q), shape, voxels = _together(a, b)
    n = first.nodes
    p, q = (q, p) if name == "rsub" else (p, q)
    if alpha != 1:
        by = n.add("const", value=float(alpha)), None
        if name == "rsub":
            q = q[0], q[1]
            p, q = p, _times(n, q, by)
        else:
            q = _times(n, q, by)
    made = _plus(n, p, q, "add" if name == "add" else "sub")
    return _made(func, (a, b), {}, first, made, shape, voxels)


@_rule("mul")
def _(func, a, b):
    first, (p, q), shape, voxels = _together(a, b)
    return _made(func, (a, b), {}, first, _times(first.nodes, p, q), shape, voxels)


@_rule("div")
def _(func, a, b, *, rounding_mode=None):
    first, (p, q), shape, voxels = _together(a, b)
    made = _over(first.nodes, p, q)
    if rounding_mode is not None:
        if rounding_mode != "floor":
            raise Unreadable("division that rounds to zero")
        made = first.nodes.add("floor", made[0]), None
    return _made(func, (a, b), {}, first, made, shape, voxels)


@_rule("pow")
def _(func, a, b):
    first, (p, q), shape, voxels = _together(a, b)
    n = first.nodes
    if p[1] is None and q[1] is None:
        made = n.add("pow", p[0], q[0]), None
    elif isinstance(b, int | float) and b in (2, 3, 4):
        made = p
        for _i in range(int(b) - 1):
            made = _times(n, made, p)
    elif p[1] is None and not isinstance(a, _Named):  # a number to a complex power
        log = n.add("log", p[0]), None
        made = _exponential(n, _times(n, q, log))
    else:
        raise Unreadable("a power of a complex number")
    return _made(func, (a, b), {}, first, made, shape, voxels)


@_rule("maximum", "minimum", "fmax", "fmin", "atan2")
def _(func, a, b):
    first, (p, q), shape, voxels = _together(a, b)
    op = _name_of(func).replace("f", "")[:3].replace("ata", "atan2")
    made = first.nodes.add(op, p[0], q[0]), None
    return _made(func, (a, b), {}, first, made, shape, voxels)


@_rule("lt", "gt", "le", "ge", "eq", "ne")
def _(func, a, b):
    first, (p, q), shape, voxels = _together(a, b)
    if p[1] is not None or q[1] is not None:
        raise Unreadable("complex numbers compared")
    n, name = first.nodes, _name_of(func)
    p, q = (q[0], p[0]) if name in ("gt", "le") else (p[0], q[0])
    made = n.add("equal" if name in ("eq", "ne") else "less", p, q)
    if name in ("le", "ge", "ne"):
        made = _not(n, made)
    return _made(func, (a, b), {}, first, (made, None), shape, voxels)


def _not(n: _Nodes, a):
    return n.add("sub", n.add("const", value=1.0), a)


@_rule("logical_and", "bitwise_and", "logical_or", "bitwise_or")
def _(func, a, b):
    if any(isinstance(v, torch.Tensor) and v.dtype != torch.bool for v in (a, b)):
        raise Unreadable("bits")
    first, (p, q), shape, voxels = _together(a, b)
    op = "mul" if "and" in _name_of(func) else "max"
    made = first.nodes.add(op, p[0], q[0]), None
    return _made(func, (a, b), {}, first, made, shape, voxels)


@_rule("logical_not", "bitwise_not")
def _(func, a):
    if a.dtype != torch.bool:
        raise Unreadable("bits")
    return a.like(_not(a.nodes, a.re), None, a.shape, a.voxels)


@_rule("where")
def _(func, c, a, b):
    first, (s, p, q), shape, voxels = _together(c, a, b)
    n = first.nodes
    if p[1] is not None or q[1] is not None:
        p, q = ((v[0], _zero(v[1], first)) for v in (p, q))
    made = [
        None if u is None else n.add("select", u, v, s[0])
        for u, v in zip(p, q, strict=True)
    ]
    return _made(func, (c, a, b), {}, first, made, shape, voxels)


@_rule("clamp", "clamp_min", "clamp_max", "hardtanh")
def _(func, a, low=None, high=None, *, min=None, max=None):
    if _name_of(func) == "clamp_max":
        low, high = None, low
    low, high = (low if min is None else min), (high if max is None else max)
    for op, v in (("max", low), ("min", high)):
        if v is not None:
            first, (p, q), shape, voxels = _together(a, v)
            size = [1 if axes else m for m, axes in zip(shape, voxels, strict=True)]
            made = first.nodes.add(op, p[0], q[0]).expand(size)
            a = first.like(made, None, shape, voxels)
    return a


@_rule("relu")
def _(func, a):
    zero = a.nodes.add("const", value=0.0)
    return a.like(a.nodes.add("max", a.re, zero), None, a.shape, a.voxels)


@_rule("addcmul", "addcdiv")
def _(func, a, b, c, *, value=1):
    by = b * c if _name_of(func) == "addcmul" else b / c
    return a + (by if value == 1 else value * by)


@_rule("lerp")
def _(func, a, b, w):
    return a + w * (b - a)


def _one(run):
    """A rule for functions of one real number, written with nodes."""

    def rule(func, a):
        if a.im is not None or not a.dtype.is_floating_point:
            raise Unreadable(f"{func} of such numbers")
        return a.like(run(a.nodes, a.re), None, a.shape, a.voxels)

    return rule


def _const(n: _Nodes, v: float):
    return n.add("const", value=v)


for _name in ("log", "sin", "cos", "tanh", "erf", "floor"):
    _RULES[_name] = _one(lambda n, a, op=_name: n.add(op, a))
_RULES |= {
    "rsqrt": _one(lambda n, a: n.add("div", _const(n, 1.0), n.add("sqrt", a))),
    "log1p": _one(lambda n, a: n.add("log", n.add("add", a, _const(n, 1.0)))),
    "log2": _one(
        lambda n, a: n.add("mul", n.add("log", a), _const(n, 1 / math.log(2)))
    ),
    "log10": _one(
        lambda n, a: n.add("mul", n.add("log", a), _const(n, 1 / math.log(10)))
    ),
    "exp2": _one(lambda n, a: n.add("exp", n.add("mul", a, _const(n, math.log(2))))),
    "tan": _one(lambda n, a: n.add("div", n.add("sin", a), n.add("cos", a))),
    "erfc": _one(lambda n, a: n.add("sub", _const(n, 1.0), n.add("erf", a))),
    "sign": _one(
        lambda n, a: n.add(
            "sub",
            n.add("less", _const(n, 0.0), a),
            n.add("less", a, _const(n, 0.0)),
        )
    ),
}


@_rule("expm1")
def _(func, a):
    # 2 tanh(a/2) / (1 - tanh(a/2)): no difference of numbers alike near zero.
    if a.im is not None:
        raise Unreadable("expm1 of a complex number")
    n = a.nodes
    t = n.add("tanh", n.add("mul", a.re, _const(n, 0.5)))
    small = n.add(
        "div", n.add("mul", t, _const(n, 2.0)), n.add("sub", _const(n, 1.0), t)
    )
    large = n.add("sub", n.add("exp", a.re), _const(n, 1.0))
    near = n.add("less", n.add("abs", a.re), _const(n, 1.0))
    return a.like(n.add("select", small, large, near), None, a.shape, a.voxels)


@_rule("sinh", "cosh")
def _(func, a):
    if a.im is not None:
        raise Unreadable("of a complex number")
    n, half = a.nodes, _const(a.nodes, 0.5)
    e = n.add("exp", a.re)
    other = n.add("div", _const(n, 1.0), e)
    op = "sub" if _name_of(func) == "sinh" else "add"
    return a.like(n.add("mul", n.add(op, e, other), half), None, a.shape, a.voxels)


@_rule("sinc")
def _(func, a):
    if a.im is not None:
        raise Unreadable("sinc of a complex number")
    n = a.nodes
    x = n.add("mul", a.re, _const(n, math.pi))
    zero = n.add("less", n.add("abs", x), _const(n, 1e-3))
    safe = n.add("select", _const(n, 1.0), x, zero)
    near = n.add(
        "sub", _const(n, 1.0), n.add("mul", n.add("mul", x, x), _const(n, 1 / 6))
    )
    made = n.add("select", near, n.add("div", n.add("sin", safe), safe), zero)
    return a.like(made, None, a.shape, a.voxels)


@_rule("sigmoid")
def _(func, a):
    n, half = a.nodes, _const(a.nodes, 0.5)
    t = n.add("tanh", n.add("mul", a.re, half))
    return a.like(n.add("add", n.add("mul", t, half), half), None, a.shape, a.voxels)


@_rule("neg")
def _(func, a):
    n, by = a.nodes, _const(a.nodes, -1.0)
    parts = [None if p is None else n.add("mul", p, by) for p in (a.re, a.im)]
    return a.like(*parts, a.shape, a.voxels)


@_rule("reciprocal")
def _(func, a):
    one = a.nodes.add("const", value=1.0), None
    return a.like(*_over(a.nodes, one, (a.re, a.im)), a.shape, a.voxels)


@_rule("square")
def _(func, a):
    return a * a


@_rule("exp")
def _(func, a):
    return a.like(*_exponential(a.nodes, (a.re, a.im)), a.shape, a.voxels)


@_rule("sqrt")
def _(func, a):
    if a.im is not None:
        raise Unreadable("the root of a complex number")
    return a.like(a.nodes.add("sqrt", a.re), None, a.shape, a.voxels)


@_rule("abs")
def _(func, a):
    n = a.nodes
    if a.im is None:
        return a.like(n.add("abs", a.re), None, a.shape, a.voxels)
    size = n.add("sqrt", _squares(n, (a.re, a.im)))
    return a.like(size, None, a.shape, a.voxels, a.dtype.to_real())


@_rule("angle")
def _(func, a):
    if a.im is None:
        raise Unreadable("the angle of a real number")
    angle = a.nodes.add("atan2", a.im, a.re)
    return a.like(angle, None, a.shape, a.voxels, a.dtype.to_real())


@_rule("complex", "polar")
def _(func, a, b):
    first, (p, q), shape, voxels = _together(a, b)
    n, made = first.nodes, (p[0], q[0])
    if _name_of(func) == "polar":
        made = _times(n, (p[0], None), (n.add("cos", q[0]), n.add("sin", q[0])))
    made = torch.broadcast_tensors(*made)
    size = [1 if axes else m for m, axes in zip(shape, voxels, strict=True)]
    dtype = torch.promote_types(a.dtype, b.dtype).to_complex()
    return first.like(*(p.expand(size) for p in made), shape, voxels, dtype)


@_rule("real", "imag")
def _(func, a):
    part = a.re if _name_of(func) == "real" else a.im
    if part is None:
        raise Unreadable("the imaginary part of a real number")
    return a.like(part, None, a.shape, a.voxels, a.dtype.to_real())


@_rule("view_as_real", "_view_as_real_physical")
def _(func, a):
    parts = torch.stack(torch.broadcast_tensors(a.re, a.im), -1)
    return a.like(parts, None, (*a.shape, 2), (*a.voxels, ()), a.dtype.to_real())


@_rule("view_as_complex")
def _(func, a):
    if a.voxels[-1]:
        raise Unreadable("two voxels as one number")
    parts = a.re[..., 0], a.re[..., 1]
    return a.like(*parts, a.shape[:-1], a.voxels[:-1], a.dtype.to_complex())


@_rule("conj", "_conj", "_conj_physical", "conj_physical", "resolve_conj")
def _(func, a):
    if a.im is None or _name_of(func) == "resolve_conj":
        return a
    im = a.nodes.add("mul", a.im, _const(a.nodes, -1.0))
    return a.like(a.re, im, a.shape, a.voxels)


@_rule("to", "_to_copy")
def _(func, a, *_, dtype=None, **__):
    dtype = dtype or a.dtype
    if dtype in (torch.int32, torch.int64):
        if a.im is not None:
            raise Unreadable("a complex number as a whole one")
        return a.like(_whole(a.nodes, a), None, a.shape, a.voxels, dtype)
    if not (dtype.is_floating_point or dtype.is_complex):
        raise Unreadable("other whole numbers")
    im = a.im if dtype.is_complex else None
    if dtype.is_complex and im is None:
        im = a.nodes.add("const", value=torch.zeros(a.re.shape))
    return a.like(a.re, im, a.shape, a.voxels, dtype)


@_rule(
    "clone", "detach", "alias", "lift_fresh", "contiguous", "resolve_neg", "positive"
)
def _(func, a, **_):
    return a.like(a.re, a.im, a.shape, a.voxels)


@_rule("ones_like", "zeros_like", "full_like")
def _(func, a, *value, dtype=None, **_):
    value = {"o": 1.0, "z": 0.0}.get(_name_of(func)[0], *value[:1])
    return torch.full((), value, dtype=dtype or a.dtype, device=a.device).expand(
        a.shape
    )


# --- the same numbers in other places ------------------------------------------------


def _moved(a: _Named, how, shape, voxels) -> _Named:
    im = None if a.im is None else how(a.im.expand(a.re.shape))
    return a.like(how(a.re), im, shape, voxels)


def _own(a: _Named, dim: int) -> int:
    """Dimension ``dim`` of ``a``, along which no voxels may lie."""
    dim %= max(a.dim(), 1)
    if a.voxels[dim]:
        raise Unreadable("voxels mixed or taken out")
    return dim


@_rule("select")
def _(func, a, dim, index):
    dim = _own(a, dim)
    drop = [i for i in range(a.dim()) if i != dim]
    shape, voxels = [a.shape[i] for i in drop], [a.voxels[i] for i in drop]
    return _moved(a, lambda p: p.select(dim, index), shape, voxels)


@_rule("slice")
def _(func, a, dim=0, start=None, end=None, step=1):
    dim %= a.dim()
    whole = range(a.shape[dim])[slice(start, end, step)]
    if len(whole) == a.shape[dim] and step == 1:  # PyTorch wants another tensor
        return _moved(a, lambda p: p, a.shape, a.voxels)
    dim = _own(a, dim)
    at = torch.tensor(list(whole), dtype=torch.int64)
    shape = [len(whole) if i == dim else n for i, n in enumerate(a.shape)]
    return _moved(a, lambda p: p.index_select(dim, at), shape, a.voxels)


@_rule("narrow")
def _(func, a, dim, start, length):
    return a[(slice(None),) * (dim % a.dim()) + (slice(start, start + length),)]


@_rule("index_select")
def _(func, a, dim, index):
    if not isinstance(a, _Named) or isinstance(index, _Named):
        raise Unreadable("an index of its own in every voxel")
    dim, index = _own(a, dim), index.cpu().reshape(-1)
    shape = [len(index) if i == dim else n for i, n in enumerate(a.shape)]
    return _moved(a, lambda p: p.index_select(dim, index), shape, a.voxels)


def _whole(n: _Nodes, a: _Named) -> torch.Tensor:
    """Names of numbers without what is behind the point."""
    if not a.dtype.is_floating_point:
        return a.re
    size = n.add("floor", n.add("abs", a.re))
    less = n.add("less", a.re, _const(n, 0.0))
    return n.add("select", n.add("mul", size, _const(n, -1.0)), size, less)


def _taken(a: torch.Tensor, at: _Named) -> _Named:
    """``a[at]``: every voxel its own entries of an array the function closes over."""
    if a.requires_grad or not a.dim() or at.dtype not in (torch.int32, torch.int64):
        raise Unreadable("an index of its own in every voxel")
    if len(a) > ROWS:
        raise Unreadable("more rows than a float can name")
    n, rest = at.nodes, a.shape[1:]
    shared = a is n.immutable_rows and a.untyped_storage().nbytes() == a.nbytes
    dtype, a = a.dtype, a.detach().cpu()
    # TAKEN loads FP32. Keep immutable single-precision directions in
    # their original storage, including a complex row with zero phase.
    if not shared or dtype not in (torch.float32, torch.complex64):
        a = _real(a)
    a = a.reshape(len(a), -1)
    # A dictionary already owns normalized complex rows. Reuse their storage.
    table = Taken(
        torch.cat([a.real, a.imag], 1) if a.is_complex() and not shared else a
    )
    made = torch.stack([n.summed(table, i) for i in at.re.reshape(-1)])
    made = made.reshape(*at.re.shape, -1, *rest).movedim(at.dim(), 0)
    re, im = made[0], made[1] if len(made) == 2 else None
    if dtype.is_complex and im is None:
        im = n.add("const", value=torch.zeros(re.shape))
    shape, voxels = (*at.shape, *rest), (*at.voxels, *[()] * len(rest))
    return at.like(re, im, shape, voxels, dtype)


@_rule("argmax")
def _(func, a, dim=None, keepdim=False):
    if dim is None or a.dtype.is_complex:
        raise Unreadable("the largest of all voxels")
    d, r, n = _own(a, dim), a._re, a.nodes
    rest = [i for i in range(a.dim()) if i != d]
    shape, voxels = [a.shape[i] for i in rest], [a.voxels[i] for i in rest]
    size = [1 if v else m for m, v in zip(shape, voxels, strict=True)]
    table = None
    if isinstance(r, _Scores) and r.size:
        re, im = r.x
        x, rows = re.reshape(-1), r.rows
        im = n.add("const", value=torch.zeros(len(x))) if im is None else im
        x, table = torch.cat([x, im.reshape(-1)]), Nearest(rows, True, n.double)
    elif isinstance(r, _Rows) and r.shape == "abs" and not r.shift.any():
        rows = r.turns if r.by is None else r.turns * r.by.reshape(-1, 1)
        x, table = r.x, Nearest(rows, False, n.double)
    if table is not None:
        made = n.summed(table, x).reshape(size)
    else:
        first, *others = a.re.unbind(d)
        made = n.add("const", value=torch.zeros(first.shape))
        for i, one in enumerate(others, 1):
            more = n.add("less", first, one)
            first = n.add("select", one, first, more)
            made = n.add("select", _const(n, float(i)), made, more)
    out = a.like(made, None, shape, voxels, torch.int64)
    return out.unsqueeze(d) if keepdim else out


@_rule("index")
def _(func, a, indices):
    if not isinstance(a, _Named):
        if len(indices) != 1:
            raise Unreadable("several indices at once")
        return _taken(a, indices[0])
    given = [(i, v) for i, v in enumerate(indices) if v is not None]
    if len(given) != 1 or isinstance(given[0][1], _Named) or given[0][1].dim() != 1:
        raise Unreadable("several indices at once")
    dim, at = _own(a, given[0][0]), given[0][1].cpu()
    at = at.nonzero().reshape(-1) if at.dtype == torch.bool else at
    shape = [len(at) if i == dim else n for i, n in enumerate(a.shape)]
    return _moved(a, lambda p: p.index_select(dim, at), shape, a.voxels)


@_rule("unsqueeze")
def _(func, a, dim):
    dim %= a.dim() + 1
    shape, voxels = list(a.shape), list(a.voxels)
    shape.insert(dim, 1), voxels.insert(dim, ())
    return _moved(a, lambda p: p.unsqueeze(dim), shape, voxels)


@_rule("squeeze")
def _(func, a, dim=None):
    dims = range(a.dim()) if dim is None else [dim] if isinstance(dim, int) else dim
    drop = {d % a.dim() for d in dims}
    drop = {d for d in drop if a.shape[d] == 1 and not a.voxels[d]}
    if any(a.shape[d % a.dim()] == 1 and a.voxels[d % a.dim()] for d in dims):
        raise Unreadable("an axis of the voxels left out")
    rest = [i for i in range(a.dim()) if i not in drop]
    shape, voxels = [a.shape[i] for i in rest], [a.voxels[i] for i in rest]
    size = [a.re.shape[i] for i in rest]
    return _moved(a, lambda p: p.reshape(size), shape, voxels)


@_rule("permute", "movedim")
def _(func, a, dims):
    dims = [d % a.dim() for d in dims]
    shape, voxels = [a.shape[i] for i in dims], [a.voxels[i] for i in dims]
    return _moved(a, lambda p: p.permute(dims), shape, voxels)


@_rule("transpose", "t")
def _(func, a, one=0, other=1):
    if a.dim() < 2:
        return a
    dims = list(range(a.dim()))
    dims[one], dims[other] = dims[other], dims[one]
    return a.permute(dims)


@_rule("expand")
def _(func, a, size, *, implicit=False):
    ahead = len(size) - a.dim()
    shape = [a.shape[i - ahead] if n == -1 else n for i, n in enumerate(size)]
    voxels = [()] * ahead + list(a.voxels)
    for i, axes in enumerate(a.voxels, ahead):
        if axes and shape[i] != a.shape[i - ahead]:
            raise Unreadable("a voxel for many")
    names = [1 if axes else n for n, axes in zip(shape, voxels, strict=True)]
    return _moved(a, lambda p: p.expand(names), shape, voxels)


@_rule("view", "reshape", "_unsafe_view", "_reshape_alias")
def _(func, a, size, *_):
    if isinstance(size, torch.dtype):
        raise Unreadable("the bits of a number")
    size = list(size)
    if -1 in size:
        rest = math.prod(n for n in size if n != -1)
        size[size.index(-1)] = a.numel() // rest if rest else 0
    # Groups of neighbours that go over into one another.
    voxels, names, i, j = [], [], 0, 0
    axes_of = a.nodes.sizes
    while i < a.dim() or j < len(size):
        m, n, i0, j0 = 1, 1, i, j
        while True:
            if (m == n and i > i0 and j > j0) or (i == a.dim() and j == len(size)):
                break
            if (m <= n and i < a.dim()) or j == len(size):
                m, i = m * a.shape[i], i + 1
            else:
                n, j = n * size[j], j + 1
        axes = [x for d in range(i0, i) for x in a.voxels[d]]
        if not axes:
            voxels += [()] * (j - j0)
            names += size[j0:j]
            continue
        if any(not a.voxels[d] and a.shape[d] > 1 for d in range(i0, i)):
            raise Unreadable("voxels and contrasts along one axis")
        for d in range(j0, j):  # each takes as many axes as make its length
            mine, length = [], 1
            while axes and length < size[d]:
                length *= axes_of[axes[0]]
                mine.append(axes.pop(0))
            if not mine and axes and size[d] == 1 and axes_of[axes[0]] == 1:
                mine.append(axes.pop(0))
            if length != size[d]:
                raise Unreadable("the axes of the voxels divided")
            voxels.append(tuple(mine))
            names.append(1)
        if axes and j > j0 and all(axes_of[x] == 1 for x in axes):
            voxels[-1] = (*voxels[-1], *axes)
        elif axes:
            raise Unreadable("an axis of the voxels left out")
    return _moved(a, lambda p: p.reshape(names), size, voxels)


@_rule("cat", "stack", "concat")
def _(func, tensors, dim=0):
    if _name_of(func) == "stack":
        dim %= tensors[0].dim() + 1
        tensors = [t.unsqueeze(dim) for t in tensors]
    tensors = [t for t in tensors if t.shape != (0,)]
    first = next(t for t in tensors if isinstance(t, _Named))
    dim, n = dim % first.dim(), first.nodes
    voxels = [()] * first.dim()
    for t in tensors:
        for i, axes in enumerate(t.voxels if isinstance(t, _Named) else ()):
            voxels[i] = voxels[i] or axes
    if voxels[dim]:
        raise Unreadable("voxels put together")
    parts = []
    for t in tensors:
        if not isinstance(t, _Named):
            p = _constant(n, t, voxels)
        elif any(
            v != w and m > 1 for v, w, m in zip(t.voxels, voxels, t.shape, strict=True)
        ):
            raise Unreadable("voxels beside other voxels")
        else:
            p = t.re, t.im
        size = [1 if v else m for m, v in zip(t.shape, voxels, strict=True)]
        parts.append(tuple(None if q is None else q.expand(size) for q in p))
    dtype = functools.reduce(torch.promote_types, (t.dtype for t in tensors))
    re, im = torch.cat([p[0] for p in parts], dim), None
    if dtype.is_complex:
        blank = [torch.zeros(p[0].shape) for p in parts]
        ims = [
            n.add("const", value=z) if p[1] is None else p[1]
            for p, z in zip(parts, blank, strict=True)
        ]
        im = torch.cat(ims, dim)
    shape = list(first.shape)
    shape[dim] = sum(t.shape[dim] for t in tensors)
    return first.like(re, im, shape, voxels, dtype)


@_rule("split", "split_with_sizes")
def _(func, a, size, dim=0):
    if isinstance(size, int):
        n = a.shape[dim]
        size = [min(size, n - i) for i in range(0, n, size)]
    ends = [sum(size[: i + 1]) for i in range(len(size))]
    return [a.narrow(dim, e - n, n) for e, n in zip(ends, size, strict=True)]


@_rule("unbind")
def _(func, a, dim=0):
    return [a.select(dim, i) for i in range(a.shape[dim])]


# --- sums over contrasts, compartments and directions --------------------------------


def _summed(n: _Nodes, p, dim: int, op: str = "add"):
    parts = p.unbind(dim)
    if not parts:
        return n.add("const", value=torch.zeros(p.select(dim, 0).shape))
    made = parts[0]
    for q in parts[1:]:
        made = n.add(op, made, q)
    return made


@_rule("sum", "mean")
def _(func, a, dim=None, keepdim=False, *, dtype=None):
    dims = (
        range(a.dim())
        if not dim and dim != 0
        else [dim] if isinstance(dim, int) else dim
    )
    dims = sorted({_own(a, d) for d in dims}, reverse=True)
    out, count = a, 1
    for d in dims:
        count *= a.shape[d]
        rest = [i for i in range(out.dim()) if i != d]
        shape, voxels = [out.shape[i] for i in rest], [out.voxels[i] for i in rest]
        out = _moved(out, lambda p, d=d: _summed(a.nodes, p, d), shape, voxels)
    if _name_of(func) == "mean":
        out = out * (1 / count)
    for d in reversed(dims) if keepdim else ():
        out = out.unsqueeze(d)
    return out


@_rule("prod", "amax", "amin")
def _(func, a, dim=None, keepdim=False, *, dtype=None):
    if isinstance(dim, list | tuple) and len(dim) == 1:
        dim = dim[0]
    if not isinstance(dim, int) or a.im is not None:
        raise Unreadable("over several axes")
    op = {"prod": "mul", "amax": "max", "amin": "min"}[_name_of(func)]
    d = _own(a, dim)
    rest = [i for i in range(a.dim()) if i != d]
    shape, voxels = [a.shape[i] for i in rest], [a.voxels[i] for i in rest]
    out = _moved(a, lambda p: _summed(a.nodes, p, d, op), shape, voxels)
    return out.unsqueeze(d) if keepdim else out


@_rule("cumsum")
def _(func, a, dim, *, dtype=None):
    parts = a.unbind(_own(a, dim))
    made = [parts[0]]
    for p in parts[1:]:
        made.append(made[-1] + p)
    return torch.stack(made, dim)


def _matmul(a, b):
    if b.dim() == 1 and isinstance(getattr(a, "_re", None), _Rows):
        made = _with_table(a, b[:, None])
        if made is not None:
            return made.squeeze(-1)
    made = _with_table(a, b)
    if made is not None:
        return made
    if b.dim() == 1:
        return (a * b).sum(-1)
    if a.dim() == 1:
        return (a[:, None] * b).sum(-2)
    return (a[..., :, None, :] * b.mT[..., None, :, :]).sum(-1)


def _einsum(equation: str, *of):
    """Products with every index an axis of its own, then the sums."""
    if len(of) == 1 and isinstance(of[0], list | tuple):
        of = of[0]
    given, arrow, out = equation.replace(" ", "").partition("->")
    terms = given.split(",")
    rest = max(
        t.dim() - len(n.replace("...", "")) for t, n in zip(of, terms, strict=True)
    )
    more = "".join(chr(0x3B1 + i) for i in range(rest))  # what the dots stand for
    full = []
    for t, names in zip(of, terms, strict=True):
        missing = t.dim() - len(names.replace("...", ""))
        full.append(names.replace("...", more[len(more) - missing :]))
    if not arrow:
        found = "".join(full)
        out = "..." + "".join(
            sorted(c for c in set(found) - set(more) if found.count(c) == 1)
        )
    out = out.replace("...", more)
    order = out + "".join(dict.fromkeys(c for c in "".join(full) if c not in out))
    if any(len(set(n)) < len(n) for n in (*full, out)):
        raise Unreadable("a diagonal")
    made = None
    for t, names in zip(of, full, strict=True):
        t = t.permute([names.index(c) for c in order if c in names])
        t = t[tuple(slice(None) if c in names else None for c in order)]
        made = t if made is None else made * t
    summed = tuple(range(len(out), len(order)))
    return made.sum(summed) if summed else made


@_rule("mm", "bmm", "matmul")
def _(func, a, b):
    return _matmul(a, b)


@_rule("mv", "dot")
def _(func, a, b):
    return (a * b).sum(-1)


@_rule("vdot")
def _(func, a, b):
    return (a.conj() * b).sum(-1)


@_rule("addmm", "addmv", "baddbmm")
def _(func, c, a, b, *, beta=1, alpha=1):
    return beta * c + alpha * _matmul(a, b)


def read(model, x: torch.Tensor, *, immutable_rows=None) -> tuple[_Nodes, torch.Tensor]:
    """The operations of ``model``, from ``(*voxels, unknowns)`` like ``x`` to
    ``(*voxels, contrasts)``, and the names of every contrast's real and imaginary
    part, -1 for none."""
    voxels = [(i,) for i in range(x.dim() - 1)] + [()]
    nodes = _Nodes(tuple(x.shape[:-1]), x.real.dtype == torch.float64)
    nodes.immutable_rows = immutable_rows
    re, im = (
        (
            nodes.add("load", 0, torch.arange(x.shape[-1]), part).reshape(
                (1,) * (x.dim() - 1) + (-1,)
            )
            if part < 1 + x.is_complex()
            else None
        )
        for part in (0, 1)
    )
    given = _Named(nodes, re, im, x.shape, voxels, x.dtype, x.device)
    # So that arrays made from learned ones on the way are seen to be (`_constant`).
    with torch.enable_grad():
        y = model(given)
    if isinstance(y, tuple):  # contrasts of several arrays, one after the other
        return nodes, torch.cat([_contrasts(v, x, voxels) for v in y])
    return nodes, _contrasts(y, x, voxels)


def _contrasts(y, x: torch.Tensor, voxels) -> torch.Tensor:
    if not isinstance(y, _Named) or (y.shape[:-1], *y.voxels) != (
        x.shape[:-1],
        *voxels,
    ):
        raise Unreadable("not a signal for every voxel")
    re = y.re.reshape(-1)
    im = torch.full_like(re, -1) if y.im is None else y.im.reshape(-1)
    return torch.stack([re, im], 1).to(torch.int32)
