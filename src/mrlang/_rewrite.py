"""Products of operators, simplified by the compiler's rules.

The rules are MLIR patterns (compiler/lib/Dialect/MRI/NormalRules.cpp),
compiled into ``mrlang-opt`` and into ``rewrite_cpu.so``, which holds MLIR's
rewriter and no code generation.  Python describes the factors, and makes what
the answer names: a factor that was given, a number, or weights worked out from
some that were given.
"""

from __future__ import annotations

import ctypes
import functools
import itertools
import math
import struct
from collections.abc import Callable, Sequence

import torch

from . import _linop
from ._autograd import live
from ._linop import (
    FFT,
    Diagonal,
    LinearOperator,
    Mix,
    Multiply,
    Pad,
    RealPart,
    _Adjoint,
    _coil_energy,
    _gram,
    _once,
    as_given,
    refilled,
)
from ._runtime import rewrite_library

# As in compiler/lib/Rewriter/Rewriter.cpp.
ANSWER, ROOM = 3, 16
OPAQUE, MULTIPLY, TRANSFORM, MIX, SCALE, NUFFT, UNITS, REAL = 0, 1, 2, 4, 5, 6, 7, 8
PAIRS, PACKED, ISOMETRY, COISOMETRY, HERMITIAN = 1, 2, 4, 8, 16
FEW = 4  # of a matrix of several rows: columns, for as many
SERVES, FIXED, ROOMY, TAKEN, COMPLEX = 2, 4, 8, 16, 32  # of a multiplication
BASIS, CENTERED, MAPS, MATRIX, FILLED, SCALED = 32, 64, 128, 256, 512, 1024
UNPLANNED, TERM, NORMAL, BESIDE = 2048, 9, 1, 2
GIVEN, NUMBER, ENERGY, GRAM, FILL, FOURIER, PHASE, WEIGHTS, SUM = range(9)
EACH, ALONG, NOTHING, TERMS = 9, 10, 11, 12
ZERO, OPEN, CLOSE, APART, TOTAL = 11, 12, 13, 4096, 16
KERNELS, WRAP, SLICES, MERGED = 14, 8192, 16384, 13
REGULAR, SHIFTED, TOGETHER, OTHER_VARIES, LINES_VARY = 15, 1, 2, 4, 8
NEGATIVE = 16
BANDS, MOVED, EVEN = 16, 1, 2
READOUT = 17
PLANES, ITEMS, ALONG_AXES, SUMMABLE = 32, 64, 131072, 262144
IMAGES = 524288  # of a sum over units: it takes those along the first axis apart
FOLDED, HELD, OWN_NORMAL, FLAT, SEPARATE = 14, 15, 16, 17, 18
JOINED, TIMES, CARRIED, WEIGHED, CONVOLVED = 19, 21, 22, 23, 24
#: Of an operator: A^H A, or A A^H, has a form of its own.
NORMED, CONORMED = 32768, 65536
#: Which fold of a lattice, as FOLDED says it.
FOLDS = "both", "lines", "other", "samples", "bands"
#: Of a factor of terms side by side: each term has its own, it reads what all
#: terms read, it adds them up.
OWN, REPEATS, ADDS = 1, 2, 4


def _bits(value: float) -> int:
    return struct.unpack("<q", struct.pack("<d", value))[0]


def _number(bits: int) -> float:
    return struct.unpack("<d", struct.pack("<q", bits))[0]


def _is_fft(f: LinearOperator) -> bool:
    return type(_plain(f)[0]) is FFT


def _plain(f: LinearOperator) -> tuple[LinearOperator, bool]:
    return (f.op, True) if isinstance(f, _Adjoint) else (f, False)


class _Names:
    """A number for each operator of a product.  An operator and its adjoint
    share it, by whichever handle and however often they were made."""

    def __init__(self) -> None:
        self.known: dict = {}

    def __call__(self, f: LinearOperator) -> tuple[int, bool, int]:
        """The number of ``f``, whether ``f`` is the adjoint of the operator
        that has it, and what is known of that operator's inverse."""
        unitary = f._unitary()
        if unitary is not None:
            this, turned, isometry, coisometry = unitary
            if (found := self.known.get(this)) is not None:
                return found
            flags = ISOMETRY * isometry | COISOMETRY * coisometry
            flags |= HERMITIAN * (this == turned)
            back = ISOMETRY * coisometry | COISOMETRY * isometry
            name = len(self.known)
            # An adjoint is described by the operator it is the adjoint of.
            if isinstance(f, _Adjoint):
                self.known[turned] = (name, False, back)
                self.known[this] = (name, True, back)
            else:
                self.known[turned] = (name, True, flags)
                self.known[this] = (name, False, flags)
            return self.known[this]
        g, adjoint = _plain(f)
        if isinstance(g, RealPart) and g.scale is None:  # its own adjoint
            key = RealPart, g.ishape, g.count
            return *self.known.setdefault(key, (len(self.known), False)), 0
        if "_alike" in g.__dict__:  # one operator, made more than once
            key = g.__dict__["_alike"]
            return self.known.setdefault(key, (len(self.known),))[0], adjoint, 0
        own = id(g.__dict__)
        name, first = self.known.setdefault(
            id(g.__dict__.get("_pair", g.__dict__)), (len(self.known), own)
        )
        return name, adjoint != (own != first), 0


def _equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether they hold the same values, seen from a few where they do not."""
    return torch.equal(a[..., :1], b[..., :1]) and torch.equal(a, b)


class _Held(_Names):
    """Names for the terms of a sum, where pointwise weights are one operator if they
    are one array, or coil maps with the same values: two encodings may have copied
    what they were given.  And the forms of weights that can be added up."""

    def __init__(self) -> None:
        super().__init__()
        self.forms = {("pointwise",): 0}
        self.maps: list[tuple[tuple, torch.Tensor]] = []

    def __call__(self, f: LinearOperator) -> tuple[int, bool, int]:
        g, adjoint = _plain(f)
        if not isinstance(g, Multiply) or f._unitary() is not None:
            return super().__call__(f)
        w = as_given(g)
        # Transform wrappers may have no storage and two views of a primal
        # can carry different tangents. Use operator identity in that case.
        if torch._C._functorch.is_functorch_wrapped_tensor(w):
            return super().__call__(f)
        like = w.shape, w.dtype, w.device, g.ishape, g.oshape, g.pairs
        # Of two copies one may be learned, or written into later.
        apart = live(g) or getattr(g, "_rewritten", False)
        key = Multiply, w.data_ptr(), w.stride(), *like, apart
        if g.ishape != g.oshape and key not in self.known and not apart:
            for other, have in self.maps:
                if other[3:] == key[3:] and _equal(have, w):
                    key = other
                    break
            else:
                self.maps.append((key, w))
        return self.known.setdefault(key, (len(self.known),))[0], adjoint, 0

    def form(self, f: LinearOperator) -> int | None:
        """A number for the form of ``f``'s weights, 0 for pointwise ones, where they
        are real, or packed Hermitian matrices, and stay as they are."""
        g, _ = _plain(f)
        if not isinstance(g, Multiply | Mix) or getattr(g, "_rewritten", False):
            return None
        if g.ishape != g.oshape or live(g):
            return None
        w = as_given(g)
        if isinstance(g, Multiply):
            return None if g.pairs or w.is_complex() else 0
        if not g.packed or g.places is not None:
            return None
        key = g.axis, w.shape, w.is_complex()
        return self.forms.setdefault(key, len(self.forms))


def _described(
    factors: Sequence[LinearOperator], normal: bool, closed: Sequence = ()
) -> list[int] | None:
    """The product as numbers, or None where no rule can apply: each is about
    an operator beside its adjoint, a sum over units, or a number.  Most
    products that are put together have none.  ``closed``: sums over units and
    kernels that do not go with the coil maps there are."""
    from ._algebra import Zero, _Scale

    names = list(map(_Names(), factors))
    varies = [_varies(f) for f in factors]
    # Weights with an operator and its adjoint around them, and other weights at most.
    around = any(
        a[0] == b[0] and None not in varies[i + 1 : i + k]
        for k in range(2, len(names))
        for i, (a, b) in enumerate(zip(names, names[k:], strict=False))
    )
    near = around or any(a[0] == b[0] for a, b in itertools.pairwise(names))
    if not near and not (
        _linop.SKIP_CONSTANT_AXES
        and len({n[0] for n, f in zip(names, factors, strict=True) if _is_fft(f)})
        < sum(map(_is_fft, factors))
    ):
        rules = (
            isinstance(f, _Scale | Zero)
            or getattr(f, "_sets", False)
            or hasattr(f, "_merged")
            for f in factors
        )
        if not any(rules):
            return None
    own: dict[int, int] = {}
    for f, (name, adjoint, _) in zip(factors, names, strict=True):
        if getattr(f, "_native", False) and getattr(f, "toeplitz", False):
            if not f.adjoint:
                own[name] = own.get(name, 0) | (CONORMED if adjoint else NORMED)
    out = [len(factors), NORMAL * normal]
    for i, (f, name) in enumerate(zip(factors, names, strict=True)):
        words = _factor(f, name, closed)
        if words[0] == OPAQUE:
            words[3] |= own.get(name[0], 0)
        if varies[i] is not None:
            words[3], words[8] = words[3] | FIXED, varies[i]
            words[3] |= COMPLEX * as_given(_plain(f)[0]).is_complex()
            words[3] |= ROOMY * _roomy(f, factors, varies)
            if 0 < i < len(factors) - 1 and names[i - 1][0] == names[i + 1][0]:
                if factors[i + 1]._takes(f):
                    words[3], words[9] = words[3] | TAKEN, names[i + 1][0]
        if words[0] == MULTIPLY and _linop.SKIP_CONSTANT_AXES:
            words[7] = sum(1 << a for a in getattr(_plain(f)[0], "_constant", ()))
        if words[0] == KERNELS:
            # The name of the mask between them and the coil maps, where that is
            # their lattice, else one nobody has.
            k = i + 1 if f.adjoint else i - 1
            on = 0 <= k < len(factors) and f._on_lattice(_plain(factors[k])[0])
            words[7] = names[k][0] if on else len(factors) + i
        out += words
    return out


def _varies(f: LinearOperator) -> int | None:
    """A bit for each axis that pointwise weights vary along, where they stay what they
    are now and may be made one with others; else None."""
    g, _ = _plain(f)
    if not isinstance(g, Multiply) or g.ishape != g.oshape or g.pairs or live(g):
        return None
    if refilled(g):
        return None
    if as_given(g).dtype in (torch.float64, torch.complex128):
        return None
    axes = (d for d, n in enumerate(g.oshape) if n > 1 and d not in g._constant)
    return sum(1 << d for d in axes)


def _roomy(f: LinearOperator, factors: Sequence[LinearOperator], varies: list) -> bool:
    """Whether weights along all axes that ``f`` and those of its shape vary along are
    small beside an image."""
    along = 0
    for g, axes in zip(factors, varies, strict=True):
        along |= axes if axes is not None and g.oshape == f.oshape else 0
    size = math.prod(n for d, n in enumerate(f.oshape) if along >> d & 1)
    return size <= 2 * math.prod(factors[-1].ishape)


def _even(w: torch.Tensor) -> torch.Tensor:
    """``w >= 0`` with one entry along the axes it is alike along but for rounding: the
    size of a phase is one."""
    for d, n in enumerate(w.shape):
        if n > 1:
            low, high = w.amin(d, keepdim=True), w.amax(d, keepdim=True)
            w = low if bool((high - low <= 5e-7 * high).all()) else w
    return w


def _times(parts: Sequence[tuple[Multiply, int]]) -> Diagonal:
    """The product of weights side by side, those at the ends one operator and its
    adjoint, and so may be the next ones."""
    shape, parts, out = parts[0][0].oshape, list(parts), None

    def given(g: Multiply) -> torch.Tensor:
        w = as_given(g)
        return _once((w if w.is_complex() else w.to(torch.float32)).expand(shape))

    while parts:
        g, turned = parts.pop(0)
        w = given(g)
        if parts and parts[-1][0] is g and parts[-1][1] != turned:
            parts.pop()
            if w.is_complex():
                w = _even(w.real.square() + w.imag.square())
            else:
                w = w.square()
        elif turned and w.is_complex():
            w = w.conj()
        out = w if out is None else out * w
    return Diagonal(out, shape)


def _factor(
    f: LinearOperator,
    names: tuple[int, bool, int],
    closed: Sequence = (),
    samples: bool = False,
    known: bool = True,
) -> list[int]:
    """A factor as numbers.  ``samples``: say what is a transform of samples.
    Not ``known``: say which operator it is, not what it does."""
    from . import _nufft
    from ._algebra import Zero, _Scale

    name, adjoint, flags = names
    g, _ = _plain(f)
    kind, rank, axis, re, im = OPAQUE, 0, 0, 0, 0
    into, onto = len(f.ishape), len(f.oshape)
    if adjoint:
        into, onto = onto, into
    if isinstance(g, _Scale):
        z = complex(f.value)
        kind, adjoint, re, im = SCALE, False, _bits(z.real), _bits(z.imag)
    elif isinstance(g, Zero):
        kind, adjoint = ZERO, False
    elif not known:
        pass
    elif isinstance(g, FFT):
        kind, flags = TRANSFORM, CENTERED * g.centered
        rank = sum(1 << axis for axis in g.axes)
    elif isinstance(g, Multiply):
        kind, flags = MULTIPLY, PAIRS * g.pairs | SERVES * g._each
        # Maps may still have to be made (CoilKernels): not asked for.
        rank = as_given(g).dim() - g.pairs if into == onto else onto
    elif isinstance(g, Mix):
        kind, flags, axis = MIX, PACKED * g.packed, g.axis
        w = as_given(g)
        if not g.packed:
            rows = g.oshape[g.axis]
            flags |= FEW * (rows > 1 and g.ishape[g.axis] < 4 * rows)
        rank = w.dim() if isinstance(w, torch.Tensor) else 64
    elif isinstance(g, RealPart):
        kind, flags = REAL, SCALED * (g.scale is not None)
    elif getattr(g, "_sets", False):
        state = getattr(g, "state", {})
        kind, flags = UNITS, MAPS * all(g is not c for c in closed)
        around = getattr(g, "around", None)
        if state.get("matrix") and not (around and isinstance(around[1], Mix)):
            flags |= MATRIX | FILLED * (around is not None)
        flags |= IMAGES * (around is None and getattr(g, "_images_apart", False))
    elif hasattr(g, "_merged"):
        kind, adjoint, rank = KERNELS, g.adjoint, g.sampled.dim()
        into, onto = (len(shape) for shape in (g.ishape, g.oshape)[:: 1 - 2 * adjoint])
        free = g.edges == "wrap" and all(g is not c for c in closed)
        flags = WRAP * free | SLICES * g.slices_apart
    elif samples and isinstance(g, _nufft.NUFFT):
        kind, rank = NUFFT, len(g.spatial)
        flags = UNPLANNED | BASIS * (g.basis is not None)
    return [kind, int(adjoint), name, flags, into, onto, rank, axis, re, im]


@functools.lru_cache(maxsize=4096)
def _answer(words: tuple[int, ...]) -> list[int]:
    """What the rules make of a product.  Kept, as the same few products are
    put together again and again: nothing in ``words`` is an array or a size."""
    lib = rewrite_library()
    given = (ctypes.c_int64 * len(words))(*words)
    room = (ctypes.c_int64 * (1 + ANSWER * (words[0] + ROOM)))()
    if lib.mrlang_cpu_rewrite(given, room):
        raise RuntimeError("the rules cannot read this product")
    return room[: 1 + ANSWER * room[0]]


@functools.lru_cache(maxsize=1024)
def slab_loop(factors: tuple) -> tuple[int, ...] | None:
    """The compiler loop for the declared restrictions, in application order.
    Cache only immutable shape and transition facts. The caller still binds
    today's weights, slab size, streams and memory budget on each new plan.
    """
    words = []
    for kind, adjoint, domain, image, absent, present, axes in factors:
        words.extend((kind, adjoint, absent, present, axes, len(domain), len(image)))
        words.extend(domain)
        words.extend(image)
    given = (ctypes.c_int64 * len(words))(*words)
    out = (ctypes.c_int64 * 7)()
    lower = rewrite_library().mrlang_cpu_slabs
    lower.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
    lower.restype = ctypes.c_int64
    status = lower(given, len(words), out)
    if status < 0:
        raise RuntimeError("the compiler cannot lower this slab product")
    return tuple(out) if status else None


def rewritten(
    factors: Sequence[LinearOperator], normal: bool = False, closed: tuple = ()
) -> list[LinearOperator]:
    """The same product with fewer factors.  ``normal``: the product is
    ``A^H A``, where weights may be made to avoid an axis (a mask and a basis
    along the frames).  ``closed``: kernels of GRAPPA that stay in k-space, and
    sums over units that take no more in."""
    from ._algebra import Identity, Zero, _Scale
    from ._algebra import _plain as plain

    words = _described(factors, normal, closed)
    if words is None:
        return list(factors)
    room = _answer(tuple(words))
    out: list[LinearOperator] = []
    transforms: dict = {}
    merged = False
    rows = zip(*[iter(room[1:])] * ANSWER, strict=True)
    for what, a, b in rows:
        if what == GIVEN:
            out.append(factors[a])
        elif what == NUMBER:
            z = plain(complex(_number(a), _number(b)))
            shape = out[-1].ishape if out else factors[0].oshape
            out.append(_Scale(z, shape))
        elif what == ENERGY:
            out.append(_coil_energy(_plain(factors[a])[0]))
        elif what == MERGED:
            F = factors[next(rows)[1]]
            made = _maps_with(factors[a], F, factors[b])
            if made is None:  # these maps cannot take them
                return rewritten(factors, normal, (*closed, factors[b]))
            out, merged = out + made, True
        elif what == SUM:  # its neighbours go into every term
            inside = [factors[next(rows)[1]] for _ in range(a)]
            units = inside[a // 2]
            inner = _with_inside(units, inside[: a // 2], inside[a // 2 + 1 :])
            if inner is None:  # it does not take these
                return rewritten(factors, normal, (*closed, units))
            _keep_costs(inner, units)
            out, merged = [*out, inner], True
        elif what == OWN_NORMAL:
            out, merged = out + factors[a].N._factors(), True
        elif what == FOURIER:
            axes = tuple(k for k in range(64) if b >> k + 1 & 1)
            shape = out[-1].ishape if out else factors[0].oshape
            key = shape, axes, False, bool(a)
            if key not in transforms:
                transforms[key] = FFT(*key)
                transforms[key]._why = (
                    f"the pattern varies along {len(axes)} of the transformed axes: "
                    "along the others the normal has no transform"
                )
            out.append(transforms[key].H if b & 1 else transforms[key])
        elif what == TIMES:
            these = [next(rows) for _ in range(a)]
            some = [(_plain(factors[k])[0], turned) for _, k, turned in these]
            out, merged = [*out, _times(some)], True
        elif what == CARRIED:
            out, merged = out + factors[a + 1]._taken(factors[a])._factors(), True
        elif what == NOTHING:
            out.append(Zero(factors[0].oshape, factors[-1].ishape))
        else:
            some = (_plain(factors[k])[0] for k in (a, b))
            out.append(_gram(*some, once=what == WEIGHED))
    if len(out) == 1 and isinstance(out[0], _Scale) and out[0].value == 1:
        return [Identity(factors[-1].ishape)]
    # What came in may go with its neighbours, as maps with the next kernels.
    return rewritten(out, normal, closed) if merged else out


def _with_inside(units, left: list, right: list) -> LinearOperator | None:
    """A sum over units with factors of both sides in every term; None where
    its kernels do not take them."""
    from ._algebra import total

    if hasattr(units, "_around"):  # streamed: one operator, not a sum
        # Nearest first: maps, then what a unit takes once they are inside.
        while units is not None and left:
            near = 2 if len(left) > 1 and isinstance(right[1], RealPart) else 1
            a, b = left[-near:], right[:near]
            units = units._around(_linop._product(a), _linop._product(b))
            left, right = left[:-near], right[near:]
        return units
    a, b = _linop._product(left), _linop._product(right)
    inner = total([(c, a @ t @ b) for c, t in units.terms])
    inner._sets = True
    return inner


def _keep_costs(inner: LinearOperator, sets: LinearOperator) -> None:
    """The estimates that came with a normal operator (``_schedules.py``) stay
    with what it becomes once coil maps are inside it."""
    costs = getattr(sets, "_costs", None)
    if costs is not None and getattr(inner, "_costs", None) is None:
        try:
            inner._costs = costs
        except AttributeError:
            pass


def _maps_with(maps, transform, kernels) -> list[LinearOperator] | None:
    """``C^H F^H G`` as factors without ``G``, or the adjoint of that."""
    C, turned = _plain(maps)
    G = kernels.H if kernels.adjoint else kernels
    made = G._merged(C, _plain(transform)[0])
    return made if turned or made is None else [f.H for f in reversed(made)]


def convolution(
    rank: int, axes: int, basis: bool, parity: int, periodic: int, centered: bool
) -> list[tuple[int, int]]:
    """What ``N^H N`` is for a transform of the last ``axes`` of ``rank`` axes,
    on the grid the planner chose: the factors to the right of the weights, as
    ``(FILL, corner)``, ``(FOURIER, centered)`` or ``(PHASE, axis)``, their
    adjoints being to the left.

    ``parity`` and ``periodic`` have a bit for each of the ``axes``: taken by
    even and odd frequencies, and with every sample on the image's grid."""
    lead = rank - axes
    flags = BASIS * basis | CENTERED * centered
    what = 0, flags, rank, 1, axes, parity << lead, periodic << lead, 0
    room = _answer((2, 1, NUFFT, 1, *what, NUFFT, 0, *what))
    words = [tuple(room[i : i + ANSWER]) for i in range(1, len(room), ANSWER)]
    middle = next(i for i, w in enumerate(words) if w[0] == WEIGHTS)
    return [(what, a - lead * (what == PHASE)) for what, a, _ in words[middle + 1 :]]


def beside(
    terms: Sequence[Sequence[LinearOperator]], repeat: bool, add: bool
) -> list[tuple[int, int, int]] | None:
    """The one product that ``terms`` are, each a list of factors: for each of
    its factors ``(EACH, place, how)``, ``(ALONG, place, 0)`` for a transform
    of samples with the terms' weights as its basis, or ``(GIVEN, place, 0)``
    for one that acts on the sum.  ``place`` is that in a term.  None where
    the terms are not alike.  ``repeat``: they read one input; ``add``: their
    outputs are added."""
    names, words = _Names(), []
    for term in terms:
        words += [TERM, *(0,) * 9]
        for f in term:
            words += _factor(f, names(f), samples=True)
    asked = BESIDE | 4 * repeat | 8 * add
    room = _answer((len(words) // 10, asked, *words))
    # A term's marker is before its first factor.
    found = [
        (room[i], room[i + 1] - 1, room[i + 2]) for i in range(1, len(room), ANSWER)
    ]
    return found if found[0][0] in (EACH, ALONG) or len(found) > 1 else None


def added(
    terms: Sequence[tuple[float | complex, LinearOperator]],
) -> tuple[list[tuple[complex, LinearOperator]], LinearOperator | None]:
    """The sum of ``a_i A_i`` with fewer terms, each with its number and the
    operator that number was given with, which may have one of its own in
    front.  And the blocks they are, where one of blocks was all there was."""
    from ._algebra import Identity, _Block, _Scale

    names, leaves, blocks = _Held(), [], None
    words: list[int] = []

    def opaque(f) -> list[int]:
        row = _factor(f, names(f), known=False)
        if row[0] == OPAQUE and (form := names.form(f)) is not None:
            row[3] |= SUMMABLE
            row[7] = form
        return row

    def row(kind: int, value, op, flags: int = 0) -> None:
        z = complex(value)
        ends = len(op.ishape), len(op.oshape)
        words.extend((kind, 0, 0, flags, *ends, 0, 0, _bits(z.real), _bits(z.imag)))

    # A list of what is left, not a function that calls itself: that one would
    # keep the operators until the garbage collector runs.
    left: list = list(reversed(terms))
    while left:
        value, op = left.pop()
        apart = isinstance(op, _Block) and (op.iaxis, op.oaxis) != (None, None)
        if value is None:
            row(CLOSE, 0, op)
        elif isinstance(op, _Block) and not apart:
            row(OPEN, value, op)
            left += [(None, op), *reversed(op.terms)]
        elif apart and len(terms) == 1:
            row(OPEN, value, op, APART)
            blocks = op
            for a, t in op.terms:
                row(TERM, a, t)
                words.extend(opaque(t))
                leaves.append(t)
            row(CLOSE, 0, op)
        else:
            row(TERM, value, op)
            leaves.append(op)
            for f in op._factors():
                if isinstance(f, Identity):
                    row(SCALE, 1, f)
                elif isinstance(f, _Scale):
                    row(SCALE, f.value, f)
                else:
                    words.extend(opaque(f))
    room = _answer((len(words) // 10, TOTAL, *words))
    if room[1] == NOTHING:
        return [], None
    rows = iter([tuple(room[i : i + ANSWER]) for i in range(4, len(room), ANSWER)])
    found = []
    for _, re, im in rows:
        value = complex(_number(re), _number(im))
        what, k, _ = next(rows)
        if what == JOINED:
            runs = [(next(rows), next(rows)[1], next(rows)[1:]) for _ in range(k)]
            of = [(_number(a[1]), leaves[leaf], run) for a, leaf, run in runs]
            found.append((value, _joined(of)))
        else:
            found.append((value, leaves[k]))
    return found, blocks


def _joined(
    terms: Sequence[tuple[float, LinearOperator, Sequence[int]]],
) -> LinearOperator:
    """The first of ``terms`` with the sum of all their weights in place of its own:
    each with its number and the run of its factors, which one and how many, that
    are weights."""
    from ._algebra import _unscaled

    each = [
        (a, _unscaled(op)[1]._factors()[at : at + count])
        for a, op, (at, count) in terms
    ]
    like = next(_plain(run[0])[0] for _, run in each if run)
    total, narrow = None, True
    for a, run in each:
        one = None
        for f in run:
            w = as_given(_plain(f)[0])
            narrow = narrow and w.dtype == torch.bfloat16
            w = _once(w if w.is_complex() else w.float())
            one = w if one is None else one * w
        if one is None:
            one = torch.ones((), device=as_given(like).device)
        total = a * one if total is None else total + a * one
    # Compact operands do not license a second rounding after algebra.
    from ._rounding import halves

    storage = torch.bfloat16 if narrow and halves() else None
    if isinstance(like, Mix):
        shape = as_given(like).shape
        middle = Mix(
            total.expand(shape), like.ishape, like.axis, storage=storage, packed=True
        )
    else:
        middle = Diagonal(total, like.ishape, storage=storage)
    _, op, (at, count) = terms[0]
    factors = _unscaled(op)[1]._factors()
    return _linop._simplest([*factors[:at], middle, *factors[at + count :]])


def folded(factors: Sequence, alike: Callable | None = None) -> list | None:
    """The product with short transforms: ``factors`` are operators, or what is
    known of a regular pattern (``_lattice._Regular``) or, with whether it is the
    adjoint, of slices excited together (``_lattice._Bands``).  An entry is a factor
    that was given, ``(pattern, "both", weighted, adjoint)`` for one of its
    folds, ``(pattern, "held", one)`` for its weights, or ``(axes,
    centred, adjoint)`` for a transform.  None where no pattern
    stands beside its transform.

    ``alike(f)``: the axes pointwise weights do not vary along, or None where that is
    not known.  Given, a step along the readout between a transform and its adjoint is
    a convolution, ``(step, "convolved", axes, weights)``, with the weights that go into
    its function.
    """
    names, words, bands = _Names(), [], {}
    for i, f in enumerate(factors):
        if isinstance(f, LinearOperator):
            g, _ = _plain(f)
            along = alike(g) if alike and isinstance(g, Multiply) else None
            some = _factor(f, names(f), known=type(g) is FFT or along is not None)
            if along is not None:
                some[7] = sum(1 << a for a in along)
            elif alike and hasattr(g, "_on_shape") and g.ishape == g.oshape:
                some[0], some[7] = READOUT, len(g.ishape) - 1
            words += some
            continue
        if isinstance(f, tuple):
            f, adjoint = f
            name = bands.setdefault(id(f), len(factors) + i)
            flags, rank = MOVED * f.moved | EVEN * f.even, len(f.shape)
            words += [BANDS, int(adjoint), name, flags, rank, rank, rank]
            words += [f.axis, 0, 0]
            continue
        other, lines = f.axes
        (along, across), flags = f.found.varies, SHIFTED * (f.found.step != 0)
        flags |= TOGETHER * f.found.together
        flags |= OTHER_VARIES * along | LINES_VARY * across
        flags |= NEGATIVE * bool((f.found.weights < 0).any())
        rank, at = len(f.shape), -1 if other is None else other
        words += [REGULAR, 0, len(factors) + i, flags, rank, rank, 2, lines, at, 0]
    room = _answer((len(factors), 0, *words))
    out: list = []
    changed = False
    rows = zip(*[iter(room[1:])] * ANSWER, strict=True)
    for what, a, b in rows:
        if what in (FOLDED, HELD):
            changed = True
            of = factors[a][0] if isinstance(factors[a], tuple) else factors[a]
        if what == FOLDED:
            out.append((of, FOLDS[b >> 2], bool(b & 2), bool(b & 1)))
        elif what == HELD:
            out.append((of, "held", bool(b)))
        elif what == CONVOLVED:
            changed, bits = True, next(rows)[2]
            axes = tuple(k for k in range(64) if bits >> k + 1 & 1)
            weights = [factors[next(rows)[1]] for _ in range(b)]
            out.append((factors[a], "convolved", axes, weights))
        elif what == FOURIER:
            axes = tuple(k for k in range(64) if b >> k + 1 & 1)
            out.append((axes, bool(a), bool(b & 1)))
        else:
            out.append(factors[a])
    return out if changed else None


def _along(some: list[int], g: Pad) -> None:
    """Zero-filling works along the axes it makes longer alone."""
    sizes = zip(g.ishape, g.oshape, strict=True)
    some[3] |= ALONG_AXES
    some[7] = sum(1 << a for a, (m, n) in enumerate(sizes) if m != n)


def items(factors: Sequence[LinearOperator]) -> int | None:
    """The first axis of the image along which no factor of a product reads one
    entry for another (frames, phases, contrasts); None where there is none."""
    names, words = _Names(), []
    for f in factors:
        some = _factor(f, names(f))
        g, _ = _plain(f)
        if isinstance(g, Pad):
            _along(some, g)
        elif some[0] == MULTIPLY and some[4] != some[5]:  # coil maps
            many = len(g.oshape) - len(getattr(g, "spatial", ()))
            alike = getattr(g, "_constant", range(1, many))
            some[7] = sum(1 << a for a in alike)
        words += some
    room = _answer((len(factors), ITEMS, *words))
    return room[2] if room[1] == SEPARATE else None


def planes(factors: Sequence[LinearOperator], alike) -> tuple | None:
    """A normal operator on volumes as one on planes: the axis of the volume the
    planes lie behind one another along, and the coil maps, the transform, the
    zero-filling or None, the factors between, and the other axes that need no
    transform either.  None where it is not one.
    ``alike(f)``: the axes of the weights of ``f`` they are alike along."""
    names, words = _Names(), []
    for f in factors:
        some = _factor(f, names(f))
        g, _ = _plain(f)
        if isinstance(g, Pad):
            _along(some, g)
        elif isinstance(g, Mix):
            some[8] = sum(1 << d for d in alike(g))
        elif some[0] == MULTIPLY and some[4] == some[5]:
            lead = len(g.oshape) - some[6]
            some[7] = sum(1 << lead + d for d in alike(g))
        words += some
    room = _answer((len(factors), PLANES, *words))
    if room[1] != FLAT:
        return None
    C, F, *rest = (factors[place] for place in room[5::ANSWER])
    fill = rest.pop(0) if room[3] & 1 else None
    also = tuple(a for a in range(3) if room[3] >> 1 + a & 1)
    return room[2], C, F, fill, rest, also
