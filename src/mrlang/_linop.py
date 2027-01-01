"""Linear operators as descriptions, and their emission to the mri dialect."""

from __future__ import annotations

import contextlib
import contextvars
import math
import sys
import weakref
from collections.abc import Hashable, Sequence

import torch

from . import _origin
from ._autograd import (
    _has_tangent,
    by_field,
    constant,
    live,
    outside_transforms,
    recorded,
    remember,
    remember_adjoint,
)
from ._rounding import halves
from ._traced import Handle, part

_ELEM = {
    torch.complex64: "complex<f32>",
    torch.float32: "f32",
    torch.bfloat16: "bf16",
    torch.complex128: "complex<f64>",
    torch.float64: "f64",
    torch.int32: "i32",  # tables of places, never data
}

#: What is computed with while a form is being emitted.  Single precision
#: unless a form is asked for in double; how weights are stored is separate.
_COMPUTE: contextvars.ContextVar[torch.dtype] = contextvars.ContextVar(
    "mrlang_compute", default=torch.complex64
)


def _weight_derivative(weights):
    # no_grad disables reverse recording only. Preserve an explicit dual
    # even if this operator is being constructed inside that context.
    return recorded(weights) or (
        torch.autograd.forward_ad._current_level >= 0 and _has_tangent(weights)
    )


def _tensor_type(rank: int, dtype: torch.dtype | None = None) -> str:
    """A tensor type of ``rank`` dimensions with sizes read at run time:
    kernels are compiled per operator *form*, not per shape."""
    return (
        "tensor<"
        + "?x" * rank
        + _ELEM[dtype if dtype is not None else _COMPUTE.get()]
        + ">"
    )


class Later:
    """A weight that is made when a kernel first needs it, not when the
    operator is described (maps kept as k-space kernels)."""

    def __init__(self, make) -> None:
        self.make = make


class Scattered(Later):
    """A weight whose entries lie in memory in another order than the kernel
    reads them in: ``view``, a tensor with strides of its own.  A solver's loop
    gathers a few places of it at a time; any other call makes a copy, once.
    ``times``: of the shape of one coil of coil maps, multiplies each of them."""

    def __init__(self, view: torch.Tensor, times: torch.Tensor | None = None) -> None:
        self.view, self.times = view, times
        self._copy = None

    def make(self) -> torch.Tensor:
        if self._copy is None and self.times is not None:
            self._copy = weighed(self.view, self.times, not self.view.is_complex())
        elif self._copy is None:
            self._copy = self.view.contiguous()
        return self._copy


def weighed(maps: torch.Tensor, phase: torch.Tensor, pairs: bool, out=None):
    """Coil maps, as they are stored, times one volume, in a copy or in ``out``.
    Maps in half precision are rounded once more, by as much as when they were
    stored."""
    if out is None:
        out = torch.empty_like(maps, memory_format=torch.contiguous_format)
    for one, into in zip(maps, out, strict=True):  # a coil at a time
        if pairs:
            one = torch.view_as_complex(one.float().contiguous())
        one = one * phase.reshape(one.shape)
        into.copy_(torch.view_as_real(one) if pairs else one)
    return out


def resolved(w):
    """A kernel argument as it is passed: a :class:`Later` made now."""
    return w.make() if isinstance(w, Later) else w


class Emitter:
    """Collects the MLIR lines of one operator and the weights it refers to."""

    def __init__(
        self,
        even: bool = True,
        device: torch.device | str = "cpu",
        defer_phases: bool = False,
    ) -> None:
        #: Centered FFTs may assume even sizes (the sign trick); otherwise
        #: they are emitted with phase weights, which any size allows.
        self.even = even
        self.device = torch.device(device)
        self.defer_phases = defer_phases
        self.phases: dict = {}
        self.lines: list[str] = []
        self.weights: list[torch.Tensor] = []
        self.wtypes: list[str] = []
        self.sizes: list[int] = []
        self._n = 0

    def size(self, n: int) -> str:
        """The argument for a size that the kernel needs as a run-time value."""
        self.sizes.append(int(n))
        return f"%s{len(self.sizes) - 1}"

    def weight(self, w: torch.Tensor, type_: str) -> str:
        """The argument for a weight; one tensor used twice is passed once, and
        so are two ``Spread`` of one tensor: a slab makes one for the mask and
        one for its adjoint."""

        def one(known) -> bool:
            if isinstance(known, Spread) and isinstance(w, Spread):
                return known.compact is w.compact and known.shape == w.shape
            return known is w

        for i, (known, t) in enumerate(zip(self.weights, self.wtypes, strict=False)):
            if t == type_ and one(known):
                return f"%w{i}"
        self.weights.append(w)
        self.wtypes.append(type_)
        return f"%w{len(self.weights) - 1}"

    def emit(self, text: str) -> str:
        name = f"%op{self._n}"
        self._n += 1
        self.lines.append(f"  {name} = {text}")
        return name


#: What is worked out from an operator and belongs to its description: never
#: copied to an operator made from it (a slab of it is not the whole).
_DERIVED = (
    "_whole",
    "_energy",
    "_materialized",
    "_written",
    "_pair",
    "_make_normal",
    "_apart",
    "_images_apart",
    "_with_kernels",
    "_wide",
    "_alone",
    "_origin",
)


def bare(op: LinearOperator) -> LinearOperator:
    """A second handle on ``op``: the same description, by sharing its
    ``__dict__``, but nothing of what ``op`` keeps.

    An operator keeps its adjoint, its normal operator and its plans, and all
    of them need the operator.  They are given such a handle instead, so what
    an operator keeps never leads back to it: weights and plans are freed when
    the last reference to it goes, not when the garbage collector next runs."""
    new = object.__new__(type(op))
    new.__dict__ = op.__dict__
    return new


def same(a: LinearOperator, b: LinearOperator) -> bool:
    """Whether these are one operator, by whichever handle."""
    return a is b or a.__dict__ is b.__dict__


def _adjoint_of(op: LinearOperator) -> LinearOperator:
    return op.H


def _normal_of(op: LinearOperator) -> LinearOperator:
    return op.N


def adjoint_pair(a: LinearOperator, b: LinearOperator) -> bool:
    """Whether one of these was made as the adjoint of the other."""
    if isinstance(a, _Adjoint):
        return same(a.op, b)
    if isinstance(b, _Adjoint):
        return same(b.op, a)
    pair = a.__dict__.get("_pair")
    return pair is not None and pair is b.__dict__.get("_pair") and not same(a, b)


def _undone(a: LinearOperator, b: LinearOperator) -> bool:
    """Whether ``a`` is the adjoint of ``b``, as far as their form says."""
    if adjoint_pair(a, b):
        return True
    this, that = a._unitary(), b._unitary()
    return this is not None and that is not None and this[0] == that[1]


class LinearOperator:
    """A linear map between complex tensors of fixed shapes.

    ``A(x)`` applies it, ``A.H`` is its adjoint, ``A.N`` is ``A.H @ A`` and
    ``A @ B`` applies ``B`` first.  ``A + B``, ``A - B``, ``-A``, ``c * A``,
    ``A / c`` and ``A ** n`` are operators too.  Applications are differentiable,
    backward and forward, with respect to the input and to the tensors the
    operator was made from (coil maps, weights, a basis, a trajectory) that
    require a gradient.  Where one of these is written into in place, by an
    optimizer for example, the operator notices at its next run and is made
    again from the new values.
    """

    #: What the operator keeps, outside ``__dict__``: its adjoint ("H") and its
    #: normal operator ("N"), its plans, and weakly what it is the adjoint of
    #: ("up").  Nothing in it may refer to the operator: see ``bare``.
    __slots__ = ("_handle", "_keeps", "__dict__", "__weakref__")

    ishape: tuple[int, ...]
    oshape: tuple[int, ...]

    def __new__(cls, *args, **keywords):
        self = object.__new__(cls)
        # What mrlang makes for itself holds arrays of its own: ``_origin.noted`` is for
        # the functions of it that make an operator from what the user gave.
        if not torch.compiler.is_compiling():
            asks = sys._getframe(1).f_globals.get("__name__", "")
            if not asks.startswith("mrlang."):
                if (origin := _origin.of(cls, args, keywords)) is not None:
                    self.__dict__["_origin"] = origin
        self._handle = Handle(self)  # last: ``torch.compile`` breaks its graph here
        return self

    @property
    def _kept(self) -> dict:
        try:
            return self._keeps
        except AttributeError:
            self._keeps = {}
            return self._keeps

    def _emit(self, e: Emitter) -> str:
        raise NotImplementedError

    def _keep_live(self, weights: torch.Tensor) -> None:
        """Keep ``weights`` as they were recorded, where a derivative with
        respect to them is asked for, and only their values for the kernels."""
        if _weight_derivative(weights):
            self._live = weights if torch.is_grad_enabled() else weights.clone()
            self.weights = constant(self.weights)

    def _factors(self) -> list[LinearOperator]:
        """The elementary operators this one is a product of, first to act last."""
        return [self]

    def _even(self) -> bool:
        """True if every size a centered FFT in this operator transforms is even."""
        return True

    def plan(self, device: str = "cpu") -> str:
        """How this operator runs on a device: the kernels, and whether the
        whole operator is one fused kernel or a sequence of smaller ones."""
        from ._apply import describe
        from ._stream import _device

        place = torch.device(device)
        if torch.cuda.is_available():  # a trial on the way starts kernels on one card
            place = _device(place)
        text = describe(self, place)
        if place.type == "cpu" and "FFT" in text:
            from . import _fft

            head, *rest = text.split("\n")
            text = "\n".join([f"{head}, FFTs by {_fft.describe()}", *rest])
        return text

    @property
    def type(self) -> str:
        return f"!mri.linop<{_tensor_type(len(self.ishape))} -> {_tensor_type(len(self.oshape))}>"  # noqa: E501

    @property
    def H(self) -> LinearOperator:
        if torch.compiler.is_compiling():
            return part(self, "H")
        self._renew()
        if "_hermitian" in self.__dict__:
            return self
        # Kept: the compiled kernel hangs on the operator object.
        kept = self._kept
        if "H" in kept:
            return kept["H"]
        if self._made_of_others and self._own_adjoint():
            self.__dict__["_hermitian"] = True
            return self
        up = kept["up"]() if "up" in kept else None
        if up is not None:
            return up
        new = remember_adjoint(None, self) if by_field(self) else self._reversed()
        new = _origin.belongs(new, _adjoint_of, (self,), held=False)
        kept["H"] = new
        new._kept["up"] = weakref.ref(self)
        new.__dict__["_pair"] = self.__dict__.setdefault("_pair", object())
        return new

    @property
    def N(self) -> LinearOperator:
        if torch.compiler.is_compiling():
            return part(self, "N")
        self._renew()
        kept = self._kept
        if "N" not in kept:
            make = self.__dict__.get("_make_normal")
            # Kept, so nothing of a torch.func transform around it may be in it.
            waiting = (
                _origin.pending(kept) if "idle" in kept else contextlib.nullcontext()
            )
            with (
                contextlib.nullcontext() if live(self) else outside_transforms()
            ), waiting:
                made = make() if make is not None else None
                if made is None:
                    made = self._normal()
                # One that has its derivatives itself (coils that move) keeps them.
                own = "_live" in made.__dict__ and hasattr(made, "_apply_live")
                own = own and not by_field(self)
                if not live(made) or not own and (make is not None or by_field(self)):
                    made = remember(made, "product", [bare(self.H), bare(self)])
                kept["N"] = _origin.belongs(made, _normal_of, (self,), held=False)
            # Its own adjoint, so that a gradient through it and (A^H A)^H (A^H A)
            # run the kernels it has.
            kept["N"].__dict__["_hermitian"] = True
        return kept["N"]

    def _renew(self) -> None:
        """Notice weights that were written into, unless they are recorded: a step for
        a gradient reads them as they are."""
        if "_origin" in self.__dict__ and not (torch.is_grad_enabled() and live(self)):
            _origin.renew(self)

    #: Whether this is a product or a sum, whose adjoint would be another one of the
    #: same factors.
    _made_of_others = False

    def _own_adjoint(self) -> bool:
        """Whether ``A^H`` is ``A``, as far as its form says."""
        return "_hermitian" in self.__dict__

    def _reversed(self) -> LinearOperator:
        """The adjoint, made anew.  It may hold ``bare(self)``, not ``self``."""
        return _Adjoint(bare(self))

    def _unitary(self) -> tuple[Hashable, Hashable, bool, bool] | None:
        """For a rearrangement or a unitary transform, whose adjoint undoes it:
        names for ``A`` and for ``A^H``, the same for every operator that does
        the same, and whether ``A^H A`` and ``A A^H`` are the identity."""
        return None

    def _takes(self, weights: LinearOperator) -> bool:
        """Whether ``A^H W A`` has a form without ``A`` for these pointwise weights."""
        return False

    def _taken(self, weights: LinearOperator) -> LinearOperator:
        """``A^H W A`` in that form."""
        raise NotImplementedError

    def _turned(self) -> LinearOperator:
        """The adjoint of an operator that has a flag for its direction."""
        other = object.__new__(type(self))
        other.__dict__.update(
            {k: v for k, v in self.__dict__.items() if k not in _DERIVED}
        )
        other.adjoint = not self.adjoint
        other.ishape, other.oshape = self.oshape, self.ishape
        return other

    def _normal(self) -> LinearOperator:
        """The normal operator, made anew, under the same condition."""
        return self._squared()

    def _squared(self) -> LinearOperator:
        return bare(self.H) @ bare(self)

    def __matmul__(self, other: LinearOperator) -> LinearOperator:
        if not isinstance(other, LinearOperator):
            return NotImplemented
        return _product([self, other])

    def __add__(self, other: LinearOperator) -> LinearOperator:
        from ._algebra import total

        if not isinstance(other, LinearOperator):
            return NotImplemented
        return total([(1.0, self), (1.0, other)])

    def __radd__(self, other) -> LinearOperator:
        # sum([A, B]) starts from the number zero.
        return self if isinstance(other, int) and other == 0 else NotImplemented

    def __sub__(self, other: LinearOperator) -> LinearOperator:
        from ._algebra import total

        if not isinstance(other, LinearOperator):
            return NotImplemented
        return total([(1.0, self), (-1.0, other)])

    def __neg__(self) -> LinearOperator:
        return -1.0 * self

    def __mul__(self, other) -> LinearOperator:
        from ._algebra import is_number, scaled

        if isinstance(other, LinearOperator):
            raise TypeError("compose operators with @, not *")
        return scaled(other, self) if is_number(other) else NotImplemented

    __rmul__ = __mul__

    def __truediv__(self, other) -> LinearOperator:
        from ._algebra import is_number, scaled

        return scaled(1.0 / complex(other), self) if is_number(other) else NotImplemented  # fmt: skip # noqa: E501

    def __pow__(self, power: int) -> LinearOperator:
        """``A ** n``: ``n`` applications of a square operator."""
        from ._algebra import Identity

        if not isinstance(power, int) or isinstance(power, bool):
            return NotImplemented
        if self.ishape != self.oshape:
            raise ValueError(
                f"a power needs a square operator, not {self.ishape} -> {self.oshape}"
            )
        if power < 0:
            raise ValueError("a negative power would be an inverse: use mr.cg")
        return _product([self] * power) if power else Identity(self.ishape)

    def __getitem__(self, key) -> LinearOperator:
        """``A[key]``: the operator whose output is ``A(x)[key]``, with
        integers, slices and at most one ``...``."""
        from ._shape import restricted

        return restricted(self, key)

    __iter__ = None  # indexing alone would make it look like a sequence

    def gram(self) -> LinearOperator:
        """``A.N``, under bartorch's name."""
        return self.N

    #: What each tensor in ``_live`` is learned for, by its name, where ``_live`` is not
    #: the weights alone.  None: a copy with several cannot be made again.
    _learns: tuple[str, ...] | None = None

    def _restated(self) -> None:
        """Work out anew what is no tensor and follows from those that were written."""

    #: A normal operator whose kernels keep state on the card they run on.
    _stays = False

    def __getstate__(self) -> dict:
        """For copies and pickles: without what is derived, such as plans,
        which hold addresses.  How it was written stays, for gradients."""
        if self._stays:
            raise TypeError(
                f"{self._name()} belongs to the card it was made on: copy, "
                "pickle or move the operator it is the normal of, and take .N there"
            )
        self._renew()
        left = set(_DERIVED) - {"_written"}
        return {k: v for k, v in self.__dict__.items() if k not in left}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        _origin.copied(type(self), self.__dict__)

    def __copy__(self) -> LinearOperator:
        """The same arrays, in a description of its own down to its last part."""
        return _moved(self, None)

    def to(
        self, device, non_blocking: bool = False, copy: bool = False
    ) -> LinearOperator:
        """This operator on ``device``: itself if it is there already.

        What it was made of moves (maps, weights, a trajectory, a basis); plans
        and the normal operator are made there on first use.  PyTorch's and
        Lightning's loops move the operators of a batch this way."""
        return _moved(self, torch.device(device), non_blocking, copy)

    def cpu(self) -> LinearOperator:
        return self.to("cpu")

    def cuda(self, device=None) -> LinearOperator:
        return self.to("cuda" if device is None else device)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if torch.compiler.is_compiling():
            return part(self, "A")(x)
        from ._apply import apply

        return apply(self, x)

    def _name(self) -> str:
        """What the operator is called inside a printed product."""
        return type(self).__name__.lstrip("_")

    def __repr__(self) -> str:
        name = self._name()
        shapes = f"{tuple(self.ishape)} -> {tuple(self.oshape)}"
        return f"{name}: {shapes}" if " " in name else f"{name}({shapes})"


def _moved(op, device, non_blocking: bool = False, copy: bool = False):
    """``op`` with every tensor it is made of on ``device``, or for None made anew of
    the same tensors.  Parts that several operators share are moved once, and shared
    after."""
    done: dict[int, object] = {}
    changed = device is None

    def move(v):
        nonlocal changed
        if id(v) in done:
            return done[id(v)][1]
        if device is None and isinstance(v, torch.Tensor | torch.device):
            return v
        if isinstance(v, torch.Tensor):
            new = v.to(device, non_blocking=non_blocking, copy=copy)
            changed = changed or new is not v
        elif isinstance(v, LinearOperator):
            state = v.__dict__  # copies share it
            if id(state) not in done:  # handles on one operator share its state
                fresh: dict = {}
                done[id(state)] = state, fresh
                fresh.update({k: move(x) for k, x in v.__getstate__().items()})
                _origin.copied(type(v), fresh)
            new = object.__new__(type(v))
            new.__dict__ = done[id(state)][1]
        elif hasattr(v, "_moved"):  # what keeps more than tensors
            new = v._moved(move)
        elif type(v) in (list, tuple):
            new = type(v)(move(x) for x in v)
        elif isinstance(v, dict):
            new = {k: move(x) for k, x in v.items()}
        elif isinstance(v, torch.device):
            new = device
        else:
            return v
        done[id(v)] = v, new  # kept, so that its id is not used again
        return new

    try:
        new = move(op)
    finally:
        # ``move`` refers to itself, a cycle that would keep the old arrays until
        # Python's garbage collector runs.
        done.clear()
    return new if changed else op


class Spread(Later):
    """Weights that are alike along some axes, as they were given: written out
    in full only for a kernel that reads them so.  A mask over (frames, z, y)
    of 48 frames at 256^3 is 12 MiB, and 3 GiB with a value for every sample;
    the normal operator of a subspace encoding needs it once, to make its
    matrix.  Copies of an operator share it, and so the array.

    A small one is written out once and kept, beside what was given: that they are
    alike along an axis is known as long as they are.  A large one (``LEAST`` bytes) is
    written out for as long as somebody runs kernels on it: a call, a slab of
    one, a solve.  That is a pass over memory, beside the transforms of all the
    coils, and with the mask of a volume it frees half an image between calls."""

    LEAST = 32 << 20

    def __init__(
        self, compact: torch.Tensor, shape: Sequence[int], brief: bool = False
    ) -> None:
        self.compact, self.shape = compact, tuple(shape)
        self.brief = brief  # not kept, small as they may be: there are many
        self._made = None  # a weak reference to what is written out now
        self._full = None  # what is written out for good

    def view(self) -> torch.Tensor:
        """All of them, in the memory of what was given."""
        return self.compact.expand(self.shape)

    @property
    def bytes(self) -> int:
        """What they take written out."""
        return math.prod(self.shape) * self.compact.element_size()

    @property
    def fleeting(self) -> bool:
        """Whether they are written out for a while only."""
        whole = tuple(self.compact.shape) == self.shape
        return (
            not whole
            and self._full is None
            and (self.brief or self.bytes >= self.LEAST)
        )

    def make(self) -> torch.Tensor:
        """All of them written out: whoever passes the array to a kernel holds
        it until the kernel has run."""
        if not self.fleeting:
            return self.whole()
        made = self._made and self._made()
        if made is None:
            made = self.view().contiguous()
            self._made = weakref.ref(made)
        return made

    def part(self, n: int, take) -> Spread:
        """Those of ``n`` entries of the leading axis, which ``take`` slices."""
        w = self.compact
        w = take.rows(w) if w.shape[0] == self.shape[0] else take.whole(w)
        return Spread(w, (n, *self.shape[1:]), brief=True)

    def whole(self) -> torch.Tensor:
        """All of them written out, from now on."""
        if self._full is None:
            self._full = self.view().contiguous()
        return self._full

    def of(self, compact: torch.Tensor) -> Spread:
        """These, given by ``compact``: a copy of what they were given by."""
        same = compact is self.compact
        return self if same else Spread(compact, self.shape, self.brief)

    def _moved(self, move) -> Spread:
        return self.of(move(self.compact))


def refilled(f) -> bool:
    """Whether the weights of ``f`` are written into between runs: what they hold while
    a run is planned, maybe nothing yet, says nothing of what they will hold in it."""
    given = f.__dict__
    return given.get("_rewritten", False) or given.get("_refilled", False)


def as_given(op) -> torch.Tensor:
    """The weights of ``op`` in full shape, but not written out where they were
    given alike along an axis: for all that is no kernel."""
    spread, w = op.__dict__.get("_spread"), op.__dict__.get("weights")
    if spread is not None and (w is None or w is spread._full):
        return spread.view()
    return op.weights


def fleeting(op) -> Spread | None:
    """The weights of ``op`` if they are written out for a while only."""
    if "weights" in op.__dict__:
        return None
    spread = op.__dict__.get("_spread")
    return spread if spread is not None and spread.fleeting else None


def _once(w: torch.Tensor, first: int = 0) -> torch.Tensor:
    """``w`` with one entry along the axes from ``first`` on it is spread over."""
    for d in range(first, w.dim()):
        if w.stride(d) == 0 and w.shape[d] > 1:
            w = w.narrow(d, 0, 1)
    return w


class _Weighted(LinearOperator):
    """An operator with ``weights``, which may be a ``Spread`` at first."""

    def _keep_weights(self, weights: torch.Tensor, shape: Sequence[int]) -> None:
        if tuple(weights.shape) == tuple(shape) or _weight_derivative(weights):
            self.weights = weights.expand(shape).contiguous()
        else:
            self._spread = Spread(weights.contiguous(), shape)

    def __getattr__(self, name: str):
        if name == "weights" and "_spread" in self.__dict__:
            self.weights = self._spread.whole()
            return self.weights
        raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")


class Multiply(_Weighted):
    """Multiplication by ``weights``, broadcast against the input on the right.

    The general form under ``Diagonal`` (same shape in and out), ``Sampling``
    (a mask on k-space) and ``Coils`` (one image to a stack of coil images),
    which are what a program normally names.

    With ``ishape`` shorter than the weights' shape the output gains the
    leading dimensions (an image times a stack of coil maps), and the adjoint
    sums over them.  Real weights (a mask) are allowed.

    ``storage=torch.bfloat16`` keeps the weights in half the memory (real
    weights as bfloat16, complex ones as bfloat16 pairs) and widens them
    inside the compiled pass; the arithmetic stays single precision.  The
    weights then carry about three significant digits, so check the image
    error for the use at hand.  Real ``bfloat16`` weights are stored as given.

    Unless ``MRLANG_HALVES=0``, one exception permits rounding inside
    ``mr.fista`` and ``mr.admm`` on a card, for a Cartesian volume and where no
    gradient is recorded, complex maps are rounded to 32 bits a number for the
    few slices at hand.  The image changes by 1e-4 to 4e-4, and the solve takes
    12 to 15 % less time.  ``storage=torch.complex64`` rules it out.
    """

    def __init__(
        self,
        weights: torch.Tensor,
        ishape: Sequence[int] | None = None,
        storage: torch.dtype | None = None,
    ) -> None:
        if storage not in (None, torch.bfloat16, torch.complex64):
            raise ValueError(
                "weights are stored as given, as torch.bfloat16 or as torch.complex64"
            )
        if storage == torch.complex64:
            if not weights.dtype.is_complex:
                raise ValueError("real weights are not stored as torch.complex64")
            self._asked, storage = True, None
        weights = weights.resolve_conj().resolve_neg()  # as kernels read them
        if weights.dtype == torch.bfloat16:
            storage = torch.bfloat16
        elif weights.dtype not in _ELEM:  # stored as given where a kernel can read it
            weights = weights.to(
                torch.complex64 if weights.dtype.is_complex else torch.float32
            )
        wshape = tuple(weights.shape)
        self.ishape = tuple(ishape) if ishape is not None else wshape
        try:
            self.oshape = tuple(torch.broadcast_shapes(wshape, self.ishape))
        except RecursionError:
            raise
        except RuntimeError:
            raise ValueError(
                f"weights of shape {wshape} do not broadcast with an input of shape {self.ishape}"  # noqa: E501
            ) from None
        tail = self.oshape[len(self.oshape) - len(self.ishape) :]
        if tail != self.ishape:
            raise ValueError(
                f"an input of shape {self.ishape} would itself be broadcast by weights of shape {wshape}; "  # noqa: E501
                "only the weights and leading output dimensions may broadcast"
            )
        # Kernels exist per (ranks, element types), not per pattern of
        # size-one dimensions.  Leading broadcast ones are dropped (free); weights that
        # broadcast along a later dimension are expanded over their own
        # dimensions when a kernel first reads them, which copies them.
        while (
            weights.dim() > 1
            and weights.shape[0] == 1
            and 0 not in self._shared
            and self.oshape[len(self.oshape) - weights.dim()] != 1
        ):
            weights = weights[0]
        target = self.oshape[len(self.oshape) - weights.dim() :]
        #: Axes of the output the weights do not vary along: where they were
        #: given with size one, or not at all.
        lead = len(self.oshape) - weights.dim()
        self._constant = tuple(range(lead)) + tuple(
            lead + d for d, n in enumerate(target) if weights.shape[d] == 1 and n != 1
        )
        #: Dimensions of the weights kept at size one and broadcast by the
        #: kernel (see ``Coils``) instead of being expanded.
        self._ones = tuple(d for d in self._shared if weights.shape[d] == 1)
        shape = [1 if d in self._ones else n for d, n in enumerate(target)]
        #: Complex weights kept as (re, im) pairs of a narrow real type.
        self.pairs = storage is not None and weights.dtype.is_complex
        if self.pairs:
            weights, shape = torch.view_as_real(weights), [*shape, 2]
        self._keep_weights(
            weights.to(storage) if storage is not None else weights, shape
        )
        self._keep_live(weights if not self.pairs else torch.view_as_complex(weights))

    #: Weight dimensions that may stay at size one; only patterns the catalog
    #: has kernels for.
    _shared: tuple[int, ...] = ()
    #: Whether the user asked for the weights as they are, and whether a kernel may
    #: round them (``rounded``).
    _asked = _rounded = False
    #: Whether an entry along the second axis serves several neighbours of the output
    #: (``_coils.Served``).
    _each = False

    def rounded(self) -> Multiply:
        """The same operator, whose kernel may round the weights."""
        new = object.__new__(type(self))
        kept = {k: v for k, v in self.__dict__.items() if k not in _DERIVED}
        new.__dict__.update(kept, _rounded=True)
        return new

    def _own_adjoint(self) -> bool:
        if self.ishape != self.oshape or self.pairs:
            return False
        kept = self.__dict__
        w = kept["weights"] if "weights" in kept else self._spread.compact
        return not w.is_complex()

    def _live_weights(self) -> torch.Tensor:
        """The weights as they were recorded."""
        return self._live

    def _apply_live(self, x: torch.Tensor, adjoint: bool) -> torch.Tensor:
        return self._weighted(x, adjoint, self._live_weights())

    def _weighted(self, x, adjoint, w):
        if not adjoint:
            return w * x
        lead = tuple(range(len(self.oshape) - len(self.ishape)))
        y = w.conj() * x
        return y.sum(lead) if lead else y

    def _wtype(self) -> str:
        w = as_given(self)
        rank = w.dim() - int(self.pairs)
        sizes = ["1x" if d in self._ones else "?x" for d in range(rank)]
        if self.pairs:
            sizes.append("2x")
        return f"tensor<{''.join(sizes)}{_ELEM[w.dtype]}>"

    def _emit(self, e: Emitter) -> str:
        said = ("pairs", self.pairs), ("rounded", self._rounded), ("each", self._each)
        said = ", ".join(name for name, true in said if true)
        attr = f" {{{said}}}" if said else ""
        return e.emit(
            f"mri.multiply {e.weight(self._argument(), self._wtype())}{attr} : {self._wtype()} as {self.type}"  # noqa: E501
        )

    def _argument(self):
        """What stands for the weights in a kernel's argument list: the
        tensor, or a :class:`Later` that makes it when a kernel first runs."""
        return fleeting(self) or self.weights


class Diagonal(Multiply):
    """Pointwise multiplication by ``diag``, on tensors of ``shape``.

    Axes of ``diag`` of size one, and leading ones it does not have, are
    broadcast.  ``shape`` defaults to that of ``diag``.  The adjoint
    multiplies by the conjugate.  ``storage`` as in ``Multiply``.
    """

    def __init__(
        self,
        diag: torch.Tensor,
        shape: Sequence[int] | None = None,
        storage: torch.dtype | None = None,
    ) -> None:
        super().__init__(diag, ishape=shape, storage=storage)
        if self.oshape != self.ishape:
            raise ValueError(
                f"a diagonal of shape {tuple(diag.shape)} does not broadcast to {self.ishape}"  # noqa: E501
            )


class Sampling(Diagonal):
    """A sampling mask on k-space of ``shape``: one where a sample was
    acquired and zero elsewhere.  Axes the mask does not vary along may have
    size one or, when leading, be left out.

    A mask is stored as real numbers whatever type it is given in.
    """

    def __init__(
        self,
        pattern: torch.Tensor,
        shape: Sequence[int] | None = None,
        storage: torch.dtype | None = None,
    ) -> None:
        if pattern.is_complex():
            if bool((pattern.imag != 0).any()):
                raise ValueError(
                    "a sampling pattern is real; use Diagonal for complex weights"
                )
            pattern = pattern.real
        # Multiply may strip leading ones or expand an interior singleton.
        # A sampling cotangent must recover the caller's original axes.
        self._pattern_shape = tuple(pattern.shape)
        super().__init__(pattern, shape, storage=storage)


class Coils(Multiply):
    """An image times each coil's sensitivity map: ``(coils, *image_shape)``
    out.  The adjoint is the conjugate-weighted sum over the coils.

    ``sensitivities`` is ``(coils, *spatial)``.  ``image_shape`` may have
    axes before the spatial ones (echoes, frames, coefficients), which all
    see the same maps; the maps may also be given with those axes, of size
    one or full.  ``storage=torch.bfloat16`` halves the maps' memory.

    Create mutable maps outside ``torch.inference_mode()``. Maps made
    inside it have no version counter. If they change, rebuild the
    operator and any retained normals before using them again.
    """

    def __init__(
        self,
        sensitivities: torch.Tensor,
        image_shape: Sequence[int],
        storage: torch.dtype | None = None,
        *,
        _spatial_ndim: int | None = None,
    ) -> None:
        image_shape = tuple(image_shape)
        missing = len(image_shape) + 1 - sensitivities.dim()
        if sensitivities.dim() < 2 or missing < 0:
            raise ValueError(
                f"maps of shape {tuple(sensitivities.shape)} are not (coils, *spatial) for "  # noqa: E501
                f"an image of shape {image_shape}"
            )
        if missing:
            coils, *spatial = sensitivities.shape
            sensitivities = sensitivities.reshape(coils, *(1,) * missing, *spatial)
        # Maps shared by a series of 2-D or 3-D images are stored once; the
        # kernel broadcasts them. Where the encoding tells us the geometry,
        # only an axis preceding its spatial grid is a shared series axis.
        # A spatial extent of one still takes the ordinary dynamic ABI. A
        # series of one frame keeps its shared ABI, just like longer series.
        shape = sensitivities.shape
        if (
            len(shape) in (4, 5)
            and shape[1] == 1
            and (_spatial_ndim is None or len(image_shape) > _spatial_ndim)
            and 1 not in shape[2:]
        ):
            self._shared = (1,)
        super().__init__(sensitivities, ishape=image_shape, storage=storage)


class FFT(LinearOperator):
    """Unitary Fourier transform of tensors of ``shape`` over ``axes``; the
    adjoint is its inverse.

    ``centred`` (the default, as in bartorch) puts the zero frequency and the
    image origin at index ``n // 2``; ``centered`` is accepted too.
    ``inverse`` makes the inverse transform the forward direction.
    """

    def __init__(
        self,
        shape: Sequence[int],
        axes: int | Sequence[int],
        inverse: bool = False,
        centred: bool = True,
        *,
        centered: bool | None = None,
    ) -> None:
        if centered is not None:
            centred = centered
        self.ishape = self.oshape = tuple(shape)
        axes = (axes,) if isinstance(axes, int) else tuple(axes)
        #: Set for an inverse transform: the operator this one is the adjoint
        #: of, which is how it is planned, so both spellings share a kernel.
        self._forward = FFT(shape, axes, centred=centred) if inverse else None
        rank = len(self.ishape)
        self.axes = tuple(sorted(a % rank if -rank <= a < rank else a for a in axes))
        if (
            not self.axes
            or len(set(self.axes)) != len(self.axes)
            or not all(0 <= a < rank for a in self.axes)
        ):
            raise ValueError(
                f"axes {tuple(axes)} are not valid for a tensor of {rank} dimensions"
            )
        self.centered = bool(centred)

    def _unitary(self):
        this = (FFT, self.ishape, self.axes, self.centered)
        return (*this, False), (*this, True), True, True

    def _factors(self) -> list[LinearOperator]:
        return [self] if self._forward is None else [self._forward.H]

    def _even(self) -> bool:
        return not self.centered or all(self.ishape[a] % 2 == 0 for a in self.axes)

    def _phases(
        self, device: torch.device, dtype: torch.dtype | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Weights that center a plain FFT for any sizes:
        ``centered = post * plain(pre * x)``, from
        ``exp(-2 pi i (j-s)(k-s)/n) = exp(-2 pi i s^2/n) exp(2 pi i ks/n)
        exp(2 pi i js/n) exp(-2 pi i jk/n)``
        with ``s = n // 2``.  They span the dimensions from the first
        transformed one on and broadcast over the leading ones."""
        cache = self.__dict__.setdefault("_phase_cache", {})
        dtype = _COMPUTE.get() if dtype is None else dtype
        device = (device, dtype)
        if device not in cache:
            first = self.axes[0]
            block = self.ishape[first:]
            # Build in host double precision even under another default device.
            pre = torch.ones(block, device="cpu", dtype=torch.complex128)
            constant = 0.0
            for axis in self.axes:
                n, s_ = self.ishape[axis], self.ishape[axis] // 2
                j = torch.arange(n, device="cpu", dtype=torch.float64)
                table = torch.polar(
                    torch.ones(n, device="cpu", dtype=torch.float64),
                    2 * torch.pi * ((j * s_) % n) / n,
                )
                shape = [1] * len(block)
                shape[axis - first] = n
                pre = pre * table.reshape(shape)
                constant -= 2 * torch.pi * ((s_ * s_) % n) / n
            post = pre * torch.polar(
                torch.tensor(1.0, device="cpu", dtype=torch.float64),
                torch.tensor(constant, device="cpu", dtype=torch.float64),
            )
            cache[device] = (pre.to(dtype).to(device[0]), post.to(dtype).to(device[0]))
        return cache[device]

    def _emit(self, e: Emitter) -> str:
        if self._forward is not None:
            return self._forward.H._emit(e)
        attrs = "axes = array<i64: " + ", ".join(map(str, self.axes)) + ">"
        if not self.centered or e.even:
            return e.emit(
                f"mri.fft {{{attrs}{', centered' if self.centered else ''}}} : {self.type}"  # noqa: E501
            )
        # Any sizes: a plain transform between two multiplications by phases,
        # which fuse with the neighbouring passes like any other weights.
        dtype = _COMPUTE.get()
        wtype = _tensor_type(len(self.ishape) - self.axes[0], dtype)
        if e.defer_phases:
            # One pair for an FFT and its adjoint, just as when emitted with
            # actual tensors. A catalog lookup or a callback never needs them.
            cache = self.__dict__.setdefault("_phase_cache", {})
            key = id(cache)
            if key not in e.phases:
                fft, device = bare(self), e.device

                def phase(i):
                    return Later(lambda: fft._phases(device, dtype)[i])

                e.phases[key] = phase(0), phase(1)
            pre, post = e.phases[key]
        else:
            pre, post = self._phases(e.device)
        p = e.emit(f"mri.multiply {e.weight(pre, wtype)} : {wtype} as {self.type}")
        f = e.emit(f"mri.fft {{{attrs}}} : {self.type}")
        q = e.emit(f"mri.multiply {e.weight(post, wtype)} : {wtype} as {self.type}")
        return e.emit(
            f"mri.compose {q}, {f}, {p} : {self.type}, {self.type}, {self.type}"
        )


class Ramp(LinearOperator):
    """Phases on the spectrum of every line along an axis, as ``FFT`` without
    centring leaves it, that move the line by its own number of places::

        exp(-2j pi f (moved + lo c_lo + hi c_hi))

    ``numbers`` are ``(lo, hi, moved)`` in double precision, or ``(arrays, 3)``,
    their own for each array along the axis in front of the last three; ``c``
    counts places from ``size // 2`` along the two others of the last three
    axes, ``lo`` along the inner one.  The phases are worked out in the pass
    that uses them and are an array nowhere (``mri.ramp``)."""

    by, gathers = None, False  # of a pair of images (``_rigid._DualRamp``)

    def __init__(self, shape, numbers: torch.Tensor, axis: int) -> None:
        self.ishape = self.oshape = tuple(int(n) for n in shape)
        self.axis = axis % len(self.ishape)
        if len(self.ishape) < 3 or self.axis < len(self.ishape) - 3:
            raise ValueError(f"one of the last three axes of {self.ishape}, not {axis}")
        lead = self.ishape[-4:-3] if numbers.dim() == 2 else ()
        if numbers.shape != (*lead, 3) or numbers.dtype != torch.float64:
            raise ValueError(
                "numbers are ([arrays,] 3) in double precision, not "
                f"{tuple(numbers.shape)} in {numbers.dtype}"
            )
        self.numbers = numbers.contiguous()
        self._made = numbers, False  # these, or the negative of these

    def _reversed(self) -> LinearOperator:
        """A ramp as well, so that a rotation back is the kernel of one there."""
        given, negative = self._made
        new = Ramp(self.ishape, -self.numbers, self.axis)
        new._made = given, not negative
        return new

    def _unitary(self):
        given, negative = self._made
        this = (Ramp, self.ishape, self.axis, id(given))
        return (*this, negative), (*this, not negative), True, True

    def _emit(self, e: Emitter) -> str:
        t = _tensor_type(self.numbers.dim(), torch.float64)
        return e.emit(
            f"mri.ramp {e.weight(self.numbers, t)} "
            f"{{axis = {self.axis} : i64}} : {t} as {self.type}"
        )


class Pad(LinearOperator):
    """Centred zero-padding from ``ishape`` to ``oshape``; ``.H`` crops.
    What ``Resize`` is made of.

    Index ``n // 2`` of the input goes to index ``N // 2`` of the output, so
    the origin of a centered FFT stays where it is.
    """

    def __init__(
        self,
        ishape: Sequence[int],
        oshape: Sequence[int],
        corner: bool = False,
        wraps: bool = False,
    ) -> None:
        self.ishape, self.oshape = tuple(ishape), tuple(oshape)
        # corner: the input stays at the start of every axis and the zeros
        # follow it (the zero-fill of a convolution on a longer grid).
        self.corner = bool(corner)
        # wraps: the middle of the input goes to the start of the last three axes and
        # what is before it to their end (``_gridded.Grid``).
        self.wraps = bool(wraps)
        if len(self.ishape) != len(self.oshape) or any(
            o < i for i, o in zip(self.ishape, self.oshape, strict=False)
        ):
            raise ValueError(f"cannot pad {self.ishape} to {self.oshape}")

    def _emit(self, e: Emitter) -> str:
        names = [e.size(n) for n in (*self.ishape, *self.oshape)]
        attrs = " {corner}" if self.corner else " {wraps}" if self.wraps else ""
        return e.emit(f"mri.pad {', '.join(names)}{attrs} : {self.type}")

    def _name(self) -> str:
        return "ZeroFill" if self.corner else "Resize"


def Resize(
    oshape: Sequence[int], ishape: Sequence[int]
) -> LinearOperator:  # noqa: N802
    """Crop or zero-fill each axis about its centre, from ``ishape`` to
    ``oshape`` (the codomain first, as in bartorch).

    Index ``n // 2`` stays the centre, which keeps the origin of a centred
    FFT in place.
    """
    oshape, ishape = tuple(oshape), tuple(ishape)
    if len(oshape) != len(ishape):
        raise ValueError(f"cannot resize {ishape} to {oshape}: the ranks differ")
    small = tuple(min(o, i) for o, i in zip(oshape, ishape, strict=True))
    if small == ishape:
        return Pad(ishape, oshape)
    crop = Pad(small, ishape).H
    return crop if small == oshape else Pad(small, oshape) @ crop


class Gradient(LinearOperator):
    """Periodic forward differences along ``axes``, stacked on a new leading
    dimension: ``y[a] = roll(x, -1, axes[a]) - x``.  The adjoint is minus the
    periodic divergence.  The building block of total-variation priors.

    ``scales`` multiplies the differences along each of ``axes``, as BART's
    ``--tvscales`` (src/iter/tgv.c)."""

    _native = False

    def __init__(
        self,
        shape: Sequence[int],
        axes: int | Sequence[int] | None = None,
        scales: Sequence[float] | None = None,
    ) -> None:
        self.ishape = tuple(shape)
        rank = len(self.ishape)
        axes = range(rank) if axes is None else axes
        axes = [a % rank for a in ((axes,) if isinstance(axes, int) else axes)]
        scales = [1.0] * len(axes) if scales is None else [float(s) for s in scales]
        if len(scales) != len(axes):
            raise ValueError(f"{len(scales)} scales for {len(axes)} axes")
        both = sorted(zip(axes, scales, strict=True))
        self.axes = tuple(a for a, _ in both)
        self.scales = tuple(s for _, s in both)
        self.oshape = (len(self.axes), *self.ishape)
        # Kernels are for differences of one size, along any axes of a volume, or
        # of a few, and else along the last ones (tools/build_kernels.py).
        last = self.axes == tuple(range(rank - len(axes), rank))
        if self.scaled or len(axes) > 3 or not (last or rank in (3, 4)):
            # No kernel: the solvers have passes for it (common/differences.h).
            self._native = self._any_precision = True

    @property
    def scaled(self) -> bool:
        return any(s != 1.0 for s in self.scales)

    def _reversed(self) -> LinearOperator:
        if not self._native:
            return super()._reversed()
        return _Divergence(self.ishape, self.axes, self.scales)

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        out = x.new_empty(self.oshape)
        for y, a, s in zip(out, self.axes, self.scales, strict=True):
            torch.sub(torch.roll(x, -1, a), x, out=y).mul_(s)
        return out

    def _emit(self, e: Emitter) -> str:
        return e.emit(
            f"mri.grad {{axes = array<i64: {', '.join(map(str, self.axes))}>}} : {self.type}"  # noqa: E501
        )


class _Divergence(LinearOperator):
    """The adjoint of a ``Gradient`` that has no kernel."""

    _native = _any_precision = True

    def __init__(self, shape, axes, scales) -> None:
        self.axes, self.scales = axes, scales
        self.ishape, self.oshape = (len(axes), *shape), tuple(shape)

    def _reversed(self) -> LinearOperator:
        return Gradient(self.oshape, self.axes, self.scales)

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        out = x.new_zeros(self.oshape)
        for y, a, s in zip(x, self.axes, self.scales, strict=True):
            out.add_(torch.roll(y, 1, a), alpha=s).sub_(y, alpha=s)
        return out


class Mix(_Weighted):
    """A matrix applied along one axis:
    ``y[.., k, i..] = sum_j w[k, j, i..] x[.., j, i..]``.

    ``weights`` is ``(out, in)`` for one matrix everywhere (a temporal basis
    taking coefficients to frames), or ``(out, in, *trailing)`` for a matrix
    per sample, aligned with the trailing dimensions of the data.

    ``packed=True`` gives a Hermitian matrix by its upper triangle alone:
    ``weights`` is ``(n (n + 1) / 2, *trailing)``, entry ``(i, j)`` with
    ``i <= j`` at ``i + j (j + 1) / 2`` (BART's ``upper_triag_idx``), and the
    lower triangle is read as the conjugate.  :func:`pack_upper` makes one.
    Trainable triangles require a real diagonal. Its gradient is real,
    and each upper entry also receives the conjugated lower contribution.

    ``places``, with a packed matrix, keeps it only where it is not zero:
    an ``int32`` table over the trailing dimensions giving each place its
    column of ``weights``, now ``(n (n + 1) / 2, kept)``, or a negative
    number where the matrix is zero.  :func:`keep_places` makes both.  This is
    bartorch's function kept only where the samples reach (``compress_psf``
    in src/csrc/substitute/nufft_finufft.c).

    With ``runs`` one run is kept of every line along the last axis, and
    ``places`` is ``(*trailing without the last, 2)``: the column of ``weights``
    where the run lies, and its start and, 16 bits up, its length.  A run may go
    past the end of the line and on from its beginning.  :func:`keep_runs` cuts one.

    ``mirrored`` says that a real matrix ``(K, J)`` is its own mirror image, so that a
    kernel may take half the products: 1, and 2 more where row ``k`` belongs to
    ``K - k`` and not to ``K - 1 - k``, and 4 more likewise for the columns
    (``_ramp.mirrored`` finds it).
    """

    def __init__(
        self,
        weights: torch.Tensor,
        ishape: Sequence[int],
        axis: int = 0,
        storage: torch.dtype | None = None,
        packed: bool = False,
        places: torch.Tensor | None = None,
        runs: bool = False,
        mirrored: int = 0,
    ) -> None:
        self.ishape = tuple(ishape)
        rank = len(self.ishape)
        self.places, self.mirrored = None, mirrored
        if places is not None:
            if not packed or weights.dim() != 2 or places.dtype != torch.int32:
                raise ValueError(
                    "places are an int32 table for a packed matrix of (entries, kept)"
                )
            last = (
                places[..., 0].long() + places[..., 1].bitwise_right_shift(16) - 1
                if runs
                else places
            )
            if int(last.max()) >= weights.shape[1]:
                raise ValueError("a place lies past the entries that are kept")
            if _weight_derivative(weights) and not weights.shape[1]:
                raise ValueError("a trainable packed matrix needs a stored column")
            self.places = places.contiguous()
        self.runs = bool(runs)
        self.axis = axis % rank
        weights = weights.resolve_conj().resolve_neg()  # as kernels read them
        self.packed = bool(packed)
        n = self.ishape[self.axis]
        if self.packed:
            if weights.dim() < 1 or weights.shape[0] != n * (n + 1) // 2:
                raise ValueError(
                    f"the upper triangle of a {n} x {n} matrix has {n * (n + 1) // 2} "
                    f"entries, not {tuple(weights.shape[:1])}"
                )
        elif weights.dim() < 2 or weights.shape[1] != n:
            raise ValueError(
                f"a matrix of shape {tuple(weights.shape[:2])} does not apply along axis {axis} "  # noqa: E501
                f"of an input of shape {self.ishape}"
            )
        trail = tuple(weights.shape[1 if self.packed else 2 :])
        if self.places is not None:
            trail = tuple(self.places.shape)
            if runs:
                if trail[-1] != 2 or self.ishape[-1] >= 1 << 15:
                    raise ValueError("runs are two numbers for a line of up to 32767")
                trail = (*trail[:-1], self.ishape[-1])
        if (
            trail
            and trail != self.ishape[rank - len(trail) :]
            or len(trail) > rank - self.axis - 1
        ):
            raise ValueError(
                f"the trailing dimensions {trail} of the weights do not match the input {self.ishape}"  # noqa: E501
            )
        if storage is not None or weights.dtype not in _ELEM:
            if storage not in (None, torch.bfloat16) or (
                storage is not None and weights.dtype.is_complex
            ):
                raise ValueError(
                    "a mixing matrix is stored as given, or real as torch.bfloat16"
                )
            weights = weights.to(
                storage
                or (torch.complex64 if weights.dtype.is_complex else torch.float32)
            )
        if self.packed and weights.is_complex() and _weight_derivative(weights):
            i = torch.arange(n, device=weights.device)
            diagonal = weights[i + i * (i + 1) // 2]
            primal, tangent = torch.autograd.forward_ad.unpack_dual(diagonal)
            if any(bool(t.imag.any()) for t in (primal, tangent) if t is not None):
                raise ValueError("a trainable Hermitian matrix needs a real diagonal")
        self._keep_weights(_once(weights, 1 if self.packed else 2), weights.shape)
        self._keep_live(weights)
        self.oshape = (
            *self.ishape[: self.axis],
            n if self.packed else weights.shape[0],
            *self.ishape[self.axis + 1 :],
        )

    @property
    def H(self) -> LinearOperator:
        return self if self.packed else super().H

    def _own_adjoint(self) -> bool:
        return self.packed

    def _apply_live(self, x: torch.Tensor, adjoint: bool) -> torch.Tensor:
        return self._weighted(x, adjoint, self._live)

    def _weighted(self, x, adjoint, w):
        if self.places is not None:
            # Gather only on the derivative path. Repeated locations share
            # gradients, and absent locations have no edge to column zero.
            at = self.places.to(device=w.device, dtype=torch.long)
            if self.runs:
                start = at[..., 1:] & 0xFFFF
                length = at[..., 1:] >> 16
                n = self.ishape[-1]
                offset = (torch.arange(n, device=w.device) - start) % n
                at = torch.where(offset < length, at[..., :1] + offset, -1)
            w = torch.where(at >= 0, w[:, at.clamp_min(0)], 0)
        if self.packed:
            # One learned value per symmetric pair. Indexing sums the two
            # partials in backward and counts each diagonal exactly once.
            i = torch.arange(self.ishape[self.axis], device=w.device)
            j = torch.maximum(i[:, None], i)
            w = w[torch.minimum(i[:, None], i) + j * (j + 1) // 2]
            if w.is_complex():
                shape = (len(i), len(i)) + (1,) * (w.ndim - 2)
                sign = (i - i[:, None]).sign().reshape(shape)
                w = torch.complex(w.real, w.imag * sign)
        w = w.to(torch.complex64)
        if adjoint:
            w = w.transpose(0, 1).conj()
        x = x.movedim(self.axis, 0)
        trail = "abcdefg"[: w.dim() - 2]
        y = torch.einsum(f"kj{trail},j...{trail}->k...{trail}", w, x)
        return y.movedim(0, self.axis)

    def _emit(self, e: Emitter) -> str:
        w = as_given(self)
        wtype = _tensor_type(w.dim(), w.dtype)
        attrs = f"axis = {self.axis}" + (", packed = true" if self.packed else "")
        attrs += ", runs = true" if self.runs else ""
        attrs += f", mirrored = {self.mirrored}" if self.mirrored else ""
        at = types = ""
        if self.places is not None:
            ptype = _tensor_type(self.places.dim(), torch.int32)
            at, types = f" at {e.weight(self.places, ptype)}", f", {ptype}"
        return e.emit(
            f"mri.mix {e.weight(self.weights, wtype)}{at} {{{attrs}}} : {wtype}{types} as {self.type}"  # noqa: E501
        )


class Matrices(_Weighted):
    """A matrix along ``axis`` for every place of the ``over`` axes before it and of
    trailing ones: ``y[.., h.., k, i..] = sum_j w[h.., k, j, i..] x[.., h.., j, i..]``.

    ``Mix`` with weights that vary over axes in front of the matrix's own as well.  A
    class of its own, because the rules that know a ``Mix`` read its weights from the
    matrix on."""

    def __init__(
        self, weights: torch.Tensor, ishape: Sequence[int], axis: int, over: int
    ) -> None:
        self.ishape, self.axis, self.over = tuple(ishape), axis, over
        weights = weights.resolve_conj().resolve_neg().to(torch.complex64)
        lead, trail = weights.shape[:over], tuple(weights.shape[over + 2 :])
        rank = len(self.ishape)
        if (
            not 0 < over <= axis < rank
            or tuple(lead) != self.ishape[axis - over : axis]
            or weights.shape[over + 1] != self.ishape[axis]
            or len(trail) > rank - axis - 1
            or trail != self.ishape[rank - len(trail) :]
        ):
            raise ValueError(
                f"matrices of {tuple(weights.shape)} do not apply along axis {axis} of "
                f"{self.ishape} and over the {over} before it"
            )
        self._keep_weights(weights.contiguous(), weights.shape)
        self._keep_live(weights)
        self.oshape = (
            *self.ishape[:axis],
            weights.shape[over],
            *self.ishape[axis + 1 :],
        )

    def _apply_live(self, x, adjoint):
        return self._weighted(x, adjoint, self._live)

    def _weighted(self, x, adjoint, w):
        if adjoint:
            w = w.transpose(self.over, self.over + 1).conj()
        # The matrix shares axes immediately before the contraction and
        # at the very end. All remaining image axes broadcast independently.
        axes = list(range(x.ndim))
        out = x.ndim
        a = self.axis
        before = axes[a - self.over : a]
        after = axes[x.ndim - (w.ndim - self.over - 2) :]
        return torch.einsum(
            w, [*before, out, a, *after], x, axes, [*axes[:a], out, *axes[a + 1 :]]
        )

    def _emit(self, e: Emitter) -> str:
        wtype = _tensor_type(self.weights.dim(), self.weights.dtype)
        return e.emit(
            f"mri.mix {e.weight(self.weights, wtype)} {{axis = {self.axis}, "
            f"over = {self.over}}} : {wtype} as {self.type}"
        )


class Blend(LinearOperator):
    """A matrix along ``axis`` for every place, made where it is applied: a sum of a few
    ``matrices`` ``(count, out, in)`` that all places share, with weights of the place.

    ``weights`` ``(count, *trailing)`` are given, or follow from ``field``, one real
    number a place ``(*trailing)``: the matrices are then those at ``first``, ``first +
    step``, ..., and a cubic between the four nearest is taken.  So the phase of a field
    beside a basis takes one real image instead of a matrix of images.  Beyond the ends
    the matrix stays that of the end.

    It has no kernel of its own: the passes of ``_composed.py`` take it.
    """

    _native = _into = True
    _label = "a matrix a place, made as it is applied"

    def __init__(
        self,
        matrices: torch.Tensor,
        ishape: Sequence[int],
        axis: int = 0,
        field: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        first: float = 0.0,
        step: float = 1.0,
    ) -> None:
        self.ishape = tuple(ishape)
        self.axis = axis % len(self.ishape)
        behind = self.ishape[self.axis + 1 :]
        if (field is None) == (weights is None):
            raise ValueError("a field or weights say which matrix a place has")
        count = len(matrices)
        if matrices.dim() != 3 or matrices.shape[2] != self.ishape[self.axis]:
            raise ValueError(
                f"matrices of {tuple(matrices.shape)} do not apply along axis "
                f"{self.axis} of {self.ishape}"
            )
        given = weights if field is None else field
        given = given.resolve_conj().resolve_neg()
        if field is None and len(given) != count:
            raise ValueError(f"{len(given)} weights for {count} matrices")
        if field is not None and (count < 4 or given.is_complex()):
            raise ValueError("a real field, and at least four matrices along it")
        kind = torch.complex64 if given.is_complex() else torch.float32
        given = given.to(kind)
        lead = 1 if field is None else 0
        trail = given.dim() - lead
        if trail > len(behind) or given.shape[lead:] != behind[len(behind) - trail :]:
            raise ValueError(
                f"weights of {tuple(given.shape)} do not match the input {self.ishape}"
            )
        self.field = given if field is not None else None
        self.weights = given if field is None else None
        # A column after the other: the processor makes a matrix as it lies there.
        matrices = matrices.to(torch.complex64).resolve_conj().resolve_neg()
        self.matrices = matrices.mT.contiguous().to(given.device)
        self.first, self.step, self.adjoint = float(first), float(step), False
        self.oshape = (*self.ishape[: self.axis], matrices.shape[1], *behind)

    def _reversed(self) -> LinearOperator:
        return self._turned()

    def _apply_native(self, x: torch.Tensor, out=None) -> torch.Tensor:
        from . import _composed

        key = "blended", x.device
        if key not in self._kept:
            self._kept[key] = _composed.composed(self, x.device)
        passes = self._kept[key]
        if isinstance(passes, str):
            raise _composed.missing(self, passes)
        return passes._apply_native(x, out)

    def _name(self) -> str:
        return f"Blend{'.H' if self.adjoint else ''}"


class RealPart(LinearOperator):
    """Drops the imaginary part of the first ``count`` entries of the leading
    axis and passes the others through.

    With it the derivative of a signal model by real tissue parameters and a
    complex amplitude is a product of operators on complex data.  It is linear
    over the real numbers only, and its own adjoint for the real inner
    product ``Re <a, b>``, which is the one solvers and gradients use.

    ``scale``, complex over the trailing axes, then multiplies those entries:
    where the signal is an amplitude times a real function of the tissue, its
    derivative is ``Mix(real matrix) @ RealPart(shape, count, amplitude)``,
    in a third or less of the memory of the complex matrix.
    """

    def __init__(
        self, shape: Sequence[int], count: int, scale: torch.Tensor | None = None
    ) -> None:
        self.ishape = self.oshape = tuple(shape)
        if not 0 <= count <= self.ishape[0]:
            raise ValueError(f"{count} is not a number of entries of {self.ishape}")
        self.count = int(count)
        self.scale = None
        if scale is not None:
            trail = tuple(scale.shape)
            if not trail or trail != self.ishape[1:][-len(trail) :]:
                raise ValueError(f"a scale over {trail} for entries of {self.ishape}")
            self.scale = scale.resolve_conj().to(torch.complex64).contiguous()
            if recorded(self.scale):
                self._live, self.scale = self.scale, constant(self.scale)

    def _apply_live(self, x: torch.Tensor, adjoint: bool) -> torch.Tensor:
        first, rest = x[: self.count], x[self.count :]
        if adjoint:
            first = (self._live.conj() * first).real
        else:
            first = self._live * first.real
        return torch.cat([first.to(torch.complex64), rest])

    @property
    def H(self) -> LinearOperator:
        return self if self.scale is None else super().H

    def _own_adjoint(self) -> bool:
        return self.scale is None

    def _emit(self, e: Emitter) -> str:
        scale = ""
        if self.scale is not None:
            stype = _tensor_type(self.scale.dim(), self.scale.dtype)
            scale = f" scale {e.weight(self.scale, stype)} : {stype}"
        return e.emit(f"mri.real_part {e.size(self.count)}{scale} as {self.type}")


class RealPairs(LinearOperator):
    """A real image, kept as half as many complex numbers: from ``(..., n / 2)``, whose
    parts are two neighbours along the last axis, to the complex ``(..., n)``, times
    ``scale``, a phase over the trailing axes.  The adjoint is that for ``Re <a, b>``,
    as in ``RealPart``, whose image it is in half the memory (``mri.pairs``)."""

    def __init__(self, shape: Sequence[int], scale: torch.Tensor | None = None) -> None:
        *lead, n = shape
        if n % 2:
            raise ValueError(f"no pairs along an axis of {n}")
        self.ishape, self.oshape, self.scale = (*lead, n // 2), (*lead, n), scale

    def _emit(self, e: Emitter) -> str:
        scale = ""
        if self.scale is not None:
            stype = _tensor_type(self.scale.dim(), self.scale.dtype)
            scale = f" scale {e.weight(self.scale, stype)} : {stype}"
        return e.emit(f"mri.pairs{scale} as {self.type}")


class Joint(LinearOperator):
    """The derivative of ``maps[c] * images[t]`` by the parameters behind the
    images and by the coil maps, which are unknown too (BART's ``moba`` and
    ``nlinv``): from ``(parameters + coils, *grid)``, the parameters first,
    to ``(coils, images, *grid)``::

        y[c, t] = maps[c] * sum_p jac[t, p] * x[p] + images[t] * x[P + c]

    ``jac`` is ``(images, parameters, *grid)``, kept in complex64
    unless real or supplied as bfloat16 (``MRLANG_HALVES=0``: the latter only).
    ``images`` ``(images, *grid)`` and ``maps``
    ``(coils, *grid)`` are complex.  In front of an encoding for
    every image and its adjoint it is part of the generated kernel, which
    then holds the volumes of one image and one coil.
    """

    _learns = "jac", "images", "maps"

    def __init__(
        self, jac: torch.Tensor, images: torch.Tensor, maps: torch.Tensor
    ) -> None:
        grid = tuple(images.shape[1:])
        if (
            not grid
            or jac.shape[:1] != images.shape[:1]
            or tuple(jac.shape[2:]) != grid
            or tuple(maps.shape[1:]) != grid
        ):
            raise ValueError(
                f"a derivative {tuple(jac.shape)}, images {tuple(images.shape)} and "
                f"coil maps {tuple(maps.shape)} do not belong together"
            )
        compact = jac.dtype == torch.bfloat16 or (not jac.is_complex() and halves())
        kept = torch.bfloat16 if compact else torch.complex64
        self.jac = jac.resolve_conj().resolve_neg().to(kept).contiguous()
        self.images, self.maps = (
            t.resolve_conj().resolve_neg().to(torch.complex64).contiguous()
            for t in (images, maps)
        )
        if any(map(recorded, (jac, images, maps))):
            self._live = jac, images, maps
            self.jac, self.images, self.maps = map(
                constant, (self.jac, self.images, self.maps)
            )
        self.ishape = (jac.shape[1] + maps.shape[0], *grid)
        self.oshape = (maps.shape[0], images.shape[0], *grid)

    def _apply_live(self, x: torch.Tensor, adjoint: bool) -> torch.Tensor:
        jac, images, maps = (t.to(torch.complex64) for t in self._live)
        if adjoint:
            back = (maps.conj()[:, None] * x).sum(0)
            coils = (images.conj() * x).sum(1)
            return torch.cat([(jac.conj() * back[:, None]).sum(0), coils])
        parameters = jac.shape[1]
        series = (jac * x[:parameters]).sum(1)
        return maps[:, None] * series + images * x[parameters:, None]

    def _emit(self, e: Emitter) -> str:
        given = (self.jac, self.images, self.maps)
        types = [_tensor_type(w.dim(), w.dtype) for w in given]
        names = [e.weight(w, t) for w, t in zip(given, types, strict=True)]
        return e.emit(
            f"mri.joint {', '.join(names)} : {', '.join(types)} as {self.type}"
        )


def pack_upper(matrix: torch.Tensor) -> torch.Tensor:
    """The upper triangle of a Hermitian ``(n, n, ...)`` matrix in the order
    :class:`Mix` reads with ``packed=True`` (BART's ``hermite_to_uppertriag``,
    src/num/triagmat.c)."""
    n = matrix.shape[0]
    i, j = torch.triu_indices(n, n, device=matrix.device)
    order = torch.argsort(i + j * (j + 1) // 2)
    return matrix[i[order], j[order]].contiguous()


def keep_places(
    packed: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A packed matrix ``(entries, *trailing)`` down to the places where
    ``mask`` holds, and the table :class:`Mix` reads it through: its
    ``weights`` and ``places``.  BART's ``md_compress`` with the index of
    ``md_compress_mask_to_index`` (src/num/multind.c), as bartorch's
    ``compress_psf`` uses them."""
    mask = mask.to(torch.bool)
    flat = mask.reshape(-1)
    places = torch.cumsum(flat, 0, dtype=torch.int32) - 1
    places[~flat] = -1
    kept = packed.reshape(packed.shape[0], -1)[:, flat].contiguous()
    return kept, places.reshape(mask.shape).contiguous()


def run_places(first: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
    """The table of a :class:`Mix` with ``runs`` whose lines keep ``length`` entries
    from entry ``first`` on, one line's after the other's."""
    before = torch.cumsum(length.reshape(-1).long(), 0).reshape(length.shape) - length
    if int(before[(-1,) * before.dim()]) >= 1 << 31:
        raise ValueError("a table of runs reaches 2^31 entries")
    both = first.int() | length.int().bitwise_left_shift(16)
    return torch.stack((before.int(), both), -1).contiguous()


def keep_runs(packed: torch.Tensor, places: torch.Tensor) -> torch.Tensor:
    """The entries ``(..., *trailing)`` that a table of runs keeps, ``(..., kept)``."""
    n, d = packed.shape[-1], places.dim() - 1
    e = torch.arange(n, device=packed.device)
    both = places[..., 1]
    start, length = both.bitwise_and(0xFFFF), both.bitwise_right_shift(16)
    lines = packed.reshape(*packed.shape[: packed.dim() - d - 1], -1, n)
    kept, size = [], 1 << 16  # lines at a time: an index is four times the entries
    for i in range(0, start.numel(), size):
        s = start.reshape(-1)[i : i + size, None]
        on = e < length.reshape(-1)[i : i + size, None]
        kept.append(
            lines[..., i : i + size, :].gather(
                -1, ((s + e) % n).expand(*lines.shape[:-2], -1, -1)
            )[..., on]
        )
    return torch.cat(kept, -1)


class Dwt(LinearOperator):
    """One periodic wavelet step along ``axis`` on the block ``[0, extents)``:
    low-pass half, then high-pass half; entries outside the block pass
    through.  ``filters`` is the real ``2 x L`` analysis bank."""

    def __init__(
        self,
        shape: Sequence[int],
        axis: int,
        extents: Sequence[int],
        filters: torch.Tensor,
        shared: dict | None = None,
    ) -> None:
        # ``shared`` holds the filters per device for all the steps of one
        # transform: one kernel input, whatever the number of steps.
        self._on = shared if shared is not None else {}
        self.ishape = self.oshape = tuple(shape)
        self.axis = axis % len(self.ishape)
        self.extents = tuple(int(n) for n in extents)
        if self.extents[self.axis] % 2:
            raise ValueError(
                f"a wavelet step needs an even extent, not {self.extents[self.axis]}"
            )
        self.filters = filters.to(torch.float32).contiguous()

    def _unitary(self):
        this = (Dwt, id(self.__dict__))
        return (*this, False), (*this, True), True, True

    def _name(self) -> str:
        return "Wavelet"  # what these steps are made for

    def _emit(self, e: Emitter) -> str:
        wtype = "tensor<2x?xf32>"
        names = ", ".join(e.size(n) for n in self.extents)
        if e.device not in self._on:
            self._on[e.device] = self.filters.to(e.device)
        f = e.weight(self._on[e.device], wtype)
        return e.emit(
            f"mri.dwt {f}, {names} {{axis = {self.axis}}} : {wtype} as {self.type}"
        )


class _Adjoint(LinearOperator):
    def __init__(self, op: LinearOperator) -> None:
        self.op = op
        self.ishape, self.oshape = op.oshape, op.ishape

    def _unitary(self):
        known = self.op._unitary()
        return known and (known[1], known[0], known[3], known[2])

    def _reversed(self) -> LinearOperator:
        return bare(self.op)

    def _factors(self) -> list[LinearOperator]:
        factors = self.op._factors()
        if len(factors) == 1 and factors[0] is self.op:
            return [self]
        return [f.H for f in reversed(factors)]

    def _even(self) -> bool:
        return self.op._even()

    def _name(self) -> str:
        name = self.op._name()
        return f"({name}).H" if " " in name else f"{name}.H"

    def _emit(self, e: Emitter) -> str:
        return e.emit(f"mri.adjoint {self.op._emit(e)} : {self.op.type}")


class _Compose(LinearOperator):
    def __init__(self, factors: list[LinearOperator], simple: bool = False) -> None:
        """``simple``: the factors are what the rules leave already."""
        flat: list[LinearOperator] = []
        for f in factors:
            flat.extend(f._factors())
        for left, right in zip(flat, flat[1:], strict=False):
            if right.oshape != left.ishape:
                raise ValueError(
                    f"cannot compose {left!r} with {right!r}: {right.oshape} is not {left.ishape}"  # noqa: E501
                )
        flat = _over_grid(flat)
        if not simple:
            flat = _simplified(flat)
        self.factors = flat
        self.ishape, self.oshape = flat[-1].ishape, flat[0].oshape

    def _factors(self) -> list[LinearOperator]:
        return [g for f in self.factors for g in f._factors()]

    _made_of_others = True

    def _own_adjoint(self) -> bool:
        """``B^H K B``, however it was put together: its factors from the left are the
        adjoints of those from the right.  Made anew it would have no kernel where the
        product runs in one that asks for the very same maps on both sides."""
        if super()._own_adjoint():
            return True
        f = self._factors()
        half = len(f) // 2
        middle = len(f) % 2 == 0 or f[half]._own_adjoint()
        return middle and all(map(_undone, f[:half], f[: -half - 1 : -1]))

    def _reversed(self) -> LinearOperator:
        return remember_adjoint(_Compose([f.H for f in reversed(self.factors)]), self)

    def _normal(self) -> LinearOperator:
        """``A^H A``.  For ``A = mask @ basis @ rest`` (a temporal basis under
        a sampling pattern) the frames never appear: mask and basis collapse
        into one matrix per k-space sample, ``W = B^H |mask|^2 B``, computed
        once, and ``A^H A = rest^H W rest`` works on coefficients only."""
        from ._rewrite import rewritten

        # ``self.H`` is ``self`` for a normal operator, factor by factor.
        found = rewritten([*self.H._factors(), *self._factors()], normal=True)
        out = _simplest(found, simple=True)
        return remember(out, "product", [bare(self.H), bare(self)])

    def _even(self) -> bool:
        return all(f._even() for f in self.factors)

    def _name(self) -> str:
        from ._algebra import _Scale

        names: list[str] = []
        for f in self.factors:
            name = f._name()
            if " + " in name or " - " in name:
                name = f"({name})"
            if name.startswith("Wavelet") and names and names[-1] == name:
                continue  # the steps of one transform
            names.append(name)
        if len(names) > 1 and isinstance(self.factors[0], _Scale):
            names[:2] = [f"{names[0]} {names[1]}"]
        return " @ ".join(names)

    def _emit(self, e: Emitter) -> str:
        names = [f._emit(e) for f in self.factors]
        return e.emit(
            f"mri.compose {', '.join(names)} : {', '.join(f.type for f in self.factors)}"  # noqa: E501
        )


#: Whether ``F^H D F`` leaves out the axes ``D`` is constant along.  Off:
#: measured on 4 CPU cores the transform along inner axes is no faster than
#: the full one and can be far slower (8 coils, 96^3, pattern constant along
#: the readout: 84 ms against 32 ms; 256^2: 1.0 against 1.0), because
#: runtime/cpu/fft.cpp walks strided lines there.  To be switched on per
#: device once that path, and the one on a card, measure faster.
SKIP_CONSTANT_AXES = False


@_origin.noted
def _product(factors: list[LinearOperator]) -> LinearOperator:
    return remember(_simplest(factors), "product", list(factors))


def _simplest(factors: list[LinearOperator], simple: bool = False) -> LinearOperator:
    """The product as an operator, which is the factor itself when only one
    is left."""
    out = _Compose(factors, simple)
    return out.factors[0] if len(out.factors) == 1 else out


def _real_parts(left: LinearOperator, right: LinearOperator) -> bool:
    """Whether they are a ``RealPart`` and its adjoint."""
    if not isinstance(right, RealPart):
        return False
    if right.scale is None and isinstance(left, RealPart):
        return left.scale is None and left.count == right.count
    return adjoint_pair(left, right)


def real_images(normal) -> LinearOperator | None:
    """What drops the imaginary part that ``normal``, and every sum of such, does
    not see of an image (``RealPart``); None where it sees all of one.

    A system of ``normal`` and finite differences alone says nothing of an
    imaginary constant.  Its solutions have none, as ``A.H(y)`` has none, but the
    gradient of a loss by them may: the solve for that gradient never ends unless
    it is dropped first, which changes no derivative of a solution."""
    if not isinstance(normal, LinearOperator):
        return None
    factors, moves = normal._factors(), []
    last = factors[-1]
    if len(factors) == 1 and last.__dict__.get("terms") and last.ishape == last.oshape:
        found = [real_images(term) for term in last.terms]
        parts = {
            f and tuple(g.__dict__.get("count") for g in f._factors()) for f in found
        }
        return found[0] if len(parts) == 1 else None
    for f in reversed(factors):
        if isinstance(f, RealPart) and f.count:
            part = RealPart(f.ishape, f.count)
            return _product([*(m.H for m in moves), part, *reversed(moves)])
        if not getattr(f, "_view", False):
            return None
        moves.append(f)
    return None


def _through(left: LinearOperator, right: LinearOperator) -> bool:
    """Whether they are a matrix for every voxel and its adjoint."""
    return (
        isinstance(right, Mix)
        and not right.packed
        and right.axis == 0
        and as_given(right).ndim == len(right.ishape) + 1
        and adjoint_pair(left, right)
    )


def _from_sets(left: LinearOperator, right: LinearOperator) -> bool:
    """Whether they are several sets of maps, the same for all coefficients of a basis,
    and their adjoint."""
    return (
        isinstance(right, Mix)
        and not right.packed
        and right.axis == 0
        and as_given(right).ndim == len(right.ishape) > 2
        and adjoint_pair(left, right)
    )


def _fans_out(op: LinearOperator) -> bool:
    return isinstance(op, Multiply) and len(op.ishape) < len(op.oshape)


def _coil_energy(op: Multiply) -> Diagonal:
    """``C^H C`` of coil maps: multiplication by the sum of their squared
    magnitudes, computed once.  No coil image is formed."""
    if "_energy" not in op.__dict__:
        lead = len(op.oshape) - len(op.ishape)
        energy: torch.Tensor | None = None
        for coil in op.weights.flatten(0, lead - 1):  # one at a time: no copy of all
            if op.pairs:
                part = coil.to(torch.float32).square().sum(-1)
            elif coil.is_complex():
                part = coil.real.square() + coil.imag.square()
            else:
                part = coil.to(torch.float32).square()
            energy = part if energy is None else energy.add_(part)
        op._energy = Diagonal(energy, op.ishape)
    return op._energy


def _over_grid(flat: list[LinearOperator]) -> list[LinearOperator]:
    """Weights next to a transform with every axis it goes over.  ``Multiply``
    drops leading axes of size one, and a mask of a volume read out along its
    first axis, (1, ny, nz), then is one of a plane, which no kernel of a volume
    takes: 160^3, 8 coils, normal operator on 4 cores 279 ms and 281 MiB in four
    pieces, 126 and 58 as one.  It is written out for a kernel only."""
    plain = (f.op if isinstance(f, _Adjoint) else f for f in flat)
    ffts = [f for f in plain if isinstance(f, FFT)]
    reach = max((len(f.ishape) - min(f.axes) for f in ffts), default=0)
    if not reach:
        return flat
    mixes = [f.op if isinstance(f, _Adjoint) else f for f in flat]
    out = []
    for i, f in enumerate(flat):
        # One mask for all frames that a basis is written out to.  (Sets of maps
        # and wave encoding, a matrix a sample, have kernels with one mask.)
        near = (m for m in mixes[max(i - 1, 0) : i + 2] if type(m) is Mix)
        beside = [m for m in near if as_given(m).dim() == 2]
        far = max((len(m.ishape) - m.axis for m in beside), default=0)
        # A convolution has a function of its own axes, whatever is around it.
        F, fill = (*flat[i + 1 : i + 3], None, None)[:2]
        if type(F) is FFT and type(fill) is Pad and fill.corner:
            far = max(far, len(F.ishape) - min(F.axes))
            out.append(_wide(f, far))
            continue
        # Samples in a list have fewer axes than the volume they came from.
        out.append(_wide(f, min(max(reach, far), len(f.oshape))))
    return out


def _wide(f: LinearOperator, rank: int) -> LinearOperator:
    """``f`` with weights over the last ``rank`` axes, if it is a ``Diagonal``."""
    if isinstance(f, _Adjoint):
        wide = _wide(f.op, rank)
        return f if wide is f.op else wide.H
    if type(f) not in (Diagonal, Sampling):
        return f
    given = as_given(f)
    pair = (2,) if f.pairs else ()
    missing = rank - (given.dim() - len(pair))
    if missing <= 0:
        return f
    known = f.__dict__.setdefault("_wide", {})
    if rank not in known:
        new = object.__new__(type(f))
        new.__dict__.update({k: v for k, v in f.__dict__.items() if k not in _DERIVED})
        new.__dict__.pop("weights", None)
        compact = _once(given).contiguous()
        new._spread = Spread(
            compact.reshape(*(1,) * missing, *compact.shape),
            (*f.oshape[len(f.oshape) - rank :], *pair),
        )
        known[rank] = new
    return known[rank]


def _simplified(flat: list[LinearOperator]) -> list[LinearOperator]:
    """The same product without what cancels: identities, a unitary transform
    against its adjoint, coil maps against theirs, and numbers, which are
    gathered into one factor in front.  (A complex number stays where it is
    unless it meets its conjugate: a Jacobian for real parameters does not
    commute with it.)

    The compiler's rules: ``NormalRules.cpp``."""
    from ._algebra import Identity, _Scale
    from ._rewrite import rewritten

    left = [f for f in flat if not isinstance(f, Identity)]
    if not left:
        return [Identity(flat[-1].ishape)]
    if len(left) == 1 and not isinstance(left[0], _Scale):
        return left
    return rewritten(left)


def _gram(mask: Multiply, basis: Mix, once: bool = False) -> Mix:
    """``B^H |m|^2 B`` as a per-sample matrix, for a mask over (frames,
    samples) and a basis along the frame axis, which may have a matrix of its own along
    the last axes of the samples.  With ``once`` ``B^H m B``, ``m`` real.
    """
    m, B = as_given(mask), basis.weights

    def wrap(w):
        return Mix(w, basis.ishape, axis=basis.axis, packed=True)

    def build():
        return _gram_weights(m, B, basis, once)

    if type(mask) not in (Multiply, Diagonal, Sampling) or type(basis) is not Mix:
        return wrap(build())
    if refilled(mask) or refilled(basis) or live(mask) or live(basis):
        return wrap(build())
    key = ("gram", basis.ishape, basis.axis, once)
    return _origin.materialize(key, (m, B), build, wrap, B.shape[0])


def _gram_weights(m, B, basis, once):
    # Form the energy in at least FP32 before squaring. A real mask must
    # never discard the phase of a complex basis (or vice versa).
    width = torch.promote_types(torch.float32, m.real.dtype)
    width = torch.promote_types(width, B.real.dtype)
    m = m.to(torch.promote_types(m.dtype, width))
    B = B.to(torch.promote_types(B.dtype, width))
    axis = basis.axis
    whole = basis.oshape[axis + 1 :]
    # (frames, *samples), once along an axis the mask is alike.
    m = _once(m.expand(basis.oshape[axis:]), 1)
    energy = (m if once else m.abs() ** 2).to(B.dtype)
    # Hermitian at every sample, so the upper triangle is the whole of it,
    # an entry at a time: bartorch's ``upper_triag`` (src/csrc/substitute/
    # nufft_finufft.c) and ``grid_compress`` (src/csrc/ops/grid.c).
    count = B.shape[1]
    trail = B.shape[2:]
    lift = (-1, *(1,) * (energy.dim() - 1 - len(trail)), *trail)
    W = torch.empty(
        (
            count * (count + 1) // 2,
            *torch.broadcast_shapes(energy.shape[1:], lift[1:]),
        ),
        dtype=B.dtype,
        device=m.device,
    )
    for hi in range(count):
        for lo in range(hi + 1):
            pair = (B[:, lo].conj() * B[:, hi]).reshape(lift)
            W[lo + hi * (hi + 1) // 2] = (pair * energy).sum(0)
    W = W.expand(W.shape[0], *whole)
    return W


def form(
    op: LinearOperator,
    even: bool | None = None,
    device: torch.device | str = "cpu",
    name: str = "mrlang_kernel",
    dtype: torch.dtype = torch.complex64,
    *,
    defer_phases: bool = False,
) -> tuple[str, list]:
    token = _COMPUTE.set(dtype)
    try:
        return _form(op, even, device, name, defer_phases)
    finally:
        _COMPUTE.reset(token)


def _form(
    op: LinearOperator,
    even: bool | None,
    device: torch.device | str,
    name: str,
    defer_phases: bool = False,
) -> tuple[str, list]:
    """The MLIR function applying ``op`` for any sizes, and the arguments its
    kernel takes between input and output: weights, then sizes (integers).
    Two operators of the same form share one kernel.

    ``even`` (default: whether the operator's centered FFT sizes are all
    even) selects how centered FFTs are emitted; see ``Emitter``."""
    e = Emitter(op._even() if even is None else even, device, defer_phases)
    # Canonical spelling: one flat product of elementary operators and
    # adjoints of elementary operators, however the user grouped them, so
    # that (A @ B).H, B.H @ A.H and a slice of a longer product are one form
    # and share one kernel.
    factors = op._factors()
    if len(factors) == 1:
        top = factors[0]._emit(e)
    else:
        names = [f._emit(e) for f in factors]
        top = e.emit(
            f"mri.compose {', '.join(names)} : {', '.join(f.type for f in factors)}"
        )
    tin, tout = _tensor_type(len(op.ishape)), _tensor_type(len(op.oshape))
    mem = lambda t: t.replace("tensor", "memref", 1)  # noqa: E731
    wtypes = [(f"%w{i}", t) for i, t in enumerate(e.wtypes)]
    args = [f"%x_m: {mem(tin)}"] + [f"{n}_m: {mem(t)}" for n, t in wtypes]
    args += [f"%s{i}: index" for i in range(len(e.sizes))] + [f"%out_m: {mem(tout)}"]
    lines = [f"func.func @{name}({', '.join(args)}) {{"]
    lines.append(f"  %x = bufferization.to_tensor %x_m restrict : {mem(tin)}")
    lines += [
        f"  {n} = bufferization.to_tensor {n}_m restrict : {mem(t)}" for n, t in wtypes
    ]
    lines += e.lines
    lines.append(f"  %y = mri.apply {top}, %x : {op.type}, {tin}")
    lines.append(
        f"  bufferization.materialize_in_destination %y in restrict writable %out_m : ({tout}, {mem(tout)}) -> ()"  # noqa: E501
    )
    lines += ["  return", "}", ""]
    return "\n".join(lines), e.weights + e.sizes
