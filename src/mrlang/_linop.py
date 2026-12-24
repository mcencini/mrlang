"""Linear operators as descriptions, and their emission to the mri dialect."""

from __future__ import annotations

import contextlib
import contextvars
import weakref
from collections.abc import Hashable, Sequence

import torch

from ._autograd import (
    constant,
    live,
    outside_transforms,
    recorded,
    remember,
    remember_adjoint,
)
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
    gathers a few places of it at a time; any other call makes a copy, once."""

    def __init__(self, view: torch.Tensor) -> None:
        self.view = view
        self._copy = None

    def make(self) -> torch.Tensor:
        if self._copy is None:
            self._copy = self.view.contiguous()
        return self._copy


def resolved(w):
    """A kernel argument as it is passed: a :class:`Later` made now."""
    return w.make() if isinstance(w, Later) else w


class Emitter:
    """Collects the MLIR lines of one operator and the weights it refers to."""

    def __init__(self, even: bool = True, device: torch.device | str = "cpu") -> None:
        #: Centered FFTs may assume even sizes (the sign trick); otherwise
        #: they are emitted with phase weights, which any size allows.
        self.even = even
        self.device = torch.device(device)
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
        """The argument for a weight; one tensor used twice is passed once."""
        for i, (known, t) in enumerate(zip(self.weights, self.wtypes, strict=False)):
            if known is w and t == type_:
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
    "_written",
    "_pair",
    "_make_normal",
    "_with_kernels",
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


def adjoint_pair(a: LinearOperator, b: LinearOperator) -> bool:
    """Whether one of these was made as the adjoint of the other."""
    if isinstance(a, _Adjoint):
        return same(a.op, b)
    if isinstance(b, _Adjoint):
        return same(b.op, a)
    pair = a.__dict__.get("_pair")
    return pair is not None and pair is b.__dict__.get("_pair") and not same(a, b)


class LinearOperator:
    """A linear map between complex tensors of fixed shapes.

    ``A(x)`` applies it, ``A.H`` is its adjoint, ``A.N`` is ``A.H @ A`` and
    ``A @ B`` applies ``B`` first.  ``A + B``, ``A - B``, ``-A``, ``c * A``,
    ``A / c`` and ``A ** n`` are operators too.  Applications are differentiable,
    backward and forward, with respect to the input and to the tensors the
    operator was made from (coil maps, weights, a basis, a trajectory) that
    require a gradient; an operator made from those is made again when they
    change, inside the training loop.
    """

    #: What the operator keeps, outside ``__dict__``: its adjoint ("H") and its
    #: normal operator ("N"), its plans, and weakly what it is the adjoint of
    #: ("up").  Nothing in it may refer to the operator: see ``bare``.
    __slots__ = ("_handle", "_keeps", "__dict__", "__weakref__")

    ishape: tuple[int, ...]
    oshape: tuple[int, ...]

    def __new__(cls, *_args, **_keywords):
        self = object.__new__(cls)
        self._handle = Handle(self)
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
        if recorded(weights):
            self._live = weights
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

        text = describe(self, torch.device(device))
        if torch.device(device).type == "cpu" and "FFT" in text:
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
        if "_hermitian" in self.__dict__:
            return self
        # Kept: the compiled kernel hangs on the operator object.
        kept = self._kept
        if "H" in kept:
            return kept["H"]
        up = kept["up"]() if "up" in kept else None
        if up is not None:
            return up
        new = kept["H"] = self._reversed()
        new._kept["up"] = weakref.ref(self)
        new.__dict__["_pair"] = self.__dict__.setdefault("_pair", object())
        return new

    @property
    def N(self) -> LinearOperator:
        if torch.compiler.is_compiling():
            return part(self, "N")
        kept = self._kept
        if "N" not in kept:
            make = self.__dict__.get("_make_normal")
            # Kept, so nothing of a torch.func transform around it may be in it.
            with contextlib.nullcontext() if live(self) else outside_transforms():
                made = make() if make is not None else None
                kept["N"] = self._normal() if made is None else made
            # Its own adjoint, so that a gradient through it and (A^H A)^H (A^H A)
            # run the kernels it has.
            kept["N"].__dict__["_hermitian"] = True
        return kept["N"]

    def _reversed(self) -> LinearOperator:
        """The adjoint, made anew.  It may hold ``bare(self)``, not ``self``."""
        return _Adjoint(bare(self))

    def _unitary(self) -> tuple[Hashable, Hashable, bool, bool] | None:
        """For a rearrangement or a unitary transform, whose adjoint undoes it:
        names for ``A`` and for ``A^H``, the same for every operator that does
        the same, and whether ``A^H A`` and ``A A^H`` are the identity."""
        return None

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
        left = set(_DERIVED) - {"_written"}
        return {k: v for k, v in self.__dict__.items() if k not in left}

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


def _moved(op, device: torch.device, non_blocking: bool = False, copy: bool = False):
    """``op`` with every tensor it is made of on ``device``.  Parts that several
    operators share are moved once, and shared after."""
    done: dict[int, object] = {}
    changed = False

    def move(v):
        nonlocal changed
        if id(v) in done:
            return done[id(v)][1]
        if isinstance(v, torch.Tensor):
            new = v.to(device, non_blocking=non_blocking, copy=copy)
            changed = changed or new is not v
        elif isinstance(v, LinearOperator):
            state = v.__dict__  # copies share it
            if id(state) not in done:  # handles on one operator share its state
                fresh: dict = {}
                done[id(state)] = state, fresh
                fresh.update({k: move(x) for k, x in v.__getstate__().items()})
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


class Spread:
    """Weights that are alike along some axes, as they were given: written out
    in full only for a kernel that reads them so.  A mask over (frames, z, y)
    of 48 frames at 256^3 is 12 MiB, and 3 GiB with a value for every sample;
    the normal operator of a subspace encoding needs it once, to make its
    matrix.  Copies of an operator share it, and so the array."""

    def __init__(self, compact: torch.Tensor, shape: Sequence[int]) -> None:
        self.compact, self.shape = compact, tuple(shape)

    def view(self) -> torch.Tensor:
        """All of them, in the memory of what was given."""
        return self.compact.expand(self.shape)

    def whole(self) -> torch.Tensor:
        """All of them written out, from now on."""
        self.compact = self.compact.expand(self.shape).contiguous()
        return self.compact

    def _moved(self, move) -> Spread:
        return Spread(move(self.compact), self.shape)


def as_given(op) -> torch.Tensor:
    """The weights of ``op`` in full shape, but not written out where they were
    given alike along an axis: for all that is no kernel."""
    if "weights" not in op.__dict__ and "_spread" in op.__dict__:
        return op._spread.view()
    return op.weights


def _once(w: torch.Tensor, first: int = 0) -> torch.Tensor:
    """``w`` with one entry along the axes from ``first`` on it is spread over."""
    for d in range(first, w.dim()):
        if w.stride(d) == 0 and w.shape[d] > 1:
            w = w.narrow(d, 0, 1)
    return w


class _Weighted(LinearOperator):
    """An operator with ``weights``, which may be a ``Spread`` at first."""

    def _keep_weights(self, weights: torch.Tensor, shape: Sequence[int]) -> None:
        if tuple(weights.shape) == tuple(shape) or recorded(weights):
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
    """

    def __init__(
        self,
        weights: torch.Tensor,
        ishape: Sequence[int] | None = None,
        storage: torch.dtype | None = None,
    ) -> None:
        if storage not in (None, torch.bfloat16):
            raise ValueError("weights are stored as given or as torch.bfloat16")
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

    def _apply_live(self, x: torch.Tensor, adjoint: bool) -> torch.Tensor:
        w = self._live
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
        attr = " {pairs}" if self.pairs else ""
        return e.emit(
            f"mri.multiply {e.weight(self._argument(), self._wtype())}{attr} : {self._wtype()} as {self.type}"  # noqa: E501
        )

    def _argument(self):
        """What stands for the weights in a kernel's argument list: the
        tensor, or a :class:`Later` that makes it when a kernel first runs."""
        return self.weights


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
        super().__init__(pattern, shape, storage=storage)


class Coils(Multiply):
    """An image times each coil's sensitivity map: ``(coils, *image_shape)``
    out.  The adjoint is the conjugate-weighted sum over the coils.

    ``sensitivities`` is ``(coils, *spatial)``.  ``image_shape`` may have
    axes before the spatial ones (echoes, frames, coefficients), which all
    see the same maps; the maps may also be given with those axes, of size
    one or full.  ``storage=torch.bfloat16`` halves the maps' memory.
    """

    def __init__(
        self,
        sensitivities: torch.Tensor,
        image_shape: Sequence[int],
        storage: torch.dtype | None = None,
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
        # kernel broadcasts them.
        shape = sensitivities.shape
        if len(shape) in (4, 5) and shape[1] == 1 and 1 not in shape[2:]:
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

    def _phases(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Weights that center a plain FFT for any sizes:
        ``centered = post * plain(pre * x)``, from
        ``exp(-2 pi i (j-s)(k-s)/n) = exp(-2 pi i s^2/n) exp(2 pi i ks/n)
        exp(2 pi i js/n) exp(-2 pi i jk/n)``
        with ``s = n // 2``.  They span the dimensions from the first
        transformed one on and broadcast over the leading ones."""
        cache = self.__dict__.setdefault("_phase_cache", {})
        dtype = _COMPUTE.get()
        device = (device, dtype)
        if device not in cache:
            first = self.axes[0]
            block = self.ishape[first:]
            pre = torch.ones(block, dtype=torch.complex128)
            constant = 0.0
            for axis in self.axes:
                n, s_ = self.ishape[axis], self.ishape[axis] // 2
                j = torch.arange(n, dtype=torch.float64)
                table = torch.polar(
                    torch.ones(n, dtype=torch.float64),
                    2 * torch.pi * ((j * s_) % n) / n,
                )
                shape = [1] * len(block)
                shape[axis - first] = n
                pre = pre * table.reshape(shape)
                constant -= 2 * torch.pi * ((s_ * s_) % n) / n
            post = pre * torch.polar(
                torch.tensor(1.0, dtype=torch.float64),
                torch.tensor(constant, dtype=torch.float64),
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
        pre, post = self._phases(e.device)
        wtype = _tensor_type(pre.dim(), pre.dtype)
        p = e.emit(f"mri.multiply {e.weight(pre, wtype)} : {wtype} as {self.type}")
        f = e.emit(f"mri.fft {{{attrs}}} : {self.type}")
        q = e.emit(f"mri.multiply {e.weight(post, wtype)} : {wtype} as {self.type}")
        return e.emit(
            f"mri.compose {q}, {f}, {p} : {self.type}, {self.type}, {self.type}"
        )


class Pad(LinearOperator):
    """Centred zero-padding from ``ishape`` to ``oshape``; ``.H`` crops.
    What ``Resize`` is made of.

    Index ``n // 2`` of the input goes to index ``N // 2`` of the output, so
    the origin of a centered FFT stays where it is.
    """

    def __init__(
        self, ishape: Sequence[int], oshape: Sequence[int], corner: bool = False
    ) -> None:
        self.ishape, self.oshape = tuple(ishape), tuple(oshape)
        # corner: the input stays at the start of every axis and the zeros
        # follow it (the zero-fill of a convolution on a longer grid).
        self.corner = bool(corner)
        if len(self.ishape) != len(self.oshape) or any(
            o < i for i, o in zip(self.ishape, self.oshape, strict=False)
        ):
            raise ValueError(f"cannot pad {self.ishape} to {self.oshape}")

    def _emit(self, e: Emitter) -> str:
        names = [e.size(n) for n in (*self.ishape, *self.oshape)]
        attrs = " {corner}" if self.corner else ""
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
        if self.scaled:
            # No kernel: the solvers have passes for it (common/differences.h).
            self._native = self._any_precision = True

    @property
    def scaled(self) -> bool:
        return any(s != 1.0 for s in self.scales)

    def _reversed(self) -> LinearOperator:
        if not self.scaled:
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
    """The adjoint of ``Gradient`` with ``scales``."""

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

    ``places``, with a packed matrix, keeps it only where it is not zero:
    an ``int32`` table over the trailing dimensions giving each place its
    column of ``weights``, now ``(n (n + 1) / 2, kept)``, or a negative
    number where the matrix is zero.  :func:`keep_places` makes both.  This is
    bartorch's function kept only where the samples reach (``compress_psf``
    in src/csrc/substitute/nufft_finufft.c).
    """

    def __init__(
        self,
        weights: torch.Tensor,
        ishape: Sequence[int],
        axis: int = 0,
        storage: torch.dtype | None = None,
        packed: bool = False,
        places: torch.Tensor | None = None,
    ) -> None:
        self.ishape = tuple(ishape)
        rank = len(self.ishape)
        self.places = None
        if places is not None:
            if not packed or weights.dim() != 2 or places.dtype != torch.int32:
                raise ValueError(
                    "places are an int32 table for a packed matrix of (entries, kept)"
                )
            if int(places.max()) >= weights.shape[1]:
                raise ValueError("a place lies past the entries that are kept")
            self.places = places.contiguous()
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

    def _apply_live(self, x: torch.Tensor, adjoint: bool) -> torch.Tensor:
        if self.packed:
            raise NotImplementedError("a packed matrix is not differentiated")
        w = self._live.to(torch.complex64)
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
        at = types = ""
        if self.places is not None:
            ptype = _tensor_type(self.places.dim(), torch.int32)
            at, types = f" at {e.weight(self.places, ptype)}", f", {ptype}"
        return e.emit(
            f"mri.mix {e.weight(self.weights, wtype)}{at} {{{attrs}}} : {wtype}{types} as {self.type}"  # noqa: E501
        )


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

    @property
    def H(self) -> LinearOperator:
        return self if self.scale is None else super().H

    def _emit(self, e: Emitter) -> str:
        scale = ""
        if self.scale is not None:
            stype = _tensor_type(self.scale.dim(), self.scale.dtype)
            scale = f" scale {e.weight(self.scale, stype)} : {stype}"
        return e.emit(f"mri.real_part {e.size(self.count)}{scale} as {self.type}")


class Joint(LinearOperator):
    """The derivative of ``maps[c] * images[t]`` by the parameters behind the
    images and by the coil maps, which are unknown too (BART's ``moba`` and
    ``nlinv``): from ``(parameters + coils, *grid)``, the parameters first,
    to ``(coils, images, *grid)``::

        y[c, t] = maps[c] * sum_p jac[t, p] * x[p] + images[t] * x[P + c]

    ``jac`` is ``(images, parameters, *grid)``, kept in half precision
    (bfloat16) where it is real; ``images`` ``(images, *grid)`` and ``maps``
    ``(coils, *grid)`` are complex.  In front of an encoding for
    every image and its adjoint it is part of the generated kernel, which
    then holds the volumes of one image and one coil.
    """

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
        kept = torch.complex64 if jac.is_complex() else torch.bfloat16
        self.jac = jac.resolve_conj().resolve_neg().to(kept).contiguous()
        self.images, self.maps = (
            t.resolve_conj().resolve_neg().to(torch.complex64).contiguous()
            for t in (images, maps)
        )
        self.ishape = (jac.shape[1] + maps.shape[0], *grid)
        self.oshape = (maps.shape[0], images.shape[0], *grid)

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
        if not simple:
            flat = _simplified(flat)
        # A^H A of an operator that has a cheaper normal form (the NUFFT's
        # gridding-free Toeplitz form) is replaced by it, wherever it occurs.
        merged: list[LinearOperator] = []
        for f in flat:
            if (
                merged
                and getattr(f, "_native", False)
                and getattr(f, "toeplitz", False)
                and not f.adjoint
                and adjoint_pair(merged[-1], f)
            ):
                merged.pop()
                merged.extend(f.N._factors())
            else:
                merged.append(f)
        self.factors = _without_cancelling_transforms(merged)
        self.ishape, self.oshape = flat[-1].ishape, flat[0].oshape

    def _factors(self) -> list[LinearOperator]:
        return [g for f in self.factors for g in f._factors()]

    def _reversed(self) -> LinearOperator:
        return remember_adjoint(_Compose([f.H for f in reversed(self.factors)]), self)

    def _normal(self) -> LinearOperator:
        """``A^H A``.  For ``A = mask @ basis @ rest`` (a temporal basis under
        a sampling pattern) the frames never appear: mask and basis collapse
        into one matrix per k-space sample, ``W = B^H |mask|^2 B``, computed
        once, and ``A^H A = rest^H W rest`` works on coefficients only."""
        from ._algebra import _unscaled, scaled
        from ._rewrite import rewritten

        # ``self.H`` is ``self`` for a normal operator, factor by factor.
        found = rewritten([*self.H._factors(), *self._factors()], normal=True)
        if found is not None:
            out = _simplest(_kernels_taken_in(found), simple=True)
            return remember(out, "product", [bare(self.H), bare(self)])
        kernel = _subspace_kernel(self.factors)
        number, rest = _unscaled(self)
        if rest is not self:
            out = scaled(abs(number) ** 2, rest.N)
        elif kernel is None:
            out = self._squared()
        else:
            rest = (
                self.factors[2]
                if len(self.factors) == 3
                else _Compose(self.factors[2:])
            )
            out = _Compose([rest.H, kernel, rest])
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


def _without_cancelling_transforms(factors: list) -> list:
    """``F^H D F`` with ``D`` pointwise and constant along some of the axes
    ``F`` transforms: along those the two transforms cancel, so they are left
    out.  bartorch's Cartesian normal transforms only the axes the pattern
    varies along (``varying`` in src/csrc/ops/grid.c, ``_CartesianNative``):
    the readout of a Cartesian scan costs nothing in ``A^H A``."""
    if not SKIP_CONSTANT_AXES:
        return factors
    for j, F in enumerate(factors):
        if type(F) is not FFT or F._forward is not None:
            continue
        for i in range(j - 1, -1, -1):
            between = factors[i + 1 : j]
            if adjoint_pair(factors[i], F) and between:
                break
            inner = factors[i].op if isinstance(factors[i], _Adjoint) else factors[i]
            if not isinstance(inner, Multiply) or inner.ishape != inner.oshape:
                i = -1
                break
        else:
            i = -1
        if i < 0:
            continue
        constant = set(F.axes)
        for f in between:
            f = f.op if isinstance(f, _Adjoint) else f
            constant &= set(getattr(f, "_constant", ()))
        keep = tuple(a for a in F.axes if a not in constant)
        # The kernels transform 1 to 3 neighbouring axes, and the catalog
        # holds these forms for a pattern that varies along the first of
        # them (phase encodes in front, the readout last).
        if (
            not constant
            or F.axes[0] in constant
            or keep != tuple(range(keep[0], keep[-1] + 1))
        ):
            continue
        G = FFT(F.ishape, keep, centred=F.centered)
        G._why = (
            f"the pattern does not vary along {len(constant)} of the "
            f"{len(F.axes)} transformed axes: the normal transforms the other "
            f"{len(keep)} only"
        )
        return _without_cancelling_transforms(
            factors[:i] + [G.H] + between + [G] + factors[j + 1 :]
        )
    return factors


def _product(factors: list[LinearOperator]) -> LinearOperator:
    return remember(_simplest(factors), "product", list(factors))


def _simplest(factors: list[LinearOperator], simple: bool = False) -> LinearOperator:
    """The product as an operator, which is the factor itself when only one
    is left, or zero when one is."""
    from ._algebra import Zero

    out = _Compose(factors, simple)
    for f in out.factors:
        if isinstance(f, Zero):
            return Zero(out.oshape, out.ishape)
    # Coil maps on both sides of a sum over frequency sets (the NUFFT's
    # Toeplitz form) go into every term, so that each set is one fused kernel
    # from image to image and no bank of coil images is kept between them:
    # bartorch's fused set (fused_coset, src/csrc/substitute/nufft_finufft.c).
    fs = out.factors
    for i in range(1, len(fs) - 1):
        if (
            getattr(fs[i], "_sets", False)
            and _fans_out(fs[i + 1])
            and adjoint_pair(fs[i - 1], fs[i + 1])
        ):
            from ._algebra import total

            if hasattr(fs[i], "_around"):  # streamed: one operator, not a sum
                inner = fs[i]._around(fs[i - 1], fs[i + 1])
                if inner is None:  # it does not take these maps inside
                    continue
                _keep_costs(inner, fs[i])
                return _product([*fs[: i - 1], inner, *fs[i + 2 :]])
            inner = total([(a, fs[i - 1] @ t @ fs[i + 1]) for a, t in fs[i].terms])
            inner._sets = True
            _keep_costs(inner, fs[i])
            return _product([*fs[: i - 1], inner, *fs[i + 2 :]])
        # A signal model's Jacobian and its adjoint around units that are
        # line kernels go into every unit too: its first pass loads through
        # the matrix and its last one stores through the adjoint.
        if (
            getattr(fs[i], "state", {}).get("matrix")
            and fs[i].around is not None
            and _through(fs[i - 1], fs[i + 1])
        ):
            reals = 1 < i < len(fs) - 2 and _real_parts(fs[i - 2], fs[i + 2])
            left, right = fs[i - 1], fs[i + 1]
            if reals:
                left, right = fs[i - 2] @ left, right @ fs[i + 2]
            inner = fs[i]._around(left, right)
            _keep_costs(inner, fs[i])
            return _product([*fs[: i - 1 - reals], inner, *fs[i + 2 + reals :]])
    return out.factors[0] if len(out.factors) == 1 else out


def _real_parts(left: LinearOperator, right: LinearOperator) -> bool:
    """Whether they are a ``RealPart`` and its adjoint."""
    if not isinstance(right, RealPart):
        return False
    if right.scale is None and isinstance(left, RealPart):
        return left.scale is None and left.count == right.count
    return adjoint_pair(left, right)


def _through(left: LinearOperator, right: LinearOperator) -> bool:
    """Whether they are a matrix for every voxel and its adjoint."""
    return (
        isinstance(right, Mix)
        and not right.packed
        and right.axis == 0
        and as_given(right).ndim == len(right.ishape) + 1
        and adjoint_pair(left, right)
    )


def _keep_costs(inner: LinearOperator, sets: LinearOperator) -> None:
    """The estimates that came with a normal operator (``_schedules.py``) stay
    with what it becomes once coil maps are inside it."""
    costs = getattr(sets, "_costs", None)
    if costs is not None and getattr(inner, "_costs", None) is None:
        try:
            inner._costs = costs
        except AttributeError:
            pass


def _inverts(a: LinearOperator, b: LinearOperator) -> bool:
    """Whether ``a @ b`` is known to be the identity: a unitary transform next
    to its adjoint, or a rearrangement and its reverse."""
    this, other = a._unitary(), b._unitary()
    return bool(this and other and this[3] and this[1] == other[0])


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


def _simplified(flat: list[LinearOperator]) -> list[LinearOperator]:
    """The same product without what cancels: identities, a unitary transform
    against its adjoint, coil maps against theirs, and numbers, which are
    gathered into one factor in front.  (A complex number stays where it is
    unless it meets its conjugate: a Jacobian for real parameters does not
    commute with it.)

    The compiler's rules, where their library is (``_rewrite``); below, the same
    in Python for platforms whose wheel does not have it yet."""
    from ._algebra import Identity, _plain, _Scale
    from ._rewrite import rewritten

    left = [f for f in flat if not isinstance(f, Identity)]
    if not left:
        return [Identity(flat[-1].ishape)]
    if len(left) == 1 and not isinstance(left[0], _Scale):
        return left
    found = rewritten(left)
    if found is not None:
        return _kernels_taken_in(found)

    number: float | complex = 1.0
    kept: list[LinearOperator] = []
    for f in flat:
        if isinstance(f, Identity):
            continue
        if isinstance(f, _Scale):
            value = f.value
            if kept and isinstance(kept[-1], _Scale):
                value = _plain(value * kept.pop().value)
            if isinstance(value, float):
                number *= value
            else:
                kept.append(_Scale(value, f.ishape))
        elif kept and _inverts(kept[-1], f):
            kept.pop()
        elif kept and _fans_out(f) and adjoint_pair(kept[-1], f):
            kept[-1] = _coil_energy(f)
        else:
            kept.append(f)
    if kept and isinstance(kept[0], _Scale):
        number = _plain(number * kept.pop(0).value)
    if number != 1:
        kept.insert(0, _Scale(number, flat[0].oshape))
    return _kernels_taken_in(kept) or [Identity(flat[-1].ishape)]


def _kernels_taken_in(factors: list[LinearOperator]) -> list[LinearOperator]:
    """The product with every GRAPPA that can go into the coil maps in them.  In
    Python, with or without the compiler's rules: whether it can is a fact about
    the kernels and the maps."""
    if not any(hasattr(f, "_merged") for f in factors):
        return factors
    kept: list[LinearOperator] = []
    for f in factors:
        kept.append(f)
        if len(kept) > 2 and (hasattr(f, "_merged") or _fans_out(f)):
            while _kernels_at_the_end(kept):
                pass
    return kept


def _kernels_at_the_end(kept: list[LinearOperator]) -> bool:
    """GRAPPA between the samples and ``Coils.H @ FFT.H`` goes into the maps
    (``_grappa.into_maps``): done to the end of ``kept``, or, for the product
    read the other way round, to ``GRAPPA.H @ FFT @ Coils`` there."""
    from ._grappa import into_maps

    last = kept[-1]
    turned = not hasattr(last, "_merged")
    for width in (3, 4):  # 4: the lattice of a GRAPPA that went in before
        some = kept[-width:]
        if len(some) < width:
            return False
        if turned:
            some = [f.H for f in reversed(some)]
        combine, inverse, *mask, G = some
        if not hasattr(G, "_merged") or not all(
            isinstance(m, _Adjoint) and isinstance(m.op, Sampling) for m in mask
        ):
            continue
        made = into_maps(combine, inverse, G, *mask)
        if made is not None:
            kept[-width:] = [f.H for f in reversed(made)] if turned else made
            return True
    return False


def _subspace_kernel(factors: list[LinearOperator]) -> Mix | None:
    """``_gram`` of the factors applied last, when those are a diagonal mask
    over (frames, samples) and a basis along the frame axis; None otherwise."""
    if len(factors) < 3:
        return None
    mask, basis = factors[0], factors[1]
    if not (isinstance(mask, Multiply) and isinstance(basis, Mix)) or mask.pairs:
        return None
    if mask.ishape != mask.oshape or as_given(basis).dim() != 2:
        return None
    if as_given(mask).dim() > len(basis.oshape) - basis.axis:
        return None  # it varies along the axes before the frames
    return _gram(mask, basis)


def _gram(mask: Multiply, basis: Mix) -> Mix:
    """``B^H |m|^2 B`` as a per-sample matrix, for a mask over (frames,
    samples) and a basis along the frame axis."""
    m, B = as_given(mask), basis.weights
    if m.dtype == torch.bfloat16 or B.dtype == torch.bfloat16:
        m, B = m.to(torch.float32), B.to(torch.float32)
    axis = basis.axis
    whole = basis.oshape[axis + 1 :]
    # (frames, *samples), once along an axis the mask is alike.
    m = _once(m.expand(basis.oshape[axis:]), 1)
    energy = (m.abs() ** 2).to(B.dtype if B.dtype.is_complex else torch.float32)
    # Hermitian at every sample, so the upper triangle is the whole of it,
    # an entry at a time: bartorch's ``upper_triag`` (src/csrc/substitute/
    # nufft_finufft.c) and ``grid_compress`` (src/csrc/ops/grid.c).
    count = B.shape[1]
    W = torch.empty(
        (count * (count + 1) // 2, *energy.shape[1:]),
        dtype=B.dtype,
        device=m.device,
    )
    lift = (-1, *(1,) * (energy.dim() - 1))
    for hi in range(count):
        for lo in range(hi + 1):
            pair = (B[:, lo].conj() * B[:, hi]).reshape(lift)
            W[lo + hi * (hi + 1) // 2] = (pair * energy).sum(0)
    W = W.expand(W.shape[0], *whole)
    return Mix(W, basis.ishape, axis=axis, packed=True)


def form(
    op: LinearOperator,
    even: bool | None = None,
    device: torch.device | str = "cpu",
    name: str = "mrlang_kernel",
    dtype: torch.dtype = torch.complex64,
) -> tuple[str, list]:
    token = _COMPUTE.set(dtype)
    try:
        return _form(op, even, device, name)
    finally:
        _COMPUTE.reset(token)


def _form(
    op: LinearOperator, even: bool | None, device: torch.device | str, name: str
) -> tuple[str, list]:
    """The MLIR function applying ``op`` for any sizes, and the arguments its
    kernel takes between input and output: weights, then sizes (integers).
    Two operators of the same form share one kernel.

    ``even`` (default: whether the operator's centered FFT sizes are all
    even) selects how centered FFTs are emitted; see ``Emitter``."""
    e = Emitter(op._even() if even is None else even, device)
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
