"""Linear operators as descriptions, and their emission to the mri dialect."""

from __future__ import annotations

from typing import Sequence

import torch

_ELEM = {torch.complex64: "complex<f32>", torch.float32: "f32"}


def _tensor_type(rank: int, dtype: torch.dtype = torch.complex64) -> str:
    """A tensor type of ``rank`` dimensions with sizes read at run time:
    kernels are compiled per operator *form*, not per shape."""
    return "tensor<" + "?x" * rank + _ELEM[dtype] + ">"


class Emitter:
    """Collects the MLIR lines of one operator and the weights it refers to."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.weights: list[torch.Tensor] = []
        self.wtypes: list[str] = []
        self._n = 0

    def weight(self, w: torch.Tensor, type_: str) -> str:
        """The argument for a weight; one tensor used twice is passed once."""
        for i, (known, t) in enumerate(zip(self.weights, self.wtypes)):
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


class Linop:
    """A linear map between complex tensors of fixed shapes.

    ``A(x)`` applies it, ``A.H`` is its adjoint, ``A.N`` is ``A.H @ A`` and
    ``A @ B`` applies ``B`` first.  Applications are differentiable with
    respect to the input; weights are treated as constants.
    """

    ishape: tuple[int, ...]
    oshape: tuple[int, ...]

    def _emit(self, e: Emitter) -> str:
        raise NotImplementedError

    def _factors(self) -> list["Linop"]:
        """The elementary operators this one is a product of, first to act last."""
        return [self]

    def _even(self) -> bool:
        """True if every size a centered FFT in this operator transforms is even."""
        return True

    def plan(self, device: str = "cpu") -> str:
        """How this operator runs on a device: the kernels, and whether the
        whole operator is one fused kernel or a sequence of smaller ones."""
        from ._apply import describe

        return describe(self, torch.device(device).type)

    @property
    def type(self) -> str:
        return f"!mri.linop<{_tensor_type(len(self.ishape))} -> {_tensor_type(len(self.oshape))}>"

    @property
    def H(self) -> "Linop":
        # Cached: the compiled kernel hangs on the operator object.
        if "_H" not in self.__dict__:
            self._H = _Adjoint(self)
        return self._H

    @property
    def N(self) -> "Linop":
        if "_N" not in self.__dict__:
            self._N = self.H @ self
        return self._N

    def __matmul__(self, other: "Linop") -> "Linop":
        if not isinstance(other, Linop):
            return NotImplemented
        return _Compose([self, other])

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        from ._apply import apply

        return apply(self, x)

    def __repr__(self) -> str:
        return f"{type(self).__name__.lstrip('_')}({tuple(self.ishape)} -> {tuple(self.oshape)})"


class Multiply(Linop):
    """Multiplication by ``weights``, broadcast against the input on the right.

    With ``ishape`` shorter than the weights' shape the output gains the
    leading dimensions (an image times a stack of coil maps), and the adjoint
    sums over them.  Real weights (a mask) are allowed.
    """

    def __init__(self, weights: torch.Tensor, ishape: Sequence[int] | None = None) -> None:
        if weights.dtype.is_complex:
            weights = weights if weights.dtype == torch.complex64 else weights.to(torch.complex64)
        elif weights.dtype != torch.float32:
            weights = weights.to(torch.float32)
        wshape = tuple(weights.shape)
        self.ishape = tuple(ishape) if ishape is not None else wshape
        try:
            self.oshape = tuple(torch.broadcast_shapes(wshape, self.ishape))
        except RuntimeError:
            raise ValueError(f"weights of shape {wshape} do not broadcast with an input of shape {self.ishape}") from None
        tail = self.oshape[len(self.oshape) - len(self.ishape):]
        if tail != self.ishape:
            raise ValueError(
                f"an input of shape {self.ishape} would itself be broadcast by weights of shape {wshape}; "
                "only the weights and leading output dimensions may broadcast"
            )
        # Kernels exist per (ranks, element types), not per pattern of
        # size-one dimensions.  Leading broadcast ones are dropped (free); weights that
        # broadcast along a later dimension are expanded over their own
        # dimensions once, here, which copies them.
        while (weights.dim() > 1 and weights.shape[0] == 1
               and self.oshape[len(self.oshape) - weights.dim()] != 1):
            weights = weights[0]
        target = self.oshape[len(self.oshape) - weights.dim():]
        self.weights = weights.expand(target).contiguous()

    def _wtype(self) -> str:
        return _tensor_type(self.weights.dim(), self.weights.dtype)

    def _emit(self, e: Emitter) -> str:
        return e.emit(f"mri.multiply {e.weight(self.weights, self._wtype())} : {self._wtype()} as {self.type}")


class FFT(Linop):
    """Unitary FFT of tensors of ``shape`` over ``axes`` (the adjoint is the inverse).

    ``centered`` puts the origin at index ``n // 2`` on both sides.
    """

    def __init__(self, shape: Sequence[int], axes: Sequence[int] = (-1,), centered: bool = False) -> None:
        self.ishape = self.oshape = tuple(shape)
        rank = len(self.ishape)
        self.axes = tuple(sorted(a % rank if -rank <= a < rank else a for a in axes))
        if not self.axes or len(set(self.axes)) != len(self.axes) or not all(0 <= a < rank for a in self.axes):
            raise ValueError(f"axes {tuple(axes)} are not valid for a tensor of {rank} dimensions")
        self.centered = bool(centered)

    def _even(self) -> bool:
        return not self.centered or all(self.ishape[a] % 2 == 0 for a in self.axes)

    def _emit(self, e: Emitter) -> str:
        attrs = "axes = array<i64: " + ", ".join(map(str, self.axes)) + ">" + (", centered" if self.centered else "")
        return e.emit(f"mri.fft {{{attrs}}} : {self.type}")


class _Adjoint(Linop):
    def __init__(self, op: Linop) -> None:
        self.op = op
        self.ishape, self.oshape = op.oshape, op.ishape

    @property
    def H(self) -> Linop:
        return self.op

    @property
    def N(self) -> Linop:
        if "_N" not in self.__dict__:
            self._N = self.op @ self
        return self._N

    def _factors(self) -> list[Linop]:
        return [f.H for f in reversed(self.op._factors())]

    def _even(self) -> bool:
        return self.op._even()

    def _emit(self, e: Emitter) -> str:
        return e.emit(f"mri.adjoint {self.op._emit(e)} : {self.op.type}")


class _Compose(Linop):
    def __init__(self, factors: list[Linop]) -> None:
        flat: list[Linop] = []
        for f in factors:
            flat.extend(f.factors if isinstance(f, _Compose) else [f])
        for left, right in zip(flat, flat[1:]):
            if right.oshape != left.ishape:
                raise ValueError(f"cannot compose {left!r} with {right!r}: {right.oshape} is not {left.ishape}")
        self.factors = flat
        self.ishape, self.oshape = flat[-1].ishape, flat[0].oshape

    def _factors(self) -> list[Linop]:
        return [g for f in self.factors for g in f._factors()]

    def _even(self) -> bool:
        return all(f._even() for f in self.factors)

    def _emit(self, e: Emitter) -> str:
        names = [f._emit(e) for f in self.factors]
        return e.emit(f"mri.compose {', '.join(names)} : {', '.join(f.type for f in self.factors)}")


def form(op: Linop, name: str = "mrlang_kernel") -> tuple[str, list[torch.Tensor]]:
    """The MLIR function applying ``op`` for any sizes, and the weights its
    kernel takes.  Two operators of the same form share one kernel."""
    e = Emitter()
    top = op._emit(e)
    tin, tout = _tensor_type(len(op.ishape)), _tensor_type(len(op.oshape))
    mem = lambda t: t.replace("tensor", "memref", 1)  # noqa: E731
    wtypes = [(f"%w{i}", t) for i, t in enumerate(e.wtypes)]
    args = [f"%x_m: {mem(tin)}"] + [f"{n}_m: {mem(t)}" for n, t in wtypes] + [f"%out_m: {mem(tout)}"]
    lines = [f"func.func @{name}({', '.join(args)}) {{"]
    lines.append(f"  %x = bufferization.to_tensor %x_m restrict : {mem(tin)}")
    lines += [f"  {n} = bufferization.to_tensor {n}_m restrict : {mem(t)}" for n, t in wtypes]
    lines += e.lines
    lines.append(f"  %y = mri.apply {top}, %x : {op.type}, {tin}")
    lines.append(f"  bufferization.materialize_in_destination %y in restrict writable %out_m : ({tout}, {mem(tout)}) -> ()")
    lines += ["  return", "}", ""]
    return "\n".join(lines), e.weights
