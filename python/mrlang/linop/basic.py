"""Basic linear operators.

Includes Identity, Zero, Diagonal, Scaling, Masking, Stack, Concat,
and BlockDiag.
"""

from __future__ import annotations

import torch

from mrlang.linop.base import LinOp


class Identity(LinOp):
    """Identity operator: ``I(x) == x``."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def adjoint(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def normal(self, x: torch.Tensor) -> torch.Tensor:
        return x


class Diagonal(LinOp):
    """Element-wise multiplication by a diagonal vector *d*.

    Parameters
    ----------
    d : torch.Tensor
        Diagonal entries.
    """

    def __init__(self, d: torch.Tensor) -> None:
        self._d = d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._d * x

    def adjoint(self, x: torch.Tensor) -> torch.Tensor:
        return self._d.conj() * x

    def normal(self, x: torch.Tensor) -> torch.Tensor:
        return (self._d.conj() * self._d) * x


class Scaling(LinOp):
    """Uniform scaling: ``S(x) == alpha * x``.

    Parameters
    ----------
    alpha : float or complex
        Scaling factor.
    """

    def __init__(self, alpha: float | complex) -> None:
        self._alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._alpha * x

    def adjoint(self, x: torch.Tensor) -> torch.Tensor:
        alpha_conj = (
            self._alpha.conjugate()
            if isinstance(self._alpha, complex)
            else self._alpha
        )
        return alpha_conj * x

    def normal(self, x: torch.Tensor) -> torch.Tensor:
        alpha_sq = abs(self._alpha) ** 2
        return alpha_sq * x


class Masking(LinOp):
    """Binary masking / subsampling operator.

    Keeps entries where *mask* is ``True`` (or non-zero) and zeros
    out the rest.

    Parameters
    ----------
    mask : torch.Tensor
        Boolean or binary mask.
    """

    def __init__(self, mask: torch.Tensor) -> None:
        self._mask = mask.bool()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self._mask

    def adjoint(self, x: torch.Tensor) -> torch.Tensor:
        return x * self._mask

    def normal(self, x: torch.Tensor) -> torch.Tensor:
        return x * self._mask


class Zero(LinOp):
    """Zero operator: always returns a zero tensor.

    Parameters
    ----------
    shape_in : tuple[int, ...]
        Shape of the input tensor.
    shape_out : tuple[int, ...]
        Shape of the output tensor.
    dtype : torch.dtype
        Data type of the output tensor.
    """

    def __init__(
        self,
        shape_in: tuple[int, ...],
        shape_out: tuple[int, ...],
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self._shape_in = shape_in
        self._shape_out = shape_out
        self._dtype = dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(self._shape_out, dtype=x.dtype, device=x.device)

    def adjoint(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(self._shape_in, dtype=x.dtype, device=x.device)

    def normal(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(self._shape_in, dtype=x.dtype, device=x.device)


class Stack(LinOp):
    r"""Stacked operator — applies each operator to the same input and
    concatenates outputs along *axis*.

    For N-dimensional tensors, this generalises "vertical stacking":

    .. math::
        y = \mathrm{cat}(A_1 x,\; A_2 x,\; \ldots,\; \text{axis}=k)

    The adjoint splits *y* along *axis* and sums the individual adjoints:

    .. math::
        A^H y = \sum_i A_i^H\, y_i

    Parameters
    ----------
    ops : list[LinOp]
        Operators to stack.
    axis : int
        Tensor dimension along which to concatenate outputs.
    """

    def __init__(self, ops: list[LinOp], axis: int = 0) -> None:
        if not ops:
            raise ValueError("Stack requires at least one operator.")
        self._ops = list(ops)
        self._axis = axis
        self._splits: list[int] | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = [op.forward(x) for op in self._ops]
        self._splits = [o.shape[self._axis] for o in outputs]
        return torch.cat(outputs, dim=self._axis)

    def adjoint(self, y: torch.Tensor) -> torch.Tensor:
        if self._splits is None:
            self.forward(torch.zeros_like(y))
        chunks = torch.split(y, self._splits, dim=self._axis)
        out = self._ops[0].adjoint(chunks[0])
        for op, c in zip(self._ops[1:], chunks[1:], strict=True):
            out = out + op.adjoint(c)
        return out


class Concat(LinOp):
    r"""Concatenation operator — splits the input along *axis* and sums
    the individual operator outputs.

    For N-dimensional tensors, this generalises "horizontal stacking":

    .. math::
        y = \sum_i A_i\, x_i

    where :math:`x = \mathrm{split}(x,\; \text{splits},\; \text{axis}=k)`.

    The adjoint applies each operator's adjoint and concatenates:

    .. math::
        A^H y = \mathrm{cat}(A_1^H y,\; A_2^H y,\; \ldots,\; \text{axis}=k)

    Parameters
    ----------
    ops : list[LinOp]
        Operators to concatenate.
    splits : list[int]
        Size of each input block along *axis*.
    axis : int
        Tensor dimension along which to split the input.
    """

    def __init__(
        self,
        ops: list[LinOp],
        splits: list[int],
        axis: int = 0,
    ) -> None:
        if not ops:
            raise ValueError("Concat requires at least one operator.")
        if len(ops) != len(splits):
            raise ValueError("Number of ops must equal number of splits.")
        self._ops = list(ops)
        self._splits = list(splits)
        self._axis = axis

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        chunks = torch.split(x, self._splits, dim=self._axis)
        out = self._ops[0].forward(chunks[0])
        for op, c in zip(self._ops[1:], chunks[1:], strict=True):
            out = out + op.forward(c)
        return out

    def adjoint(self, y: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [op.adjoint(y) for op in self._ops], dim=self._axis
        )


class BlockDiag(LinOp):
    r"""Block-diagonal operator.

    Splits the input along *axis*, applies each operator independently,
    and concatenates the results along the same *axis*:

    .. math::
        y = \mathrm{diag}(A_1, A_2, \ldots)\, x

    Parameters
    ----------
    ops : list[LinOp]
        Block-diagonal operators.
    splits : list[int]
        Size of each input block along *axis*.
    axis : int
        Tensor dimension along which to split/concatenate.
    """

    def __init__(
        self,
        ops: list[LinOp],
        splits: list[int],
        axis: int = 0,
    ) -> None:
        if not ops:
            raise ValueError("BlockDiag requires at least one operator.")
        if len(ops) != len(splits):
            raise ValueError("Number of ops must equal number of splits.")
        self._ops = list(ops)
        self._splits = list(splits)
        self._axis = axis

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        chunks = torch.split(x, self._splits, dim=self._axis)
        return torch.cat(
            [
                op.forward(c)
                for op, c in zip(self._ops, chunks, strict=True)
            ],
            dim=self._axis,
        )

    def adjoint(self, y: torch.Tensor) -> torch.Tensor:
        if not hasattr(self, "_osplits"):
            dummy_chunks = torch.split(
                torch.zeros_like(y), self._splits, dim=self._axis
            )
            outs = [
                op.forward(c)
                for op, c in zip(
                    self._ops, dummy_chunks, strict=True
                )
            ]
            self._osplits = [o.shape[self._axis] for o in outs]
        chunks = torch.split(y, self._osplits, dim=self._axis)
        return torch.cat(
            [
                op.adjoint(c)
                for op, c in zip(self._ops, chunks, strict=True)
            ],
            dim=self._axis,
        )
