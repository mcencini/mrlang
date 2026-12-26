"""A batch of scans: one operator each, applied one after another.

PyTorch puts the samples of a batch together by stacking their tensors.  Scans
differ in their maps, and often in their trajectory, so their operators cannot
be stacked; ``Batch`` keeps them side by side and behaves as one operator
towards a network, so that the same ``forward`` serves one scan or several.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import torch
from torch.utils.data._utils.collate import default_collate_fn_map

from ._linop import LinearOperator
from ._nlop import NonlinearOperator

__all__ = ["Batch"]


def together(parts: list[torch.Tensor]):
    """One tensor with the scans in front, or a list where their shapes differ."""
    if len({(p.shape, p.dtype, p.device) for p in parts}) == 1:
        return torch.stack(parts)
    return parts


class Batch:
    """Operators of several scans, one for each entry of a batch::

        class MoDL(nn.Module):
            def forward(self, A, y):
                return self.steps(A.N, A.H(y))      # self.steps: mr.Unrolled

        for A, y, truth in DataLoader(scans, batch_size=4):
            loss = (model(A, y) - truth).abs().square().mean()

    PyTorch's ``DataLoader`` makes one of the operators its samples hold; TorchIO's
    ``SubjectsLoader`` gives a list of them, for ``mr.Batch(subjects["A"])``.
    Nonlinear operators have no ``H`` and ``N``.
    ``A(x)`` applies operator ``i`` to ``x[i]`` and stacks the results, or gives
    a list where their shapes differ; a list may be given too.  ``A.H`` and
    ``A.N`` are batches, ``A[i]`` is an operator and ``A.to(device)`` moves all.

    Scans run one after another, so working memory is that of one.
    ``mr.Unrolled`` solves for each scan on its own.  ``mr.block_diag`` instead
    makes one operator of several, for which a solver has one step length.
    """

    def __init__(self, operators: Iterable[LinearOperator]) -> None:
        self.operators = tuple(operators)
        if not self.operators:
            raise ValueError("a batch has at least one operator")
        for op in self.operators:
            if not isinstance(op, LinearOperator | NonlinearOperator):
                raise TypeError(f"a batch holds operators, not {type(op).__name__}")

    @property
    def H(self) -> Batch:
        return Batch(op.H for op in self.operators)

    @property
    def N(self) -> Batch:
        return Batch(op.N for op in self.operators)

    def __len__(self) -> int:
        return len(self.operators)

    def __iter__(self) -> Iterator[LinearOperator]:
        return iter(self.operators)

    def __getitem__(self, i):
        picked = self.operators[i]
        return Batch(picked) if isinstance(i, slice) else picked

    def __call__(self, x):
        return together([op(v) for op, v in self.with_each(x)])

    def with_each(self, x):
        """Pairs of an operator and its entry of ``x``."""
        if len(x) != len(self):
            raise ValueError(f"{len(self)} scans, but {len(x)} entries in the batch")
        return zip(self.operators, x, strict=True)

    def to(self, device, non_blocking: bool = False, copy: bool = False) -> Batch:
        moved = [op.to(device, non_blocking, copy) for op in self.operators]
        if all(a is b for a, b in zip(moved, self.operators, strict=True)):
            return self
        return Batch(moved)

    def cpu(self) -> Batch:
        return self.to("cpu")

    def cuda(self, device=None) -> Batch:
        return self.to("cuda" if device is None else device)

    def plan(self, device: str = "cpu") -> str:
        """How the first scan runs; the others follow it."""
        return f"{len(self)} scans, one after another; the first:\n" + "\n".join(
            "  " + line for line in self.operators[0].plan(device).splitlines()
        )

    def __repr__(self) -> str:
        return f"Batch({len(self)} x {self.operators[0]!r})"


def _collate(batch, *, collate_fn_map=None) -> Batch:
    return Batch(batch)


# PyTorch's own way for types it does not know (``default_collate``'s notes).
default_collate_fn_map[LinearOperator] = _collate
default_collate_fn_map[NonlinearOperator] = _collate
