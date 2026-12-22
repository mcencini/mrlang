"""Which of a train's numbers each entry of its tables was made from, to carry
a gradient by the tables (``_adjoint``) back to them."""

from __future__ import annotations

import dataclasses

import torch

# Columns of the gradient.  Keep in step with runtime/epg_adjoint.h.
PER_ROW, PER_SAMPLE = 5, 3
BY_TIME, BY_FLIP, BY_PHASE, BY_EFFICIENCY, BY_MOMENT = range(5)
BY_DELAY, BY_TURN, BY_SWAY = range(3)


@dataclasses.dataclass
class Links:
    """What each entry of the kernel's gradient adds to that of each number a
    train was made from: ``rows`` hold (number, row, column, factor), and
    ``samples`` the same."""

    leaves: list[torch.Tensor]
    rows: list[tuple[int, int, int, float]] = dataclasses.field(default_factory=list)
    samples: list[tuple[int, int, int, float]] = dataclasses.field(default_factory=list)

    def values(self) -> torch.Tensor:
        """The numbers, as one tensor that remembers where they came from."""
        if not self.leaves:
            return torch.zeros(0, dtype=torch.float64)
        return torch.stack([v.to("cpu", torch.float64) for v in self.leaves])

    def gather(self, by_train: torch.Tensor, rows: int, samples: int) -> torch.Tensor:
        """The gradient by the numbers from ``(entries,)`` of the kernel's."""
        out = torch.zeros(len(self.leaves), dtype=torch.float64)
        start = rows * PER_ROW
        for links, count, base, width in (
            (self.rows, rows, 0, PER_ROW),
            (self.samples, samples, start, PER_SAMPLE),
        ):
            links = [e for e in links if e[1] < count]
            if links:
                leaf, at, column, factor = zip(*links, strict=True)
                where = base + width * torch.tensor(at) + torch.tensor(column)
                factor = torch.tensor(factor, dtype=torch.float64)
                out.index_add_(0, torch.tensor(leaf), by_train[where] * factor)
        return out
