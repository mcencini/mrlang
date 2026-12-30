"""What the training of a network of several iterations keeps for its gradient.

A denoiser keeps the image it was given and runs again, patch after patch, for the
gradient.  Where memory is to spare, the results inside the network can stay instead,
which saves a whole run of it.  ``Keeping`` decides that for all iterations at once
(``kept`` in runtime/common/budget.h):

- Patches cost the same to keep and to run again, so only their number matters, and
  the last ones are kept.  The backward pass begins with those and gives their memory
  back, so what has to run again later finds it free.
- What a patch keeps is read from the network's operations without running them
  (``_reading``), or measured on the first patch where they cannot be followed.
  Nothing is compiled, so any network will do.

This is the plan of PyTorch's activation memory budget (a knapsack over the results of
one network, torch/_functorch/partitioners.py) with whole patches as its pieces; which
results a patch has to keep is decided inside, by ``_networks.lean``.
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar

from ._call import extension

_NOW: ContextVar[Keeping | None] = ContextVar("mrlang_keeping", default=None)


def current() -> Keeping | None:
    return _NOW.get()


class Keeping:
    """The plan of one forward pass with so many ``calls`` of a denoiser.  ``memory``
    is how many bytes the training step may add in all."""

    def __init__(self, calls: int, memory: int) -> None:
        self.calls, self.memory = max(calls, 1), memory
        self.done = 0  # calls so far, this one included

    @contextlib.contextmanager
    def active(self):
        token = _NOW.set(self)
        try:
            yield
        finally:
            _NOW.reset(token)

    def grant(self, patches, cost, inside, image, weights) -> int:
        """How many of the ``patches`` of this call are kept.  In bytes: ``cost`` of
        a patch kept, ``inside`` what the gradient of one takes besides, ``image`` what
        a call keeps anyway, and ``weights`` those of the network."""
        # A plan can underestimate the number of calls (e.g. different blocks).
        # Do not keep more patches once its predicted calls have been used.
        if self.done > self.calls:
            return 0
        later = (self.calls - self.done) * patches
        of_a_call = patches, cost, inside, image, weights
        return extension().kept(self.memory, self.calls, later, *map(int, of_a_call))
