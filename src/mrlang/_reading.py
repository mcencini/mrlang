"""What a network computes and what it takes, read without running it.

The network runs once on PyTorch's fake tensors, which have a shape, a type and a
device but no values: every operation is seen with its sizes, forward and backward, and
nothing is computed or allocated.  Control flow that depends on the values cannot be
followed that way, nor can a network that ``torch.compile`` has compiled, or one with
an operator or a solver of mrlang inside, whose kernels are handed addresses; ``read``
then returns None and the caller measures.

PyTorch's own parts do the work: ``FakeTensorMode``, which ``torch.export`` and
``torch.compile`` trace with, and the formulas of ``FlopCounterMode``.  No graph is
made, since the order of the operations is all that memory and arithmetic depend on.
"""

from __future__ import annotations

import dataclasses
import weakref

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from ._networks import _is_fake, adding, lean


@dataclasses.dataclass(frozen=True)
class Reading:
    """Of one pass and its gradient; memory without the input and the weights."""

    work: float  #: operations of the matrix products and convolutions, forward
    kept: int  #: bytes that wait for the gradient
    peak: int  #: the most there is at a time, bytes; the weights' gradients pass by


class _Alive(TorchDispatchMode):
    """Counts the bytes of all arrays made while it is on, and the arithmetic.
    ``FlopCounterMode`` itself takes operations apart, and more is then recorded."""

    def __init__(self, formulas) -> None:
        super().__init__()
        self.formulas, self.work = formulas, 0
        self.known = weakref.WeakKeyDictionary()
        self.now = self.peak = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        formula = self.formulas.get(func._overloadpacket)
        if formula is not None:
            self.work += formula(*args, **kwargs, out_val=out)
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor) and t.layout == torch.strided:
                held = t.untyped_storage()
                if held not in self.known:
                    size = held.nbytes()
                    self.known[held] = weakref.finalize(held, self._gone, size)
                    self.now += size
                    self.peak = max(self.peak, self.now)
        return out

    def _gone(self, size: int) -> None:
        self.now -= size


class _Unaddressed(TorchFunctionMode):
    """Refuses the address of an array without memory, which PyTorch gives as 0, before
    a kernel reads there.  The calls in C++ ask for it as those in Python do."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.data_ptr and _is_fake(args[0]):
            raise RuntimeError("a kernel cannot run on an array without values")
        return func(*args, **(kwargs or {}))


def read(run, given, weights, gradient: bool = True) -> Reading | None:
    """``run(*given)`` and the gradient by those of ``given`` and of ``weights`` that
    ask for one, None where it cannot be told.  ``gradient=False``: the pass alone."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.utils.flop_counter import flop_registry

    weights = list(weights)
    try:
        with (
            FakeTensorMode(allow_non_fake_inputs=True) as mode,
            _Unaddressed(),
            torch.set_grad_enabled(gradient),
        ):
            given = [mode.from_tensor(t.detach()).requires_grad_(t.requires_grad) for t in given]  # fmt: skip # noqa: E501
            own = [mode.from_tensor(w).untyped_storage() for w in weights]
            with _Alive(flop_registry) as alive:
                alive.known.update((held, None) for held in own)  # there already
                with lean() as saved:
                    out = run(*given)
                if not gradient:
                    return Reading(float(alive.work), 0, alive.peak)
                work, kept = alive.work, saved.kept([*weights, *given])
                wanted = [t for t in (*given, *weights) if t.requires_grad]
                learned = [w for w in weights if w.requires_grad]
                with adding(learned, None, set()):  # their sum is held elsewhere
                    torch.autograd.grad(out, wanted, torch.empty_like(out), allow_unused=True)  # fmt: skip # noqa: E501
            return Reading(float(work), kept, alive.peak)
    except Exception:  # whatever a network does with values it does not have
        return None
