"""How Python calls compiled kernels: the one binding layer of the library.

A planned operator's kernels take the same arguments in every application, but
for the addresses of the input and of the output.  ``launch`` packs them once
into an object with two methods, both without ctypes and without an argument
tuple (METH_FASTCALL, runtime/python/call.cpp):

- ``run(x, out)``: ``x`` is contiguous and of the planned kind; the result is
  written into ``out`` unless that is None.
- ``attempt(x)``: checks that, and that no derivative of ``x`` is asked for,
  and answers None where the general path has to look at ``x``.

Where the extension cannot be loaded (free-threaded Python has no stable ABI)
``Launch`` below does the same through ctypes; the tests compare the two.
"""

from __future__ import annotations

import ctypes
import functools
import importlib.machinery
import importlib.util
import math
from collections.abc import Sequence

import torch
import torch.autograd.forward_ad as fwAD

from ._autograd import plain_tensor
from ._runtime import LINE_CALLS, _file, runtime

MAX_ARGS = 160


@functools.cache
def extension():
    """The compiled layer, or None."""
    path = str(_file("call", "cpu"))
    loader = importlib.machinery.ExtensionFileLoader("mrlang_call", path)
    spec = importlib.util.spec_from_file_location("mrlang_call", path, loader=loader)
    try:
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
    except ImportError:
        return None
    module.setup(
        torch.Tensor,
        torch.empty,
        torch.is_grad_enabled,
        torch._C._functorch.peek_interpreter_stack,
        fwAD,
        LINE_CALLS,
    )
    return module


def memref(t: torch.Tensor) -> list[int]:
    """A tensor as a kernel takes it."""
    at = plain_tensor(t).data_ptr()
    return [at, at, 0, *t.shape, *t.stride()]


def blank(shape: Sequence[int]) -> list[int]:
    """The memref of a contiguous array whose address is not known yet."""
    strides = [math.prod(shape[i + 1 :]) for i in range(len(shape))]
    return [0, 0, 0, *shape, *strides]


def launch(steps, ishape, dtype: torch.dtype, device: torch.device):
    """Kernels applied one after the other to an array of ``ishape`` on
    ``device``.  Each of ``steps`` is a function, its arguments with zeros for
    the addresses of the input and the output, where the output's begin, and
    the output's shape."""
    shape = tuple(ishape)
    fast = extension()
    # A line kernel of the CPU is given with the kernel that stands in for it.
    pairs = [
        (fn.line, fn.plain) if hasattr(fn, "line") else (fn, None) for fn, *_ in steps
    ]
    if fast is None or any(
        not isinstance(fn, ctypes._CFuncPtr) or len(words) > MAX_ARGS
        for (fn, _), (_, words, *_) in zip(pairs, steps, strict=True)
    ):
        return Launch(steps, dtype, device)
    clear = error = 0
    if device.type == "cuda":
        lib = runtime("cuda")
        clear, error = map(
            _address, (lib.mrlang_cuda_clear_error, lib.mrlang_cuda_last_error)
        )
    return fast.Launch(
        tuple(
            (_address(fn), tuple(w), at, tuple(o), _address(plain) if plain else 0)
            for (fn, plain), (_, w, at, o) in zip(pairs, steps, strict=True)
        ),
        shape,
        dtype,
        device.index if device.type == "cuda" else -1,
        {"dtype": dtype, "device": device},
        clear,
        error,
        torch.cuda.current_device if device.type == "cuda" else None,
    )


@functools.cache
def _error_state(kind: str) -> tuple[int, int]:
    """The addresses that clear and read a card's error; zeros on a CPU."""
    if kind != "cuda":
        return 0, 0
    lib = runtime(kind)
    return _address(lib.mrlang_cuda_clear_error), _address(lib.mrlang_cuda_last_error)


def call(fn, *given, kind: str) -> None:
    """A compiled kernel once, with these tensors and integers: for one whose
    arguments differ from call to call."""
    fast = extension()
    if fast is not None and isinstance(fn, ctypes._CFuncPtr):
        return fast.kernel(_address(fn), *_error_state(kind), *given)
    words: list[int] = []
    for g in given:
        words += memref(g) if isinstance(g, torch.Tensor) else [g]
    if kind == "cuda":
        lib = runtime(kind)
        lib.mrlang_cuda_clear_error()
    fn(*map(ctypes.c_int64, words))
    if kind == "cuda" and (error := lib.mrlang_cuda_last_error().decode()):
        raise RuntimeError(f"mrlang CUDA kernel failed: {error}")


def function(name: str, fn):
    """``fn``, a function of a loaded library, without ctypes.  Its signature is
    the one of ``name`` in the list of runtime/python/call.cpp.  Where that
    takes the address of an array, the tensor can be given."""
    fast = extension()
    if fast is not None:
        return fast.function(name, _address(fn))

    def call(*args):
        return fn(*[a.data_ptr() if isinstance(a, torch.Tensor) else a for a in args])

    return call


def _address(fn) -> int:
    return ctypes.cast(fn, ctypes.c_void_p).value


class Launch:
    """What the extension's ``Launch`` does, for what is not a plain function
    of pointers and integers, and where there is no extension."""

    def __init__(self, steps, dtype, device) -> None:
        self.stages = [
            (fn, [ctypes.c_int64(w) for w in words], at, tuple(oshape))
            for fn, words, at, oshape in steps
        ]
        self.dtype, self.device = dtype, device

    def attempt(self, x: torch.Tensor) -> None:
        return None

    def run(self, x: torch.Tensor, out: torch.Tensor | None) -> torch.Tensor:
        cuda = self.device.type == "cuda"
        if cuda:
            lib = runtime("cuda")
            lib.mrlang_cuda_clear_error()
        for i, (fn, words, at, oshape) in enumerate(self.stages):
            y = out if i == len(self.stages) - 1 else None
            if y is None:
                y = torch.empty(oshape, dtype=self.dtype, device=self.device)
            args = list(words)
            args[0] = args[1] = ctypes.c_void_p(x.data_ptr())
            args[at] = args[at + 1] = ctypes.c_void_p(y.data_ptr())
            fn(*args)
            x = y
        if cuda and (error := lib.mrlang_cuda_last_error().decode()):
            raise RuntimeError(f"mrlang CUDA kernel failed: {error}")
        return x
