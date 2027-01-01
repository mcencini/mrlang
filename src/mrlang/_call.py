"""How Python calls compiled kernels: the one binding layer of the library.

A planned operator's kernels take the same arguments in every application, but
for the addresses of the input and of the output.  ``launch`` packs them once
into an object with two methods, both without ctypes and without an argument
tuple (METH_FASTCALL, runtime/python/call.cpp):

- ``run(x, out, spend, add)``: ``x`` is contiguous and of the planned kind; the
  result is written into ``out`` unless that is None.  With ``spend`` nobody needs
  ``x`` again and a kernel may write over it.  With ``add`` the result is added to
  ``out``, if the last kernel can do so, or another array comes back.
- ``attempt(x)``: checks that, and that no derivative of ``x`` is asked for,
  and answers None where the general path has to look at ``x``.

Where the extension cannot be loaded (free-threaded Python has no stable ABI)
``Launch`` below does the same through ctypes; the tests compare the two.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import importlib.machinery
import importlib.util
import math
import threading
from collections.abc import Sequence

import torch
import torch.autograd.forward_ad as fwAD

from . import _runtime
from ._autograd import plain_tensor
from ._runtime import (
    _ENDS_AT,
    LINE_CALLS,
    _file,
    adding,
    can_add,
    heard_again,
    host_settings,
    runtime,
)

MAX_ARGS = 192
MAX_LINE_ARGS = 160  # of a card's line kernel (runtime/common/lines.h)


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
        ctypes.addressof(_ENDS_AT),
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


_THREAD = threading.local()


def current_card() -> int:
    """The number of the current card, with its context on this thread: PyTorch's
    backward pass has threads of its own, where nothing has touched the card yet."""
    card = torch.cuda.current_device()
    if not getattr(_THREAD, "touched", False):
        torch.cuda.set_device(card)
        _THREAD.touched = True
    return card


def _uses_driver(fn):
    # Plain MLIR entry points and their cuFFT scratch use the default
    # stream (runtime/cuda/{driver,fft}.c). A line may fall back to one.
    lines = getattr(fn, "lines", None)
    return lines is None or bool(lines.plain or lines.other)


def _borrow(device, owners, driver, x, out):
    """Called for *every* launch including cached Ready calls. Return the
    cleanup to run even after a partial submission, or None in the common
    case. The caller still orders producers before the calling stream."""
    switch = device.index != current_card()
    caller = torch.cuda.current_stream(device)
    bridge = driver and caller.cuda_stream != 0
    if not switch and not bridge:
        record_stream(caller, x, out, *owners)
        return None
    stack = contextlib.ExitStack()
    try:
        if switch:
            stack.enter_context(torch.cuda.device(device))
        target = caller
        if bridge:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "generated default-stream kernels cannot bridge CUDA graph capture"
                )
            target = torch.cuda.default_stream(device)
            target.wait_stream(caller)
            stack.enter_context(torch.cuda.stream(target))
        record_stream(target, x, out, *owners)

        def finish(result):
            with stack:
                if bridge:
                    try:
                        caller.wait_stream(target)
                    except BaseException:
                        # Even a failed call may already have enqueued writes.
                        try:
                            target.synchronize()
                        except BaseException:
                            torch.cuda.synchronize(device)
                        raise
                    record_stream(caller, result)

        return finish
    except BaseException:
        stack.close()
        raise


def _unwind(finish, error):
    if finish is not None:
        try:
            finish(None)
        except BaseException as cleanup:
            raise error from cleanup


def _bound(bindings, before):
    # Split calls temporarily replace the address table. The packed fast
    # path must wait for the same lock as Composed._apply_native. Hold the
    # native handles here, not the operators that cache this launch.
    handles = sorted(set(bindings), key=id)
    if len(handles) == 1 and before is None:
        handle = handles[0]

        def release(_):
            handle.binding.release()

        def acquire(x, out):
            handle.binding.acquire()
            return release

        return acquire

    def enter(x, out):
        locks = contextlib.ExitStack()
        try:
            for handle in handles:
                locks.enter_context(handle.binding)

            def leave(result):
                with locks:
                    if finish is not None:
                        finish(result)

            finish = None if before is None else before(x, out)
            return leave
        except BaseException:
            locks.close()
            raise

    return enter


def launch(
    steps,
    ishape,
    dtype: torch.dtype,
    device: torch.device,
    passes=None,
    *,
    owners=(),
    bindings=(),
):
    """Kernels applied one after the other to an array of ``ishape`` on
    ``device``.  Each of ``steps`` is a function, its arguments with zeros for
    the addresses of the input and the output, where the output's begin, and
    the output's shape.  ``passes``: see ``passes_launch``."""
    shape = tuple(ishape)
    fast = extension()
    # A line kernel of the CPU is given with the kernel that stands in for it.
    pairs = [
        (fn.line, fn.plain) if hasattr(fn, "line") else (fn, None) for fn, *_ in steps
    ]
    lines = [hasattr(fn, "line") for fn, *_ in steps]
    before = None
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", current_card())
        driver = passes is None and any(_uses_driver(fn) for fn, *_ in steps)
        tensors = tuple(v for v in owners if isinstance(v, torch.Tensor) and v.is_cuda)
        before = functools.partial(_borrow, device, tensors, driver)
    if bindings:
        before = _bound(bindings, before)
    cards = [_card_lines(fn, words, device) for fn, words, *_ in steps]
    if fast is None or any(
        card is None and not isinstance(fn, ctypes._CFuncPtr) or len(words) > MAX_ARGS
        for (fn, _), (_, words, *_), card in zip(pairs, steps, cards, strict=True)
    ):
        return Launch(steps, dtype, device, before)
    clear = error = 0
    settings = host_settings() if device.type == "cpu" else None
    if device.type == "cuda":
        lib = runtime("cuda")
        clear, error = map(
            _address, (lib.mrlang_cuda_clear_error, lib.mrlang_cuda_last_error)
        )
    made = fast.Launch(
        tuple(
            (
                0 if card else _address(fn),
                tuple(w),
                at,
                tuple(o),
                _address(plain) if plain else 0,
                line,
                _address(settings) if line and settings else 0,
                card,
            )
            for (fn, plain), line, (_, w, at, o), card in zip(
                pairs, lines, steps, cards, strict=True
            )
        ),
        shape,
        dtype,
        device.index if device.type == "cuda" else -1,
        {"dtype": dtype, "device": device},
        clear,
        error,
        current_card if device.type == "cuda" else None,
        passes,
    )
    if before is not None:
        if not hasattr(made, "borrow"):  # old packaged extension
            return Launch(steps, dtype, device, before, made)
        made.borrow(before)
    return made


def _stream(device: torch.device) -> tuple:
    """PyTorch's stream now, for the extension: a tuple that begins with 0 for its own,
    and the address of another."""
    return (
        functools.partial(torch._C._cuda_getCurrentStream, device.index),
        lambda: torch.cuda.current_stream(device).cuda_stream,
    )


def _card_lines(fn, words, device: torch.device) -> tuple | None:
    """What starts a line kernel of a card (``_runtime._line_kernel``) without Python,
    None for any other function."""
    lines = getattr(fn, "lines", None)
    if lines is None or device.type != "cuda" or len(words) > MAX_LINE_ARGS:
        return None
    adds, can = ctypes.addressof(_adds(fn.form)), fn.in_place is not None
    return ctypes.addressof(lines), adds, can, *_stream(device), fn


def passes_launch(lib, passes, ishape, oshape, device: torch.device, owners=()):
    """Passes put together for a product, whose place in ``lib`` is ``passes.at``,
    called like a ``launch``: one kernel, and no plain function of its arrays."""
    given = _address(lib.mrlang_lines_any_run), passes.at, passes
    if device.type == "cuda":
        given += (
            _address(lib.mrlang_lines_stream),
            _address(lib.mrlang_lines_ends),
            *_stream(device),
            lambda: _runtime._give_back(),
        )
    # The function here is never called: the step says the shapes.
    step = lib.mrlang_lines_any_run, [0, 0, 0, 0], 2, tuple(oshape)
    return launch(
        [step],
        ishape,
        torch.complex64,
        device,
        given,
        owners=owners,
        bindings=(passes,),
    )


def ready(made, counts, whole, settings, solve):
    """``made``, a ``launch``, for an operator that has run before: the function that
    runs it again, or answers None where the general path has to look.  ``counts``:
    tensors and their versions when it was planned.  ``whole()``: for how many
    seconds it runs in one go with the memory settings of this thread, a ``Carried``, or
    None: not at all; it is kept for so long, but not in a solve (``solve``, a
    ``ContextVar``).  None for it: always.  Answers None where the extension cannot."""
    fast = extension()
    if fast is None or type(made) is not fast.Launch:
        return None
    known, get = torch._C._is_key_in_tls, torch._C._get_obj_in_tls
    given = settings.name, settings.default
    counts = tuple(counts)
    return fast.Ready(made, counts, whole, solve.get, known, get, *given).attempt


IN_PLACE, ADDS = 1, 2  # what a line kernel says it can (`Able`, lines.cuh)


def able(fn: int, words, count: int, settings: int) -> int:
    """What the line kernel at ``fn`` says it can do with these arguments beside
    filling an array nobody reads: ``IN_PLACE``, ``ADDS``."""
    tune = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.c_int)(settings)
    asked = ctypes.CFUNCTYPE(ctypes.c_int, *[ctypes.c_int64] * count)(fn)
    tune(9, 1)
    try:
        said = asked(*words[:count])
    finally:
        tune(9, 0)
    return said & (IN_PLACE | ADDS) if said & 16 else 0


@functools.cache
def _error_state(kind: str) -> tuple[int, int]:
    """The addresses that clear and read a card's error; zeros on a CPU."""
    if kind != "cuda":
        return 0, 0
    lib = runtime(kind)
    return _address(lib.mrlang_cuda_clear_error), _address(lib.mrlang_cuda_last_error)


def record_stream(stream, *given) -> None:
    """Keep CUDA storage borrowed by a raw launch until the stream is done.

    This covers allocator lifetime. The submitting code still orders producers
    before consumers, as it does for PyTorch operations on a side stream.
    """
    for value in given:
        if isinstance(value, torch.Tensor) and value.is_cuda:
            value.record_stream(stream)


def call(fn, *given, kind: str) -> None:
    """A compiled kernel once, with these tensors and integers: for one whose
    arguments differ from call to call."""
    if kind == "cuda":
        card = torch.device("cuda", current_card())
        device = next(
            (v.device for v in given if isinstance(v, torch.Tensor) and v.is_cuda), card
        )
        finish = _borrow(device, given, _uses_driver(fn), None, None)
        try:
            answer = _invoke(fn, given, kind)
        except BaseException as error:
            _unwind(finish, error)
            raise
        if finish is not None:
            finish(None)
        return answer
    return _invoke(fn, given, kind)


def _invoke(fn, given, kind):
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


@functools.cache
def _adds(form) -> ctypes.c_int64:
    """Not 0 once a kernel of this form has asked, as it ran, whether to add to what is
    there.  The extension reads it and writes it."""
    return ctypes.c_int64(0)


class Launch:
    """What the extension's ``Launch`` does, for what is not a plain function
    of pointers and integers, and where there is no extension."""

    def __init__(self, steps, dtype, device, before=None, legacy=None) -> None:
        self.before, self.legacy = before, legacy
        self.stages = [
            (fn, [ctypes.c_int64(w) for w in words], at, tuple(oshape))
            for fn, words, at, oshape in steps
        ]
        self.dtype, self.device = dtype, device
        self.over = [None] * len(self.stages)  # may each write over its input

    def _over(self, i: int, args, shape) -> bool:
        """Whether kernel ``i`` can have its input's array for its output."""
        if self.over[i] is None:
            fn, _, _, oshape = self.stages[i]
            ask = getattr(fn, "in_place", None)
            same = ask is not None and tuple(shape) == oshape
            self.over[i] = same and ask(*args)
        return self.over[i]

    def attempt(self, x: torch.Tensor) -> torch.Tensor | None:
        if self.legacy is not None and self.legacy.takes(x):
            return self.run(x, None)
        return None

    def _added(self, fn, args, out: torch.Tensor) -> bool:
        """Whether the last kernel has added its result to ``out``."""
        form = getattr(fn, "form", None)
        if form is None or not _adds(form).value:
            return False
        with adding(out.device):
            return fn(*args, instead=False)

    def run(
        self,
        x: torch.Tensor,
        out: torch.Tensor | None,
        spend: bool = False,
        add: bool = False,
    ) -> torch.Tensor:
        finish = self.before(x, out) if self.before is not None else None
        try:
            if self.legacy is not None:
                result = self.legacy.run(x, out, spend, add)
            else:
                result = self._submit(x, out, spend, add)
        except BaseException as error:
            _unwind(finish, error)
            raise
        if finish is not None:
            finish(result)
        return result

    def _submit(self, x, out, spend, add):
        cuda = self.device.type == "cuda"
        if cuda:
            lib = runtime("cuda")
            lib.mrlang_cuda_clear_error()
        for i, (fn, words, at, oshape) in enumerate(self.stages):
            args = list(words)
            args[0] = args[1] = ctypes.c_void_p(x.data_ptr())
            y = out if i == len(self.stages) - 1 else None
            if y is not None and add:
                args[at] = args[at + 1] = ctypes.c_void_p(y.data_ptr())
                if self._added(fn, args, y):
                    x = y
                    continue
                y = None
            if y is None and (i > 0 or spend) and self._over(i, args, x.shape):
                y = x
            if y is None:
                y = torch.empty(oshape, dtype=self.dtype, device=self.device)
            args[at] = args[at + 1] = ctypes.c_void_p(y.data_ptr())
            form = getattr(fn, "form", None)
            ask = form is not None and not _adds(form).value
            if ask:
                before, plain = can_add(self.device), LINE_CALLS["plain"]
            fn(*args)
            if ask:
                heard = can_add(self.device)
                if heard and LINE_CALLS["plain"] == plain:
                    _adds(form).value = 1
                if before or heard:  # for whoever asks next
                    heard_again(self.device)
            x = y
        if cuda and (error := lib.mrlang_cuda_last_error().decode()):
            raise RuntimeError(f"mrlang CUDA kernel failed: {error}")
        return x
