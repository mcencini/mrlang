"""Fused steps for the networks used as denoisers, and what puts them into a
network without changing it.

A denoising network spends its time in convolutions, which stay PyTorch's.
Between them, a group norm, its scale and shift from the noise level (FiLM)
and SiLU read and write the activations four or five times; ``group_norm_silu``
does the same in one pass over statistics and one over the rest, forward and
backward.  In training it keeps one array where PyTorch keeps three.

``fused()`` is a context in which any PyTorch network takes that path by itself.
Inside it a group or instance norm is not computed at once but remembered; a
scale, a shift and a SiLU that follow join it, and anything else that looks at
the values has them computed first.  The network's code runs as it is written,
with whatever control flow it has, and nothing is traced or compiled.

The kernels are bartorch's (``src/csrc/ops/groupnorm.cu``, ``attention.cu``, and
``learning/_groupnorm.py``, ``_neighborhood.py``); the gradient of the fused norm,
the CPU version and ``fused()`` are not in bartorch, whose networks call the
fused norm by name and only for inference.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import math

import torch
import torch.autograd.forward_ad as fwAD
import torch.nn.functional as F
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef
from torch.overrides import TorchFunctionMode

from ._autograd import Once
from ._runtime import network_library

__all__ = ["NeighborhoodAttention3d", "group_norm_silu", "neighborhood_attention3d"]

_ELEMENTS = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}
_HALF = (torch.float16, torch.bfloat16)


# --- group norm, scale and shift, SiLU ----------------------------------------


def _rows(t: torch.Tensor | None, ndim: int) -> torch.Tensor | None:
    """``(n, channels)`` or ``(channels,)`` against activations of ``ndim`` axes."""
    if t is None:
        return None
    lead = (1,) if t.dim() == 1 else ()
    return t.float().reshape(*lead, *t.shape, *(1,) * (ndim - 2))


def _in_torch(x, groups, weight, bias, scale, shift, eps, silu):
    """The same arithmetic in PyTorch, statistics in float32."""
    with torch.autocast(x.device.type, enabled=False):
        h = F.group_norm(x.float(), groups, _plain(weight), _plain(bias), eps)
        if scale is not None:
            h = h * (1 + _rows(scale, x.dim()))
        if shift is not None:
            h = h + _rows(shift, x.dim())
        return (F.silu(h) if silu else h).to(x.dtype)


def _plain(t):
    return None if t is None else t.float()


def _channels_last(x: torch.Tensor) -> bool:
    if x.dim() not in (4, 5) or x.is_contiguous() or x.shape[1] > 4096:
        return False
    layout = torch.channels_last if x.dim() == 4 else torch.channels_last_3d
    return x.is_contiguous(memory_format=layout)


def _library(x: torch.Tensor):
    """The compiled module, where it takes ``x``."""
    kind = x.device.type
    if kind == "cpu" and x.dtype == torch.float16:
        return None
    if kind not in ("cpu", "cuda") or x.dtype not in _ELEMENTS or not x.numel():
        return None
    return network_library(kind)


def _pointer(t: torch.Tensor | None):
    return None if t is None else t.data_ptr()


def _settings(x, *tensors):
    """Weights as the kernels take them: float32, contiguous, on the device."""
    n, c = x.shape[:2]
    out = []
    for t in tensors:
        if t is not None:
            t = t.detach().to(x.device, torch.float32)
            t = (t if t.dim() == 1 else t.expand(n, c)).contiguous()
        out.append(t)
    return out


def _check(error) -> None:
    if error:
        raise RuntimeError(f"a fused network step failed: {error.decode()}")


@contextlib.contextmanager
def _stream(device: torch.device):
    with torch.cuda.device(device):
        yield torch.cuda.current_stream(device).cuda_stream


def _forward(lib, x, groups, affine, eps, silu):
    """The step, and the statistics of every group."""
    last = _channels_last(x)
    x = x if last else x.contiguous()
    n, c = x.shape[:2]
    shape = (ctypes.c_int64 * 4)(n, c, x[0, 0].numel(), groups)
    out = torch.empty_like(x)
    stats = torch.empty(n * groups, 2, device=x.device)
    if _is_fake(x):
        return out, stats
    call = (x.data_ptr(), out.data_ptr(), shape, *map(_pointer, affine))
    call = (*call, eps, int(silu), stats.data_ptr())
    if x.is_cuda:
        size = lib.mrlang_cuda_group_norm_workspace(shape)
        room = torch.empty(size, device=x.device)
        with _stream(x.device) as s:
            _check(lib.mrlang_cuda_group_norm(*call, int(last), _ELEMENTS[x.dtype], room.data_ptr(), s))  # fmt: skip # noqa: E501
    else:
        lib.mrlang_cpu_group_norm(*call, int(last), _ELEMENTS[x.dtype], torch.get_num_threads())  # fmt: skip # noqa: E501
    return out, stats


def _backward(x, g, dx, affine, groups, silu, stats, sums, last) -> None:
    """The gradient by ``x``, into ``dx``, and the sums those of the weights take."""
    n, c = x.shape[:2]
    lib = network_library(x.device.type)
    shape = (ctypes.c_int64 * 4)(n, c, x[0, 0].numel(), groups)
    call = (x.data_ptr(), g.data_ptr(), dx.data_ptr(), shape)
    call = (*call, *map(_pointer, affine), int(silu))
    call = (*call, stats.data_ptr(), sums.data_ptr())
    if x.is_cuda:
        size = lib.mrlang_cuda_group_norm_workspace(shape)
        room = torch.empty(size, device=x.device)
        with _stream(x.device) as s:
            _check(lib.mrlang_cuda_group_norm_vjp(*call, int(last), _ELEMENTS[x.dtype], room.data_ptr(), s))  # fmt: skip # noqa: E501
    else:
        lib.mrlang_cpu_group_norm_vjp(*call, int(last), _ELEMENTS[x.dtype], torch.get_num_threads())  # fmt: skip # noqa: E501


def _is_fake(t) -> bool:
    """Whether ``t`` has a shape and no values: ``_reading`` looks at the network."""
    return type(t) is not torch.Tensor and type(t).__name__ == "FakeTensor"


def _is_plain(t) -> bool:
    return type(t) is torch.Tensor or _is_fake(t)


def _norm_again(*given):
    return _forward(*given)[0]


class _Again:
    """An array that was not kept, and what makes it again."""

    def __init__(self, make, *given) -> None:
        self.make, self.given = make, given

    def __call__(self) -> torch.Tensor:
        with torch.no_grad():
            return self.make(*self.given)


class _Lean:
    """While a network is recorded: the result of a norm and its activation is made
    again for the gradient of the convolution that reads it, from the array the norm
    keeps for its own.  That is one pass over it in place of one more array a layer.
    The weights that a convolution casts to half precision are cast again likewise.

    The idea is that of PyTorch's min-cut partitioner (torch/_functorch/partitioners.py:
    recompute what is cheap from what is kept anyway), without a compiler: PyTorch's
    hooks on saved tensors do it, for any network."""

    now: _Lean | None = None

    def __init__(self) -> None:
        self.made: dict = {}
        self._kept: dict[int, int] = {}

    def kept(self, weights) -> int:
        """The bytes PyTorch has kept so far, less the ``weights``."""
        own = {w.untyped_storage()._cdata for w in weights}
        return sum(n for at, n in self._kept.items() if at not in own)

    def _keep(self, t):
        if t.layout == torch.strided:
            held = t.untyped_storage()
            self._kept[held._cdata] = held.nbytes()
        return t

    def note(self, out, again: _Again) -> None:
        held = StorageWeakRef(out.untyped_storage())
        self.made[held.cdata, out.storage_offset()] = held, out.shape, out.stride(), again  # fmt: skip # noqa: E501

    def cast(self, weight):
        """A convolution's weights as autocast would hand them over."""
        kind = weight.device.type
        if not isinstance(weight, nn.Parameter) or weight.dtype != torch.float32:
            return weight
        if not torch.is_autocast_enabled(kind):
            return weight
        dtype = torch.get_autocast_dtype(kind)
        half = weight.to(dtype)
        self.note(half, _Again(weight.detach().to, dtype))
        return half

    def pack(self, t):
        found = None
        if t.layout == torch.strided:
            found = self.made.get((t.untyped_storage()._cdata, t.storage_offset()))
        if found is None:
            return self._keep(t)
        held, shape, stride, again = found
        # Memory is used again, and a network may change an array in place.
        if held.expired() or t._version or (t.shape, t.stride()) != (shape, stride):
            return self._keep(t)
        return again

    @staticmethod
    def unpack(t):
        return t() if isinstance(t, _Again) else t


@contextlib.contextmanager
def lean():
    """A context in which networks are recorded with fewer arrays kept."""
    before, _Lean.now = _Lean.now, _Lean()
    try:
        with torch.autograd.graph.saved_tensors_hooks(_Lean.now.pack, _Lean.unpack):
            yield _Lean.now
    finally:
        _Lean.now = before


@contextlib.contextmanager
def adding(weights, totals: list | None, summed: set, homes: list | None = None):
    """Adds the gradient of each of the ``weights`` to ``totals`` as soon as there is
    one, and hands PyTorch zeros without memory in its place.  It would keep those of
    all weights until the pass is over: as much as the network again (368 MiB for a 3-D
    DRUNet).  The numbers of those added go into ``summed``, and those that are there
    already are left out: a pass that ran out of memory may come again in parts.
    Without ``totals`` they are dropped.  ``homes``: arrays for the first ones, None
    where a gradient may stay where it was made."""

    def add(g, i):
        if totals is not None and i not in summed:
            if totals[i] is not None:
                totals[i].add_(g)
            elif homes is not None and homes[i] is not None:
                totals[i], homes[i] = homes[i].copy_(g), None
            else:
                totals[i] = g
            summed.add(i)
        return g.new_zeros(()).expand_as(g)

    hooks = [
        w.register_hook(functools.partial(add, i=i)) for i, w in enumerate(weights)
    ]
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()


class _GroupNormSilu(Once):
    """The fused step with its gradient: see runtime/group_norm.h."""

    @staticmethod
    def forward(ctx, x, weight, bias, scale, shift, groups, eps, silu):
        x = x if _channels_last(x) else x.contiguous()
        affine = _settings(x, weight, bias, scale, shift)
        out, stats = _forward(network_library(x.device.type), x, groups, affine, eps, silu)  # fmt: skip # noqa: E501
        if _Lean.now is not None:
            lib = network_library(x.device.type)
            _Lean.now.note(out, _Again(_norm_again, lib, x, groups, affine, eps, silu))
        ctx.save_for_backward(x, stats, *affine)
        ctx.like = [None if t is None else t for t in (scale, shift)]
        ctx.like = [None if t is None else (t.shape, t.dtype) for t in ctx.like]
        ctx.groups, ctx.silu = groups, silu
        return out

    @staticmethod
    def backward(ctx, g):
        x, stats, *affine = ctx.saved_tensors
        n, c = x.shape[:2]
        last = _channels_last(x)
        layout = torch.channels_last if x.dim() == 4 else torch.channels_last_3d
        layout = layout if last else torch.contiguous_format
        g = g.to(x.dtype).contiguous(memory_format=layout)
        dx = torch.empty_like(x)
        sums = torch.empty(n, c, 2, device=x.device)
        if not _is_fake(x):
            _backward(x, g, dx, affine, ctx.groups, ctx.silu, stats, sums, last)

        weight, bias, scale, _ = affine
        s0, s1 = sums.unbind(-1)
        needs = ctx.needs_input_grad
        up = 1.0 if scale is None else 1.0 + scale
        out = [dx, None, None, None, None]
        if needs[1]:
            out[1] = (up * s1).sum(0)
        if needs[2]:
            out[2] = (up * s0).sum(0)
        if needs[3]:
            back = s1 if weight is None else weight * s1
            out[3] = back if bias is None else back + bias * s0
        if needs[4]:
            out[4] = s0
        for i, like in zip((3, 4), ctx.like, strict=True):
            if out[i] is not None:  # one scale for all items, or in half precision
                out[i] = out[i].sum_to_size(like[0]).to(like[1])
        return (*out, None, None, None)


def group_norm_silu(
    x: torch.Tensor,
    groups: int,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    *,
    eps: float = 1e-5,
    silu: bool = True,
) -> torch.Tensor:
    """``silu((group_norm(x) * weight + bias) * (1 + scale) + shift)`` in one step.

    ``x`` is ``(n, channels, *spatial)`` in float32, float16 or bfloat16, and the
    result has its shape and type; statistics are in float32.  ``weight`` and
    ``bias`` are ``(channels,)``, ``scale`` and ``shift`` ``(n, channels)`` or
    ``(1, channels)``.  Differentiable once.  Where the compiled step does not
    apply (float16 on the CPU, forward-mode derivatives), PyTorch does the
    same arithmetic.
    """
    if x.shape[1] % groups:
        raise ValueError(f"{x.shape[1]} channels do not split into {groups} groups")
    given = (x, weight, bias, scale, shift)
    lib = _library(x)
    forward_mode = fwAD._current_level >= 0 and any(
        t is not None and fwAD.unpack_dual(t).tangent is not None for t in given
    )
    if lib is None or forward_mode:
        return _in_torch(*_order(given, groups), eps, silu)
    if torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in given
    ):
        return _GroupNormSilu.apply(*given, groups, eps, silu)
    return _forward(lib, x, groups, _settings(x, *given[1:]), eps, silu)[0]


def _order(given, groups):
    return given[0], groups, *given[1:]


# --- a norm that waits for what follows it --------------------------------------


class CannotFuse(RuntimeError):
    """A network hands a pending norm to code that ``fused`` cannot see into."""


#: What can be asked of a pending norm without computing it.
_QUESTIONS = (
    "shape",
    "dtype",
    "device",
    "ndim",
    "is_cuda",
    "layout",
    "is_sparse",
    "requires_grad",
)
_SIZES = {
    torch.Tensor.size,
    torch.Tensor.dim,
    torch.Tensor.numel,
    torch.Tensor.is_floating_point,
    torch.Tensor.is_complex,
    torch.Tensor.__len__,
    torch.is_floating_point,
    torch.is_complex,
    torch.numel,
}
_PRODUCTS = {torch.mul, torch.multiply, torch.Tensor.mul, torch.Tensor.__mul__, torch.Tensor.__rmul__}  # fmt: skip # noqa: E501
_SUMS = {torch.add, torch.Tensor.add, torch.Tensor.__add__, torch.Tensor.__radd__}
_CASTS = {torch.Tensor.float, torch.Tensor.half, torch.Tensor.bfloat16, torch.Tensor.to, torch.Tensor.type, torch.Tensor.type_as}  # fmt: skip # noqa: E501


def _cast(func, args, kwargs) -> torch.dtype | None:
    """The type a cast asks for, where that is all it asks for."""
    named = {
        torch.Tensor.float: torch.float32,
        torch.Tensor.half: torch.float16,
        torch.Tensor.bfloat16: torch.bfloat16,
    }
    if len(args) == 1 and not kwargs:
        return named.get(func)
    if len(args) != 2 or kwargs or func in named:
        return None
    wanted = args[1]
    if isinstance(wanted, torch.dtype):
        return wanted
    if func is torch.Tensor.type_as and isinstance(wanted, torch.Tensor):
        return wanted.dtype
    return None


def _lost(_gradient):
    raise CannotFuse(
        "a gradient reached a normalisation that was not computed yet, through a "
        "custom autograd function that follows it; use fuse=False"
    )


class _Pending(torch.Tensor):
    """``(norm(x) * scale + shift)`` to be computed, or, before the norm, ``x`` to
    be cast to float32."""

    @staticmethod
    def __new__(cls, source, dtype, norm=None, scale=None, shift=None):
        grad = torch.is_grad_enabled()
        made_of = (source, *(norm or ())[1:3], scale, shift)
        needs = grad and any(getattr(t, "requires_grad", False) for t in made_of)
        self = torch.Tensor._make_wrapper_subclass(
            cls, source.shape, dtype=dtype, device=source.device, requires_grad=needs
        )
        self._recording = grad
        self._source, self._norm = source, norm
        self._scale, self._shift = scale, shift
        self._value = None
        if needs:
            # Gradients go to the values, once computed.  One that arrives here
            # comes from code that took this for them, and would be lost.
            with torch._C.DisableTorchFunctionSubclass():
                self.register_hook(_lost)
        return self

    def _compute(self, silu: bool = False) -> torch.Tensor:
        """The values.  Computed once, unless they go through SiLU."""
        if self._value is not None:
            return self._value
        x = self._source
        if self._norm is not None:
            with torch.set_grad_enabled(self._recording):  # as when the norm was called
                x = group_norm_silu(
                    x,
                    *self._norm[:3],
                    None if self._scale is None else self._scale - 1.0,
                    self._shift,
                    eps=self._norm[3],
                    silu=silu,
                )
        if silu:
            return x
        self._value = x.to(super().dtype)
        self._source = None
        return self._value

    def _joined(self, by: torch.Tensor, product: bool) -> _Pending | None:
        """This with one more factor or term, where that is one per item and
        channel; None otherwise."""
        if self._norm is None or self._value is not None:
            return None
        if torch.is_grad_enabled() != self._recording:
            return None
        n, c = self._source.shape[:2]
        if isinstance(by, int | float):
            by = torch.full((1, c), float(by), device=self._source.device)
        elif (
            (_is_plain(by) or type(by) is nn.Parameter)
            and by.dim() == self._source.dim()
            and by.shape[0] in (1, n)
            and by.shape[1] == c
            and math.prod(by.shape[2:]) == 1
            and by.is_floating_point()
        ):
            by = by.reshape(by.shape[:2]).float()
        else:
            return None
        scale, shift = self._scale, self._shift
        if product:
            scale = by if scale is None else scale * by
            shift = None if shift is None else shift * by
        else:
            shift = by if shift is None else shift + by
        with torch._C.DisableTorchFunctionSubclass():
            dtype = self.dtype
        return _Pending(self._source, dtype, self._norm, scale, shift)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = getattr(func, "__name__", "")
        me = args[0] if args else None
        if isinstance(me, _Pending):
            owner = getattr(getattr(func, "__self__", None), "__name__", "")
            if func in _SIZES or (name == "__get__" and owner in _QUESTIONS):
                with torch._C.DisableTorchFunctionSubclass():
                    return func(*args, **kwargs)
            if me._value is None and type(me) is _Pending:
                if name in ("silu", "silu_"):
                    out = me._compute(silu=True)
                    if name == "silu_" or kwargs.get("inplace") or args[1:] == (True,):
                        me._value, me._source = out, None
                    return out
                if func is F.group_norm and me._norm is None:
                    return _remember(*args, **kwargs)
                if func in _CASTS and me._norm is not None:
                    wanted = _cast(func, args, kwargs)
                    if wanted in _ELEMENTS:
                        return _Pending(me._source, wanted, me._norm, me._scale, me._shift)  # fmt: skip # noqa: E501
        if len(args) == 2 and not kwargs and (func in _PRODUCTS or func in _SUMS):
            a, b = args if isinstance(me, _Pending) else args[::-1]
            made = a._joined(b, func in _PRODUCTS) if isinstance(a, _Pending) else None
            if made is not None:
                return made
        args, kwargs = torch.utils._pytree.tree_map_only(
            _Pending, lambda t: t._compute(), (args, kwargs)
        )
        return func(*args, **kwargs)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        # Reached only past __torch_function__: from C++, or inside a custom
        # autograd function, where the values would come without their history.
        raise CannotFuse(
            f"{func} got a normalisation that is not computed yet; use fuse=False"
        )


def _remember(input, num_groups, weight=None, bias=None, eps=1e-5):
    if type(input) is _Doubled:
        input = input._compute()
    source = input._source if isinstance(input, _Pending) else input
    # In half precision the result stays there: the next convolution wants it so.
    with torch._C.DisableTorchFunctionSubclass():
        dtype = input.dtype
    return _Pending(source, dtype, (int(num_groups), weight, bias, float(eps)))


#: Voxels of the larger grid, over all items, from which sums of weights are worth
#: making: their time does not shrink with the grid.  Measured on a processor, 3-D.
_WORTH_SUMMING = 2**15


class _Doubled(_Pending):
    """``x`` with every value repeated along every axis of space, before that is done:
    a convolution that follows does without (``doubled_convolution``)."""

    @staticmethod
    def __new__(cls, source, func, args, kwargs):
        shape = (*source.shape[:2], *(2 * n for n in source.shape[2:]))
        needs = torch.is_grad_enabled() and source.requires_grad
        self = torch.Tensor._make_wrapper_subclass(
            cls, shape, dtype=source.dtype, device=source.device, requires_grad=needs
        )
        self._recording, self._value = torch.is_grad_enabled(), None
        self._source, self._norm, self._make = source, None, (func, args, kwargs)
        if needs:
            with torch._C.DisableTorchFunctionSubclass():
                self.register_hook(_lost)
        return self

    def _compute(self, silu: bool = False) -> torch.Tensor:
        if self._value is None:
            func, args, kwargs = self._make
            with torch.set_grad_enabled(self._recording):
                self._value = func(*args, **kwargs)
            self._source = self._make = None
        return self._value

    def convolved(self, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        """The convolution of it, or None if it has to be computed first."""
        axes = self.dim() - 2
        ones = all(v in (1, (1,) * axes, [1] * axes) for v in (stride, dilation))
        if self._value is not None or isinstance(padding, str) or not ones:
            return None
        if groups != 1 or not isinstance(weight, torch.Tensor):
            return None
        if self.shape[0] * math.prod(self.shape[2:]) < _WORTH_SUMMING:
            return None
        if torch.is_grad_enabled() != self._recording:
            return None
        padding = [padding] * axes if isinstance(padding, int) else list(padding)
        if any(p >= k for p, k in zip(padding * axes, weight.shape[2:], strict=False)):
            return None
        padding = padding * (axes // len(padding))
        return doubled_convolution(self._source, weight, bias, padding)


def _doubles(x, size=None, scale_factor=None, mode="nearest", align_corners=None, recompute_scale_factor=None, antialias=False) -> bool:  # fmt: skip # noqa: E501
    """Whether ``F.interpolate`` of these repeats every value once along every axis."""
    if mode not in ("nearest", "nearest-exact") or not _is_plain(x):
        return False
    if x.dim() not in (4, 5) or not x.is_floating_point() or x.numel() == 0:
        return False
    axes = x.dim() - 2
    if size is not None:
        size = [size] * axes if isinstance(size, int) else list(size)
        return size == [2 * n for n in x.shape[2:]]
    by = scale_factor if isinstance(scale_factor, tuple | list) else [scale_factor]
    return all(v == 2 for v in by)


def _takes(x) -> bool:
    return _is_plain(x) and x.dim() >= 3 and _library(x) is not None


_CONVOLUTIONS = (F.conv2d, F.conv3d, F.conv_transpose2d, F.conv_transpose3d)


_JOINS = (torch.cat, torch.concat, torch.concatenate)


def _alike(parts):
    """What a network joins, in one order of the axes.  PyTorch gives up channels last
    if one part is not, such as the map of the noise level beside the image in a
    DRUNet, and every convolution after it then brings its input into that order and
    its output back: a fifth of the time of a training step on an A40."""
    if not all(_is_plain(t) for t in parts) or not any(map(_channels_last, parts)):
        return parts
    layout = torch.channels_last if parts[0].dim() == 4 else torch.channels_last_3d
    return [t.contiguous(memory_format=layout) for t in parts]


class _Fused(TorchFunctionMode):
    """Turns the norms of a network into pending ones; see ``fused``."""

    def __init__(self) -> None:
        super().__init__()
        self.norms = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        x = args[0] if args else None
        if func is F.group_norm and (_takes(x) or isinstance(x, _Pending)):
            self.norms += 1
            if isinstance(x, _Pending) and x._norm is not None:
                x = x._compute()
            return _remember(x, *args[1:], **kwargs)
        if func is F.instance_norm and _takes(x):
            made = self._instance(*args, **kwargs)
            if made is not None:
                self.norms += 1
                return made
        if func is F.interpolate and _doubles(*args, **kwargs):
            return _Doubled(x, func, args, kwargs)
        if func in (F.conv2d, F.conv3d) and type(x) is _Doubled:
            made = x.convolved(*args[1:], **kwargs)
            if made is not None:
                return made
        if func in _CASTS and _is_plain(x) and x.dtype in _HALF:
            # Diffusion networks cast to float32 for the norm and back after it.
            if x.dim() >= 4 and _cast(func, args, kwargs) == torch.float32:
                if _library(x) is not None:
                    return _Pending(x, torch.float32)
        if _Lean.now is not None and func in _CONVOLUTIONS and len(args) > 1:
            args = (x, _Lean.now.cast(args[1]), *args[2:])
        if func in _JOINS and isinstance(x, tuple | list):
            args = (_alike(x), *args[1:])
        if func is F.conv3d and _left_slow(x):
            return _conv3d(func, *args, **kwargs)
        if func is F.scaled_dot_product_attention:
            return self._attend(func, *args, **kwargs)
        if func is F.linear and x.dim() == 2 and torch.is_autocast_enabled(x.device.type):  # fmt: skip # noqa: E501
            # What a network computes from its noise level and labels: small, and
            # everything depends on it, so it stays in float32.
            if x.dtype in _ELEMENTS and args[1].dtype == torch.float32:
                with torch.autocast(x.device.type, enabled=False):
                    return func(x.float(), *args[1:], **kwargs)
        return func(*args, **kwargs)

    @staticmethod
    def _instance(input, running_mean=None, running_var=None, weight=None, bias=None, use_input_stats=True, momentum=0.1, eps=1e-5):  # fmt: skip # noqa: E501
        if not use_input_stats or running_mean is not None:
            return None
        return _remember(input, input.shape[1], weight, bias, eps)

    @staticmethod
    def _attend(func, query, key, value, attn_mask=None, *args, **kwargs):
        """Queries, keys and values as the fused attention kernels take them, dense and
        with an axis of heads: otherwise PyTorch falls back to one that writes all
        weights out, in float32 (mri2qmap ``models/unet.py``, ``_attend``)."""
        three = (query, key, value)
        if not all(_is_plain(t) and _on_card(t) for t in three):
            return func(*three, attn_mask, *args, **kwargs)
        heads = all(t.dim() == 3 for t in three)
        if heads:
            three = [t[:, None] for t in three]
            if attn_mask is not None and attn_mask.dim() == 3:
                attn_mask = attn_mask[:, None]
        out = func(*[t.contiguous() for t in three], attn_mask, *args, **kwargs)
        return out[:, 0] if heads else out


def _left_slow(x) -> bool:
    """Whether PyTorch would run a 3-D convolution of ``x`` by matrix products on
    unfolded copies: on the CPU in float32 it leaves oneDNN out for a single image
    whose first axes multiply to 20480 or less (``use_mkldnn`` in its
    ``aten/src/ATen/native/Convolution.cpp``), such as patches of 32 and the deep
    levels of a UNet.  oneDNN is up to ten times as fast there."""
    return (
        _is_plain(x)
        and x.device.type == "cpu"
        and x.dtype == torch.float32
        and x.dim() == 5
        and x.shape[0] == 1
        and 0 < math.prod(x.shape[1:4]) <= 20480
        and x.shape[4] > 0
        and not torch.is_grad_enabled()
        and not torch.is_autocast_enabled("cpu")
        and torch.backends.mkldnn.is_available()
        and not hasattr(x, "fake_mode")  # _reading.py: oneDNN takes no array of theirs
    )


def _conv3d(func, input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    if isinstance(padding, str) or weight.dtype != torch.float32:
        return func(input, weight, bias, stride, padding, dilation, groups)
    stride, padding, dilation = (
        [v] * 3 if isinstance(v, int) else list(v) * (3 // len(v))
        for v in (stride, padding, dilation)
    )
    return torch.mkldnn_convolution(input, weight, bias, padding, stride, dilation, groups)  # fmt: skip # noqa: E501


def _on_card(t: torch.Tensor) -> bool:
    return t.is_cuda


def fused() -> _Fused:
    """A context in which networks use the fused steps of this module."""
    return _Fused()


def computed(out):
    """A network's output, with a norm it may end on computed."""
    return torch.utils._pytree.tree_map_only(_Pending, lambda t: t._compute(), out)


# --- a grid doubled and then convolved ---------------------------------------------


def _summed(weight: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The weights of the transposed convolution that ``doubled_convolution`` runs."""
    if weight.dtype in _HALF:  # rounded once, after the sums
        weight = weight.float()
    axes = weight.dim() - 2
    for axis in range(axes):
        before = [0] * (2 * axes)
        after = list(before)
        before[2 * axis], after[2 * axis + 1] = 1, 1
        weight = F.pad(weight, before) + F.pad(weight, after)
    made = weight.flip(tuple(range(2, 2 + axes))).transpose(0, 1)
    return made.to(dtype).contiguous()


def doubled_convolution(x, weight, bias=None, padding=0) -> torch.Tensor:
    """``conv(interpolate(x, scale_factor=2, mode="nearest"), weight)`` without the
    larger grid.  Values in a cell of two along every axis are equal, so weights that
    fall into one cell can be added first: 3 weights along an axis become 2 for every
    voxel, 8 in place of 27 in 3-D.  Which two depends on whether the voxel is even or
    odd, and that is a transposed convolution with stride 2 and one more weight."""
    axes, kind = weight.dim() - 2, weight.device.type
    padding = [padding] * axes if isinstance(padding, int) else list(padding)
    over = [k - 1 - p for k, p in zip(weight.shape[2:], padding, strict=True)]
    run = F.conv_transpose3d if axes == 3 else F.conv_transpose2d
    dtype = weight.dtype
    if dtype == torch.float32 and torch.is_autocast_enabled(kind):
        dtype = torch.get_autocast_dtype(kind)
    made = _summed(weight, dtype)
    if _Lean.now is not None and dtype != weight.dtype:
        _Lean.now.note(made, _Again(_summed, weight.detach(), dtype))
    return run(x, made, bias, stride=2, padding=over)


# --- neighbourhood attention ------------------------------------------------------

_CHANNELS = (8, 16, 32, 64)
_MAX_WINDOW = 9


def _starts(n: int, window: int, device) -> torch.Tensor:
    """First voxel of each voxel's window, shifted inwards at the edges."""
    return (torch.arange(n, device=device) - window // 2).clamp(0, n - window)


def _neighbours(extent, window: int, device) -> torch.Tensor:
    """``(voxels, window^3)``: the neighbours of each voxel, z-major."""
    nz, ny, nx = extent
    offsets = torch.arange(window, device=device)
    z = (_starts(nz, window, device)[:, None] + offsets)[:, None, None, :, None, None]
    y = (_starts(ny, window, device)[:, None] + offsets)[None, :, None, None, :, None]
    x = (_starts(nx, window, device)[:, None] + offsets)[None, None, :, None, None, :]
    return ((z * ny + y) * nx + x).reshape(nz * ny * nx, window**3)


def _attend_in_torch(q, k, v, extent, window, bias, heads):
    index = _neighbours(extent, window, q.device)
    scale = q.shape[-1] ** -0.5
    logits = torch.einsum("gvc,gvmc->gvm", q.float() * scale, k[:, index].float())
    if bias is not None:
        logits = logits + bias.float().repeat(q.shape[0] // heads, 1)[:, None, :]
    weights = logits.softmax(-1)
    return torch.einsum("gvm,gvmc->gvc", weights, v[:, index].float()).to(q.dtype)


def _attention_pass(name: str, first, second, out, extent, window: int):
    groups, _, channels = second.shape
    shape = (ctypes.c_int64 * 5)(groups, *extent, channels)
    fn = getattr(network_library("cuda"), f"mrlang_cuda_attention_{name}")
    with _stream(second.device) as s:
        _check(fn(first.data_ptr(), second.data_ptr(), out.data_ptr(), shape, window, _ELEMENTS[second.dtype], s))  # fmt: skip # noqa: E501
    return out


class _Attend(Once):
    """Neighbourhood attention through the CUDA passes, and its gradient."""

    @staticmethod
    def _gather_dot(a, b, extent, window):
        out = torch.empty(*a.shape[:2], window**3, device=a.device)
        return _attention_pass("gather_dot", a, b, out, extent, window)

    @staticmethod
    def forward(ctx, q, k, v, bias, extent, window, heads):
        scale = q.shape[-1] ** -0.5
        qs = (q * scale).contiguous()
        k, v = k.to(q.dtype).contiguous(), v.to(q.dtype).contiguous()
        logits = _Attend._gather_dot(qs, k, extent, window)
        if bias is not None:
            by_head = logits.view(-1, heads, *logits.shape[1:])
            by_head.add_(bias.float()[None, :, None, :])
        weights = logits.softmax(-1)
        out = torch.empty_like(v)
        _attention_pass("gather_sum", weights, v, out, extent, window)
        ctx.save_for_backward(qs, k, v, weights)
        ctx.extent, ctx.window, ctx.heads, ctx.scale = extent, window, heads, scale
        ctx.bias = None if bias is None else bias.dtype
        return out

    @staticmethod
    def backward(ctx, g):
        qs, k, v, weights = ctx.saved_tensors
        how = ctx.extent, ctx.window
        g = g.to(qs.dtype).contiguous()
        by = _Attend._gather_dot(g, v, *how)
        by = weights * (by - (by * weights).sum(-1, keepdim=True))
        dq = _attention_pass("gather_sum", by, k, torch.empty_like(k), *how) * ctx.scale
        dk = _attention_pass("scatter_sum", by, qs, torch.empty_like(qs), *how)
        dv = _attention_pass("scatter_sum", weights, g, torch.empty_like(g), *how)
        d_bias = None
        if ctx.bias is not None:
            d_bias = by.view(-1, ctx.heads, *by.shape[1:]).sum((0, 2)).to(ctx.bias)
        return dq, dk, dv, d_bias, None, None, None


def neighborhood_attention3d(q, k, v, window: int = 5, bias=None) -> torch.Tensor:
    """Attention of each voxel over the ``window^3`` voxels around it.

    ``q``, ``k`` and ``v`` are ``(n, heads, z, y, x, channels)``.  At the edges the
    window shifts inwards, so every voxel has as many neighbours.  ``bias``,
    ``(heads, window^3)``, is added to the logits.  On a card with 8, 16, 32 or 64
    channels per head, memory is linear in the volume; elsewhere PyTorch writes
    every neighbourhood out.
    """
    window = int(window)
    if window < 1 or window % 2 == 0 or window > _MAX_WINDOW:
        raise ValueError(f"window is odd and at most {_MAX_WINDOW}, not {window}")
    if q.dim() != 6 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("q, k and v are (n, heads, z, y, x, channels), all alike")
    n, heads, nz, ny, nx, channels = q.shape
    extent = (nz, ny, nx)
    if min(extent) < window:
        raise ValueError(f"every extent is at least the window ({window}): {extent}")
    if bias is not None and tuple(bias.shape) != (heads, window**3):
        raise ValueError(f"bias is (heads, window^3) = ({heads}, {window**3})")
    flat = [t.reshape(n * heads, nz * ny * nx, channels) for t in (q, k, v)]
    compiled = (
        q.is_cuda
        and channels in _CHANNELS
        and q.dtype in _ELEMENTS
        and network_library("cuda") is not None
    )
    attend = _Attend.apply if compiled else None
    if attend is None:
        out = _attend_in_torch(*flat, extent, window, bias, heads)
    else:
        out = attend(*flat, bias, extent, window, heads)
    return out.reshape(q.shape)


class NeighborhoodAttention3d(nn.Module):
    """Multi-head attention of each voxel over a window, on ``(n, channels, z, y,
    x)``: bartorch's module, with the same parameters.  Its cost grows with the
    volume, that of full attention with its square."""

    def __init__(self, channels: int, heads: int | None = None, *, window: int = 5):
        super().__init__()
        heads = max(channels // 16, 1) if heads is None else int(heads)
        if channels % heads:
            raise ValueError(f"{channels} channels do not split into {heads} heads")
        self.heads, self.window = heads, int(window)
        self.qkv = nn.Conv3d(channels, 3 * channels, 1)
        self.project = nn.Conv3d(channels, channels, 1)
        self.bias = nn.Parameter(torch.zeros(heads, self.window**3))
        nn.init.trunc_normal_(self.bias, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, nz, ny, nx = x.shape
        q, k, v = (
            self.qkv(x)
            .reshape(n, 3, self.heads, c // self.heads, nz, ny, nx)
            .permute(1, 0, 2, 4, 5, 6, 3)
        )
        made = neighborhood_attention3d(q, k, v, self.window, self.bias)
        return self.project(made.permute(0, 1, 5, 2, 3, 4).reshape(n, c, nz, ny, nx))
