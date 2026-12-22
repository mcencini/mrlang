"""Applying an operator to PyTorch tensors: plan, kernels, gradients.

A plan is a list of steps, each one precompiled kernel.  When the whole
operator's form is in the shipped catalog the plan is a single fused kernel;
otherwise it is one kernel per elementary factor, and ``LinearOperator.plan`` says so.
"""

from __future__ import annotations

import ctypes
import dataclasses

import torch

from ._linop import LinearOperator, form
from ._linop import _Compose as _compose
from ._runtime import cpu_level, jit_enabled, kernel, runtime


class MissingKernel(RuntimeError):
    """No precompiled kernel covers an operator on this device."""


@dataclasses.dataclass
class Step:
    op: LinearOperator
    fn: object
    weights: list


@dataclasses.dataclass
class Plan:
    steps: list[Step]
    fused: bool
    note: str = ""


def _step(op: LinearOperator, device: torch.device, dtype: torch.dtype) -> Step | None:
    text, weights = form(op, device=device, dtype=dtype)
    fn = kernel(text, op._even(), device.type, double=dtype == torch.complex128)
    return Step(op, fn, weights) if fn is not None else None


def _native(op: LinearOperator) -> bool:
    return getattr(op, "_native", False)


def _plan(
    op: LinearOperator, device: torch.device, dtype: torch.dtype = torch.complex64
) -> Plan:
    cache = op.__dict__.setdefault("_plans", {}).setdefault(dtype, {})
    kind = device.type
    double = dtype == torch.complex128
    if device not in cache and any(_native(f) for f in op._factors()):
        # Library transforms (the NUFFT) are steps of their own; the compiled
        # factors between them are planned, and fused, as usual.
        steps: list[Step] = []
        run: list[LinearOperator] = []  # in order of application

        def flush() -> None:
            if run:
                sub = run[0] if len(run) == 1 else _compose(list(reversed(run)))
                steps.extend(_plan(sub, device, dtype).steps)
                run.clear()

        order = list(reversed(op._factors()))  # in order of application
        # A coil-map product next to the NUFFT joins it where the library can
        # apply the maps inside its own passes (cuFINUFFT).
        if dtype == torch.complex64 and device.type == "cuda":
            from ._nufft import _SenseNUFFT

            i = 0
            while i + 1 < len(order):
                fused = _SenseNUFFT.match(order[i], order[i + 1], device)
                if fused is not None:
                    order[i : i + 2] = [fused]
                i += 1
        for f in order:
            if _native(f):
                flush()
                steps.append(Step(f, None, []))
            else:
                run.append(f)
        flush()
        cache[device] = Plan(steps, fused=False)
    if device not in cache:
        whole = _step(op, device, dtype)
        if whole is not None:
            cache[device] = Plan([whole], fused=True)
        else:
            order = list(reversed(op._factors()))  # order of application
            if len(order) == 1:
                missing = op
                steps = [None]
            else:
                # The longest runs of consecutive factors the catalog holds
                # as one kernel, taken greedily from the first factor on.
                steps, i, missing = [], 0, None
                while i < len(order):
                    for j in range(len(order) if i else len(order) - 1, i, -1):
                        run = order[i:j]
                        sub = run[0] if len(run) == 1 else _compose(list(reversed(run)))
                        step = _step(sub, device, dtype)
                        if step is not None:
                            steps.append(step)
                            i = j
                            break
                    else:
                        missing = order[i]
                        steps.append(None)
                        break
            if missing is not None:
                if double:
                    raise MissingKernel(
                        f"no double-precision {kind} kernel for {missing!r}. mrlang computes in single precision "  # noqa: E501
                        "by default and ships no double kernels: build them with `tools/build_kernels.py "  # noqa: E501
                        "--double`, set MRLANG_JIT=1, or pass complex64 data."
                    )
                raise MissingKernel(
                    f"no precompiled {kind} kernel for {missing!r}. Add its form to tools/build_kernels.py, "  # noqa: E501
                    "or set MRLANG_JIT=1 to compile it on this machine (needs LLVM 18)."
                )
            pieces = sum(len(s.op._factors()) > 1 for s in steps)
            cache[device] = Plan(
                steps,
                fused=False,
                note="this composition is not in the kernel catalog as a whole, so it runs as "  # noqa: E501
                + (
                    "the largest fused pieces the catalog holds"
                    if pieces
                    else "its factors one after the other, without fusion"
                ),
            )
    return cache[device]


def describe(op: LinearOperator, device: torch.device) -> str:
    kind = device.type
    plan = _plan(op, device)
    where = f"{kind} [{cpu_level()}]" if kind == "cpu" else kind
    head = f"{op!r} on {where}: " + (
        "1 fused kernel" if plan.fused else f"{len(plan.steps)} kernels in sequence"
    )
    lines = [head] + [
        f"  {i + 1}. {s.op!r}"
        + (
            f"  [{getattr(s.op, '_label', None) or ('cuFINUFFT' if kind == 'cuda' else 'FINUFFT')}]"  # noqa: E501
            if _native(s.op)
            else (
                ""
                if s.op._even()
                else "  [odd FFT size: centered with phase weights, still fused]"
            )
        )
        for i, s in enumerate(plan.steps)
    ]
    if plan.note:
        lines.append(f"  note: {plan.note}")
    from . import _stream

    lines += _stream.explain(op, device)
    if jit_enabled():
        lines.append(
            "  note: MRLANG_JIT is on; missing forms are compiled on this machine"
        )
    return "\n".join(lines)


def _memref(t: torch.Tensor) -> list:
    """The C arguments of an MLIR memref: two pointers, offset, sizes, strides."""
    ptr = ctypes.c_void_p(t.data_ptr())
    return [ptr, ptr, ctypes.c_int64(0)] + [
        ctypes.c_int64(n) for n in (*t.shape, *t.stride())
    ]


def _run(op: LinearOperator, x: torch.Tensor) -> torch.Tensor:
    kind = x.device.type
    # Single precision unless the data is double: double is an opt-in.
    dtype = (
        torch.complex128
        if x.dtype in (torch.complex128, torch.float64)
        else torch.complex64
    )
    from . import _stream

    streamed = _stream.run(op, x, _run)
    if streamed is not None:
        return streamed
    plan = _plan(op, x.device, dtype)
    x = x.to(dtype).contiguous()
    if any(_native(s.op) for s in plan.steps):
        if dtype != torch.complex64:
            raise NotImplementedError(
                "the non-uniform FFT is built in single precision only"
            )
        for step in plan.steps:
            x = step.op._apply_native(x) if _native(step.op) else _run(step.op, x)
        return x
    calls = []
    for step in plan.steps:
        # The weights of a step do not change: their C arguments are made once.
        wargs = step.__dict__.get("_wargs")
        if wargs is None:
            wargs = []
            for w in step.weights:
                if isinstance(w, torch.Tensor) and w.device != x.device:
                    raise ValueError(
                        f"the input is on {x.device} but a weight of the operator is on {w.device}"  # noqa: E501
                    )
                wargs += (
                    _memref(w) if isinstance(w, torch.Tensor) else [ctypes.c_int64(w)]
                )
            step.__dict__["_wargs"] = wargs
        out = torch.empty(step.op.oshape, dtype=dtype, device=x.device)
        # x is kept alive until the call
        calls.append((step.fn, _memref(x) + wargs + _memref(out), x))
        x = out
    if kind == "cpu":
        for fn, args, _ in calls:
            fn(*args)
        return x
    lib = runtime("cuda")
    # Make this tensor's card the current one for the driver calls.
    with torch.cuda.device(x.device):
        lib.mrlang_cuda_clear_error()
        for fn, args, _ in calls:
            fn(*args)
        error = lib.mrlang_cuda_last_error().decode()
    if error:
        raise RuntimeError(f"mrlang CUDA kernel failed: {error}")
    return x


class _Apply(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, op):
        ctx.op = op
        return _run(op, x)

    @staticmethod
    def backward(ctx, grad):
        # For y = A x and a real loss, the gradient with respect to x in
        # PyTorch's convention is A^H applied to the gradient with respect to y.
        return _Apply.apply(grad, ctx.op.H), None


def apply(op: LinearOperator, x: torch.Tensor) -> torch.Tensor:
    if tuple(x.shape) != tuple(op.ishape):
        raise ValueError(f"{op!r} applied to a tensor of shape {tuple(x.shape)}")
    return _Apply.apply(x, op)
