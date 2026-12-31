"""Signal models fitted voxel by voxel, with the amplitude in closed form.

The loop, its small linear systems and the derivatives at the solution are in C++
(runtime/varpro.h).  Here are the models it calls."""

from __future__ import annotations

import ctypes
import math
import operator

import torch

from ._autograd import Once
from ._model import SignalModel
from ._native import Pool, _run
from ._nlop import NonlinearOperator
from ._sequences import SequenceModel

UNKNOWNS = 16  # in a voxel, besides the amplitude
_EVALUATE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int32)
_i64, _ptr = ctypes.c_int64, ctypes.c_void_p


class _Signal(ctypes.Structure):
    _fields_ = [
        *((n, _ptr) for n in ("s", "J")),
        *((n, _i64) for n in ("s_row", "J_row", "J_column")),
        *((n, _ptr) for n in ("packed", "slopes", "turn")),
        ("at", ctypes.c_int32 * (UNKNOWNS + 2)),
    ]


class _Fit(ctypes.Structure):
    _fields_ = [
        *((n, _i64) for n in ("voxels", "rows", "iters")),
        ("y", _ptr),
        ("y_row", _i64),
        *((n, _ptr) for n in ("p0", "p")),
        ("apart", _i64),
        *((n, _ptr) for n in ("trial", "g", "H", "cost", "mu", "size", "a")),
        ("now", _Signal),
        ("evaluate", _EVALUATE),
        ("context", _ptr),
        *((n, ctypes.c_int32) for n in ("unknowns", "sums")),
        ("lam", ctypes.c_float),
    ]


class _Implicit(ctypes.Structure):
    _fields_ = [
        *((n, _i64) for n in ("voxels", "rows")),
        ("y", _ptr),
        *((n, _i64) for n in ("y_row", "apart")),
        *((n, _ptr) for n in ("p0", "p", "a")),
        ("now", _Signal),
        *((n, _ptr) for n in ("gp", "ga", "gy", "g0", "dy", "d0", "dp", "da")),
        ("unknowns", ctypes.c_int32),
        ("lam", ctypes.c_float),
    ]


def varpro(
    model: NonlinearOperator,
    images: torch.Tensor,
    x0: torch.Tensor,
    *,
    iters: int = 10,
    lam: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit a signal model to an image series, voxel by voxel, with the complex
    amplitude solved in closed form (variable projection).

    ``images`` is ``(contrasts, *spatial)``.  ``model`` is a compiled sequence
    model, whose amplitude entry in ``x0`` is ignored, or a ``SignalModel``
    predicting the series for unit amplitude (for BlochSim, a
    ``ModelOperator`` with ``amplitude=False``).  A signal is linear in its
    amplitude, so for any parameters the best one per voxel is ``a = <s, y> /
    <s, s>`` where the signal is nonzero. This requires image-domain
    residuals that separate over voxels and an unrestricted amplitude.
    Encoded data, shared amplitudes and amplitude penalties generally need
    a coupled fit.

    Each voxel's step is a small system solved directly, with a damping of
    its own that grows when a step does not reduce the misfit (Levenberg and
    Marquardt), so a voxel with a poor start does not disturb the others.
    ``lam`` adds ``lam ||x - x0||^2``, relative to a signal of unit norm.
    Returns the parameters and the amplitude map, differentiable by the
    images and ``x0`` in both of PyTorch's modes as ``gauss_newton`` is, with
    one small Gauss-Newton solve per voxel. This assumes a locally
    identifiable solution and omits residual curvature and derivatives
    of the finite iteration trace.
    """
    compiled = isinstance(model, SequenceModel)
    if not compiled and not isinstance(model, SignalModel):
        raise TypeError("varpro requires a voxelwise SignalModel or SequenceModel")
    iters = operator.index(iters)
    if not 0 <= iters < (1 << 63) - 1:
        raise ValueError("iters must be a nonnegative iteration count")
    lam = float(lam)
    rounded = ctypes.c_float(lam).value
    if lam < 0 or not math.isfinite(rounded) or (lam != 0 and rounded == 0):
        raise ValueError("lam must be nonnegative and representable in float32")
    if images.device != x0.device:
        raise ValueError("images and x0 must be on the same device")
    if not images.ndim or not x0.ndim or not images.numel() or not x0.numel():
        raise ValueError("varpro requires nonempty images and unknowns")
    spatial = images.shape[1:]
    if compiled:
        if images.shape != model.oshape or x0.shape != model.ishape:
            raise ValueError(
                f"sequence expects images {model.oshape} and x0 {model.ishape}"
            )
    elif x0.is_complex():
        raise ValueError("SignalModel requires real parameters")
    elif x0.shape[:-1] != spatial:
        raise ValueError(
            f"images of {tuple(images.shape)}, contrasts first, and unknowns of "
            f"{tuple(x0.shape)} do not have the same voxels"
        )
    unknowns = x0.shape[0] - 1 if compiled else x0.shape[-1]
    if unknowns < 1:
        raise ValueError("varpro needs at least one unknown besides amplitude")
    if unknowns > UNKNOWNS:
        raise ValueError(f"{unknowns} unknowns in a voxel, more than {UNKNOWNS}")
    if compiled:
        p0 = x0[:-1].real.reshape(unknowns, -1)
    else:
        p0 = torch.movedim(x0, -1, 0).reshape(unknowns, -1)
    y = images.reshape(images.shape[0], -1)
    dense, found = PerVoxel(model, spatial), None
    if torch.is_grad_enabled() and model._learned():
        with torch.no_grad():
            x, a = found = _Varpro.apply(y, p0, dense, iters, lam, None)
        if compiled:
            at, a = torch.cat([x.to(a.dtype), torch.ones_like(a)[None]]), a[None]
            at = at.reshape(x0.shape)
        else:
            at = torch.movedim(x.reshape(-1, *spatial), 0, -1)
        s = a.reshape(-1) * model(at).reshape(len(y), -1)
        y = y + (s.detach() - s)
    x, a = _Varpro.apply(y, p0, dense, iters, lam, found)
    if compiled:
        out = torch.cat([x.to(torch.complex64), a[None]])
        return out.reshape(x0.shape), a.reshape(spatial)
    return torch.movedim(x.reshape(-1, *spatial), 0, -1), a.reshape(spatial)


class PerVoxel:
    """A model's signal at unit amplitude and its derivatives, a chunk of voxels at a
    time."""

    def __init__(self, model: NonlinearOperator, spatial: tuple[int, ...]) -> None:
        self.model, self.spatial = model, spatial
        self.compiled = isinstance(model, SequenceModel)
        #: Whether a kernel gives their inner products without storing them.
        self.sums = self.compiled and model._sums()

    def chunks(self, p: torch.Tensor, fit: bool = False) -> list[slice]:
        """The voxels in parts, for one evaluation each or for a ``fit``."""
        if fit and self.sums:
            k = p.shape[0]
            products, matrix = (k + 2) * (k + 3) // 2, k * (k + 1) // 2
            each = 8 * products + 4 * (4 * k + matrix + 8)
            if p.device.type == "cpu":
                # With the data 8 MiB, which stay in the cache from one iteration to
                # the next: a fifth of the time less than with four times as many.
                each = 2 * (each + 8 * self.model.rows)
            return self.model._slabs(p.device, each)
        if self.compiled:
            return self.model._slabs(p.device)
        return [slice(0, p.shape[1])]

    def signal(self, now: _Signal, p: torch.Tensor, c: slice, rows: int):
        """Points ``now`` to the signal and its derivatives at ``p (unknowns, V)``,
        the voxels ``c``.  Returns what has to be kept meanwhile."""
        if self.compiled:
            q = torch.cat([p, torch.ones_like(p[:1])]).to(torch.complex64)
            J = self.model._simulate(q, True, c, True)
            s = J[:, -1]
        else:
            p = torch.movedim(p.reshape(-1, *self.spatial), 0, -1)
            s, J = self.model._dense(p)
            # The native loop indexes these pointers with dimensions supplied
            # by images and x0. Validate every callback, including the pullback.
            k = p.shape[-1]
            if s.shape != (rows, *self.spatial) or J.shape != (rows, k, *self.spatial):
                raise ValueError(
                    f"expected signal {(rows, *self.spatial)} and Jacobian "
                    f"{(rows, k, *self.spatial)}, got {tuple(s.shape)} "
                    f"and {tuple(J.shape)}"
                )
            if any(t.device != p.device or t.dtype != torch.complex64 for t in (s, J)):
                raise ValueError(
                    "expected complex64 signal and Jacobian on x0's device"
                )
            s = s.reshape(rows, -1).resolve_conj().contiguous()
            J = J.reshape(rows, k, -1).resolve_conj().contiguous()
        now.s, now.s_row = s.data_ptr(), s.stride(0)
        now.J, now.J_row, now.J_column = J.data_ptr(), J.stride(0), J.stride(1)
        return s, J

    def products(self, now: _Signal, p, y, amplitude, derivatives: bool, c: slice):
        """Points ``now`` to the inner products of the signal, its derivatives and
        ``amplitude * signal - y``."""
        x = torch.cat([p.to(y.dtype), amplitude[None]])
        packed, at, slopes, turn = self.model._packed(x, y, derivatives, c)
        slopes = torch.stack(slopes).to(p.dtype) if slopes else None
        if turn is not None:
            turn = turn.to(y.dtype).resolve_conj().contiguous()
        now.packed, now.at[: len(at)] = packed.data_ptr(), at
        now.slopes = None if slopes is None else slopes.data_ptr()
        now.turn = None if turn is None else turn.data_ptr()
        return packed, slopes, turn

    def fit(self, y, p0, x, a, c: slice, iters: int, lam: float) -> None:
        """Fits the voxels ``c`` of ``y (rows, V)`` from ``p0`` on, into ``x`` and
        ``a``."""
        y, p0, x, a = (t[..., c] for t in (y, p0, x, a))
        unknowns, voxels = x.shape
        trial, g = x.new_empty(2, unknowns, voxels)
        H = x.new_empty(unknowns * (unknowns + 1) // 2, voxels)
        cost, mu, size = x.new_empty(3, voxels)
        pool, held = Pool([a]), []

        def evaluate(_context, derivatives: int) -> int:
            held.clear()  # its memory is for what comes now

            def call():
                if self.sums:
                    given = trial, y, a * size, bool(derivatives), c
                    held.extend(self.products(run.now, *given))
                else:
                    held.extend(self.signal(run.now, trial, c, len(y)))

            return pool.guard(call)

        run = _Fit(voxels, len(y), iters, y.data_ptr(), y.stride(0))
        run.p0, run.p, run.apart = p0.data_ptr(), x.data_ptr(), x.stride(0)
        run.trial, run.g, run.H = trial.data_ptr(), g.data_ptr(), H.data_ptr()
        run.cost, run.mu, run.size = (t.data_ptr() for t in (cost, mu, size))
        run.a, run.evaluate = a.data_ptr(), _EVALUATE(evaluate)
        run.unknowns, run.sums, run.lam = unknowns, self.sums, lam
        _run("varpro", pool, run)
        run.evaluate = _EVALUATE()  # which holds this function's variables


class _Varpro(Once):
    """Per voxel, ``min |a s(p) - y|^2 + lam |y|^2 |p - p0|^2``: its normal
    equations at the solution give the derivatives, one small solve each."""

    @staticmethod
    def forward(ctx, y, p0, dense, iters, lam, found):
        ctx.real = not y.is_complex()
        y = y.detach().to(torch.complex64).resolve_conj().contiguous()
        p0 = p0.detach().to(torch.float32).contiguous()
        if found is not None:
            x, a = (v.clone() for v in found)
        else:
            x = torch.empty_like(p0)
            a = torch.empty(y.shape[1], dtype=torch.complex64, device=y.device)
            for c in dense.chunks(x, fit=True):
                dense.fit(y, p0, x, a, c, iters, lam)
        ctx.dense, ctx.lam = dense, lam
        ctx.save_for_backward(y, p0, x, a)
        ctx.save_for_forward(y, p0, x, a)
        return x, a

    @staticmethod
    def _along(ctx, back: bool, **given):
        """The pass of runtime/varpro.h on arrays whose last axis is the voxels."""
        y, p0, x, a = (t.detach() for t in ctx.saved_tensors)
        for c in ctx.dense.chunks(x):
            run = _Implicit(0, len(y), None, y.stride(0), x.stride(0))
            for name, t in dict(y=y, p0=p0, p=x, a=a, **given).items():
                if t is not None:
                    setattr(run, name, t[..., c].data_ptr())
            run.voxels = a[c].numel()
            run.unknowns, run.lam = len(x), ctx.lam
            held = ctx.dense.signal(run.now, x[:, c], c, len(y))
            _run("varpro_along", Pool([a]), run, back)
            del held

    @staticmethod
    def jvp(ctx, dy, dp0, *_):
        _, _, x, a = ctx.saved_tensors
        if dy is not None:
            dy = dy.to(a.dtype).resolve_conj().contiguous()
        if dp0 is not None:
            dp0 = dp0.to(x.dtype).contiguous()
        dx, da = torch.empty_like(x), torch.empty_like(a)
        _Varpro._along(ctx, False, dy=dy, d0=dp0, dp=dx, da=da)
        return dx, da

    @staticmethod
    def backward(ctx, gx, ga):
        y, p0, _, _ = ctx.saved_tensors
        gy, gp = torch.empty_like(y), torch.empty_like(p0)
        gx, ga = gx.contiguous(), ga.resolve_conj().contiguous()
        _Varpro._along(ctx, True, gp=gx, ga=ga, gy=gy, g0=gp)
        return gy.real if ctx.real else gy, gp, None, None, None, None
