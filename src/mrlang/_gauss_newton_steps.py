"""Finite Gauss–Newton iterations with a differentiable linearization."""

import torch

from ._autograd import live
from ._cg_steps import _cg_solver, _check_steps
from ._echoes import InversionMultiEcho, MultiEcho
from ._joint import LookLocker, LookLockerT1
from ._linop import FFT, Coils, LinearOperator, Sampling, _Compose, as_given, refilled
from ._model import SignalModel
from ._nufft import NUFFT
from ._solvers import _dot


def _fit_signal(model):
    # LookLocker's reusable linearization snapshots a detached point. Keep
    # the signal expression live for curvature and acquisition derivatives.
    return model._evaluate if isinstance(model, LookLocker) else model


def _encoded(encoding, image, data=None):
    """E* E image, or E* (data - E image) for the residual."""

    def apply(op, value):
        # The batched native path has no torch.func transform rules.
        if torch._C._are_functorch_transforms_active():
            return torch.stack([op(v) for v in value])
        return op(value)

    def evaluate():
        samples = apply(encoding, image)
        return apply(encoding.H, samples if data is None else data - samples)

    if (
        not torch.is_grad_enabled()
        and torch.autograd.forward_ad._current_level >= 0
        and live(encoding)
    ):
        # Record both uses of the live weights long enough to carry
        # their forward tangents. Drop the temporary reverse graph.
        with torch.enable_grad():
            result = evaluate()
        return result.clone()
    return evaluate()


class _Normal(LinearOperator):
    """J* E* E J at one iterate, with the real inner product on complex arrays."""

    def __init__(self, model, point, pull, encoding, prediction):
        self.encoding = encoding
        self.push = None
        if (
            torch.autograd.forward_ad._current_level >= 0
            and not torch._C._are_functorch_transforms_active()
        ):
            # A raw dual level cannot nest another one. Transposing
            # the real-linear pullback gives J once for all inner steps.
            _, self.push = torch.func.vjp(pull, torch.zeros_like(prediction))
        self.model, self.point, self.pull = model, point, pull
        self.ishape = self.oshape = tuple(point.shape)

    def __call__(self, p):
        if self.push is None:
            _, tangent = torch.func.jvp(self.model, (self.point,), (p,))
        else:
            (tangent,) = self.push((p,))
        if self.encoding is not None:
            tangent = _encoded(self.encoding, tangent)
        return self.pull(tangent)[0]


def gauss_newton_steps(
    model: MultiEcho | InversionMultiEcho | LookLocker | SignalModel,
    y: torch.Tensor,
    x0: torch.Tensor,
    *,
    iters: int,
    cg_iters: int,
    lam: float | torch.Tensor,
    checkpoint_every: int | None = None,
    encoding: LinearOperator | None = None,
) -> torch.Tensor:
    """Take exactly ``iters`` undamped Gauss–Newton steps from x0.

    Fit one complex64 CPU data set to unsmoothed MultiEcho or
    InversionMultiEcho, or to LookLocker or LookLockerT1 without
    interpolation, with a positive quadratic penalty centred at x0.
    Each full update uses exactly ``cg_iters`` unpreconditioned CG steps
    starting at zero. A breakdown raises as in :func:`cg_steps`.
    Optional checkpoint_every applies to the inner CG steps and
    requires ordinary autograd reverse mode.

    For a shared Cartesian Sense encoding, pass one spatial operator
    (without an echo axis) as encoding. Then y is sampled k-space of
    shape (echoes, coils, *spatial). Coil maps and real sample weights
    may be trainable. For reverse derivatives construct the encoding
    with gradients enabled and keep it unchanged through backward.
    Without checkpointing, forward AD and both orders of mixed
    forward/reverse differentiation are supported. Construct the model
    and encoding inside the function transformed by torch.func when
    differentiating their parameters.

    A SignalModel takes a real float32 start (*spatial, parameters).
    Pass a pure differentiable contrast-last signal equation and either
    no encoding or shared non-Cartesian SENSE acting on the contrast-first
    stack. Use complex64 data in the resulting coordinates. This case
    supports ordinary reverse mode including mixed and checkpointed
    derivatives through coil maps, trajectory, weights and temporal basis.

    The Jacobian uses the signal expression in single precision, even
    where :func:`gauss_newton` may store an approximate derivative.
    Derivatives follow this finite algorithm, including the
    changing Jacobian, the starting point and the penalty. Keep model
    parameters unchanged until backward completes. For the implicit
    differentiation contract see :func:`gauss_newton`.
    """
    if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
        raise ValueError("iters must be a positive integer")
    if (
        encoding is not None
        and checkpoint_every is not None
        and (
            torch.autograd.forward_ad._current_level >= 0
            or torch._C._are_functorch_transforms_active()
        )
    ):
        raise NotImplementedError(
            "encoded checkpointing supports autograd reverse mode only"
        )
    _check_steps(cg_iters, checkpoint_every)
    if type(model) is SignalModel:
        signal = _voxel_signal(model, y, x0, encoding)
        lam = _penalty(lam)
    else:
        lam = _fit_penalty(model, y, x0, lam, encoding)
        signal = _fit_signal(model)
    x = x0
    for _ in range(iters):
        prediction, pull = torch.func.vjp(signal, x)
        if encoding is None:
            residual = y - prediction
        else:
            residual = _encoded(encoding, prediction, y)
        rhs = pull(residual)[0] - lam * (x - x0)
        # Bind the linearization at each outer step for checkpoint
        # replay. One real CG recurrence covers real and complex points.
        normal = _Normal(signal, x, pull, encoding, prediction)
        solve = _cg_solver(
            lambda p, normal=normal: normal(p) + lam * p,
            lambda r: (r, _dot(r, r)),
            cg_iters,
            checkpoint_every,
        )
        step = solve(rhs, None)
        x = x + step
        if not bool(torch.isfinite(x).all()):
            raise ArithmeticError("nonfinite Gauss–Newton iterate")
    return x


def _voxel_signal(model, y, x0, encoding):
    # A finite response must retain the graph of the user equation at
    # every iterate. The compiled stationary products freeze their point.
    if torch.is_inference_mode_enabled():
        raise RuntimeError("linearization needs autograd, use no_grad for evaluation")
    if (
        torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
    ):
        raise NotImplementedError(
            "SignalModel steps support autograd reverse mode only"
        )
    if any(hasattr(model.model, name) for name in ("jacobian", "A_jvp", "A_vjp")):
        raise NotImplementedError("SignalModel steps require automatic derivatives")
    for arg, dtype in ((x0, torch.float32), (y, torch.complex64)):
        if (
            arg.device.type != "cpu"
            or arg.dtype != dtype
            or arg.layout != torch.strided
        ):
            raise TypeError(f"expected a strided CPU tensor of dtype {dtype}")
        if not arg.numel() or not torch.isfinite(arg).all():
            raise ValueError("expected finite, nonempty data and start")
    if not 2 <= x0.ndim <= 5:
        raise ValueError("expected (*spatial, parameters) start")
    shape = y.shape if encoding is None else _nufft_shape(encoding, x0, y)

    def signal(p):
        z = model.model(p)
        if z.device.type != "cpu" or z.dtype not in (torch.float32, torch.complex64):
            raise TypeError("expected a single-precision CPU signal")
        if z.shape[:-1] != x0.shape[:-1] or (z.shape[-1], *z.shape[:-1]) != shape:
            raise ValueError(
                "expected a contrast-last equation matching the acquisition"
            )
        return model._frames_first(z)

    return signal


def _nufft_shape(encoding, x0, y):
    if not isinstance(encoding, LinearOperator):
        raise TypeError("expected a linear encoding")
    encoding._renew()
    parts = encoding._factors()
    if tuple(map(type, parts)) != (NUFFT, Coils):
        raise NotImplementedError("SignalModel steps require non-Cartesian SENSE")
    n, coils = parts
    if (
        n.adjoint
        or n.spatial != x0.shape[:-1]
        or len(n.spatial) not in (2, 3)
        or coils._ones != (1,)
        or coils.pairs
        or coils._rounded
        or any(refilled(op) or "_written" in vars(op) for op in parts)
    ):
        raise ValueError("expected a forward NUFFT with shared full-precision maps")
    maps = as_given(coils)
    weight_type = None if n._sample_parameter is None else n._sample_parameter[1]
    if (
        n.traj.device.type != "cpu"
        or n.traj.dtype != torch.float32
        or maps.device.type != "cpu"
        or maps.dtype != torch.complex64
        or n._basis_dtype not in (None, torch.float32, torch.complex64)
        or weight_type not in (None, torch.float32, torch.complex64)
    ):
        raise TypeError("expected single-precision CPU encoding parameters")
    for value in (maps, n.traj, n.weights, n.basis):
        if value is not None and not torch.isfinite(value).all():
            raise ValueError("expected finite encoding parameters")
    if y.shape != encoding.oshape:
        raise ValueError(f"expected data of shape {encoding.oshape}")
    return encoding.ishape


def _encoded_shape(model, encoding):
    if not isinstance(encoding, _Compose) or tuple(map(type, encoding.factors)) not in (
        (FFT, Coils),
        (Sampling, FFT, Coils),
    ):
        raise NotImplementedError("expected Cartesian Sense with optional Sampling")
    *masks, fourier, coils = encoding.factors
    if (
        encoding.ishape != model.oshape[1:]
        or len(encoding.oshape) != len(model.oshape)
        or fourier.axes != tuple(range(1, len(encoding.oshape)))
    ):
        raise ValueError("encoding must transform one spatial echo per coil")
    for factor in [coils, *masks]:
        tensor = as_given(factor)
        dtype = torch.complex64 if factor is coils else torch.float32
        if tensor.device.type != "cpu" or tensor.dtype != dtype or factor._rounded:
            raise TypeError("expected single-precision CPU maps and sampling")
    return (model.oshape[0], *encoding.oshape)


def _fit_penalty(model, y, x0, lam, encoding=None):
    if type(model) in (LookLocker, LookLockerT1):
        if model.interpolate is not None:
            raise NotImplementedError("LookLocker fits do not support interpolation")
        basis = model.basis
        if basis is not None and (
            basis.dtype != torch.float32
            or basis.ndim != 2
            or basis.layout != torch.strided
        ):
            raise TypeError("expected a real float32 LookLocker basis matrix")
    elif (
        type(model) not in (MultiEcho, InversionMultiEcho) or model._smooth is not None
    ):
        raise NotImplementedError("expected an unsmoothed CPU echo model")
    if torch.is_inference_mode_enabled():
        raise RuntimeError("linearization needs autograd, use no_grad for evaluation")
    if any(
        isinstance(v, torch.Tensor) and v.device.type != "cpu"
        for v in vars(model).values()
    ):
        raise ValueError("model tensors must be on CPU")
    data_shape = model.oshape if encoding is None else _encoded_shape(model, encoding)
    for arg, shape in ((x0, model.ishape), (y, data_shape)):
        if (
            arg.device.type != "cpu"
            or arg.dtype != torch.complex64
            or arg.layout != torch.strided
        ):
            raise TypeError("expected complex64 CPU images")
        if tuple(arg.shape) != shape or not arg.numel():
            raise ValueError(f"expected a nonempty image of shape {shape}")
    return _penalty(lam)


def _penalty(lam):
    if isinstance(lam, torch.Tensor):
        if lam.device.type != "cpu" or lam.ndim or not lam.is_floating_point():
            raise ValueError("lam must be a real scalar on CPU")
        lam = lam.float()
        value = float(lam.detach())
    elif type(lam) in (float, int):
        value = float(lam)
    else:
        raise TypeError("expected a real penalty")
    info = torch.finfo(torch.float32)
    if not info.tiny <= value <= info.max:
        raise ValueError("lam must be positive and in the float32 normal range")
    return lam
