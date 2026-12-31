"""Finite Gauss–Newton iterations with a differentiable linearization."""

import torch

from ._autograd import live
from ._cg_steps import cg_steps
from ._echoes import InversionMultiEcho, MultiEcho
from ._joint import LookLocker, LookLockerT1
from ._linop import FFT, Coils, LinearOperator, Sampling, _Compose, as_given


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
    model: MultiEcho | InversionMultiEcho | LookLocker,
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
        step = cg_steps(
            _Normal(signal, x, pull, encoding, prediction),
            rhs,
            lam=lam,
            iters=cg_iters,
            checkpoint_every=checkpoint_every,
        )
        x = x + step
        if not bool(torch.isfinite(x).all()):
            raise ArithmeticError("nonfinite Gauss–Newton iterate")
    return x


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
