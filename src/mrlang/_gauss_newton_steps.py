"""Finite Gauss–Newton iterations with a differentiable linearization."""

import torch

from ._cg_steps import cg_steps
from ._echoes import InversionMultiEcho, MultiEcho
from ._linop import FFT, Coils, LinearOperator, Sampling, _Compose, as_given


class _Normal(LinearOperator):
    """J*J at one iterate, with the real inner product on complex arrays."""

    def __init__(self, model, point, pull, encoding):
        self.encoding = encoding
        self.model, self.point, self.pull = model, point, pull
        self.ishape = self.oshape = tuple(point.shape)

    def __call__(self, p):
        _, tangent = torch.func.jvp(self.model, (self.point,), (p,))
        if self.encoding is not None:
            tangent = self.encoding.H(self.encoding(tangent))
        return self.pull(tangent)[0]


def gauss_newton_steps(
    model: MultiEcho,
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

    Fit one complex64 CPU data set to an unsmoothed MultiEcho or
    InversionMultiEcho model with a positive quadratic penalty centred
    at x0. Each full update uses exactly ``cg_iters`` unpreconditioned
    CG steps starting at zero. A breakdown raises as in :func:`cg_steps`.
    Optional checkpoint_every applies to the inner CG steps only.

    For a shared Cartesian Sense encoding, pass one spatial operator
    (without an echo axis) as encoding. Then y is sampled k-space of
    shape (echoes, coils, *spatial). Coil maps and real sample weights
    may be trainable. Construct the encoding with gradients enabled and
    keep it unchanged through backward. Encoded fits support reverse
    derivatives, including reverse-over-reverse products.

    The Jacobian uses the signal expression in single precision, even
    where :func:`gauss_newton` may store an approximate derivative.
    Reverse derivatives follow this finite algorithm, including the
    changing Jacobian, the starting point and the penalty. Keep model
    parameters unchanged until backward completes. For the implicit
    differentiation contract see :func:`gauss_newton`.
    """
    if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
        raise ValueError("iters must be a positive integer")
    if encoding is not None and (
        torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
    ):
        raise NotImplementedError(
            "encoded echo steps support autograd reverse mode only"
        )
    lam = _fit_penalty(model, y, x0, lam, encoding)
    x = x0
    for _ in range(iters):
        prediction, pull = torch.func.vjp(model, x)
        if encoding is None:
            residual = y - prediction
        else:
            residual = encoding.H(y - encoding(prediction))
        rhs = pull(residual)[0] - lam * (x - x0)
        step = cg_steps(
            _Normal(model, x, pull, encoding),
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
    if type(model) not in (MultiEcho, InversionMultiEcho) or model._smooth is not None:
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
