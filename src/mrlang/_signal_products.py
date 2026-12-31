"""One compiled CPU signal linearization and its directional derivative."""

from dataclasses import dataclass, replace

import torch

from . import _composed, _formula, _signal_tiles
from ._autograd import tracked
from ._linop import LinearOperator, _Adjoint, _once, as_given
from ._model import SignalModel
from ._operator_precision import _retained, plan_precision
from ._signal_sensitivity import _global_norm, _solve, _voxel_norm
from .uncertainty import Noisy


def _input(x, shape, dtype):
    if (
        not isinstance(x, torch.Tensor)
        or x.device.type != "cpu"
        or x.layout != torch.strided
        or x.dtype != dtype
        or x.shape != shape
        or tracked(x)
        or torch._C._are_functorch_transforms_active()
        or not torch.isfinite(x).all()
    ):
        raise ValueError(f"need finite detached CPU {dtype} of shape {tuple(shape)}")
    return x.resolve_conj().resolve_neg()


def _finite(x):
    if not torch.isfinite(x).all():
        raise FloatingPointError("nonfinite signal derivative product")
    return x


def _snapshot(formulas, shape, direction):
    # The formula writer addresses known inputs in real scalar elements.
    # Preserve sharing between derivative and primal, including broadcasts.
    saved = {}
    for formula in formulas:
        maps = []
        for source, offset, strides in formula.maps:
            if source is direction:
                maps.append((source, offset, strides))
                continue
            if (
                source.dtype != torch.float32
                or source.device.type != "cpu"
                or source.layout != torch.strided
                or tracked(source)
            ):
                raise ValueError("need fixed CPU float32 formula maps")
            key = source.data_ptr(), offset, tuple(strides)
            if key not in saved:
                view = source.as_strided(
                    shape, strides[: len(shape)], source.storage_offset() + offset
                )
                copy = _finite(_once(view)).clone(memory_format=torch.contiguous_format)
                expanded = copy.expand(shape)
                saved[key] = expanded, 0, (*expanded.stride(), *(0,) * (4 - len(shape)))
            maps.append(saved[key])
        formula.maps = maps


def _bind(op, shape):
    if op is None:
        return None, None
    if not isinstance(op, LinearOperator) or op.ishape != shape:
        raise ValueError("encoding must accept the model's contrast-first images")
    op._renew()
    for factor in op._factors():
        f = factor.op if type(factor) is _Adjoint else factor
        spread = vars(f).get("_spread")
        if (
            spread is not None
            and spread._full is not None
            and not torch.equal(spread._full, as_given(f))
        ):
            raise ValueError("inconsistent materialized encoding weights")
    plan = plan_precision(op, max_error=0, expected_uses=1)
    back = _composed.composed(plan.operator.op.H, torch.device("cpu"))
    if isinstance(back, str) or back.called is None:
        raise NotImplementedError("native CPU encoding adjoint unavailable")
    return plan, back


@dataclass(frozen=True)
class _Plan:
    channels: int
    contrasts: int
    contrasts_per_pass: int
    jvp_rule: str
    encoding_weights: tuple
    variation_weights: tuple
    encoding_retained_bytes: int
    encoding_workspace_bytes: int
    passes: tuple
    program_table_bytes: int
    contrast_buffer_bytes: int
    streamed: bool
    readout: tuple = ()
    readout_weights: tuple = ()
    readout_retained_bytes: int = 0
    readout_state_bytes: int = 0
    readout_workspace_bytes: int = 0
    precision: str = "CPU float32 and complex64, exact coefficient storage"
    target: str = "smooth signal and supplied linear encoding variation"
    fallback: str = "none"


class _Products:
    def __init__(
        self, primal, mixed, direction, encoding, variation, chunk, rule, streamed
    ):
        self._direction = direction
        self._f, self._df, self._x = primal, mixed.formula, mixed.x
        self.ishape = tuple(self._x.shape)
        shape = mixed.oshape
        exact, self._back = _bind(encoding, shape)
        change, self._other = _bind(variation, shape)
        self._op = exact.operator if exact else None
        self._dop = change.operator if change else None
        self.oshape = self._op.oshape if exact else shape
        self._encoded = self.oshape
        self._readout = None
        if change and self._dop.oshape != self.oshape:
            raise ValueError("encoding and its variation must have the same output")
        n = primal.contrasts
        self._tiles = tuple((i, min(chunk, n - i)) for i in range(0, n, chunk))
        passes = [
            p for p in (self._op, self._back, self._dop, self._other) if p is not None
        ]
        self._f, self._df, schedule, table_bytes = _signal_tiles.bind(
            self._f, self._df, self._tiles
        )
        self.plan = _Plan(
            primal.unknowns,
            n,
            min(n, chunk),
            rule,
            exact.weights if exact else (),
            change.weights if change else (),
            _retained(*passes),
            max((8 * p.work for p in passes), default=0),
            schedule,
            table_bytes,
            8 * self._x[..., 0].numel() * (min(n, chunk) if streamed else n),
            streamed,
        )

    def _stream(self):
        return _signal_tiles._Stream(
            self._x, self._f, self._df, self._tiles, self.plan.contrasts_per_pass
        )

    def _extend(self, readout, rules):
        from ._signal_readout import _Readout

        r = _Readout(readout, self.signal(), self.directional(), rules)
        self._readout = r
        self.oshape = tuple(r.signal.shape)
        self.plan = replace(
            self.plan,
            readout=tuple(r.stages),
            readout_weights=tuple(r.weights),
            readout_retained_bytes=_retained(*r.passes),
            readout_state_bytes=r.state_bytes,
            readout_workspace_bytes=max((8 * p.work for p in r.passes), default=0),
            target="smooth encoded signal and composed readout",
        )

    def _apply(self, formula, op, v=None):
        if v is not None:
            v = _input(v, self.ishape, torch.float32)
        # One image stack even when a downstream encoding mixes contrasts.
        out = self._x.new_zeros(
            (self.plan.contrasts, *self.ishape[:-1]), dtype=torch.complex64
        )
        for start, count in self._tiles:
            dst = out[start : start + count]
            args = (start, count, self.ishape[:-1])
            if v is None:
                formula._run(_formula.SIGNAL, *args, x=self._x, y=dst)
            else:
                formula._run(_formula.PRODUCT, *args, x=self._x, d=v, y=dst)
        return _finite(op(out) if op is not None else out)

    def _pull(self, formula, back, y):
        y = _input(y, self._encoded, torch.complex64)
        if back is not None:
            y = back(y)
        out = torch.zeros_like(self._x)
        for start, count in self._tiles:
            formula.adjoint(self._x, y[start : start + count], start, add_to=out)
        return _finite(out)

    @torch.no_grad()
    def signal(self):
        """Encoded signal after the optional readout."""
        if self._readout is not None:
            return self._readout.signal.clone()
        return self._apply(self._f, self._op)

    @torch.no_grad()
    def directional(self):
        """Total variation in the bound tissue and acquisition direction."""
        if self._readout is not None:
            return self._readout.directional.clone()
        y = self._apply(self._df, self._op)
        if self._dop is not None:
            y.add_(self._apply(self._f, self._dop))
        return _finite(y)

    @torch.no_grad()
    def jvp(self, v):
        """Apply the encoded tissue Jacobian."""
        y = self._apply(self._f, self._op, v)
        return self._readout.push(y) if self._readout is not None else y

    @torch.no_grad()
    def vjp(self, y):
        """Real adjoint of jvp."""
        if self._readout is not None:
            y, _ = self._readout.pull(y)
        return self._pull(self._f, self._back, y)

    @torch.no_grad()
    def mixed(self, v):
        """Variation of jvp(v) in the bound tissue and acquisition direction."""
        y = self._apply(self._df, self._op, v)
        if self._dop is not None:
            y.add_(self._apply(self._f, self._dop, v))
        if self._readout is not None:
            return self._readout.push(self._apply(self._f, self._op, v), _finite(y))
        return _finite(y)

    @torch.no_grad()
    def mixed_vjp(self, y):
        """Real adjoint of mixed, including the encoding contribution."""
        if self._readout is not None:
            y, dy = self._readout.pull(y, mixed=True)
        v = self._pull(self._df, self._back, y)
        if self._readout is not None:
            v.add_(self._pull(self._f, self._back, dy))
        if self._other is not None:
            v.add_(self._pull(self._f, self._other, y))
        return _finite(v)

    @torch.no_grad()
    def loss(self, target, *, objective=None):
        """Loss, tissue gradient and its total directional change.

        Defaults to half squared error. A custom objective(y, target)
        must return a smooth real scalar and support nested torch.func.
        """
        target = _input(target, self.oshape, torch.complex64)
        if objective is not None:
            if self.plan.streamed:
                raise ValueError("a custom objective needs the complete signal")
            if torch.is_inference_mode_enabled():
                raise ValueError("custom objectives need AD outside inference mode")

            def gradient(y):
                value, pull = torch.func.vjp(lambda z: objective(z, target), y)
                if value.is_complex() or value.ndim:
                    raise ValueError("objective must return a real scalar")
                return value, pull(torch.ones_like(value))[0]

            (value, g), (_, dg) = torch.func.jvp(
                gradient, (self.signal(),), (self.directional(),), strict=True
            )
            return (
                _finite(value),
                self.vjp(g),
                _finite(self.vjp(dg) + self.mixed_vjp(g)),
            )
        if self.plan.streamed:
            value, g, hvp = self._stream().loss(target)
            return _finite(value), _finite(g), _finite(hvp)
        residual = self.signal() - target
        gradient = self.vjp(residual)
        hvp = self.vjp(self.directional()) + self.mixed_vjp(residual)
        return residual.cdouble().abs().square().sum() / 2, gradient, _finite(hvp)

    @torch.no_grad()
    def training_loss(self, target, predict, parameters, tangents, *, objective=None):
        """Pull loss gradient and its variation back to a tissue predictor.

        predict(*parameters) must be a pure smooth torch.func program with
        fixed captures. Pass nonempty tuples of detached CPU float32 arrays.
        Its output and JVP must reproduce the bound point and direction.
        Returns loss, parameter gradients and their directional derivatives.
        """
        if torch.is_inference_mode_enabled():
            raise ValueError("training products need AD outside inference mode")
        if not (
            isinstance(parameters, tuple)
            and parameters
            and isinstance(tangents, tuple)
            and len(parameters) == len(tangents)
            and all(isinstance(p, torch.Tensor) for p in parameters)
        ):
            raise ValueError("need matching nonempty parameter and tangent tuples")
        for p, d in zip(parameters, tangents, strict=True):
            _input(p, p.shape, torch.float32)
            _input(d, p.shape, torch.float32)
        x, dx = torch.func.jvp(predict, parameters, tangents, strict=True)
        for actual, bound in ((x, self._x), (dx, self._direction)):
            if not torch.equal(_input(actual, self.ishape, torch.float32), bound):
                raise ValueError("predictor must match the bound point and direction")
        value, g, dg = self.loss(target, objective=objective)

        def pull(*args):
            return torch.func.vjp(predict, *args[:-1])[1](args[-1])

        # Differentiating both arguments includes predictor curvature as
        # well as the variation of the tissue gradient from the signal plan.
        grad, change = torch.func.jvp(pull, (*parameters, g), (*tangents, dg))
        for p, v, dv in zip(parameters, grad, change, strict=True):
            _input(v, p.shape, torch.float32)
            _input(dv, p.shape, torch.float32)
        return value, grad, change

    @torch.no_grad()
    def variance(self, noise, probe, *, dstd=None):
        """Linearized variance of the probe pairing and its directional change.

        Supply real Noisy inputs at the bound point. Optional
        dstd varies the standard deviation on the same grid as the tissue.
        """
        if (
            not isinstance(noise, Noisy)
            or noise.data.device.type != "cpu"
            or noise.data.dtype != self._x.dtype
            or not torch.equal(noise.data, self._x)
        ):
            raise ValueError("need real Noisy inputs at the bound point")
        std = noise._by if noise._scale is None else noise._scale.double()
        if noise._scale is not None and (std < 0).any():
            raise ValueError("need nonnegative standard deviations")
        g, dg = self.vjp(probe).double(), self.mixed_vjp(probe).double()
        scaled, change = g * std, dg * std
        if dstd is not None:
            dstd = _input(dstd, self.ishape, torch.float32)
            if ((std == 0) & (dstd != 0)).any():
                raise ValueError("cannot vary a zero standard deviation")
            change += g * dstd
        if noise._factor is not None:
            # Covariance D L Lᵀ D. Vary only the diagonal scale D.
            factor = noise._factor[..., 0].double()
            scaled = scaled.movedim(noise.axis, -1) @ factor
            change = change.movedim(noise.axis, -1) @ factor
        return _finite(scaled.square().sum()), _finite(2 * (scaled * change).sum())

    @torch.no_grad()
    def normal_response(self, b, *, lam, precond=None, tol=1e-5, iters=100):
        """Solve (JᵀJ + lam I) z = b for the encoded J and return z and dz.

        b and lam stay fixed. A positive inverse diagonal preconditioner
        only changes iteration counts. Check both original equation residuals.
        """
        b = _input(b, self.ishape, torch.float32)
        if (
            type(lam) not in (int, float)
            or not torch.finfo(b.dtype).tiny <= lam <= torch.finfo(b.dtype).max
            or type(tol) not in (int, float)
            or not 0 < tol < 1
            or isinstance(iters, bool)
            or not isinstance(iters, int)
            or iters < 1
        ):
            raise ValueError(
                "need positive FP32 lam, tolerance below one and positive iters"
            )
        if precond is not None:
            precond = _input(precond, self.ishape, torch.float32)
            if not (precond > 0).all():
                raise ValueError("need a positive diagonal preconditioner")

        # Symmetric scaling preserves a real SPD system. Check the original
        # unscaled residual even when the transformed equation was accurate.
        scale = 1.0 if precond is None else precond.sqrt()
        norm = (
            _voxel_norm if self._op is None and self._readout is None else _global_norm
        )

        stream = self._stream() if self.plan.streamed else None

        def normal(x):
            if stream is not None:
                return _finite(stream.contract(self._f, self._f, x)) + lam * x
            return self.vjp(self.jvp(x)) + lam * x

        def scaled(x):
            return normal(x * scale) * scale

        def solve(rhs):
            z = _solve(scaled, rhs * scale, iters, tol, norm) * scale
            error = _finite(normal(z) - rhs)
            if not (norm(error) <= tol * norm(rhs)).all():
                raise RuntimeError("signal normal response residual failed")
            return z

        z = solve(b)
        if stream is not None:
            rhs = stream.contract(self._df, self._f, z) + stream.contract(
                self._f, self._df, z
            )
        else:
            rhs = self.mixed_vjp(self.jvp(z)) + self.vjp(self.mixed(z))
        return z, solve(-rhs)


@torch.no_grad()
def signal_derivatives(
    model,
    x,
    direction,
    *,
    encoding=None,
    dencoding=None,
    jvp=None,
    contrasts=None,
    readout=None,
    mixed_rules=None,
    max_contrast_bytes=None,
):
    """Compile reusable first and mixed CPU products of a smooth SignalModel.

    Use detached float32 channel-last tissue maps x and direction. An optional
    fixed linear encoding E acts on the contrast-first signal. Supply its
    linear directional change dencoding explicitly when varying acquisition.
    Set contrasts to cap the number of contrasts per formula pass. The plan
    uses exact coefficient storage and refuses unsupported equations or
    passes. A manual jvp(p, d) must give the correct smooth directional
    equation, including for custom model derivatives.

    For independent voxels, max_contrast_bytes caps the reusable complex64
    contrast buffer in half squared loss and normal solves. It excludes
    inputs, returned arrays, tissue vectors and runtime scratch. Encodings,
    readouts and custom objectives require complete stacks and reject this cap.

    Optional readout composes smooth complex64 TorchFunction stages and
    generated linear operators by sums and chains. Stages without manual
    derivatives use torch.func. For explicit stages supply jvp and vjp on
    the stage and mixed_rules={stage: (mixed, mixed_vjp)}. Both mixed rules
    take the point, bound direction and tangent or cotangent. Callbacks
    must be pure and their captures held fixed for the plan's lifetime.

    The snapshot provides signal(), directional(), jvp(v), vjp(y), mixed(v),
    mixed_vjp(y), loss(target), training_loss, variance and normal_response.
    Products are detached. Rebuild to use new parameters or a new direction.
    """
    if torch.is_inference_mode_enabled():
        raise ValueError("derivative plans need forward AD outside inference mode")
    if mixed_rules is not None and (
        not isinstance(mixed_rules, dict) or readout is None
    ):
        raise ValueError("mixed_rules needs a readout and a dictionary of rule pairs")
    if type(model) is not SignalModel:
        raise TypeError("expected a SignalModel")
    if contrasts is not None and (
        isinstance(contrasts, bool) or not isinstance(contrasts, int) or contrasts < 1
    ):
        raise ValueError("contrasts must be a positive integer")
    if dencoding is not None and encoding is None:
        raise ValueError("supply the encoding when varying it")
    if not isinstance(x, torch.Tensor):
        raise TypeError("expected tissue tensor")
    x = _input(x, x.shape, torch.float32)
    direction = _input(direction, x.shape, torch.float32)
    if max_contrast_bytes is not None:
        if encoding is not None or readout is not None:
            raise ValueError("encodings and readouts require a complete signal stack")
        if (
            not isinstance(max_contrast_bytes, int)
            or isinstance(max_contrast_bytes, bool)
            or max_contrast_bytes < 1
        ):
            raise ValueError("max_contrast_bytes must be a positive integer")
        if x.ndim < 2 or not x.numel():
            raise ValueError("need a nonempty tissue grid")
        count = max_contrast_bytes // (8 * x[..., 0].numel())
        if count < 1:
            raise MemoryError("contrast buffer cannot hold one complex image")
        contrasts = min(contrasts or count, count)
    mixed, bound, primal = model._second_order(x, direction, jvp)
    _snapshot((primal, mixed.formula), x.shape[:-1], bound)
    result = _Products(
        primal,
        mixed,
        bound,
        encoding,
        dencoding,
        contrasts or primal.contrasts,
        "automatic" if jvp is None else "explicit",
        max_contrast_bytes is not None,
    )
    if readout is not None:
        result._extend(readout, mixed_rules or {})
    return result
