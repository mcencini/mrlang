"""One compiled CPU signal linearization and its directional derivative."""

from dataclasses import dataclass

import torch

from . import _composed, _formula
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
    precision: str = "CPU float32 and complex64, exact coefficient storage"
    target: str = "smooth signal and supplied linear encoding variation"
    fallback: str = "none"


class _Products:
    def __init__(self, primal, mixed, encoding, variation, chunk, rule):
        self._f, self._df, self._x = primal, mixed.formula, mixed.x
        self.ishape = tuple(self._x.shape)
        shape = mixed.oshape
        exact, self._back = _bind(encoding, shape)
        change, self._other = _bind(variation, shape)
        self._op = exact.operator if exact else None
        self._dop = change.operator if change else None
        self.oshape = self._op.oshape if exact else shape
        if change and self._dop.oshape != self.oshape:
            raise ValueError("encoding and its variation must have the same output")
        n = primal.contrasts
        self._tiles = tuple((i, min(chunk, n - i)) for i in range(0, n, chunk))
        passes = [
            p for p in (self._op, self._back, self._dop, self._other) if p is not None
        ]
        self.plan = _Plan(
            primal.unknowns,
            n,
            min(n, chunk),
            rule,
            exact.weights if exact else (),
            change.weights if change else (),
            _retained(*passes),
            max((8 * p.work for p in passes), default=0),
        )
        # Bind just signal, products and transposes. No MATRIX program.
        for formula in (self._f, self._df):
            for first, count in self._tiles:
                for kind in (_formula.SIGNAL, _formula.PRODUCT, _formula.ADJOINT):
                    formula.program(kind, first, count)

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
        y = _input(y, self.oshape, torch.complex64)
        if back is not None:
            y = back(y)
        out = torch.zeros_like(self._x)
        for start, count in self._tiles:
            formula.adjoint(self._x, y[start : start + count], start, add_to=out)
        return _finite(out)

    @torch.no_grad()
    def signal(self):
        """E F(x)."""
        return self._apply(self._f, self._op)

    @torch.no_grad()
    def directional(self):
        """Total variation E J d + dE F(x)."""
        y = self._apply(self._df, self._op)
        if self._dop is not None:
            y.add_(self._apply(self._f, self._dop))
        return _finite(y)

    @torch.no_grad()
    def jvp(self, v):
        """Apply the encoded tissue Jacobian."""
        return self._apply(self._f, self._op, v)

    @torch.no_grad()
    def vjp(self, y):
        """Real adjoint of jvp."""
        return self._pull(self._f, self._back, y)

    @torch.no_grad()
    def mixed(self, v):
        """Variation of jvp(v) in the bound tissue and acquisition direction."""
        y = self._apply(self._df, self._op, v)
        if self._dop is not None:
            y.add_(self._apply(self._f, self._dop, v))
        return _finite(y)

    @torch.no_grad()
    def mixed_vjp(self, y):
        """Real adjoint of mixed, including the encoding contribution."""
        v = self._pull(self._df, self._back, y)
        if self._other is not None:
            v.add_(self._pull(self._f, self._other, y))
        return _finite(v)

    @torch.no_grad()
    def loss(self, target):
        """Half squared loss, tissue gradient and its total directional change."""
        residual = self.signal() - _input(target, self.oshape, torch.complex64)
        gradient = self.vjp(residual)
        hvp = self.vjp(self.directional()) + self.mixed_vjp(residual)
        return residual.cdouble().abs().square().sum() / 2, gradient, _finite(hvp)

    @torch.no_grad()
    def variance(self, noise, probe, *, dstd=None):
        """Linearized variance of Re <probe, E F(x)> and its directional change.

        Supply independent real Noisy inputs at the bound point. Optional
        dstd varies the standard deviation on the same grid as the tissue.
        """
        if (
            not isinstance(noise, Noisy)
            or noise._factor is not None
            or noise.data.device.type != "cpu"
            or noise.data.dtype != self._x.dtype
            or not torch.equal(noise.data, self._x)
        ):
            raise ValueError("need independent Noisy inputs at the bound point")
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
        norm = _voxel_norm if self._op is None else _global_norm

        def normal(x):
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
        rhs = self.mixed_vjp(self.jvp(z)) + self.vjp(self.mixed(z))
        return z, solve(-rhs)


@torch.no_grad()
def signal_derivatives(
    model, x, direction, *, encoding=None, dencoding=None, jvp=None, contrasts=None
):
    """Compile reusable first and mixed CPU products of a smooth SignalModel.

    Use detached float32 channel-last tissue maps x and direction. An optional
    fixed linear encoding E acts on the contrast-first signal. Supply its
    linear directional change dencoding explicitly when varying acquisition.
    Set contrasts to cap the number of contrasts per formula pass. The plan
    uses exact coefficient storage and refuses unsupported equations or
    passes. A manual jvp(p, d) must give the correct smooth directional
    equation, including for custom model derivatives.

    The snapshot provides signal(), directional(), jvp(v), vjp(y), mixed(v),
    mixed_vjp(y), loss(target), variance(noise, probe), and normal_response.
    Products are detached. Rebuild to use new parameters or a new direction.
    """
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
    mixed, bound, primal = model._second_order(x, direction, jvp)
    _snapshot((primal, mixed.formula), x.shape[:-1], bound)
    return _Products(
        primal,
        mixed,
        encoding,
        dencoding,
        contrasts or primal.contrasts,
        "automatic" if jvp is None else "explicit",
    )
