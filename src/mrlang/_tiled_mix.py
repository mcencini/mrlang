"""Fixed voxelwise CPU products using bounded, shared MRLang pass inputs."""

import math
from dataclasses import dataclass
from threading import Lock

import torch

from . import _composed
from ._autograd import live
from ._linop import Diagonal, Mix, as_given, refilled
from ._operator_precision import _retained

_FORMATS = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "int8": torch.int8,
}


class _Product(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, plan, kind):
        ctx.plan, ctx.kind = plan, kind
        return plan._run(x, kind)

    @staticmethod
    def backward(ctx, dy):
        adj = {"forward": "adjoint", "adjoint": "forward", "normal": "normal"}
        return _Product.apply(dy, ctx.plan, adj[ctx.kind]), None, None

    @staticmethod
    def jvp(ctx, dx, *unused):
        return _Product.apply(dx, ctx.plan, ctx.kind)


@dataclass(frozen=True, eq=False)
class TiledMix:
    ishape: tuple[int, ...]
    oshape: tuple[int, ...]
    storage: str
    scaling: str | None
    tile: int
    error_bound: float
    normal_error_bound: float
    retained_bytes: int
    workspace_bytes: int
    _codes: torch.Tensor
    _scales: torch.Tensor | None
    _matrix: torch.Tensor
    _gain: torch.Tensor | None
    _push: _composed.Composed
    _pull: _composed.Composed
    _lock: Lock

    def __call__(self, x):
        return _Product.apply(x, self, "forward")

    def jvp(self, dx):
        return self(dx)

    def vjp(self, dy):
        return _Product.apply(dy, self, "adjoint")

    def normal(self, x):
        return _Product.apply(x, self, "normal")

    def _run(self, x, kind):
        incoming, outgoing = self.ishape, self.oshape
        if kind == "adjoint":
            incoming, outgoing = outgoing, incoming
        elif kind == "normal":
            outgoing = incoming
        if (
            not isinstance(x, torch.Tensor)
            or x.device.type != "cpu"
            or x.layout != torch.strided
            or x.dtype != torch.complex64
            or tuple(x.shape) != incoming
            or torch._C._are_functorch_transforms_active()
        ):
            raise ValueError(f"expected complex64 CPU data of shape {incoming}")
        try:
            v = x.view(incoming[0], -1)
        except RuntimeError as err:
            raise ValueError("spatial dimensions must flatten without a copy") from err
        result = x.new_empty((outgoing[0], v.size(1)))
        # Each pair of synchronous calls completes before the next refill.
        with self._lock:
            u = x.new_zeros(self._push.ishape)
            y = x.new_zeros(self._push.oshape)
            for i, start in enumerate(range(0, v.size(1), self.tile)):
                region = slice(start, start + self.tile)
                n = v[:, region].size(1)
                self._matrix[..., :n].copy_(self._codes[..., region])
                if self._gain is not None:
                    j = 0 if self._scales.size(1) == 1 else i
                    self._gain.copy_(self._scales[:, j : j + 1])
                # Zero unused lanes before using a new scale on the last tile.
                if n < self.tile:
                    (y if kind == "adjoint" else u)[:, n:].zero_()
                if kind == "adjoint":
                    y[:, :n].copy_(v[:, region])
                else:
                    u[:, :n].copy_(v[:, region])
                    self._push._apply_native(u, y)
                if kind != "forward":
                    self._pull._apply_native(y, u)
                out = y if kind == "forward" else u
                # A finite coefficient can still overflow on the unscaled sum.
                lo, hi = torch.aminmax(torch.view_as_real(out))
                if not math.isfinite(float(lo)) or not math.isfinite(float(hi)):
                    raise FloatingPointError("nonfinite tiled product")
                del lo, hi
                result[:, region].copy_(out[:, :n])
        return result.view(outgoing)


def _scale_shape(m, sites, width, scaling):
    rows = m if scaling in ("row", "row_block") else 1
    groups = (sites + width - 1) // width if scaling in ("block", "row_block") else 1
    return rows, groups


def _encode(w, dtype, scaling, width):
    codes = torch.empty_like(w, dtype=dtype)
    scales = None
    if dtype == torch.int8:
        rows, groups = _scale_shape(w.size(0), w.size(2), width, scaling)
        scales = w.new_zeros((rows, groups))
        for i, block in enumerate(w.split(width, dim=2)):
            peak = block.abs().amax(dim=(1, 2)) if rows > 1 else block.abs().amax()
            gain = scales[:, i if groups > 1 else 0]
            torch.maximum(gain, peak, out=gain)
        empty = scales == 0
        scales.div_(127).masked_fill_(empty, 1)
        if not ((scales > 0) & scales.isfinite()).all():
            raise ValueError("unrepresentable INT8 scale")
    error = normal = 0.0
    for i, block in enumerate(w.split(width, dim=2)):
        if not block.isfinite().all():
            raise ValueError("need finite coefficients")
        dst = codes[:, :, i * width : (i + 1) * width]
        if scales is None:
            dst.copy_(block)
            effective = dst.double()
        else:
            gain = scales[:, i if groups > 1 else 0].view(-1, 1, 1)
            dst.copy_((block / gain).round_().clamp_(-127, 127))
            effective = dst.double() * gain
        if not effective.isfinite().all():
            raise ValueError("storage overflow")
        exact = block.double()
        norm = torch.linalg.vector_norm(exact, dim=(0, 1))
        delta = torch.linalg.vector_norm(effective - exact, dim=(0, 1))
        error = max(error, float(delta.max()))
        normal = max(normal, float((delta * (2 * norm + delta)).max()))
    return codes, scales, error, normal


@torch.inference_mode(False)
@torch.no_grad()
def plan_tiled_mix(
    op: Mix,
    *,
    storage: str = "fp32",
    scaling: str | None = None,
    tile: int = 256,
    max_error: float = 0.0,
    max_normal_error: float | None = None,
    max_bytes: int | None = None,
) -> TiledMix:
    """Snapshot a real dense axis-zero voxelwise Mix for complex64 CPU inputs.

    Storage may be fp32, fp16, bf16 or int8. INT8 scales cover the whole
    tensor ('global'), each output row ('row'), each spatial tile ('block'),
    or each output row within each tile ('row_block', default). tile limits
    the number of sites per pass. Use at least two tiles.
    max_error and max_normal_error limit the numerical induced L2 bounds
    from coefficient rounding alone. Zero requires exact representation.
    max_bytes covers the snapshot, staging and pass workspace, excluding
    setup, caller I/O, autograd and library overhead.
    Products, jvp, vjp and normal all reuse the same fixed coefficients.
    """
    if (
        type(op) is not Mix
        or op.axis != 0
        or op.packed
        or op.mirrored
        or op.places is not None
        or refilled(op)
        or live(op)
        or torch._C._are_functorch_transforms_active()
    ):
        raise ValueError("need a fixed dense axis-zero Mix")
    w = as_given(op)
    if (
        w.dtype != torch.float32
        or w.device.type != "cpu"
        or not w.is_contiguous()
        or w.shape[2:] != op.ishape[1:]
        or math.prod(op.ishape[1:]) < 2
        or not w.numel()
    ):
        raise ValueError("need dense real FP32 CPU matrices at two or more sites")
    if (
        not isinstance(tile, int)
        or isinstance(tile, bool)
        or tile <= 0
        or storage not in _FORMATS
    ):
        raise ValueError("need a positive tile and supported storage")
    if storage == "int8":
        if scaling is None:
            scaling = "row_block"
        if scaling not in ("global", "row", "block", "row_block"):
            raise ValueError("invalid INT8 scaling")
    elif scaling is not None:
        raise ValueError("only INT8 takes scaling")
    for limit in (max_error, 0 if max_normal_error is None else max_normal_error):
        if type(limit) not in (int, float) or not math.isfinite(limit) or limit < 0:
            raise ValueError("need finite nonnegative error limits")
    if max_bytes is not None and (
        not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes < 0
    ):
        raise ValueError("need a nonnegative byte limit")
    m, k, sites = w.flatten(2).shape
    width = min(tile, (sites + 1) // 2)
    dtype = _FORMATS[storage]
    # Reject impossible caps before allocating even a coded snapshot.
    retained = w.numel() * dtype.itemsize
    if scaling is not None:
        retained += 4 * (math.prod(_scale_shape(m, sites, width, scaling)) + m * width)
    retained += m * k * width * (2 if storage in ("bf16", "int8") else 4)
    if max_bytes is not None and retained > max_bytes:
        raise MemoryError(f"snapshot and staging need {retained} bytes")
    stage = torch.bfloat16 if storage in ("bf16", "int8") else torch.float32
    matrix = w.new_zeros((m, k, width), dtype=stage)
    block = Mix(matrix, (k, width))
    block._refilled = True
    gain = None
    if scaling is not None:
        gain = w.new_zeros((m, width))
        diagonal = Diagonal(gain)
        diagonal._refilled = True
        block = diagonal @ block
    push, pull = (_composed.composed(q, w.device) for q in (block, block.H))
    if isinstance(push, str) or isinstance(pull, str):
        raise RuntimeError("no paired generated CPU passes")
    staged = {matrix.data_ptr()}
    if gain is not None:
        staged.add(gain.data_ptr())
    for op_pass in (push, pull):
        if staged != {t.data_ptr() for t in _composed._arrays(op_pass._held, "cpu")}:
            raise RuntimeError("generated passes require private staging")
    workspace = 8 * ((m + k) * width + max(1, push.work, pull.work))
    if max_bytes is not None and retained + workspace > max_bytes:
        raise MemoryError(f"plan needs {retained+workspace} bytes")
    codes, scales, err, normal = _encode(w.view(m, k, sites), dtype, scaling, width)
    if err > max_error or (max_normal_error is not None and normal > max_normal_error):
        raise ValueError(
            f"coefficient error {err} or normal error {normal} exceeds budget"
        )
    if retained != codes.nbytes + (0 if scales is None else scales.nbytes) + _retained(
        push, pull
    ):
        raise RuntimeError("unexpected staging storage")
    return TiledMix(
        op.ishape,
        op.oshape,
        storage,
        scaling,
        width,
        err,
        normal,
        retained,
        workspace,
        codes,
        scales,
        matrix,
        gain,
        push,
        pull,
        Lock(),
    )
