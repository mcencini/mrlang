"""Common one-coil CPU decode for compact SENSE accuracy experiments."""

import json
import math
import sys
from functools import partial

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from bench.cg_map_budget import envelope, measure
from bench.cg_refinement import inputs
from bench.toeplitz_int8 import pack

FORMATS = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "int8": torch.int8,
    "int8x16": torch.int8,
}


MAP_TYPES = {
    **FORMATS,
    "int16": torch.int16,
    "int16x16": torch.int16,
    "fit16x16": torch.int16,
    "byte16x16": torch.int16,
    "peakbyte16x16": torch.int16,
}
BLOCK = {
    "int8x16": 16,
    "int16x16": 16,
    "fit16x16": 16,
    "byte16x16": 16,
    "peakbyte16x16": 16,
}


def fit_scale(blocks, codes, scales):
    """Try nearby larger FP32 scales. Compare actual decoded block SSE."""
    limit = torch.iinfo(codes.dtype).max
    blocks = blocks.view_as(codes)
    error = (blocks.double() - codes.float() * scales).square().sum(-1, keepdim=True)
    best = scales
    for step in range(1, 33):
        trial = scales * (1 + step / 8192)
        rounded = (blocks / trial).round().clamp(-limit, limit)
        cost = (blocks.double() - rounded * trial).square().sum(-1, keepdim=True)
        improved = cost < error
        best = torch.where(improved, trial, best)
        codes = torch.where(improved, rounded.to(codes.dtype), codes)
        error = torch.where(improved, cost, error)
    return codes, best


def byte_scale(pairs, width, *, fit):
    """Fit INT16 blocks with one shared FP32 power of two and byte multipliers."""
    if not torch.isfinite(pairs).all():
        raise ValueError("nonfinite maps")
    limit = torch.iinfo(torch.int16).max
    blocks = pairs.view(len(pairs), -1, width)
    codes = torch.zeros_like(blocks, dtype=torch.int16)
    peak = blocks.abs().amax(dim=-1, keepdim=True)
    maximum = float(peak.max())
    exponent = math.ceil(math.log2(maximum / (255 * limit))) if maximum else 0
    unit = pairs.new_tensor(2.0**exponent)
    if not unit > 0:
        raise ValueError("scale underflow")
    lo = (peak.double() / (float(unit) * limit)).ceil().clamp_min(1).float()
    if not (lo <= 255).all():
        raise ValueError("unrepresentable map")
    error = torch.full_like(peak, float("inf"), dtype=torch.float64)
    best = lo
    exact = blocks.double()
    for step in range(33 if fit else 1):
        q = (lo + step).clamp_max(255)
        rounded = (blocks / (q * unit)).round().clamp(-limit, limit)
        cost = (exact - rounded * q * unit).square().sum(-1, keepdim=True)
        improved = cost < error
        best = torch.where(improved, q, best)
        codes = torch.where(improved, rounded.to(codes.dtype), codes)
        error = torch.where(improved, cost, error)
    if not torch.isfinite(error).all():
        raise ValueError("unrepresentable map")
    return codes, best.byte(), unit


def three_bytes(pairs):
    """E8M15 components, round nearest with ties to even."""
    if sys.byteorder != "little":
        raise ValueError("three-byte maps require little endian")
    if not torch.isfinite(pairs).all():
        raise ValueError("nonfinite maps")
    bits = pairs.view(torch.int32)
    rounded = (bits + 127 + ((bits >> 8) & 1)) & -256
    if not torch.isfinite(rounded.view(torch.float32)).all():
        raise ValueError("unrepresentable map")
    return rounded.view(torch.uint8).view(*pairs.shape, 4)[..., 1:].contiguous()


def decode_three(codes, dest):
    raw = dest.view(torch.uint8).view(*dest.shape, 4)
    raw[..., 0].zero_()
    raw[..., 1:].copy_(codes)


def layout(shape, storage, *, reuse=False):
    """Retained map bytes and the reusable one-coil decode buffer."""
    coils, h, w = shape
    if min(shape) < 1:
        raise ValueError("empty grid")
    sites = h * w
    if storage == "fp32":
        return 8 * coils * sites, 0
    width = BLOCK.get(storage, 2 * sites)
    if 2 * sites % width:
        raise ValueError("incomplete scale block")
    components = 2 * math.prod(shape)
    if storage == "three":
        return components * 3 + sites + 4 * 8, 0 if reuse else 8 * sites
    dtype = MAP_TYPES[storage]
    scales = components // width * 4 if dtype in (torch.int8, torch.int16) else 0
    if storage in ("byte16x16", "peakbyte16x16"):
        scales = components // width + 4
    return components * dtype.itemsize + scales + sites + 4 * 8, (
        0 if reuse else 8 * sites
    )


class Packed:
    """Immutable maps, binary mask and a single reusable real/imag pair buffer."""

    def __init__(self, maps, mask, storage, budget, *, reuse=False):
        if (
            maps.ndim != 3
            or maps.dtype != torch.complex64
            or mask.dtype != torch.bool
            or mask.shape != maps.shape[1:]
            or maps.device.type != "cpu"
            or mask.device.type != "cpu"
            or maps.requires_grad
            or not maps.is_contiguous()
            or not maps.numel()
        ):
            raise ValueError("need fixed complex64 CPU coils and a binary grid")
        self.mask = mask
        pairs = torch.view_as_real(maps)
        dtype = torch.uint8 if storage == "three" else MAP_TYPES[storage]
        width = BLOCK.get(storage, pairs[0].numel())
        self.payload, decode = layout(maps.shape, storage, reuse=reuse)
        if self.payload + decode > budget:
            raise MemoryError("map, metadata and decode budget exceeded")
        self.unit = None
        self.scales = None
        if dtype == torch.uint8:
            self.codes = three_bytes(pairs)
        elif storage in ("byte16x16", "peakbyte16x16"):
            codes, self.scales, self.unit = byte_scale(
                pairs, width, fit=storage == "byte16x16"
            )
            self.codes = codes.view_as(pairs)
        elif dtype in (torch.int8, torch.int16):
            codes, scales = pack(pairs, width, dtype=dtype)
            if storage == "fit16x16":
                codes, scales = fit_scale(pairs, codes, scales)
            self.codes = codes.view_as(pairs)
            self.scales = scales
        else:
            self.codes = pairs.to(dtype)
        if not torch.isfinite(self.codes).all():
            raise ValueError("unrepresentable map")
        self.buffer = torch.empty_like(pairs[0]) if decode else None
        if decode and self.buffer.untyped_storage().nbytes() != decode:
            raise AssertionError("unexpected coil buffer")

    def coil(self, i, scratch=None):
        buffer = self.buffer
        if buffer is None:
            if (
                scratch is None
                or scratch.dtype != torch.complex64
                or not scratch.is_contiguous()
            ):
                raise ValueError("need a contiguous complex64 coil workspace")
            buffer = torch.view_as_real(scratch)
        if self.codes.dtype == torch.uint8:
            decode_three(self.codes[i], buffer)
        else:
            buffer.copy_(self.codes[i])
        if self.scales is not None:
            buffer.view(self.scales.shape[1], -1).mul_(self.scales[i])
            if self.unit is not None:
                buffer.mul_(self.unit)
        return torch.view_as_complex(buffer)

    def metadata(self, maps):
        # Full temporary allowed only at pack time. Check actual retained storage.
        if self.codes.dtype == torch.uint8:
            decoded = torch.empty_like(torch.view_as_real(maps))
            decode_three(self.codes, decoded)
        else:
            decoded = self.codes.float()
        if self.scales is not None:
            decoded.view(*self.scales.shape[:2], -1).mul_(self.scales)
            if self.unit is not None:
                decoded.mul_(self.unit)
        meta = envelope(maps, decoded)
        kept = [self.codes, meta[0]]
        if self.scales is not None:
            kept.append(self.scales)
        if self.unit is not None:
            kept.append(self.unit)
        if sum(t.untyped_storage().nbytes() for t in kept) + 32 != self.payload:
            raise AssertionError("unexpected retained storage")
        return meta

    def __call__(self, x):
        axes = (-2, -1)
        images = x.new_empty((len(self.codes), *x.shape))
        for i, out in enumerate(images):
            # Decode straight into the FFT destination before multiplying.
            torch.mul(x, self.coil(i, out), out=out)
        data = torch.fft.fft2(torch.fft.ifftshift(images, dim=axes), norm="ortho")
        return torch.fft.fftshift(data, dim=axes).mul_(self.mask)

    def H(self, data):
        axes = (-2, -1)
        y = torch.fft.ifftshift(data * self.mask, dim=axes)
        images = torch.fft.fftshift(torch.fft.ifft2(y, norm="ortho"), dim=axes)
        x = torch.zeros_like(images[0])
        for i, image in enumerate(images):
            # The private masked FFT input is dead after the inverse.
            x.addcmul_(self.coil(i, y[0]).conj_physical_(), image)
        return x

    def N(self, x):
        return self.H(self(x))


def prepare(seed, rate, budget, *, storage):
    return from_inputs(*inputs(seed, rate), budget, storage)


def from_inputs(maps, mask, data, budget, storage, *, reuse=False):
    import mrlang as mr

    source = StorageWeakRef(maps.untyped_storage())
    op = Packed(maps, mask, storage, budget, reuse=reuse)
    b = mr.Sense(maps, mask=mask, storage=torch.complex64).H(data)
    return op, b, op.metadata(maps), op.payload, source


def study(seed, rate, shift):
    for storage in FORMATS:
        row = measure(
            seed,
            rate,
            shift,
            image=True,
            budget=6432,
            prepare_operator=partial(prepare, storage=storage),
        )
        row.update(storage=storage, decode_bytes=row["original_bytes"] // 4)
        yield row


def main():
    torch.set_num_threads(1)
    prepare(254, 0.5, 6432, storage="fp16")
    for seed in range(254, 260):
        for rate in (0.2, 0.5):
            for shift in (0.001, 0.1):
                for record in study(seed, rate, shift):
                    print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
