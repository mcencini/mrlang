"""Warm CPU timing of online half-storage matching with actual FP32 fallback."""

import ctypes
import json
import random
import tempfile
from time import perf_counter_ns
from unittest.mock import patch

import torch

from bench.dictionary_adaptive import WIDTHS, bounds
from bench.dictionary_half import load, store
from bench.dictionary_rescore import compile_cpu, split
from bench.dictionary_tiles import signals


def build(folder):
    f = compile_cpu(folder, __file__).adaptive
    p = ctypes.c_void_p
    f.argtypes = [p] * 4 + [ctypes.c_int] * 8 + [ctypes.c_double] * 2 + [p] * 3
    f.restype = ctypes.c_int
    return f


def prepare(d, dtype):
    import mrlang as mr

    packed = store(d.atoms, dtype)
    decoded = mr.Dictionary(load(packed, d.atoms.is_complex()))
    norms = torch.linalg.vector_norm(decoded.atoms.to(d._unit.dtype), dim=1)
    if packed.ndim == 3:
        packed = packed.transpose(1, 2).contiguous()
    grouped = packed.view(len(norms) // 64, 64, -1).transpose(1, 2).contiguous()
    return grouped, norms, split(d._unit), bounds(d._unit, decoded._unit)


def ms(start):
    return (perf_counter_ns() - start) * 1e-6


def match(f, d, table, x, cap, batch, *, fixed=False, refine=False, audit=None):
    start = perf_counter_ns()
    rows, norms, unit, limits = table
    components = 64 if x.is_complex() else 32
    three = rows.dtype == torch.uint8 and cap > 0
    layout = (len(unit) // 64, components, 64)
    if (
        x.ndim != 2
        or len(x) != 32
        or not 1 <= batch <= 256
        or any(t.device.type != "cpu" for t in (x, rows, norms, unit))
        or any(not t.is_contiguous() for t in (rows, norms, unit))
        or norms.dtype != torch.float64
        or norms.shape != (len(unit),)
        or unit.dtype != torch.float32
        or unit.shape != (len(d.atoms), components)
        or rows.shape != ((*layout, 3) if three else layout)
        or (
            not three
            and rows.dtype
            not in ((torch.float16, torch.bfloat16) if cap else (torch.float32,))
        )
    ):
        raise ValueError("unexpected timed fixture")
    index = torch.empty(x.shape[1], dtype=torch.int32)
    width = torch.empty_like(index)
    counts = (ctypes.c_int64 * 2)() if audit is not None else None
    inputs = split(x.mT)
    for i in range(0, len(index), batch):
        part = inputs[i : i + batch]
        if not f(
            rows.data_ptr(),
            norms.data_ptr(),
            unit.data_ptr(),
            part.data_ptr(),
            len(unit),
            len(part),
            len(x),
            x.is_complex(),
            2 if three else rows.dtype == torch.bfloat16,
            cap,
            fixed,
            refine,
            *limits,
            index[i:].data_ptr(),
            width[i:].data_ptr(),
            counts,
        ):
            raise ValueError("unsupported fixture")
    if audit is not None:
        audit.update(extra_scans=counts[0], survivor_groups=counts[1])
    fallback = index < 0
    before = perf_counter_ns()
    if fallback.any():
        index[fallback] = d.match(x[:, fallback]).index
    fallback_ms = ms(before)
    scale = (d._unit[index].to(x.dtype).conj() * x.mT).sum(dim=1) * d._over[
        index, 0
    ].float()
    return index, scale, width, ms(start), fallback_ms


def measure(f, family, atoms, x):
    import mrlang as mr

    d = mr.Dictionary(atoms)
    ref = d.match(x)
    for name, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        start = perf_counter_ns()
        table = prepare(d, dtype)
        setup = ms(start)
        configs = [(16, 256), (63, 256), (63, 32)]
        records = {}
        fp32 = table[2].view(len(atoms) // 64, 64, -1).transpose(1, 2).contiguous()
        control = (fp32, *table[1:])
        full = []
        grouped = []
        order = random.Random(254)
        for turn in range(6):
            choices = [None, (0, 256), *configs]
            order.shuffle(choices)
            for case in choices:
                if case is None:
                    start = perf_counter_ns()
                    d.match(x)
                    elapsed = ms(start)
                    if turn:
                        full.append(elapsed)
                    continue
                cap, batch = case
                index, scale, width, total, extra = match(
                    f, d, table if cap else control, x, cap, batch
                )
                if not torch.equal(index, ref.index):
                    raise AssertionError(
                        (family, name, case, int((index != ref.index).sum()))
                    )
                torch.testing.assert_close(scale, ref.scale, rtol=2e-6, atol=2e-6)
                if not cap:
                    if turn:
                        grouped.append(total)
                    continue
                counts = {str(k): int((width == k).sum()) for k in WIDTHS if k <= cap}
                record = records.setdefault(
                    case,
                    dict(
                        family=family,
                        complex=x.is_complex(),
                        storage=name,
                        cap=cap,
                        batch=batch,
                        setup_ms=setup,
                        full_ms=full,
                        grouped_ms=grouped,
                        adaptive_ms=[],
                        fallback_ms=[],
                        accepted=counts,
                        fallback=int((width == 0).sum()),
                        scale_max=float((scale - ref.scale).abs().max()),
                        packed_bytes=table[0].nbytes,
                        norm_bytes=table[1].nbytes,
                        unit_bytes=table[2].nbytes,
                    ),
                )
                if counts != record["accepted"]:
                    raise AssertionError("inconsistent stops")
                if turn:
                    record["adaptive_ms"].append(total)
                    record["fallback_ms"].append(extra)
        yield from records.values()


def main():
    from mrlang import _equation

    torch.set_num_threads(1)
    with (
        tempfile.TemporaryDirectory() as folder,
        patch.object(_equation.Nearest, "whole", 1),
    ):
        f = build(folder)
        for dtype in (torch.float32, torch.complex64):
            for args in signals(dtype):
                for record in measure(f, *args):
                    print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
