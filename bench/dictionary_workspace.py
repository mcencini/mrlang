"""One explicit scratch allocation for compact CPU matching and projection."""

import ctypes
import json
import tempfile
from time import perf_counter_ns
from unittest.mock import patch

import torch

from bench import dictionary_compact
from bench.dictionary_compact import FORMATS, Compact
from bench.dictionary_half import load, store
from bench.dictionary_rescore import compile_cpu
from bench.dictionary_tiles import signals
from bench.dictionary_timed import ms


def build(folder):
    f = compile_cpu(folder, dictionary_compact.__file__).tiled
    p, i = ctypes.c_void_p, ctypes.c_int
    f.argtypes = [p] * 3 + [i] * 4 + [p] * 4 + [i, i]
    f.restype = i
    return f


def check(x):
    if (
        x.device.type != "cpu"
        or x.ndim != 2
        or len(x) != 32
        or not 1 <= x.shape[1] < 2**31
        or not x.is_contiguous()
        or x.is_neg()
        or x.is_conj()
        or x.dtype not in (torch.float32, torch.complex64)
    ):
        raise ValueError("expected contiguous CPU signals")


def workspace(x, budget):
    check(x)
    step = 4 * (1 + 32 * (1 + x.is_complex()))
    tile = min(x.shape[1], budget // step - 64, 65536)
    if tile < 1:
        raise MemoryError("need room for one group and one voxel")
    return tile, torch.empty((tile + 64) * step // 4, dtype=torch.float32)


def apply(f, d, x, room):
    check(x)
    if (
        room.numel() >= 2**31
        or room.is_neg()
        or any(
            room.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
            for t in (x, d.rows, d.norm)
        )
        or d.dtype != x.dtype
        or room.device.type != "cpu"
        or room.dtype != torch.float32
        or not room.is_contiguous()
    ):
        raise ValueError("invalid signal dtype or workspace")
    index = torch.empty(x.shape[1], dtype=torch.int32)
    scale = torch.empty_like(x[0])
    proj = torch.empty_like(x)
    if not f(
        d.rows.data_ptr(),
        d.norm.data_ptr(),
        x.data_ptr(),
        d.count,
        len(index),
        x.is_complex(),
        d.format,
        index.data_ptr(),
        scale.data_ptr(),
        proj.data_ptr(),
        room.data_ptr(),
        room.numel(),
        0,
    ):
        raise ValueError("invalid workspace or nonfinite signal")
    return index, scale, proj


def measure(f, family, atoms, first):
    import mrlang as mr
    from test_dictionary import image

    more = image(
        atoms, (257,), first.dtype, noise=0 if family == "cluster" else 0.1, seed=2
    )[0]
    x = torch.cat((first, more), dim=1).contiguous()
    for name, dtype in FORMATS.items():
        d = Compact(atoms, name, atoms.nbytes + 8 * len(atoms))
        oracle = mr.Dictionary(load(store(atoms, dtype), atoms.is_complex()))
        want = oracle.match(x)
        proj = oracle.project(x.clone())
        previous = None
        for budget in (24 * 1024, 128 * 1024):
            tile, room = workspace(x, budget)
            times = []
            for _ in range(4):
                start = perf_counter_ns()
                got = apply(f, d, x, room)
                times.append(ms(start))
            if previous is not None and not all(
                torch.equal(a, b) for a, b in zip(previous, got, strict=True)
            ):
                raise AssertionError("workspace changed results")
            previous = got
            if not torch.equal(got[0], want.index):
                raise AssertionError("native labels differ")
            torch.testing.assert_close(got[1], want.scale, rtol=2e-6, atol=2e-6)
            torch.testing.assert_close(got[2], proj, rtol=2e-6, atol=2e-6)
            yield dict(
                family=family,
                complex=x.is_complex(),
                storage=name,
                voxels=x.shape[1],
                budget=budget,
                tile=tile,
                workspace=room.nbytes,
                outputs=sum(y.nbytes for y in got),
                scale_max=float((got[1] - want.scale).abs().max()),
                projection_max=float((got[2] - proj).abs().max()),
                apply_ms=times[1:],
            )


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
