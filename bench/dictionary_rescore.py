"""Rescore bounded prefixes from half storage using the native CPU score function."""

import ctypes
import json
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

from bench.dictionary_half import load, relative, store
from bench.dictionary_tiles import signals


def compile_cpu(folder, filename):
    source = Path(filename).resolve().with_suffix(".cpp")
    lib = Path(folder) / source.with_suffix(".so").name
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-shared",
            "-fPIC",
            "-I",
            str(source.parents[1] / "runtime"),
            str(source),
            "-o",
            str(lib),
        ],
        check=True,
    )
    return ctypes.CDLL(str(lib))


def build(folder):
    f = compile_cpu(folder, __file__).shortlist
    f.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 5 + [ctypes.c_void_p] * 3
    f.restype = ctypes.c_int
    return f


def split(x):
    return (
        (torch.cat((x.real, x.imag), dim=1) if x.is_complex() else x)
        .float()
        .contiguous()
    )


def shortlist(f, rows, original, x, cap=16):
    if (
        rows.ndim != 2
        or x.ndim != 2
        or rows.shape != original.shape
        or x.shape[0] != rows.shape[1]
        or any(
            t.device.type != "cpu" or t.is_complex() != rows.is_complex()
            for t in (rows, original, x)
        )
    ):
        raise ValueError("expected matching CPU atoms and signals")
    n = x.shape[1]
    ids = torch.empty((n, cap + 1), dtype=torch.int32)
    rounded = torch.empty_like(ids, dtype=torch.float32)
    exact = torch.empty((n, cap), dtype=torch.float32)
    inputs = split(rows), split(original), split(x.mT)
    if not f(
        *(t.data_ptr() for t in inputs),
        len(rows),
        n,
        len(x),
        x.is_complex(),
        cap + 1,
        ids.data_ptr(),
        rounded.data_ptr(),
        exact.data_ptr(),
    ):
        raise ValueError("need complete native groups and a bounded prefix")
    return ids, rounded, exact


def choose(ids, rounded, exact, k):
    if not 1 <= k <= exact.shape[1]:
        raise ValueError("invalid prefix")
    chosen = ids[:, :k]
    values = exact[:, :k]
    best = values.amax(dim=1, keepdim=True)
    index = chosen.masked_fill(values != best, torch.iinfo(ids.dtype).max).amin(dim=1)
    return index, rounded[:, k - 1] == rounded[:, k]


def measure(f, family, atoms, x):
    import mrlang as mr

    original = mr.Dictionary(atoms)
    ref = original.match(x).index
    projection = original.project(x.clone())
    control, _, _ = shortlist(f, original._unit, original._unit, x)
    if not torch.equal(control[:, 0], ref):
        raise AssertionError("FP32 ranking differs from native")
    for name, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        packed = store(atoms, dtype)
        d = mr.Dictionary(load(packed, atoms.is_complex()))
        ids, rounded, exact = shortlist(f, d._unit, original._unit, x)
        if not torch.equal(ids[:, 0], d.match(x).index):
            raise AssertionError("half-storage ranking differs from native")
        for k in (1, 2, 4, 8, 16):
            index, tie = choose(ids, rounded, exact, k)
            changed = index != ref
            if (changed & (ids[:, :k] == ref[:, None]).any(dim=1)).any():
                raise AssertionError("rescoring lost an available native winner")
            y = torch.empty_like(x)
            original._onto(x, 0, y, place=index.float())
            if not torch.equal(y[:, ~changed], projection[:, ~changed]):
                raise AssertionError("recovered row changed its projection")
            yield dict(
                family=family,
                complex=x.is_complex(),
                storage=name,
                k=k,
                voxels=x.shape[1],
                packed_bytes=packed.nbytes,
                original_bytes=atoms.nbytes,
                misses=int(changed.sum()),
                ties=int(tie.sum()),
                misses_after_tie_fallback=int((changed & ~tie).sum()),
                projection_rel=relative(y, projection),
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
