"""One raw CPU table plus row norms. The fixture oracle runs separately."""

import ctypes
import json
import tempfile
from time import perf_counter_ns
from unittest.mock import patch

import torch

from bench.dictionary_half import load, relative, store
from bench.dictionary_rescore import compile_cpu, split
from bench.dictionary_tiles import signals
from bench.dictionary_timed import ms

FORMATS = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def build(folder):
    f = compile_cpu(folder, __file__).compact
    p = ctypes.c_void_p
    f.argtypes = [p] * 3 + [ctypes.c_int] * 5 + [p]
    f.restype = ctypes.c_int
    return f


class Compact:
    @torch.no_grad()
    def __init__(self, atoms, storage, budget):
        if (
            atoms.ndim != 2
            or atoms.shape[1] != 32
            or not 1 <= len(atoms) <= 2**24
            or atoms.device.type != "cpu"
            or atoms.dtype not in (torch.float32, torch.complex64)
        ):
            raise ValueError("expected nonempty CPU rows of length 32")
        self._allocate(len(atoms), atoms.dtype, storage, budget)
        dtype = self.rows.dtype
        n, c, _ = self.rows.shape
        for i in range(n):
            chunk = atoms[64 * i : 64 * i + 64].resolve_conj().resolve_neg()
            if len(chunk) < 64:
                chunk = torch.cat((chunk, chunk[-1:].expand(64 - len(chunk), -1)))
            packed = store(chunk, dtype)
            wide = torch.complex128 if atoms.is_complex() else torch.float64
            norms = load(packed, atoms.is_complex()).to(wide).norm(dim=1)
            if not torch.isfinite(norms.reciprocal().float()).all():
                raise ValueError("unrepresentable reciprocal")
            self.norm[64 * i : 64 * i + 64] = norms
            if packed.ndim == 3:
                packed = packed.transpose(1, 2)
            self.rows[i] = packed.reshape(64, c).T

    def _allocate(self, count, kind, storage, budget):
        self.count = count
        self.dtype = kind
        self.format = list(FORMATS).index(storage)
        dtype = FORMATS[storage]
        n = (count + 63) // 64
        c = 64 if kind.is_complex else 32
        if n * 64 * (c * dtype.itemsize + 8) > budget:
            raise MemoryError("packed table and norms exceed budget")
        self.rows = torch.empty((n, c, 64), dtype=dtype)
        self.norm = torch.empty(n * 64, dtype=torch.double)

    @torch.no_grad()
    def apply(self, f, x):
        if (
            x.device.type != "cpu"
            or x.dtype != self.dtype
            or x.ndim != 2
            or len(x) != 32
            or not 1 <= x.shape[1] <= 256
            or not torch.isfinite(x).all()
        ):
            raise ValueError("expected 1 to 256 finite matching signals")
        v = split(x.mT)
        index = torch.zeros(len(v), dtype=torch.int32)
        if not f(
            self.rows.data_ptr(),
            self.norm.data_ptr(),
            v.data_ptr(),
            len(self.norm),
            len(v),
            len(x),
            x.is_complex(),
            self.format,
            index.data_ptr(),
        ):
            raise ValueError("unsupported table")
        index.clamp_max_(self.count - 1)
        raw = self.rows[index // 64, :, index % 64].float()
        if x.is_complex():
            raw = torch.complex(*raw.chunk(2, dim=1))
        norm = self.norm[index]
        wide = torch.complex128 if x.is_complex() else torch.float64
        unit = (raw.to(wide) / norm[:, None]).to(x.dtype)
        dot = (unit.conj() * x.mT).sum(dim=1)
        return index, dot * norm.reciprocal().float(), (unit * dot[:, None]).mT


def measure(f, family, atoms, x):
    import mrlang as mr

    original = mr.Dictionary(atoms)
    ref = original.match(x)
    proj = original.project(x.clone())
    for name, dtype in FORMATS.items():
        start = perf_counter_ns()
        compact = Compact(atoms, name, atoms.nbytes + 8 * len(atoms))
        setup = ms(start)
        times = []
        for _ in range(4):
            start = perf_counter_ns()
            ids, scale, y = compact.apply(f, x)
            times.append(ms(start))
        oracle = mr.Dictionary(load(store(atoms, dtype), atoms.is_complex()))
        want = oracle.match(x)
        if not torch.equal(ids, want.index):
            raise AssertionError((name, family, int((ids != want.index).sum())))
        torch.testing.assert_close(scale, want.scale, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(y, oracle.project(x.clone()), atol=2e-6, rtol=2e-6)
        yield dict(
            family=family,
            complex=x.is_complex(),
            storage=name,
            rows_bytes=compact.rows.nbytes,
            norm_bytes=compact.norm.nbytes,
            setup_ms=setup,
            apply_ms=times[1:],
            changed=int((ids != ref.index).sum()),
            scale_rel=relative(scale, ref.scale),
            projection_rel=relative(y, proj),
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
