"""Pack a compact CPU dictionary from a bounded raw row stream."""

import json
import math
import tempfile
from time import perf_counter_ns

import torch

from bench.dictionary_compact import FORMATS, Compact
from bench.dictionary_tiles import signals
from bench.dictionary_timed import ms


def block_size(count, kind, scratch):
    if not 1 <= count <= 2**24 or kind not in (torch.float32, torch.complex64):
        raise ValueError("need finite CPU rows, 32 coefficients each")
    # FP32 source, double norm input and one double scalar reduction.
    step = 32 * kind.itemsize * 3
    block = min(64, count, (scratch - 8) // step)
    if block < 1:
        raise MemoryError("need scratch for a row")
    return block, block * step + 8


def fill(source, target):
    """Complete short reads directly into the CPU tensor."""
    view = memoryview(target.numpy()).cast("B")
    while view:
        used = source.readinto(view)
        if not used:
            raise EOFError("incomplete atom data")
        if not 0 < used <= len(view):
            raise ValueError("invalid read size")
        view = view[used:]


@torch.no_grad()
def pack(source, count, kind, storage, budget, scratch):
    """Read exactly count raw native-endian rows, with no shape header."""
    block, _ = block_size(count, kind, scratch)
    obj = Compact.__new__(Compact)
    obj._allocate(count, kind, storage, budget)
    raw = torch.empty((block, 32), dtype=kind)
    wide = torch.empty_like(
        raw, dtype=torch.complex128 if kind.is_complex else torch.float64
    )
    for base in range(len(obj.rows)):
        group = obj.rows[base]
        valid = min(64, count - 64 * base)
        norms = obj.norm[64 * base : 64 * base + 64]
        for j in range(0, valid, block):
            n = min(block, valid - j)
            fill(source, raw[:n])
            # Round into final storage before measuring norms of decoded rows.
            for k, (a, b) in enumerate(
                ((raw.real, wide.real), (raw.imag, wide.imag))
                if kind.is_complex
                else ((raw, wide),)
            ):
                dest = group[32 * k : 32 * k + 32, j : j + n].T
                dest.copy_(a[:n])
                b[:n].copy_(dest)
            sizes = norms[j : j + n]
            torch.linalg.vector_norm(wide[:n], dim=1, out=sizes)
            if not (
                float(sizes.min()) >= 1 / torch.finfo(torch.float32).max
                and math.isfinite(float(sizes.max()))
            ):
                raise ValueError("invalid stored row or reciprocal")
        if valid < 64:
            group[:, valid:].copy_(group[:, valid - 1 : valid])
            norms[valid:].copy_(norms[valid - 1 : valid])
    return obj


def measure(family, atoms):
    count = len(atoms)
    budget = atoms.nbytes + count * 8
    with tempfile.TemporaryFile(buffering=0) as source:
        atoms.numpy().tofile(source)
        for storage in FORMATS:
            ref = Compact(atoms, storage, budget)
            for scratch in (8192, 65536):
                block, used = block_size(count, atoms.dtype, scratch)
                source.seek(0)
                start = perf_counter_ns()
                obj = pack(source, count, atoms.dtype, storage, budget, scratch)
                elapsed = ms(start)
                if (
                    source.tell() != atoms.nbytes
                    or not torch.equal(ref.rows, obj.rows)
                    or not torch.equal(ref.norm, obj.norm)
                ):
                    raise AssertionError("streamed table changed")
                yield dict(
                    family=family,
                    complex=atoms.is_complex(),
                    storage=storage,
                    source_bytes=source.tell(),
                    table_bytes=obj.rows.nbytes + obj.norm.nbytes,
                    limit=scratch,
                    block=block,
                    scratch_bytes=used,
                    pack_ms=elapsed,
                )
                del obj


def main():
    torch.set_num_threads(1)
    for dtype in (torch.float32, torch.complex64):
        for family, atoms, _ in signals(dtype):
            for record in measure(family, atoms):
                print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
