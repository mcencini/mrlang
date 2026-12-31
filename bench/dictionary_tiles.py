"""One-pass CPU INT8 screening and grouped exhaustive native reranking for #254."""

import json
from time import perf_counter_ns
from unittest.mock import patch

import torch

from bench.dictionary_int8 import angular
from bench.toeplitz_int8 import pack


def decode(codes, scales):
    rows = (codes.float() * scales).flatten(1).double()
    return rows / rows.norm(dim=1, keepdim=True)


def compress(unit, width, tile):
    """Build compact tiles without retaining a full decoded matrix."""
    if width <= 0 or unit.shape[1] % width or tile < 1:
        raise ValueError("need a positive tile and blocks dividing each component")
    chunks = []
    for u in unit.split(tile):
        real = torch.cat((u.real, u.imag), 1) if u.is_complex() else u
        codes, scales = pack(real.float(), width)
        d = (decode(codes, scales) - real).norm(dim=1).float()
        chunks.append(
            (codes, scales, torch.nextafter(d, torch.full_like(d, torch.inf)))
        )
    return chunks


def screen(chunks, x, cap):
    """Keep the largest cap+1 upper endpoints and a running maximum lower bound."""
    if cap < 1 or not chunks:
        raise ValueError("need a positive cap and dictionary")
    wide = x.to(torch.complex128 if x.is_complex() else torch.float64)
    size = wide.norm(dim=0)
    valid = (size > 0) & torch.isfinite(size)
    voxel = (wide / size).to(x.dtype)
    best = torch.full_like(x.real[0], -torch.inf)
    upper = best.new_empty(0, len(best))
    ids = upper.long()
    offset = 0
    for codes, scales, radius in chunks:
        q = decode(codes, scales).float()
        if q.shape[1] != len(x):
            q = torch.complex(*q.chunk(2, 1))
        c = (q.to(x.dtype).conj() @ voxel).abs()
        margin = (
            angular(c, radius[:, None]) + 16 * len(x) * torch.finfo(torch.float32).eps
        )
        valid &= torch.isfinite(c + margin).all(dim=0)
        best = torch.maximum(best, (c - margin).amax(dim=0))
        values, idx = (c + margin).topk(min(cap + 1, len(c)), dim=0)
        combined = torch.cat((upper, values))
        upper, keep = combined.topk(min(cap + 1, len(combined)), dim=0)
        ids = torch.cat((ids, idx + offset)).gather(0, keep)
        offset += len(c)
    survivors = upper >= best
    counts = survivors.sum(dim=0)
    accepted = valid & (counts > 0) & (counts <= cap)
    return ids[:cap].masked_fill(~(survivors[:cap] & accepted), -1)


def rerank(d, x, ids):
    """Batch all accepted signals on the sorted union, and all others on d."""
    import mrlang as mr

    ok = ids[0] >= 0
    index = torch.empty(x.shape[1], dtype=torch.int32)
    scale = torch.empty_like(x[0])
    union = torch.unique(ids[ids >= 0], sorted=True)
    sub = None
    if len(union):
        sub = mr.Dictionary(d.atoms[union])
        got = sub.match(x[:, ok])
        index[ok], scale[ok] = union[got.index].int(), got.scale
    if not ok.all():
        full = d.match(x[:, ~ok])
        index[~ok], scale[~ok] = full.index, full.scale
    return index, scale, len(union), sub


def elapsed(start):
    return (perf_counter_ns() - start) / 1e6


def measure(atoms, x, family, tile=1024, batch=128, cap=8, width=8):
    import mrlang as mr

    d = mr.Dictionary(atoms)
    ref = d.match(x)
    start = perf_counter_ns()
    chunks = compress(d._unit, width, tile)
    setup = elapsed(start)
    out = dict(
        family=family,
        complex=x.is_complex(),
        atoms=len(atoms),
        k=len(x),
        voxels=x.shape[1],
        tile=tile,
        batch=batch,
        cap=cap,
        width=width,
        packed_bytes=sum(t.nbytes for chunk in chunks for t in chunk),
        setup_ms=setup,
        samples_ms=[],
    )
    for trial in range(6):

        def baseline():
            start = perf_counter_ns()
            d.match(x)
            return elapsed(start)

        if trial % 2:
            full = baseline()
        screening = native = repeat = 0.0
        fallback = candidates = comparisons = 0
        for offset in range(0, x.shape[1], batch):
            part = slice(offset, offset + batch)
            y = x[:, part]
            start = perf_counter_ns()
            ids = screen(chunks, y, cap)
            screening += elapsed(start)
            start = perf_counter_ns()
            index, scale, union, sub = rerank(d, y, ids)
            native += elapsed(start)
            ok = ids[0] >= 0
            if sub is not None:
                signals = x[:, part][:, ok].contiguous()
                start = perf_counter_ns()
                sub.match(signals)
                repeat += elapsed(start)
                del sub
            if (ok & ~(ids == ref.index[part]).any(dim=0)).any():
                raise AssertionError("individually screened out the winner")
            if not torch.equal(index, ref.index[part]) or not torch.equal(
                scale, ref.scale[part]
            ):
                raise AssertionError("native answer changed")
            fallback += int((~ok).sum())
            candidates += int((ids >= 0).sum())
            comparisons += union * int(ok.sum())
        if not trial % 2:
            full = baseline()
        if trial:
            out["samples_ms"].append(
                dict(full=full, screen=screening, rerank=native, repeat=repeat)
            )
    out.update(fallback=fallback, candidates=candidates, union_comparisons=comparisons)
    return out


def signals(dtype):
    from test_dictionary import decays, image

    for family in ("random", "decays", "cluster"):
        g = torch.Generator().manual_seed(7)
        atoms = torch.randn(16384, 32, dtype=dtype, generator=g)
        if family == "cluster":
            atoms = atoms[:1024].repeat_interleave(16, 0) + 1e-4 * atoms
        if family == "decays":
            atoms = decays(16384, 32, dtype)
        x = image(atoms, (256,), dtype, noise=0 if family == "cluster" else 0.1)[0]
        yield family, atoms, x


def main():
    from mrlang import _equation

    torch.set_num_threads(1)
    with patch.object(_equation.Nearest, "whole", 1):
        for dtype in (torch.float32, torch.complex64):
            for family, atoms, x in signals(dtype):
                for batch in (128, 32):
                    print(
                        json.dumps(
                            measure(atoms, x, family, batch=batch), allow_nan=False
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
