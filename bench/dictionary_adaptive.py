"""Offline width selection on #497 native FP32 prefixes, CPU development signals."""

import json
import math
import tempfile
from unittest.mock import patch

import torch

from bench.dictionary_half import load, store
from bench.dictionary_rescore import build, choose, shortlist, split
from bench.dictionary_tiles import signals

WIDTHS = (1, 2, 4, 8, 16, 32, 63)


def bounds(original, decoded):
    """One chord and absolute score allowance for the entire pair of tables."""
    u, q = (split(t).double() for t in (original, decoded))
    nu, nq = (t.norm(dim=1, keepdim=True) for t in (u, q))
    d = float((u / nu - q / nq).norm(dim=1).max())
    deviation = max(float((norm - 1).abs().max()) for norm in (nu, nq))
    if not (0 <= d < 1 and 0 <= deviation < 1e-5):
        raise ValueError("unexpected row directions")
    components = u.shape[1]
    eps = 2.0**-24
    gamma = components * eps / (1 - components * eps)
    dot = gamma * (math.sqrt(2) if original.is_complex() else 1)
    slack = deviation + (1 + deviation) * (dot + (1 + dot) * 2 * eps)
    return d + 1e-12, slack + 1e-12


def upper(c, chord):
    """Largest possible correlation after turning a unit direction by this chord."""
    cos = 1 - chord**2 / 2
    sin = math.sqrt(1 - cos**2)
    moved = c * cos + (1 - c.square()).clamp_min(0).sqrt() * sin
    return torch.where(c >= cos, 1.0, moved)


def normalized(x, scores):
    """Undo the native near_one power of two for these moderate fixture amplitudes."""
    s = split(x.mT).double()
    peak = s.abs().amax(dim=1)
    if not ((peak >= 2.0**-40) & (peak <= 2.0**40)).all():
        raise ValueError("outside the signal range of this experiment")
    norm = torch.ldexp(s.norm(dim=1), 1 - torch.frexp(peak).exponent)
    return scores.double().sqrt() / norm[:, None]


def widths(rounded, exact, chord, slack, cap):
    """First sufficient prefix or zero for exhaustive fallback."""
    if cap not in WIDTHS or cap > exact.shape[1]:
        raise ValueError("unsupported cap")
    take = torch.zeros(len(exact), dtype=torch.int64)
    for k in WIDTHS:
        if k > cap:
            break
        incumbent = exact[:, :k].amax(dim=1)
        next_score = rounded[:, k]
        ceiling = upper(next_score + slack, chord) + slack
        valid = torch.isfinite(incumbent) & torch.isfinite(next_score)
        take[(take == 0) & valid & (incumbent > ceiling)] = k
    return take


def measure(f, family, atoms, x):
    import mrlang as mr

    original = mr.Dictionary(atoms)
    ref = original.match(x).index
    for name, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        d = mr.Dictionary(load(store(atoms, dtype), atoms.is_complex()))
        chord, slack = bounds(original._unit, d._unit)
        ids, rounded, exact = shortlist(f, d._unit, original._unit, x, cap=63)
        if not torch.equal(ids[:, 0], d.match(x).index):
            raise AssertionError("half-storage ranking differs from native")
        a, b = normalized(x, rounded), normalized(x, exact)
        for cap in (16, 32, 63):
            take = widths(a, b, chord, slack, cap)
            fallback = take == 0
            found = torch.empty_like(ref)
            counts = {}
            for k in WIDTHS:
                if k > cap:
                    break
                ok = take == k
                counts[str(k)] = int(ok.sum())
                found[ok] = choose(ids, rounded, exact, k)[0][ok]
            if fallback.any():
                found[fallback] = original.match(x[:, fallback]).index
            fixed = choose(ids, rounded, exact, cap)[0]
            if ((fixed != ref) & ~fallback).any():
                raise AssertionError("an accepted prefix precedes a fixed-cap miss")
            yield dict(
                family=family,
                complex=x.is_complex(),
                storage=name,
                cap=cap,
                atoms=len(atoms),
                voxels=len(ref),
                chord=chord,
                slack=slack,
                accepted=counts,
                fallback=int(fallback.sum()),
                fixed_misses=int((fixed != ref).sum()),
                final_misses=int((found != ref).sum()),
                prefix_rows=int(take.sum()) + cap * int(fallback.sum()),
                fallback_rows=int(fallback.sum()) * len(atoms),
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
