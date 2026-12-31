"""Separate compact scorer differences from path changes during CPU FISTA."""

import json
from collections import Counter
from unittest.mock import patch

import mrlang as mr
import torch
from mrlang._compact_dictionary import CompactDictionary

from bench.dictionary_reconstruction import AMBIGUOUS, fixture


def trace(d, normal, b, initial):
    # Snapshot before the in-place projection overwrites its own input.
    calls = []
    apply = d._apply

    def record(x, axis, out=None, place=None, scale=None):
        assert axis == 0 and out is x and place is None
        before = x.clone()
        result = apply(x, axis, out, place, scale)
        calls.append((before, out.clone()))
        return result

    with patch.object(d, "_apply", record):
        final = mr.fista(
            normal,
            b,
            mr.priors.InDictionary(d),
            x0=initial.clone(),
            iters=40,
            step=0.95,
        )
    return calls, final


def peak_scaled(x):
    # The compact Python scorer divides by the largest real or imaginary
    # component. Feeding this to the native scorer removes its scale choice.
    parts = torch.view_as_real(x.flatten(1).T.contiguous())
    peak = parts.abs().amax((1, 2), keepdim=True)
    scaled = torch.view_as_complex(parts / peak.masked_fill(peak == 0, 1))
    return scaled.T.reshape_as(x)


def scores(rows, x):
    # The entire reference table is small here (400 rows by 576 voxels).
    v = x.flatten(1).cdouble()
    return (rows.conj() @ v).abs() / v.norm(dim=0).clamp_min(1e-30)


def take(score, index):
    return score.gather(0, index.long().reshape(1, -1))[0]


def check_fixed(d, x, fit, projected):
    out = torch.empty_like(x)
    scale = torch.empty_like(fit.scale)
    d._apply(x, 0, out=out, place=fit.index, scale=scale)
    if not torch.equal(scale, fit.scale) or not torch.equal(out, projected):
        raise AssertionError("changing the backend changed a fixed-label result")


@torch.no_grad()
def measure(seed, complex_rows, snr, counts):
    a, data, atoms, rates, _, _ = fixture(seed, complex_rows, snr)
    b = a.H(data)
    initial = mr.cg(a.N, b, iters=8)
    py = CompactDictionary(atoms, rates[:, None])
    cpu = CompactDictionary(atoms, rates[:, None], native=True)
    t_calls, t_final = trace(py, a.N, b, initial)
    n_calls, n_final = trace(cpu, a.N, b, initial)
    assert len(t_calls) == len(n_calls) == 41
    assert torch.equal(t_calls[0][0], n_calls[0][0])
    raw = cpu._codes.double()
    rows = (torch.view_as_complex(raw) if complex_rows else raw).cdouble()
    rows /= rows.norm(dim=1, keepdim=True)

    def maximum(key, value):
        counts[key] = max(counts[key], float(value))

    for i, ((tx, _), (x, projection)) in enumerate(zip(t_calls, n_calls, strict=True)):
        # In both directions force one scorer's chosen labels through the
        # other's projection and scale calculation. Include real and complex rows.
        t, n = py.match(x), cpu.match(x)
        check_fixed(py, x, n, projection)
        check_fixed(cpu, x, t, py.project(x.clone()))
        changed = (t.index != n.index).flatten()
        counts["matched_voxels"] += changed.numel()
        counts["matched_changes"] += int(changed.sum())
        scaled = cpu.match(peak_scaled(x)).index
        counts["scaled_vs_python"] += int((scaled != t.index).sum())
        counts["scaled_vs_native"] += int((scaled != n.index).sum())
        if i in (0, 10, 40):
            counts[f"path_call_{i + 1}"] += int((py.match(tx).index != n.index).sum())

        score = scores(rows, x)
        top = score.topk(2, dim=0).values
        gap = top[0] - top[1]
        counts["exact_ties"] += int((gap == 0).sum())
        if changed.any():
            maximum("max_changed_gap", gap[changed].max())
        for fit in (t, n):
            loss = top[0] - take(score, fit.index)
            maximum("max_loss", loss.max())
            if not bool((loss <= AMBIGUOUS).all()):
                raise AssertionError("matched-input score loss exceeds tolerance")

    t_end = py.match(t_final).index
    n_end = cpu.match(n_final).index
    counts["final_voxels"] += t_end.numel()
    counts["final_changes"] += int((t_end != n_end).sum())
    for name, x, other in (("python", t_final, n_end), ("native", n_final, t_end)):
        counts[name + "_end_rescore_changes"] += int(
            (py.match(x).index != cpu.match(x).index).sum()
        )
        score = scores(rows, x)
        loss = score.amax(0) - take(score, other)
        counts[name + "_cross_over_limit"] += int((loss > AMBIGUOUS).sum())
        maximum(name + "_max_cross_loss", loss.max())


if __name__ == "__main__":
    torch.set_num_threads(1)
    for complex_rows in (False, True):
        results = Counter()
        for seed in (254, 255):
            for snr in (None, 40, 20):
                measure(seed, complex_rows, snr, results)
        print(
            json.dumps(dict(complex=complex_rows, **results), allow_nan=False),
            flush=True,
        )
