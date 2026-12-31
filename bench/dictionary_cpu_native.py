"""Paired CPU comparison of compact PyTorch, compact native and original atoms."""

import json
from time import perf_counter_ns

import mrlang as mr
import torch
from mrlang._compact_dictionary import CompactDictionary

from bench.dictionary_cpu_storage import retained
from bench.dictionary_reconstruction import AMBIGUOUS, fixture, oracle


@torch.no_grad()
def measure(seed, complex_rows, snr):
    op, data, atoms, rates, truth, _ = fixture(seed, complex_rows, snr)
    b = op.H(data)
    initial = mr.cg(op.N, b, iters=8)
    row = dict(seed=seed, complex=complex_rows, snr_db=snr)
    cases = ["torch", "native", "original"]
    results = {}
    for name in cases if seed % 2 == 0 else reversed(cases):
        start = perf_counter_ns()
        d = (
            mr.Dictionary(atoms, rates[:, None])
            if name == "original"
            else CompactDictionary(atoms, rates[:, None], native=name == "native")
        )
        first = d.match(initial)
        x = mr.fista(
            op.N, b, mr.priors.InDictionary(d), x0=initial.clone(), iters=40, step=0.95
        )
        fit = d.match(x)
        row[name] = dict(
            ms=(perf_counter_ns() - start) / 1e6,
            retained=retained(d),
            rmse=float((fit.values[0] - truth).square().mean().sqrt()),
            bias=float((fit.values[0] - truth).mean()),
        )
        results[name] = first, fit, x
    first, fit, x = results["native"]
    for name in ("torch", "original"):
        ref_initial, ref, reference = results[name]
        row["vs_" + name] = dict(
            initial_changes=int((first.index != ref_initial.index).sum()),
            final_changes=int((fit.index != ref.index).sum()),
            scale_drift=float((fit.scale - ref.scale).norm() / ref.scale.norm()),
            image_drift=float((x - reference).norm() / reference.norm()),
        )
    # Independent reference outside the timed runs, using rounded components.
    raw = CompactDictionary(atoms)._codes.double()
    rounded = torch.view_as_complex(raw) if complex_rows else raw
    for name in ("torch", "native"):
        first, fit, x = results[name]
        for stage, signal, match in (("cg", initial, first), ("fista", x, fit)):
            ids, gap, loss = oracle(rounded, signal, match.index)
            changed = ids != match.index.flatten()
            if (changed & (gap > AMBIGUOUS)).any() or loss.max() > AMBIGUOUS:
                raise AssertionError("FP32 score outside comparison tolerance")
            row[name][stage] = dict(
                changed=int(changed.sum()), score_loss=float(loss.max())
            )
    return row


if __name__ == "__main__":
    torch.set_num_threads(1)
    for complex_rows in (False, True):
        measure(254, complex_rows, None)
    for seed in (254, 255):
        for complex_rows in (False, True):
            for snr in (None, 40, 20):
                print(
                    json.dumps(measure(seed, complex_rows, snr), allow_nan=False),
                    flush=True,
                )
