"""Audit every compact projection and time uninstrumented SENSE reconstructions."""

import json
from time import perf_counter_ns

import mrlang as mr
import torch
from mrlang._compact_dictionary import CompactDictionary

from bench.dictionary_reconstruction import fixture


class Previous(CompactDictionary):
    """PyTorch loop at d5961715, one score block per decode."""

    def _batch(self):
        return min(self._voxels, self._scores // self._tile())

    def _best(self, s):
        # Use the same reduction order on short final tiles and full ones.
        # Scaling the signal preserves the order while bounding the dot products.
        parts = torch.view_as_real(s).flatten(1) if s.is_complex() else s
        peak = parts.abs().amax(1, keepdim=True)
        if not torch.isfinite(peak).all():
            raise ValueError("need finite signals")
        parts = parts / peak.masked_fill(peak == 0, 1)
        s = (
            torch.view_as_complex(parts.view(len(s), self._k, 2))
            if s.is_complex()
            else parts
        )
        best = s.real.new_full((len(s),), -1)
        index = torch.zeros(len(s), dtype=torch.long, device=s.device)
        tile = self._tile()
        for start in range(0, len(self), tile):
            rows = self._decode(slice(start, start + tile))
            dot = s.new_zeros((len(s), len(rows)))
            for a, b in zip(s.unbind(1), rows.unbind(1), strict=True):
                dot.addcmul_(a[:, None], b.conj())
            score, at = dot.abs().max(1)
            index = torch.where(score > best, at + start, index)
            best = torch.maximum(score, best)
            del a, b, dot, rows
        return index


def execute(cls, atoms, op, b, initial, audit=None):
    class Observed(cls):
        def _best(self, s):
            at = super()._best(s)
            audit[0].append(at.clone())
            return at

        def project(self, v, axis=0):
            y = super().project(v, axis)
            audit[1].append(y.clone())
            return y

    start = perf_counter_ns()
    d = (cls if audit is None else Observed)(atoms)
    first = d.match(initial)
    x = mr.fista(
        op.N, b, mr.priors.InDictionary(d), x0=initial.clone(), iters=40, step=0.95
    )
    fit = d.match(x)
    return (perf_counter_ns() - start) / 1e6, (
        first.index,
        first.scale,
        x,
        fit.index,
        fit.scale,
    )


def equal(x, y):
    return torch.equal(
        x.contiguous().reshape(-1).view(torch.uint8),
        y.contiguous().reshape(-1).view(torch.uint8),
    )


@torch.no_grad()
def measure(seed, complex_rows, snr):
    op, data, atoms, _, _, _ = fixture(seed, complex_rows, snr)
    b = op.H(data)
    initial = mr.cg(op.N, b, iters=8)
    audits = []
    for cls in (Previous, CompactDictionary):
        trace = ([], [])
        _, result = execute(cls, atoms, op, b, initial, trace)
        audits.append((torch.cat(trace[0]), torch.stack(trace[1]), *result))
    if not all(equal(a, b) for a, b in zip(*audits, strict=True)):
        raise AssertionError("trajectory changed")
    labels, images, *ref = audits[0]
    assert labels.numel() == (len(images) + 2) * initial.shape[1:].numel()
    times = {"previous": [], "reuse": []}
    paths = {"previous": Previous, "reuse": CompactDictionary}
    for repeat in range(2):
        for name in paths if repeat == 0 else reversed(paths):
            ms, result = execute(paths[name], atoms, op, b, initial)
            if not all(equal(a, b) for a, b in zip(ref, result, strict=True)):
                raise AssertionError("timed result changed")
            times[name].append(ms)
    return dict(
        seed=seed,
        complex=complex_rows,
        snr_db=snr,
        projections=len(images),
        labels=labels.numel(),
        exact=True,
        ms=times,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for seed in (254, 255):
        for complex_rows in (False, True):
            for snr in (None, 40, 20):
                print(
                    json.dumps(measure(seed, complex_rows, snr), allow_nan=False),
                    flush=True,
                )
