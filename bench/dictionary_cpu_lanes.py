"""Audit compact native CPU search on short complex signals against grouped search."""

import json
from time import perf_counter_ns

import mrlang as mr
import torch
from mrlang._compact_dictionary import CompactDictionary

from bench.dictionary_cpu_reuse import equal
from bench.dictionary_cpu_storage import retained
from bench.dictionary_reconstruction import fixture


class Grouped(CompactDictionary):
    """Previous native path, with lanes across rows."""

    _short = 0


@torch.no_grad()
def measure(
    seed, complex_rows, snr, *, count=400, trials=9, ordered=False, shuffled=False
):
    op, data, atoms, rates, _, _ = fixture(seed, complex_rows, snr, count=count)
    if shuffled:
        perm = torch.randperm(count, generator=torch.Generator().manual_seed(seed))
        atoms, rates = atoms[perm], rates[perm]
    b = op.H(data)
    initial = mr.cg(op.N, b, iters=8)

    if shuffled:
        variants = ("lanes", "regrouped")
    elif ordered:
        variants = ("lanes", "ordered")
    else:
        variants = ("grouped", "lanes")

    def execute(name, trace=None):
        backend = Grouped if name == "grouped" else CompactDictionary

        class Observed(backend):
            def project(self, v, axis=0):
                # Write to separate memory so the same projection also
                # returns the selected labels. Timings use in-place calls.
                x, axis = self._taken(v, axis)
                out = torch.empty_like(x)
                ids = self._onto(x, axis, out)
                trace.append((ids, out))
                return v.copy_(out)

        cls = Observed if trace is not None else backend
        start = perf_counter_ns()
        d = (
            mr.Dictionary(atoms, rates[:, None])
            if name == "ordinary"
            else cls(
                atoms,
                rates[:, None],
                native=True,
                ordered=name == "ordered",
                regroup=name == "regrouped",
            )
        )
        if name == "lanes" and not (d._dense or d._stream):
            raise RuntimeError("rebuild the CPU formula module")
        if name == "ordered" and d._reach is None:
            raise RuntimeError("ordered compact scoring unavailable")
        if name == "regrouped" and d._order is None:
            raise RuntimeError("regrouping unavailable")
        first = d.match(initial)
        result = mr.fista(
            op.N, b, mr.priors.InDictionary(d), x0=initial.clone(), iters=40, step=0.95
        )
        last = d.match(result)
        ms = (perf_counter_ns() - start) / 1e6
        return (
            ms,
            (
                first.index,
                first.scale,
                first.values,
                result,
                last.index,
                last.scale,
                last.values,
            ),
            retained(d),
        )

    controls = []
    for name in variants:
        trace = []
        _, ref, _ = execute(name, trace)
        assert len(trace) == 41
        ids, images = zip(*trace, strict=True)
        controls.append((torch.stack(ids), torch.stack(images), *ref))
    if not all(equal(a, b) for a, b in zip(*controls, strict=True)):
        raise AssertionError("trajectory changed")

    paths = ["ordinary", *variants]
    if ordered or shuffled:
        for name in paths:
            execute(name)
    times = {key: [] for key in paths}
    memory = {}
    for trial in range(trials):
        shift = trial % len(paths)
        for name in paths[shift:] + paths[:shift]:
            ms, result, memory[name] = execute(name)
            if name != "ordinary" and not all(
                equal(a, b) for a, b in zip(result, ref, strict=True)
            ):
                raise AssertionError("timed result changed")
            times[name].append(ms)
    return dict(
        seed=seed,
        complex=complex_rows,
        snr_db=snr,
        exact=True,
        labels=(len(ids) + 2) * ids[0].numel(),
        projections=len(images),
        ms=times,
        retained=memory,
    )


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
