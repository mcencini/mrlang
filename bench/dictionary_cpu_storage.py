"""Measure compact CPU dictionary execution on the SENSE development cases."""

import json
from time import perf_counter_ns

import mrlang as mr
import torch
from mrlang._compact_dictionary import CompactDictionary

from bench.dictionary_reconstruction import fixture


def retained(d):
    if isinstance(d, CompactDictionary):
        tensors = [d._codes, d._over, d.values, d._length, d._reach, d._order]
    else:
        tensors = [d.atoms, d._unit, d._over, d.values]
        for along in (d._matched, d._projected_by):
            for table in along._tables:
                tensors.extend(table.of())
                for value in table._held.values():
                    tensors.append(value[0] if isinstance(value, tuple) else value)
    return sum(
        {
            t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
            for t in tensors
            if t is not None
        }.values()
    )


@torch.no_grad()
def compare(seed, complex_rows, snr):
    op, data, atoms, rates, truth, image = fixture(seed, complex_rows, snr)
    b = op.H(data)
    initial = mr.cg(op.N, b, iters=8)
    row = dict(seed=seed, complex=complex_rows, snr_db=snr)
    for name, cls in (("default", mr.Dictionary), ("compact", CompactDictionary)):
        start = perf_counter_ns()
        d = cls(atoms, rates[:, None])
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
            image_error=float((x - image).norm() / image.norm()),
        )
        if name == "default":
            ref_initial, ref, reference = first, fit, x
        else:
            row.update(
                initial_changes=int((first.index != ref_initial.index).sum()),
                final_changes=int((fit.index != ref.index).sum()),
                scale_drift=float((fit.scale - ref.scale).norm() / ref.scale.norm()),
                image_drift=float((x - reference).norm() / reference.norm()),
            )
    return row


@torch.no_grad()
def capacity(kind):
    import weakref

    gen = torch.Generator().manual_seed(254)
    atoms = torch.randn(300000, 5, dtype=kind, generator=gen)
    ref = weakref.ref(atoms)
    x = torch.randn(5, 65, dtype=torch.complex64, generator=gen)
    raw = atoms.nbytes
    start = perf_counter_ns()
    d = CompactDictionary(atoms)
    del atoms
    assert ref() is None
    fit = d.match(x)
    y = d.project(x.clone())
    assert torch.isfinite(y).all() and torch.isfinite(fit.scale).all()
    return dict(
        raw=raw,
        complex=kind.is_complex,
        stored=d._codes.nbytes + d._over.nbytes,
        ms=(perf_counter_ns() - start) / 1e6,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for kind in (torch.float32, torch.complex64):
        print(json.dumps(capacity(kind), allow_nan=False), flush=True)
    for complex_rows in (False, True):
        compare(254, complex_rows, None)
    for seed in (254, 255):
        for complex_rows in (False, True):
            for snr in (None, 40, 20):
                print(
                    json.dumps(compare(seed, complex_rows, snr), allow_nan=False),
                    flush=True,
                )
