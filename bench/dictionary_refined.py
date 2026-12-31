"""Fresh Linux CPU trials on synthetic two-decay dictionary signals."""

import ctypes
import json
import multiprocessing
import resource
from time import perf_counter_ns

import mrlang as mr
import torch
from mrlang._tune_dictionary import retained_bytes


def measure(pipe, atoms, signals, refined):
    def peak():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

    before = peak()
    start = perf_counter_ns()
    model = (mr.RefinedDictionary if refined else mr.Dictionary)(atoms)
    ready = perf_counter_ns()
    fit = model.match(signals, axis=1)
    matched = perf_counter_ns()
    projected = model.project(signals.clone(), axis=1)
    end = perf_counter_ns()
    high = peak()
    # Account for the borrowed source even with an older retained_bytes
    # helper that only counts the inherited CompactDictionary entries.
    size = retained_bytes(model)
    if refined:
        size = sum(
            t.untyped_storage().nbytes()
            for t in (model._atoms, model._codes, model._over)
        )
    record = dict(
        method=type(model).__name__,
        rows=len(atoms),
        voxels=len(signals),
        retained_including_source=size,
        inputs=atoms.nbytes + signals.nbytes,
        before_rss=before,
        peak_rss=high,
        setup_ms=(ready - start) * 1e-6,
        match_ms=(matched - ready) * 1e-6,
        project_ms=(end - matched) * 1e-6,
    )
    pipe.send((record, fit.index.numpy(), fit.scale.numpy(), projected.numpy()))


def main():
    from test_dictionary import decays, image

    torch.set_num_threads(1)
    ctx = multiprocessing.get_context("fork")
    atoms = decays(16384, 32, torch.complex64)
    x = (
        image(atoms, (16, 16, 16), atoms.dtype, noise=0.01)[0]
        .flatten(1)
        .mT.contiguous()
    )
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
    if trim:
        trim(0)
    # Start both from the same parent footprint, before receiving large
    # result arrays. Each executes with one CPU worker.
    jobs = []
    for refined in (False, True):
        read, write = ctx.Pipe(False)
        child = ctx.Process(target=measure, args=(write, atoms, x, refined))
        child.start()
        write.close()
        jobs.append((read, child))
    for i, (read, child) in enumerate(jobs):
        record, ids, scale, projected = read.recv()
        child.join()
        if child.exitcode:
            raise RuntimeError("failed child")
        if not i:
            reference = ids, scale, projected
        else:
            record.update(
                changed=int((reference[0] != ids).sum()),
                max_scale_error=float(abs(reference[1] - scale).max()),
                max_projection_error=float(abs(reference[2] - projected).max()),
            )
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
