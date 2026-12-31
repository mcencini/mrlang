"""Fresh Linux CPU trials on synthetic two-decay dictionary signals."""

import argparse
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
    size = retained_bytes(model)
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


def selection(pipe, atoms, signals):
    limit = atoms.nbytes + atoms.nbytes // 2 + 4 * len(atoms)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    plan = mr.tune_dictionary(
        atoms,
        signals,
        axis=1,
        matches=1,
        projections=1,
        budget=limit,
        try_refined=True,
        max_label_change=0,
    )
    high = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    assert plan.chosen.method == "refined" and plan.chosen.retained_bytes == limit
    assert plan.chosen.changed_fraction == 0
    pipe.send(
        dict(
            rows=len(atoms),
            voxels=len(signals),
            budget=limit,
            chosen=plan.chosen.method,
            rejected=plan.rejected,
            before_rss=before,
            peak_rss=high,
            tuning_ms=plan.tuning_ns * 1e-6,
            trials=[
                dict(
                    method=t.method,
                    retained=t.retained_bytes,
                    first_ms=t.first_ns * 1e-6,
                    changed=t.changed_fraction,
                )
                for t in plan.trials
            ],
        )
    )


def main():
    from test_dictionary import decays, image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tune", action="store_true")
    args = parser.parse_args()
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
    if args.tune:
        read, write = ctx.Pipe(False)
        child = ctx.Process(target=selection, args=(write, atoms, x))
        child.start()
        write.close()
        child.join()
        if child.exitcode:
            raise RuntimeError("failed selection")
        print(json.dumps(read.recv()), flush=True)
        return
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
