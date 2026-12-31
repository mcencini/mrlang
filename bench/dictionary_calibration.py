"""Public CPU calibration in a fresh process for each budget and measurement."""

import ctypes
import json
import multiprocessing
from contextlib import nullcontext
from resource import RUSAGE_SELF, getrusage

import mrlang as mr
import torch
from test_dictionary import decays, image

from bench.cg_map_setup import Live


class LiveCPU(Live):
    """Exclude symbolic _Named equation outputs. They have no data."""

    def observe(self, outputs):
        super().observe(
            x for x in outputs if type(x) is torch.Tensor and x.device.type == "cpu"
        )


def worker(conn, atoms, signals, limit, instrument):
    before = getrusage(RUSAGE_SELF).ru_maxrss
    with LiveCPU(atoms, signals) if instrument else nullcontext() as ledger:
        plan = mr.tune_dictionary(
            atoms,
            signals,
            axis=1,
            matches=1,
            projections=1,
            max_label_change=0.25,
            budget=limit,
        )
    peak = getrusage(RUSAGE_SELF).ru_maxrss
    compact = next(t for t in plan.trials if t.method == "compact")
    assert compact.changed_fraction == 2 / len(signals)
    if limit is not None:
        assert plan.chosen.method == "compact" and plan.chosen.retained_bytes <= limit
    report = dict(
        budget=limit,
        inputs=atoms.nbytes + signals.nbytes,
        chosen=plan.chosen.method,
        changed=compact.changed_fraction,
        retained=plan.chosen.retained_bytes,
        trials=[t.method for t in plan.trials],
        ordinary=plan.rejected.get("ordinary"),
    )
    if instrument:
        report["peak_tensor_bytes"] = ledger.peak
    else:
        report.update(before_kib=before, peak_kib=peak, tuning_ms=plan.tuning_ns * 1e-6)
    conn.send(report)


def main():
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
    for instrument in (False, True):
        for limit in (None, atoms.nbytes // 2 + 4 * len(atoms)):
            recv, send = ctx.Pipe(False)
            child = ctx.Process(target=worker, args=(send, atoms, x, limit, instrument))
            child.start()
            send.close()
            child.join()
            if child.exitcode:
                raise RuntimeError("failed calibration")
            print(json.dumps(recv.recv()), flush=True)
            recv.close()


if __name__ == "__main__":
    main()
