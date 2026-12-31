"""Diagnostic A/B for one shifted normal. Run separately at one and four threads.

Use the same environment as schedule_fold_trace. No production edits. Check
the actual scratch branch on an untimed warmup, disable accounting for timing.
"""

import argparse
import ctypes
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from bench import schedule_cpu_routes as r
from bench.schedule_experiment import measure

HEADER = r"""
#include <atomic>
#include <cstdint>
namespace scratch_probe {
static bool active = false;
static bool count = false;
static std::atomic<int64_t> runs{0}, full{0}, used{0}, weights{0};
}
extern "C" void scratch_mode(int active, int count) {
    scratch_probe::active = active;
    scratch_probe::count = count;
    scratch_probe::runs = scratch_probe::full = scratch_probe::used =
        scratch_probe::weights = 0;
}
extern "C" void scratch_counts(int64_t* values) {
    values[0] = scratch_probe::runs;
    values[1] = scratch_probe::full;
    values[2] = scratch_probe::used;
    values[3] = scratch_probe::weights;
}
"""
FULL = "memset((void*)out.data(), 0, sizeof(cplx) * p.n * R);"
ALTERNATE = (
    """{
    if (!falls && scratch_probe::count) {
        ++scratch_probe::runs;
        scratch_probe::full += sizeof(cplx) * p.n * R;
        scratch_probe::used += sizeof(cplx) * p.n * some;
        scratch_probe::weights += f.out.w.n != 0;
    }
    if (!falls && scratch_probe::active) {
        for (int i = 0; i < p.n; ++i)
            memset((void*)(out.data() + i * R), 0, sizeof(cplx) * some);
    } else {
        """
    + FULL
    + """
    }
}"""
)


def instrument(tmp):
    import card_on_host
    from mrlang import _composed

    source = (card_on_host.RUNTIME / "cuda/lines/any.cu").read_text()
    if source.count(FULL) != 1:
        raise RuntimeError("Review updated scratch implementation")
    (tmp / "observed.cu").write_text(HEADER + source.replace(FULL, ALTERNATE))
    lib = card_on_host.for_processor(tmp, str(tmp / "observed"))
    lib.scratch_mode.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.scratch_counts.argtypes = [ctypes.POINTER(ctypes.c_int64)]
    lib.scratch_mode.restype = lib.scratch_counts.restype = None
    return _composed._entries(lib)


def compare(lib, threads, repeat):
    import mrlang as mr
    import torch
    from mrlang import _composed, _lattice, _packed, _runtime

    torch.set_num_threads(threads)
    if not _runtime.threads_attached() or torch.get_num_threads() != threads:
        raise RuntimeError("thread pool unavailable")
    shape, stride = r.CASES["3x2-control"]
    mask = r._mask("shifted", shape, stride)
    gen = torch.Generator().manual_seed(404)
    maps = torch.randn(8, *shape, dtype=torch.complex64, generator=gen)
    x = torch.randn(*shape, dtype=maps.dtype, generator=gen)
    record = dict(
        threads=threads,
        shape=shape,
        diagnostic_only=True,
        probe=_packed.content(Path(lib._name)),
        runtime=_packed.content(Path(_runtime.runtime("cpu")._name)),
        fft=_runtime.fft_library(),
        torch=torch.__version__,
    )
    if r._grid(_lattice, mask, shape, record) != 6:
        raise RuntimeError("wrong lattice")
    mask = mask[..., None]
    op = _lattice.stand_in(mr.Sense(maps, mask=mask).N, x.device)
    r._check_folds(_lattice, op, 6, record)
    out = torch.empty_like(x)
    with patch.object(_composed, "_library", return_value=lib):
        run = r._bind("passes", op, x, out, record)
    want = r._reference("normal", maps, mask, x)
    checks = {}
    baseline = None
    for mode in ("full", "active"):
        lib.scratch_mode(mode == "active", True)
        before = dict(_runtime.LINE_CALLS)
        out.fill_(float("nan"))
        got = run()
        r._check_calls(
            "passes",
            before,
            _runtime.LINE_CALLS,
            counted_passes=record["counted_passes"],
        )
        values = (ctypes.c_int64 * 4)()
        lib.scratch_counts(values)
        error = float((got - want).norm() / want.norm())
        if not error <= 1e-4 or got.data_ptr() != out.data_ptr():
            raise ArithmeticError("wrong diagnostic output")
        if baseline is None:
            baseline = got.clone()
        elif not torch.equal(got, baseline):
            raise ArithmeticError("active and full outputs differ")
        checks[mode] = dict(
            zip(
                ("runs", "full_bytes", "active_bytes", "with_weights"),
                values,
                strict=True,
            ),
            relative_error=error,
        )

    def prepare(mode):
        lib.scratch_mode(mode == "active", False)
        return run

    def check(mode, got):
        if not torch.equal(got, baseline):
            raise ArithmeticError(f"{mode} output differs")

    record["checks"] = checks
    record["samples_ms"] = measure(
        checks, activate=prepare, check=check, synchronize=lambda: None, repeats=repeat
    )
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, choices=(1, 4), required=True)
    parser.add_argument("--repeat", type=int, default=11)
    args = parser.parse_args()
    os.environ.update(r._environment("passes", args.threads))
    with tempfile.TemporaryDirectory() as tmp:
        result = compare(instrument(Path(tmp)), args.threads, args.repeat)
        print(json.dumps(result, allow_nan=False))
