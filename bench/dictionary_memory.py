"""Measure explicit CPU storage and process peaks during online refinement."""

import ctypes
import hashlib
import json
import multiprocessing
import resource
import tempfile
from time import perf_counter_ns

import torch

from bench.dictionary_rescore import compile_cpu

FORMATS = {"fp16": 2, "bf16": 2, "three": 3, "int8": 1, "fp32": 4}


def build(folder):
    lib = compile_cpu(folder, __file__)
    for f, ints, pointers in ((lib.calibrate, 3, 6), (lib.search, 4, 17)):
        f.argtypes = [ctypes.c_int] * ints + [ctypes.c_void_p] * pointers
        f.restype = ctypes.c_int
    return lib


def layout(atoms, x, fmt, tile):
    """Bytes of backing storage, including any padding held by the inputs."""
    if (
        fmt not in FORMATS
        or isinstance(tile, bool)
        or not isinstance(tile, int)
        or not 1 <= tile <= 256
    ):
        raise ValueError("invalid format or tile")
    inputs = {}
    for name, t in (("atoms", atoms), ("queries", x)):
        if (
            t.device.type != "cpu"
            or t.layout != torch.strided
            or t.dtype not in (torch.float32, torch.complex64)
            or t.ndim != 2
            or t.shape[1] != 32
            or not t.is_contiguous()
            or t.is_conj()
            or t.is_neg()
            or t.requires_grad
            or not len(t)
            or t.data_ptr() % 4
            or t.storage_offset() * t.element_size() + t.nbytes
            > t.untyped_storage().nbytes()
        ):
            raise ValueError(f"invalid {name} descriptor")
        inputs.setdefault(t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
    n, v = len(atoms), len(x)
    if n % 64 or n > 2**24 or atoms.dtype != x.dtype:
        raise ValueError("need full groups of 64 matching CPU rows")
    c = 32 * (1 + int(atoms.is_complex()))
    refine = fmt != "fp32"
    return dict(
        inputs=sum(inputs.values()),
        table=n * c * FORMATS[fmt],
        norms=8 * n * refine,
        reciprocal=4 * n,
        limits=16,
        split=4 * c * tile,
        candidates=8 * (17 if refine else 1) * tile,
        signals=4 * c * tile,
        group=64 * c * 4,
        lengths=8 * tile,
        scores=64 * 4,
        ids=4 * v,
        widths=4 * v,
        audit=16,
        scales=v * x.element_size(),
        projection=x.nbytes,
    )


def plan(atoms, x, fmt, budget):
    if budget is not None and (
        isinstance(budget, bool) or not isinstance(budget, int) or budget < 0
    ):
        raise ValueError("expected nonnegative byte budget")
    minimum = sum(layout(atoms, x, fmt, 1).values())
    if budget is not None and budget < minimum:
        raise MemoryError(f"need at least {minimum} bytes including inputs")
    tile = min(256, len(x))
    if budget is not None:
        step = sum(layout(atoms, x, fmt, 2).values()) - minimum
        tile = min(tile, 1 + (budget - minimum) // step)
    return tile, layout(atoms, x, fmt, tile)


def run(lib, atoms, x, fmt):
    """Apply the current explicit CPU memory limit before the first allocation."""
    from mrlang import _stream

    start = perf_counter_ns()
    tile, ledger = plan(atoms, x, fmt, _stream.given_budget())
    # Typed outputs and byte buffers are all allocated before calibration.
    types = dict(
        ids=torch.int32,
        widths=torch.int32,
        scales=x.dtype,
        projection=x.dtype,
        audit=torch.int64,
    )
    buffers = {}
    for name, size in ledger.items():
        if name == "inputs":
            continue
        dtype = types.get(name, torch.uint8)
        buffers[name] = torch.empty(size // dtype.itemsize, dtype=dtype, device="cpu")
    ptr = {k: t.data_ptr() for k, t in buffers.items()}
    paired = int(x.is_complex())
    args = list(FORMATS).index(fmt), len(atoms), paired
    common = (
        ptr["table"],
        ptr["norms"],
        ptr["reciprocal"],
        ptr["limits"],
    )
    buffers["audit"].zero_()
    if not lib.calibrate(*args, atoms.data_ptr(), *common, ptr["group"]):
        raise ValueError("unrepresentable row or calibration")
    ready = perf_counter_ns()
    scratch = [
        ptr[k] for k in ("split", "candidates", "signals", "group", "lengths", "scores")
    ]
    item = x.element_size()
    for i in range(0, len(x), tile):
        if not lib.search(
            *args,
            min(tile, len(x) - i),
            x.data_ptr() + 32 * i * item,
            *common[:2],
            atoms.data_ptr(),
            *common[2:],
            *scratch,
            ptr["ids"] + 4 * i,
            ptr["widths"] + 4 * i,
            ptr["audit"],
            ptr["scales"] + i * item,
            ptr["projection"] + 32 * i * item,
        ):
            raise ValueError("invalid query or failed refinement")
    end = perf_counter_ns()
    observed = {
        t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
        for t in (atoms, x, *buffers.values())
    }
    if sum(observed.values()) != sum(ledger.values()):
        raise AssertionError("backing storage disagrees with preflight")
    result = {name: buffers[name] for name in ("ids", "scales", "projection", "widths")}
    return result, dict(
        tile=tile,
        ledger=ledger,
        storage_bytes=sum(observed.values()),
        calibration_ms=(ready - start) * 1e-6,
        match_project_ms=(end - ready) * 1e-6,
        total_ms=(end - start) * 1e-6,
        rescans=int(buffers["audit"][0]),
        groups=int(buffers["audit"][1]),
        transfers=0,
        # Each rescored original contributes one to width. Projection
        # reconstructs the winner once more in the same group buffer.
        regenerated=(
            sum(memoryview(buffers["widths"].numpy())) + len(x) if fmt != "fp32" else 0
        ),
    )


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def measure(pipe, lib, atoms, x, fmt, budget):
    import mrlang as mr

    if fmt == "tuner":
        # Separate public calibration. The retained-byte cap has deliberately
        # different semantics from the online refinement limit above.
        before = peak()
        plan = mr.tune_dictionary(
            atoms,
            x,
            axis=1,
            matches=1,
            projections=1,
            max_label_change=0.25,
            budget=budget,
        )
        high = peak()
        pipe.send(
            dict(
                format=fmt,
                rows=len(atoms),
                voxels=len(x),
                retained_budget=budget,
                before_rss_bytes=before,
                peak_rss_bytes=high,
                inputs=atoms.nbytes + x.nbytes,
                chosen=plan.chosen.method,
                total_ms=plan.tuning_ns * 1e-6,
                trials=[
                    dict(
                        method=t.method,
                        retained=t.retained_bytes,
                        changed=t.changed_fraction,
                        first_ms=t.first_ns * 1e-6,
                    )
                    for t in plan.trials
                ],
            )
        )
        return
    with mr.memory(budget=budget, device="cpu"):
        before = peak()
        result, report = run(lib, atoms, x, fmt)
        high = peak()
    digest = hashlib.sha256()
    for key in ("ids", "scales", "projection"):
        digest.update(memoryview(result[key].numpy()).cast("B"))
    pipe.send(
        dict(
            format=fmt,
            rows=len(atoms),
            voxels=len(x),
            budget=budget,
            before_rss_bytes=before,
            peak_rss_bytes=high,
            result_digest=digest.hexdigest(),
            **report,
        )
    )


def main():
    import mrlang  # noqa: F401  (load in the parent before measuring children)
    from test_dictionary import decays, image

    torch.set_num_threads(1)
    ctx = multiprocessing.get_context("fork")
    atoms = decays(16384, 32, torch.complex64)
    x = (
        image(atoms, (16, 16, 16), atoms.dtype, noise=0.01)[0]
        .flatten(1)
        .mT.contiguous()
    )
    with tempfile.TemporaryDirectory() as folder:
        lib = build(folder)
        # Discard caches from fixture creation before forking fresh workers.
        trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
        if trim:
            trim(0)
        for fmt in ("fp32", "fp16", "bf16", "three", "int8", "tuner"):
            tight = (
                atoms.nbytes // 2 + 4 * len(atoms)
                if fmt == "tuner"
                else sum(layout(atoms, x, fmt, 32).values())
            )
            for budget in (None, tight):
                recv, send = ctx.Pipe(False)
                child = ctx.Process(
                    target=measure, args=(send, lib, atoms, x, fmt, budget)
                )
                child.start()
                send.close()
                record = recv.recv()
                child.join()
                if child.exitcode:
                    raise RuntimeError("failed child")
                if fmt == "fp32" and budget is None:
                    reference = record["result_digest"]
                if fmt != "tuner" and record["result_digest"] != reference:
                    raise AssertionError("adaptive result differs from grouped FP32")
                print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
