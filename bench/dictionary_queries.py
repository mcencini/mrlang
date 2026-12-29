"""Stream voxel-major signals through compact CPU matching and projection."""

import json
import tempfile
from contextlib import ExitStack
from time import perf_counter_ns

import torch

from bench.dictionary_compact import FORMATS, Compact
from bench.dictionary_stream import fill
from bench.dictionary_tiles import signals
from bench.dictionary_timed import ms
from bench.dictionary_workspace import apply, build, workspace


def write_all(sink, tensor):
    view = memoryview(tensor.numpy()).cast("B")
    while view:
        used = sink.write(view)
        if not used or not 0 < used <= len(view):
            raise OSError("incomplete result write")
        view = view[used:]


def stream(f, d, source, sinks, count, budget):
    """Read exactly count signals. Emit index, scale and projection in order."""
    if count < 1:
        raise ValueError("need a positive signal count")
    labels, scales, projections = sinks
    step = 4 * (1 + 32 * (1 + d.dtype.is_complex))
    per = step + 4 + 33 * d.dtype.itemsize
    batch = min(count, 65536, (budget - 64 * step) // per)
    if batch < 1:
        raise MemoryError("need room for one group and one voxel with I/O")
    x = torch.empty((batch, 32), dtype=d.dtype, device="cpu")
    scale = torch.empty(batch, dtype=d.dtype, device="cpu")
    index = torch.empty(batch, dtype=torch.int32, device="cpu")
    room = torch.empty((batch + 64) * step // 4, dtype=torch.float32, device="cpu")
    for start in range(0, count, batch):
        n = min(count - start, batch)
        fill(source, x[:n])
        if not f(
            d.rows.data_ptr(),
            d.norm.data_ptr(),
            x.data_ptr(),
            d.count,
            n,
            d.dtype.is_complex,
            d.format,
            index.data_ptr(),
            scale.data_ptr(),
            x.data_ptr(),
            room.data_ptr(),
            room.numel(),
            1,
        ):
            raise ValueError("invalid workspace or nonfinite signal")
        write_all(labels, index[:n])
        write_all(scales, scale[:n])
        write_all(projections, x[:n])
    return batch, sum(t.nbytes for t in (x, index, scale, room))


def measure(f, family, atoms, first):
    from test_dictionary import image

    more = image(
        atoms, (257,), first.dtype, noise=0 if family == "cluster" else 0.1, seed=2
    )[0]
    x = torch.cat((first, more), dim=1).contiguous()
    for name in FORMATS:
        d = Compact(atoms, name, atoms.nbytes + 8 * len(atoms))
        idx, scale, y = apply(f, d, x, workspace(x, 128 * 1024)[1])
        for budget in (64 * 1024, 256 * 1024):
            with ExitStack() as stack:
                src, *sinks = (
                    stack.enter_context(tempfile.TemporaryFile(buffering=0))
                    for _ in range(4)
                )
                write_all(src, x.mT.contiguous())
                src.seek(0)
                start = perf_counter_ns()
                batch, used = stream(f, d, src, sinks, x.shape[1], budget)
                elapsed = ms(start)
                errors = []
                for sink, expected in zip(sinks, (idx, scale, y.mT), strict=True):
                    sink.seek(0)
                    got = torch.frombuffer(
                        bytearray(sink.read()), dtype=expected.dtype
                    ).reshape_as(expected)
                    tol = 0 if expected.dtype == torch.int32 else 2e-6
                    torch.testing.assert_close(got, expected, rtol=tol, atol=tol)
                    errors.append(float((got - expected).abs().max()))
                yield dict(
                    family=family,
                    complex=x.is_complex(),
                    storage=name,
                    voxels=x.shape[1],
                    budget=budget,
                    batch=batch,
                    used=used,
                    input_bytes=x.nbytes,
                    output_bytes=idx.nbytes + scale.nbytes + y.nbytes,
                    label_max=errors[0],
                    scale_max=errors[1],
                    projection_max=errors[2],
                    stream_ms=elapsed,
                )


def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as folder:
        f = build(folder)
        for dtype in (torch.float32, torch.complex64):
            for args in signals(dtype):
                for record in measure(f, *args):
                    print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
