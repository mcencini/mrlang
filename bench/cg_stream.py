"""One-coil FP32 replay for original residuals in BF16-map SENSE refinement."""

import json
import resource
import tempfile
import zlib
from time import perf_counter_ns

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from bench.cg_refinement import TOL, inputs, problem, solve
from bench.dictionary_stream import fill


class StreamNormal:
    """Sequential reads from a private file, one reusable complex map."""

    def __init__(self, source, maps, mask, budget):
        self.mask = mask
        self.source = source
        self.checks = []
        self.read_bytes = 0
        if maps[0].nbytes > budget:
            raise MemoryError("need a full coil")
        self.coil = torch.empty_like(maps[0])
        for coil in maps:
            view = memoryview(coil.numpy()).cast("B")
            self.checks.append(zlib.crc32(view))
            if source.write(view) != len(view):
                raise OSError("incomplete coil write")

    def __call__(self, x):
        self.source.seek(0)
        out = torch.zeros_like(x)
        for checksum in self.checks:
            coil = self.coil
            fill(self.source, coil)
            self.read_bytes += coil.nbytes
            if zlib.crc32(memoryview(coil.numpy()).cast("B")) != checksum:
                raise ValueError("coil checksum changed")
            y = torch.fft.fftshift(
                torch.fft.fft2(torch.fft.ifftshift(coil * x), norm="ortho")
            )
            y.mul_(self.mask)
            image = torch.fft.fftshift(
                torch.fft.ifft2(torch.fft.ifftshift(y), norm="ortho")
            )
            # Reuse the read buffer for the adjoint, then overwrite on refill.
            out.addcmul_(coil.conj_physical_(), image)
        return out


@torch.no_grad()
def prepare(seed, rate, file, budget):
    import mrlang as mr

    maps, mask, data = inputs(seed, rate)
    original = StorageWeakRef(maps.untyped_storage())
    if maps.nbytes // 2 + maps[0].nbytes > budget:
        raise MemoryError("BF16 maps and one FP32 coil exceed map budget")
    b = mr.Sense(maps, mask=mask, storage=torch.complex64).H(data)
    low = mr.Sense(maps, mask=mask, storage=torch.bfloat16)
    payload = next(op for op in low._factors() if isinstance(op, mr.Coils)).weights
    size = payload.untyped_storage().nbytes()
    normal = StreamNormal(file, maps, mask, budget - size)
    return normal, low.N, b, size, original


def measure(seed, rate, shift):
    with tempfile.TemporaryFile(buffering=0) as file:
        start = perf_counter_ns()
        stream, low, b, size, original = prepare(seed, rate, file, 6144)
        setup = (perf_counter_ns() - start) / 1e6
        if not original.expired():
            raise AssertionError("FP32 maps still live")
        records = []
        file_size = file.tell()

        def run(full, kind):
            times = []
            for _ in range(4):
                stream.read_bytes = 0
                start = perf_counter_ns()
                x, status, trace = solve(full, low, b, shift, early=True)
                times.append((perf_counter_ns() - start) / 1e6)
                if x is None:
                    raise AssertionError("failed original residual check")
            products = len(trace) + sum(
                row["products"] for row in trace if row["kind"] == "fp32"
            )
            records.append(
                (
                    x,
                    dict(
                        kind=kind,
                        seed=seed,
                        rate=rate,
                        shift=shift,
                        status=status,
                        full_products=products,
                        low_products=sum(
                            row["products"] for row in trace if row["kind"] == "bf16"
                        ),
                        read_bytes=stream.read_bytes,
                        solve_ms=times[1:],
                        map_bytes=size
                        + (stream.coil.nbytes if kind == "stream" else file_size),
                        process_peak_kib=resource.getrusage(
                            resource.RUSAGE_SELF
                        ).ru_maxrss,
                    ),
                )
            )

        run(stream, "stream")
        # Only now recreate resident FP32 maps and dense audit tensors.
        full, _, rhs, gram, raw = problem(seed, rate)
        torch.testing.assert_close(b, rhs)
        torch.testing.assert_close(stream(b), full(b), rtol=2e-5, atol=2e-6)
        del _, stream.coil
        run(full, "resident")
        system = gram + shift * torch.eye(len(gram), dtype=gram.dtype)
        y = b.flatten().cdouble()
        ref = torch.linalg.solve(system, y)
        for x, record in records:
            v = x.flatten().cdouble()
            audit = float((system @ v - y).norm() / y.norm())
            if not audit <= TOL:
                raise AssertionError("dense residual failed")
            record.update(
                independent_residual=audit,
                error=float((v - ref).norm() / ref.norm()),
                file_bytes=raw if record["kind"] == "stream" else 0,
                stream_setup_ms=setup,
            )
            yield record


def main():
    torch.set_num_threads(1)
    # Warm imports, encoding construction and the adjoint before timing.
    with tempfile.TemporaryFile(buffering=0) as file:
        prepare(254, 0.5, file, 6144)
    for seed in range(254, 257):
        for rate in (0.2, 0.5):
            for shift in (0.001, 0.1):
                for record in measure(seed, rate, shift):
                    print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
