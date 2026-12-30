"""Count metadata copies in the acquired-line path with the CPU emulator."""

import ctypes
import tempfile
from pathlib import Path
from unittest.mock import patch

import card_on_host
import torch
from mrlang._apply import _memref, form
from mrlang._linop import resolved
from test_frontend import _line_unit
from test_lined_on_host import cplx, product, rel

PROBE = """
static int counts[5];
static const void *host[3];
extern "C" void locate(const void *at, const void *weight, const void *matrix) {
    host[0] = at;
    host[1] = weight;
    host[2] = matrix;
    std::fill_n(counts, 5, 0);
}
extern "C" int probe(int k) {
    return counts[k];
}
static cudaError_t place_of(cudaPointerAttributes *at, const void *p) {
    const bool here = std::find(host, host + 3, p) != host + 3;
    at->type = here ? cudaMemoryTypeHost : cudaMemoryTypeDevice;
    return cudaSuccess;
}
static void probe_copied(void *to, const void *from, size_t n, int kind,
                   cudaStream_t stream) {
    int k = kind == cudaMemcpyDeviceToHost ? 0 : 2;
    if (kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyHostToDevice) {
        counts[k]++;
        counts[k + 1] += n;
    }
    cudaMemcpyAsync(to, from, n, kind, stream);
}
static cudaError_t waited(cudaStream_t stream) {
    counts[4]++;
    return cudaStreamSynchronize(stream);
}
#define cudaPointerGetAttributes place_of
#define cudaMemcpyAsync probe_copied
#define cudaStreamSynchronize waited
"""


def build(op, out):
    made = _line_unit(op, out)
    if made is None:
        raise RuntimeError("Build build/compiler/mrlang-opt first")
    unit, _ = made
    header = out / "probe.h"
    header.write_text(PROBE)
    original = card_on_host._compile

    def instrument(command, built):
        command = ["-O0" if flag == "-O2" else flag for flag in command]
        if built.name == "acquired.o":
            command = [*command[:-1], "-include", str(header), command[-1]]
        original(command, built)

    with patch.object(card_on_host, "_compile", instrument):
        sources = card_on_host.RUNTIME / "cuda" / "lines"
        return card_on_host.lines(
            out,
            sources / "support.cu",
            sources / "blocks.cu",
            sources / "acquired.cu",
            unit,
            shared=False,
        )


def main():
    with tempfile.TemporaryDirectory() as temp:
        lib = None
        for kind in ("few", "many"):
            op, plain = product((8, 18, 37), "full", True, kind)
            lib = lib or build(op, Path(temp))
            weights = form(op, device=torch.device("cuda"), dtype=torch.complex64)[1]
            held = [resolved(v) for v in weights]
            args = [a for v in held for a in _memref(v)]
            x = cplx(*op.ishape, seed=6)
            want = plain(x)
            lib.locate.argtypes = [ctypes.c_void_p] * 3
            lib.locate.restype = None
            # Host bitmask in form order: places, weights, mixing matrix.
            baseline = None
            for mode in (7, 0, 1, 2, 3, 7):
                lib.locate(
                    *(
                        v.data_ptr() if mode & 1 << i else None
                        for i, v in enumerate(held[:3])
                    )
                )
                out = torch.full(op.oshape, 7 + 0j)
                status = lib.k(*_memref(x), *args, *_memref(out))
                assert status == 0
                copies, down, sends, up, waits = (lib.probe(i) for i in range(5))
                tables = [t for i, t in enumerate(held[:2]) if not mode & (1 << i)]
                assert copies == waits == len(tables)
                assert down == sum(t.numel() * t.element_size() for t in tables)
                assert sends > 0 and up > 0
                error = rel(out, want)
                assert error < 2e-6
                if baseline is None:
                    baseline = out
                assert torch.equal(out, baseline)
                print(kind, mode, error, copies, down, sends, up, waits)


if __name__ == "__main__":
    main()
