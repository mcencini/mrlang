# ruff: noqa: E402
"""The signal and its derivatives of a train of equal pulses, by the matrix of a
period and its powers (runtime/repeats.h).

    python bench/repeated_train.py [cuda|cpu] [pulses=1000] [side=256] [coefficients=4]
        [keep=FILE] [repeats=9]

One line for each set of unknowns: the median time, the memory of the card beyond
the maps and the derivatives, and with ``keep`` how far the result is from one stored
there before (it is stored if there is none).
"""

import math
import pathlib
import statistics
import sys
import time

given = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
device = next((a for a in sys.argv[1:] if "=" not in a), "cpu")
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src" / "tests"))
import mrlang as mr
import torch
from card_memory import peak

pulses, side = int(given.get("pulses", 1000)), int(given.get("side", 256))
coefficients = int(given.get("coefficients", 4))
KNOWN = {"T1": 900.0, "T2": 80.0}


def sequence() -> mr.EPGSequence:
    """An inversion and balanced pulses of alternating sign."""
    shape, train = mr.PulseShape.sinc(1.0, 4.0), mr.Train().invert().wait(5e-3)
    for i in range(pulses):
        train.pulse(0.6, math.pi * (i % 2), shape, parts=3).wait(1e-3)
        train.sample(math.pi * (i % 2)).wait(2e-3)
    return mr.EPGSequence(train, states=1, slice_samples=5)


make = torch.Generator().manual_seed(1)
maps = {
    "T1": 200 + 2000 * torch.rand(side, side, generator=make),
    "T2": 10 + 150 * torch.rand(side, side, generator=make),
    "B1": 0.7 + 0.6 * torch.rand(side, side, generator=make),
}
maps = {k: v.to(device) for k, v in maps.items()}
basis = torch.randn(coefficients, pulses, dtype=torch.complex64, generator=make)
basis = (basis / math.sqrt(pulses)).to(device)
file = pathlib.Path(given["keep"]) if "keep" in given else None
stored = torch.load(file, weights_only=True) if file and file.is_file() else None
results = {}

for unknown in (("T1",), ("T1", "T2"), ("T1", "T2", "B1")):
    known = {k: v for k, v in KNOWN.items() if k not in unknown}
    M = sequence().operator((side, side), *unknown, basis=basis, known=known)
    x = M.initial(1.0 + 0.5j, **{k: maps[k] for k in unknown})
    J = M._simulate(x, True)
    assert M.sequence.tables.__dict__["_repeats"]["period"] is not None

    def run(M=M, x=x, J=J):
        M._simulate(x, True, out=J)
        if device == "cuda":
            torch.cuda.synchronize()

    took = []
    for _ in range(int(given.get("repeats", 9))):
        start = time.perf_counter()
        run()
        took.append(1e3 * (time.perf_counter() - start))
    name = "+".join(unknown)
    line = f"{name:9s} {statistics.median(took):8.2f} ms"
    if device == "cuda":
        line += "  peak {:.1f} MiB (card {:.1f})".format(*peak(run))
    results[name] = J.cpu()
    if stored is not None:
        want = stored[name]
        line += f"  differs by {(results[name] - want).norm() / want.norm():.1e}"
    print(line, flush=True)

if file and stored is None:
    torch.save(results, file)
