"""An operator whose coil maps stay on the host and cross a slab at a time.

    python bench/slabs.py [--device cuda] [CASE ...]

Milliseconds of ``A^H A``, the MiB it adds on the card, and how far the image is from
that of the whole operator, for slabs of a few coils and one or two streams.
"""

import argparse
import json
import statistics
import time

import mrlang as mr
import torch

#: Coils, image, and the coils of a slab.
CASES = {
    "plane-64": (64, (128, 128), (1, 4)),
    "plane-256": (32, (256, 256), (1, 4)),
    "volume": (12, (64, 256, 256), (1, 2)),
}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("cases", nargs="*", default=list(CASES))
    p.add_argument("--device", default="cpu")
    p.add_argument("--repeats", type=int, default=40)
    a = p.parse_args()
    card = a.device == "cuda"
    wait = torch.cuda.synchronize if card else lambda: None
    for case in a.cases:
        coils, shape, slabs = CASES[case]
        torch.manual_seed(0)
        maps = torch.randn(coils, *shape, dtype=torch.complex64)
        mask = (torch.rand(shape) < 0.3).float().to(a.device)
        x = torch.randn(shape, dtype=torch.complex64)
        want = mr.Sense(maps, mask=mask.cpu()).N(x)
        x = x.to(a.device)
        N = mr.Sense(maps, mask=mask).N
        for slab in slabs:
            for streams in (1, 2) if card else (1,):
                with mr.memory(slab=slab, streams=streams):
                    for _ in range(3):  # what lasts is made
                        y = N(x)
                    wait()
                    added = None
                    if card:
                        torch.cuda.reset_peak_memory_stats()
                        added = torch.cuda.memory_allocated()
                    y, took = None, []
                    for _ in range(a.repeats):
                        start = time.perf_counter()
                        y = N(x)
                        wait()
                        took.append(1e3 * (time.perf_counter() - start))
                    if card:
                        added = (torch.cuda.max_memory_allocated() - added) / 2**20
                off = float((y.cpu() - want).norm() / want.norm())
                row = {"case": case, "slab": slab, "slabs": -(-coils // slab)}
                row |= {"streams": streams, "ms": round(statistics.median(took), 3)}
                row |= {"added_mib": added, "error": float(f"{off:.1e}")}
                print(json.dumps(row | {"device": a.device}), flush=True)
                mr.release(N)


if __name__ == "__main__":
    main()
