"""The normal operator by the rule for blocks and with blocks found on the card.

    MRLANG_WISDOM=/tmp/new.json python found_blocks.py 192 --rank 4 --budget 8G
    python found_blocks.py 32 432 496 --cartesian --coils 8

One operator in one process: applied by the rule, applied until the library has found
the blocks of all its launches (runtime/cuda/lines/climb.h), then both in turns.  The
answers must agree to the last bit.  The peak is the whole card's.
"""

import argparse
import contextlib
import ctypes
import json
import statistics
import threading
import time

import mrlang as mr
import torch
from mrlang import _choices, _runtime, _wisdom

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("shape", type=int, nargs="+")
p.add_argument("--rank", type=int, default=0)
p.add_argument("--coils", type=int, default=4)
p.add_argument("--cartesian", action="store_true", help="a third of the phase encodes")
p.add_argument("--budget", default="")
p.add_argument("--most", type=int, default=300, help="applications to find them in")
a = p.parse_args()

shape = tuple(a.shape * 3 if len(a.shape) == 1 else a.shape)
dev, g = torch.device("cuda"), torch.Generator().manual_seed(7)
maps = torch.randn(a.coils, *shape, dtype=torch.complex64, generator=g)
maps = (maps / maps.norm(dim=0)).to(dev)
x = torch.randn(
    *([a.rank] if a.rank else []), *shape, dtype=torch.complex64, generator=g
)
x, more = x.to(dev), {}
if a.rank:
    more["basis"] = torch.randn(a.rank, 16, generator=g).to(dev)
if a.cartesian:
    frames = [16] if a.rank else []
    more["mask"] = (
        (torch.rand(*frames, *shape[:-1], 1, generator=g) < 1 / 3).float().to(dev)
    )
else:
    traj = torch.rand(40 * shape[0] * shape[1], 3, generator=g) - 0.5
    traj = (traj * torch.tensor(shape)).to(dev)
    more["traj"] = traj.reshape(16, -1, 3) if a.rank else traj
    more["toeplitz"] = "lines"

_choices.FIND_BLOCKS = True
finds, known = _choices.blocks, set()


def by_rule(lib, device):
    """In the place of ``_choices.blocks``: every launch keeps the rule."""
    launch = ctypes.c_ulonglong()
    what, us = (ctypes.c_int * 8)(), (ctypes.c_double * 2)()
    while lib.mrlang_lines_news(ctypes.byref(launch), what, us):
        known.add(launch.value)
        lib.mrlang_lines_blocks(launch, 0, 0)


def use(way):
    _choices.blocks = way
    for lib in _runtime.line_libraries():
        if lib.chooses:
            lib.mrlang_lines_blocks_forget()
    N(x)  # notes the launches


def took(times=10):
    N(x)
    torch.cuda.synchronize()
    each = []
    for _ in range(times):
        start = time.perf_counter()
        N(x)
        torch.cuda.synchronize()
        each.append(1e3 * (time.perf_counter() - start))
    return each


def used():
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20


def peak():
    torch.cuda.empty_cache()
    most, stop = [used()], threading.Event()

    def watch():
        while not stop.wait(0.002):
            most[0] = max(most[0], used())

    thread = threading.Thread(target=watch)
    thread.start()
    took(5)
    stop.set()
    thread.join()
    return round(max(most[0], used()))


with mr.memory(budget=a.budget) if a.budget else contextlib.nullcontext():
    N = mr.Sense(maps, **more).N
    use(by_rule)
    before = dict(_runtime.LINE_CALLS)
    want = N(x)
    fused = _runtime.LINE_CALLS["fused"] - before["fused"]
    rule_peak = peak()

    def winners():
        return {k: e for k, e in _wisdom._known()["winners"].items() if "blocks" in e}

    had = len(winners())
    use(finds)
    applied, start = 0, time.perf_counter()
    while applied < a.most and len(winners()) - had < len(known):
        N(x)
        applied += 1
    torch.cuda.synchronize()
    finding = 1e3 * (time.perf_counter() - start) / max(applied, 1)
    found_peak = peak()
    use(finds)
    same = torch.equal(N(x), want)

    rule, found = [], []
    for _ in range(4):
        use(by_rule)
        rule += took()
        use(finds)
        found += took()

for entry in winners().values():
    print("  ", entry["what"], "|", entry["pick"], entry["ms"])
print(
    json.dumps(
        {
            "case": " ".join(map(str, shape)) + (" cartesian" if a.cartesian else ""),
            "rank": a.rank,
            "coils": a.coils,
            "budget": a.budget,
            "rule_ms": [round(f(rule), 3) for f in (min, statistics.median)],
            "found_ms": [round(f(found), 3) for f in (min, statistics.median)],
            "card_MiB": [rule_peak, found_peak],
            "same_bits": same,
            "line_kernels": fused,
            "launches": [len(known), len(winners()) - had],
            "applied_to_find": applied,
            "ms_while_finding": round(finding, 3),
        }
    ),
    flush=True,
)
