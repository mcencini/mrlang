"""What an encoding keeps after its first call, tensor by tensor: by the ordinary call, whose
trial runs several ways, by hand, and by each way alone, each on an encoding of its own.

    python what_stays.py MANIFEST DEVICE ID...
"""

import gc
import json
import sys

import torch
from bench import schedule_v2
from mrlang import _composed, _lattice

manifest, dev = json.load(open(sys.argv[1])), torch.device(sys.argv[2])


def alive() -> dict:
    gc.collect()
    out = {}
    for o in gc.get_objects():
        if type(o) is torch.Tensor and o.device.type == dev.type:
            s = o.untyped_storage()
            out[s.data_ptr()] = s.nbytes(), tuple(o.shape), str(o.dtype), o
    return out


def holders(t) -> str:
    """Who refers to it, two steps up."""
    out = []
    for r in gc.get_referrers(t):
        if isinstance(r, dict) and "ishape" in r or type(r).__module__.startswith("mrlang"):
            out.append(str(list(r)[:5]) if isinstance(r, dict) else type(r).__name__)
        elif isinstance(r, (list, tuple, dict)):
            up = {type(u).__name__ for u in gc.get_referrers(r)} - {"frame", "list_iterator"}
            out.append(f"{type(r).__name__} of {sorted(up)[:3]}")
    return "; ".join(out[:4])


def show(what: str, op, x) -> None:
    before, held = alive(), torch.cuda.memory_allocated() if dev.type == "cuda" else 0
    y = op(x)
    after = alive()
    now = torch.cuda.memory_allocated() - y.untyped_storage().nbytes() if held else 0
    print(f"  {what}: {(now - held) / 2**20:.2f} MiB more in PyTorch")
    found = {k: after[k] for k in after.keys() - before.keys()}
    found.pop(y.untyped_storage().data_ptr(), None)
    total = sum(v[0] for v in found.values()) / 2**20
    print(f"    {total:.2f} MiB of it in {len(found)} tensors that Python can see")
    for k, (n, shape, kind, t) in found.items():
        if n > 1 << 14 and k != y.untyped_storage().data_ptr():
            print(f"    {n / 2**20:.2f} MiB {shape} {kind}: {holders(t)}")


for id in sys.argv[3:]:
    made = lambda: schedule_v2.make(manifest, id, lambda t: t.to(dev))  # noqa: B023, E731
    a = made()
    print(id, a["op"])
    show("the ordinary call", a["op"], a["x"])
    here = _lattice.stand_in(a["op"], dev)
    choice = here._kept.get(("choice", dev), {})
    told = choice.get("selected")
    print("  it took", told, choice.get("decision"), list(choice))
    del a, here
    b = made()
    show("by hand", b["by_hand"], b["x"])
    for way in {_composed.PARTS, told} - {None}:
        b = made()
        try:
            _composed.force(b["op"], dev, way)
        except ValueError as e:
            print("  ", way, str(e)[:100])
            continue
        show(way, b["op"], b["x"])
