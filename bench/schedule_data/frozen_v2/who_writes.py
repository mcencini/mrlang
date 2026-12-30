"""Who writes weights out in full during an ordinary first call:
who_writes.py MANIFEST DEVICE ID..."""

import json
import sys
import traceback

import torch
from bench import schedule_v2
from mrlang import _lattice, _linop

plain = _linop.Spread.whole


def whole(self):
    if self._full is None and self.bytes > 1 << 20:
        frames = traceback.extract_stack()[-15:-1]
        at = " < ".join(f"{f.filename.split('/')[-1]}:{f.lineno}:{f.name}" for f in frames[::-1])
        print(f"  written out {self.shape}, {self.bytes / 2**20:.2f} MiB: {at}")
    return plain(self)


_linop.Spread.whole = whole
manifest, dev = json.load(open(sys.argv[1])), torch.device(sys.argv[2])
for case_id in sys.argv[3:]:
    case = schedule_v2.make(manifest, case_id, lambda t: t.to(dev))
    op = case["op"]
    print(case_id, op)
    for call in ("first", "second"):
        op(case["x"])
        inner = _lattice.stand_in(op, dev)
        choice = inner._kept.get(("choice", dev), {})
        print(f"  after the {call} call: took", choice.get("selected"), choice.get("decision"))
        for f in {id(f.__dict__): f for f in [*op._factors(), *inner._factors()]}.values():
            f = getattr(f, "op", f)
            spread = f.__dict__.get("_spread")
            if spread is not None:
                full = spread._full is not None
                print(f"    {f!r}: weights kept {'weights' in f.__dict__}, full {full}")
