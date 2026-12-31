"""Transform lengths and memory for every size, coil count and graph that the final draw
of issue 412 can give. Shapes only: arrays of zeros, masks and places from a fixed
generator that is not that of any manifest. Nothing is run or timed, no case is drawn.

    python domain.py GENERATOR_FOLDER LINES_ON_HOST.so OUT.jsonl [size ...] [crossed]

The core goes over both sizes with both coil counts: ``crossed`` lists it for the
coils of the other size; a composition has those of its own.

LINES_ON_HOST: any.cu of the commit as src/tests/card_on_host builds it, so the
planner lists the ways that it lists for a card.
"""

import collections
import ctypes
import gc
import json
import math
import sys

import torch

folder, library, target, *sizes = sys.argv[1:]
CROSSED = "crossed" in sizes
sizes = [n for n in sizes if n != "crossed"]
sys.path.insert(0, folder)
import schedule_v2 as v2  # noqa: E402
import schedule_v2_composition as composition  # noqa: E402
import schedule_v2_core as core  # noqa: E402
from mrlang import _composed  # noqa: E402

LIB = ctypes.CDLL(library)
_composed._library = lambda device: _composed._entries(LIB)
FROZEN = dict(low=(104, 112, 136, 152), high=(184, 208, 232))
COILS = dict(low=(3, 4, 5), high=(7, 9, 10))
RECIPE = dict(fraction=0.5, dense=0.30, sparse=0.08)  # the most that can be drawn


class Data:
    """Shapes in place of draws; every array that a case is given is noted."""

    def __init__(self):
        self.recipe, self.hashes, self.given = RECIPE, {}, {}
        self.g = torch.Generator().manual_seed(1)

    def record(self, key, t):
        self.given[key] = [
            list(t.shape),
            str(t.dtype)[6:],
            t.numel() * t.element_size(),
        ]
        return t

    def randn(self, key, shape, dtype=None):
        dtype = dtype or torch.complex64
        if key in ("basis", "trajectory"):
            return self.record(key, torch.randn(shape, dtype=dtype, generator=self.g))
        return self.record(key, torch.zeros(shape, dtype=dtype))

    def rand(self, key, shape):
        return self.record(key, torch.rand(shape, generator=self.g))

    def sample(self, key, n, k):
        return torch.randperm(n, generator=self.g)[:k].tolist()


def lengths(op, out):
    for f in getattr(op, "_factors", lambda: [op])():
        if f._name().startswith("FFT"):
            f = f if hasattr(f, "axes") else f.H
            out.update(f.ishape[a] for a in f.axes)


def listed(op):
    """Ways of the planner by form, the reasons of the others, the most scratch."""
    host = torch.device("cpu")
    from mrlang import _lattice

    found = _lattice.stand_in(op, host)
    ways = _composed._every_way(found, host, True)
    good = {n: w for n, w in ways.items() if not isinstance(w, str)}
    why = collections.Counter(w for w in ways.values() if isinstance(w, str))
    if not ways:
        for form, written in _composed._forms(found, host).items():
            why[form + str(_composed.composed(written, host))[:120]] += 1
    seen = set()
    for written in (_composed._forms(found, host) or {"": op}).values():
        lengths(written, seen)
    return dict(
        ways=len(good),
        refused=dict(why),
        most_scratch_bytes=max((8 * w.work for w in good.values()), default=0),
        fft_lengths=sorted(seen),
    )


def of_a_shot(row, data):
    """The lines of one shot of the motion rows: what their kernels or passes do."""
    import mrlang as mr
    from mrlang import _rigid

    n, z, slab = row["size"], row["depth"], row["variant"]
    rows = z - 2 if slab else z
    share = RECIPE["sparse" if slab else "dense"]
    count = max(2, math.floor(share * rows * n / row["shots"]))
    maps = data.randn("maps", (row["coils"], z, n, n))
    at = torch.randperm(rows * n, generator=data.g)[:count].sort()[0]
    across = data.randn("across", (rows, z)) if slab else None
    given = mr.Coils(maps, (z, n, n)), None, at.int(), data.randn("weights", (count,))
    op = _rigid._line_product(*given, across)
    product = core._direction(
        _rigid._line_passes(*given, across), row["way"], shot=True
    )
    op = core._direction(op, row["way"], shot=True)
    op._given, op._in_lines = product, True
    return op


def main():
    for level in ("low", "high"):
        for n in FROZEN[level]:
            if sizes and str(n) not in sizes:
                continue
            other = "high" if level == "low" else "low"
            for c in COILS[other if CROSSED else level]:
                rows = [
                    dict(r, size=n, coils=c, suite="core") for r in core.descriptions()
                ]
                v = int(level == "high")
                for family in () if CROSSED else v2.FAMILIES:
                    for p in v2.graph_options(family, v, n, c):
                        for way in ("A", "AH", "N"):
                            rows.append(
                                dict(p, size=n, coils=c, way=way, suite="composition")
                            )
                for row in rows:
                    data = Data()
                    impl = core if row["suite"] == "core" else composition
                    out = dict(row)
                    try:
                        made = impl.make(row, lambda t: t, data)
                        op = made["product"]
                        out |= dict(
                            given_bytes=sum(b for _, _, b in data.given.values()),
                            x_bytes=8 * math.prod(op.ishape),
                            out_bytes=8 * math.prod(op.oshape),
                            largest_between_bytes=8
                            * max(math.prod(f.oshape) for f in op._factors()),
                        )
                        if (
                            row.get("family") == "slab"
                        ):  # the bank the maps are views of
                            step = 3 if row["variant"] else 2
                            out["given_bytes"] += step * data.given["maps"][2]
                        if row.get("family") == "motion":
                            op = made = None
                            op = of_a_shot(row, Data())
                        out |= listed(op)
                    except Exception as e:  # noqa: BLE001  told, and looked at
                        out["error"] = f"{type(e).__name__}: {e}"[:300]
                    with open(target, "a") as f:
                        f.write(json.dumps(out) + "\n")
                    made = op = None
                    gc.collect()


main()
