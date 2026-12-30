"""The table of `domain.json` from what `domain.py` listed: the transform lengths of
every size that can be drawn, whether the kernels take them, and a bound on card
memory.

    python capacity.py LINES_ON_HOST.so LISTED.jsonl DEV_LISTED.jsonl ROWS.jsonl DEV.json

The bound knows shapes only, no time and no peak: all arrays a case is given, its
input, three outputs (the public one, the one kept, the reference), three times the
largest array between two factors, or the scratch of the hungriest way listed if that
is more, 2 GiB for code, tables and plans, and off the grid the fine grid of all coils
twice and that of the convolution twice. Against it stand the peaks of round 1 (ROWS),
the first call included.
"""

import collections
import ctypes
import json
import sys
from math import ceil

CARD = 47_697_690_624
SIZES = (104, 112, 136, 152, 184, 208, 232)


def even_smooth(n):
    """FINUFFT's length of a fine grid: even, of factors 2, 3 and 5."""
    n += n % 2
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 2


def bound(r):
    n, most = r["size"], max(3 * r["largest_between_bytes"], r["most_scratch_bytes"])
    held = r["given_bytes"] + r["x_bytes"] + 3 * r["out_bytes"] + most + (2 << 30)
    if r.get("group") == "grid":
        d = 3 if r["ordinal"] else 2
        held += 16 * r["coils"] * even_smooth(ceil(1.25 * n)) ** d
        held += 16 * even_smooth(ceil(2.5 * n)) ** d
    return held


def key(r):
    kind = r["graph"] if r["suite"] != "core" else [r["group"], r["ordinal"]]
    return json.dumps([r["suite"], r["size"], r["coils"], r["way"], kind])


def name(r):
    return f"{r.get('name') or r['graph']}, {r['way']}, {r['coils']} coils"


def read(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def main(library, eligible, development, measured, manifest):
    takes = ctypes.CDLL(library).mrlang_lines_takes
    rows, table = read(eligible), {}
    assert not [r for r in rows if "error" in r]
    for n in SIZES:
        mine = [r for r in rows if r["size"] == n]
        found = sorted({k for r in mine for k in r["fft_lengths"]})
        most = {
            suite: max((r for r in mine if r["suite"] == suite), key=bound)
            for suite in ("core", "composition")
        }
        table[n] = {
            "products": len(mine),
            "coils": sorted({r["coils"] for r in mine}),
            "transform_lengths": found,
            "of_them_odd_slices_of_a_stack": [k for k in found if k % 2],
            "refused_by_the_line_kernels_alone": [
                k for k in found if not takes(ctypes.c_int64(k))
            ],
            "fine_grid": even_smooth(ceil(1.25 * n)),
            "fine_grid_of_the_convolution": even_smooth(ceil(2.5 * n)),
            "bound_bytes": {
                s: {"most": bound(r), "case": name(r)} for s, r in most.items()
            },
            "fits": all(bound(r) <= CARD for r in mine),
        }
    none = collections.Counter(
        f"{r.get('name')}, {r['way']}: {', '.join(r['refused'])}"
        for r in rows
        if not r["ways"]
    )
    refused = collections.Counter(k for r in rows for k in r["refused"])
    listed = {key(r): r for r in read(development)}
    with open(manifest) as f:
        cases = {c["id"]: c for c in json.load(f)["cases"]}
    seen = []
    for m in read(measured):
        peak = m["baseline_bytes"] + max(m["cold_peak_bytes"], m["highest"]["bytes"])
        seen.append((peak / bound(listed[key(cases[m["id"]])]), m["id"], peak))
    share, worst, peak = max(seen)
    out = {
        "what": "shapes only: no case drawn, nothing timed, nothing left out",
        "products": len(rows),
        "card_bytes": CARD,
        "sizes": table,
        "products_without_passes": dict(none),
        "a_length_refused": sum("length that the transform" in k for k in refused),
        "bound_against_round_1": {
            "rows": len(seen),
            "exceeded": sum(s > 1 for s, *_ in seen),
            "nearest": {"id": worst, "peak_bytes": peak, "share_of_bound": share},
        },
    }
    print(json.dumps(out, indent=1))


main(*sys.argv[1:])
