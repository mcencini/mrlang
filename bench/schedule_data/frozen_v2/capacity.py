"""The table of `domain.json` from what `domain.py` listed: the transform lengths of
every size that can be drawn, whether the kernels take them, and a bound on card
memory.

    python capacity.py LINES_ON_HOST.so LISTED.jsonl DEV_LISTED.jsonl ROWS.jsonl DEV

An engineering estimate and no proven bound. It knows shapes only, no time and no
peak: all arrays a case is given, its input, three outputs (the public one, the one
kept, the reference), three times the largest array between two factors, or the
scratch of the hungriest way listed if that is more, 2 GiB for code, tables and
plans, and off the grid the fine grid of all coils twice and that of the convolution
twice. Beside it stand the same with four times, and an envelope for the packed lines
whose number is drawn: as if every line were acquired. Against it stand the peaks of
round 1 (ROWS), the first call included.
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


def bound(r, times=3):
    n = r["size"]
    most = max(times * r["largest_between_bytes"], r["most_scratch_bytes"])
    held = r["given_bytes"] + r["x_bytes"] + 3 * r["out_bytes"] + most + (2 << 30)
    if r.get("group") == "grid":
        d = 3 if r["ordinal"] else 2
        held += 16 * r["coils"] * even_smooth(ceil(1.25 * n)) ** d
        held += 16 * even_smooth(ceil(2.5 * n)) ** d
    return held


def doubled(n):
    """What a card's line kernels zero-fill 2n - 1 to (`_runtime.line_length`)."""
    need = 2 * n - 1
    fits = [p << k for k in range(2, 11) for p in (1, 3) if need <= p << k <= 1024]
    if fits and min(fits) * 8 <= need * 9:
        return min(fits)
    odd = (5, 7, 9, 15, 21, 25)
    return min(fits + [p << k for k in range(2, 11) for p in odd if p << k >= need])


def at_most(r):
    """``r`` with every line acquired, where domain.py drew which ones are, and with
    every coil on a card's doubled grid for A^H A off the grid, whichever way it goes:
    domain.py took the way of a processor there, which is not always a card's."""
    if r.get("group") == "grid" and r["way"] == "N":
        whole = 8 * r["coils"] * doubled(r["size"]) ** (3 if r["ordinal"] else 2)
        most = "largest_between_bytes", "most_scratch_bytes"
        return dict(r, **{k: max(r[k], whole) for k in most})
    if r.get("group") != "lines":
        return r
    n, i = r["size"], r["ordinal"]
    rows = 30 if i >= 6 else 32 if i % 4 >= 2 else n
    full = 8 * r["coils"] * rows * n * n
    r = dict(r, given_bytes=r["given_bytes"] + rows * n * (16 + 8))
    for end in ("x_bytes", "out_bytes"):
        if r[end] > 8 * n**3 or (end == "out_bytes") == (r["way"] == "A"):
            r[end] = max(r[end], full)
    r["largest_between_bytes"] = max(r["largest_between_bytes"], full)
    r["most_scratch_bytes"] += full
    return r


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
    rows, table = [at_most(r) for r in read(eligible)], {}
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
            "doubled_grid_on_a_card": doubled(n),
            "fine_grid": even_smooth(ceil(1.25 * n)),
            "fine_grid_of_the_convolution": even_smooth(ceil(2.5 * n)),
            "estimate_bytes": {
                s: {"most": bound(r), "case": name(r)} for s, r in most.items()
            },
            "estimate_below_the_card": all(bound(r) <= CARD for r in mine),
        }
    over = [
        {
            "case": name(r),
            "size": r["size"],
            "times_4_bytes": bound(r, 4),
            "times_3_bytes": bound(r),
            "largest_between_bytes": r["largest_between_bytes"],
            "most_scratch_listed_bytes": r["most_scratch_bytes"],
        }
        for r in rows
        if bound(r, 4) > CARD
    ]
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
        seen.append((peak / bound(at_most(listed[key(cases[m["id"]])])), m["id"], peak))
    share, worst, peak = max(seen)
    out = {
        "what": "shapes only: no case drawn, nothing timed, nothing left out",
        "products": len(rows),
        "card_bytes": CARD,
        "sizes": table,
        "over_the_card_with_4_times": over,
        "products_without_passes": dict(none),
        "a_length_refused": sum("length that the transform" in k for k in refused),
        "estimate_against_round_1": {
            "rows": len(seen),
            "exceeded": sum(s > 1 for s, *_ in seen),
            "nearest": {"id": worst, "peak_bytes": peak, "share_of_estimate": share},
        },
    }
    print(json.dumps(out, indent=1))


main(*sys.argv[1:])
