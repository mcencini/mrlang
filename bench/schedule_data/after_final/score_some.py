"""Rows of some cases by the frozen scorer, beside those of the final test.

    PYTHONPATH=<#618's bench> python score_some.py MANIFEST ROWS.jsonl.xz OLD.jsonl [OLD ...]"""

import hashlib
import json
import lzma
import statistics
import sys

import schedule_v2_score as sc


def read(names):
    for n in names:
        with (lzma.open if n.endswith(".xz") else open)(n, "rt") as f:
            yield from map(json.loads, f)


def judged(manifest, sha, rows, names):
    rows = [r for r in rows if r["id"] in names]
    v = sc.device_score(manifest, sha, "A40", sc.design(manifest), rows, {}, False)
    first = {n: [r["first_s"] for r in rows if r["id"] == n] for n in names}
    told = [p for p in v["problems"] if "missing" not in p and "membership" not in p]
    return {r["id"]: r for r in v["rows"]}, first, told


raw = open(sys.argv[1], "rb").read()
manifest = json.loads(raw)
new = list(read([sys.argv[2]]))
old = list(read(sys.argv[3:]))
names = sorted({r["id"] for r in new})
a = judged(manifest, new[0]["manifest_sha256"], new, names)
b = judged(dict(manifest, freeze_sha256=old[0]["freeze_sha256"]),
           old[0]["manifest_sha256"], old, names)
print("problems:", a[2], b[2])
for n in names:
    text = n.ljust(8)
    for rows, first, _ in (b, a):
        starts = [s for s in rows[n]["starts"] if "strict" in s]
        ratios = " ".join(f"{s['strict']['C_B']:.3f}" for s in starts)
        hit = "hit " if all(s["strict"]["hit"] for s in starts) else "MISS"
        over = "" if all(s["strict"]["fits"] for s in starts) else " over the memory"
        text += f"| {ratios} {hit}{over}, first {statistics.median(first[n]):.2f} s "
    print(text)
for (rows, first, _), what in ((b, "before"), (a, "after")):
    print(what, "first calls together", round(sum(statistics.median(x) for x in first.values()), 2), "s")
