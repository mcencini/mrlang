"""Cross-start CPU replay of the archived short public-call controls (#663)."""

import hashlib
import json
import lzma
import subprocess
from itertools import combinations
from statistics import median

from bench.schedule_trial_pairs import PATH, SHA256, SOURCE, key, pair


def unique(entries):
    out = {}
    for name, value in entries:
        label = key(name)
        if label in out:
            raise ValueError(f"duplicate label {label}")
        out[label] = value
    return out


def picks(row, taken):
    """Use one start only. Preserve the observed list and workspace charges."""
    trials = unique(row["trial_ms"].items())
    work = unique(
        (c["name"], c["work_bytes"])
        for c in row["told"]["candidates"]
        if c["name"] in row["trial_ms"]
    )
    labels = list(trials)

    def choose(times, own=0):
        held = tuple(work[n] + (own if n == "K" else 0) for n in labels)
        return labels[taken(tuple(times[n] for n in labels), held)]

    result = {"trial": choose(trials)}
    if result["trial"] != key(row["selected"]):
        raise ValueError("stored choice did not replay")
    for mode, group in [("named", row), ("public", row["public"])]:
        routes = unique(group["routes"].items())
        samples = {n: routes[n]["ms"] for n in labels}
        if any(len(v) != 9 for v in samples.values()):
            raise ValueError("incomplete trial control")
        result[mode] = choose({n: median(v) for n, v in samples.items()})
        if mode == "public":
            result["first"] = choose({n: v[0] for n, v in samples.items()})
            for j, inds in enumerate(combinations(range(9), 4)):
                for summary in (min, median):
                    result[f"{summary.__name__}4_{j}"] = choose(
                        {n: summary(v[i] for i in inds) for n, v in samples.items()}
                    )
    for n in ((4 << 20) - 1, 4 << 20):
        result[f"extra_{n}"] = choose(trials, n)
    return result


def score(row, other, taken):
    if (
        row["id"] != other["id"]
        or row["block"] == other["block"]
        or row["hashes"] != other["hashes"]
    ):
        raise ValueError("expected independent starts with matching inputs")
    chosen = picks(row, taken)
    public = other["public"]["routes"]
    cap = max(median(public[n]["peak_bytes"]) for n in ("H", other["rules"]))
    eligible = unique(
        (n, median(r["ms"]))
        for n, r in public.items()
        if median(r["peak_bytes"]) <= cap
    )
    best = min(eligible.values())
    return dict(
        id=row["id"],
        source=row["block"],
        target=other["block"],
        picked=chosen,
        ratios={
            method: eligible[n] / best if n in eligible else None
            for method, n in chosen.items()
        },
    )


def main():
    from mrlang._call import extension

    raw = subprocess.check_output(["git", "show", f"{SOURCE}:{PATH}"])
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("unexpected archive")
    rows = [json.loads(line) for line in lzma.decompress(raw).splitlines()]
    pairs = {(r["id"], r["block"]): r for r in rows if pair(r)}
    for (name, block), row in sorted(pairs.items()):
        print(json.dumps(score(row, pairs[name, 3 - block], extension().taken)))


if __name__ == "__main__":
    main()
