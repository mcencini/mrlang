"""Inject archived public calls into the trial screen, skipping final ranking."""

import hashlib
import json
import lzma
import math
import subprocess
from collections import Counter
from itertools import combinations
from statistics import median
from unittest.mock import patch

from bench.schedule_public_transfer import unique
from bench.schedule_trial_pairs import PATH, SHA256, SOURCE


def target(other):
    public = other["public"]["routes"]
    cap = max(median(public[n]["peak_bytes"]) for n in ("H", other["rules"]))
    medians = unique(
        (n, median(r["ms"]))
        for n, r in public.items()
        if median(r["peak_bytes"]) <= cap
    )
    best = min(medians.values())
    return {n for n, value in medians.items() if value <= 1.05 * best}


def replay(choices, samples, goal, threshold, initial=None, tail=False):
    """All four-round subsets and each possible first call within each subset."""
    labels = list(samples)
    if len(labels) <= choices.MANY or any(
        len(v) != 9 or not all(0 < x < math.inf for x in v) for v in samples.values()
    ):
        raise ValueError("expected a full screen with nine valid public rounds")
    counts = Counter()

    def injected(name, device, least, times=3, alone=False):
        if alone:
            return 0.001  # only membership of the retimed list matters
        if least or times not in (1, 3):
            raise ValueError("unexpected screen")
        if times == 1:
            if tail and name in retry:
                counts["repeat"] += 1
                return (
                    min(
                        readings[name],
                        min(samples[name][i] for i in subset if i != first),
                    )
                    * 1e-3
                )
            return readings[name] * 1e-3
        counts["repeat"] += 1
        return min(samples[name][i] for i in subset if i != first) * 1e-3

    with (
        patch.object(choices, "_best", injected),
        patch.object(choices, "_give_back", lambda device: None),
        patch.object(choices, "BRIEF", 0 if tail else threshold),
    ):
        for subset in combinations(range(9), 4 if initial is None else 3):
            for first in subset if initial is None else (None,):
                readings = (
                    initial
                    if initial is not None
                    else {n: v[first] for n, v in samples.items()}
                )
                if tail:
                    retry = {
                        n
                        for n in sorted(labels, key=readings.get)[choices.MANY :]
                        if readings[n] < threshold
                    }
                _, survivors = choices._in_turns(
                    {n: n for n in labels}, labels, None, lambda: 0
                )
                counts["total"] += 1
                counts["miss"] += int(goal.isdisjoint(survivors))
                counts["retimed"] += len(survivors)
    return dict(counts)


def main():
    from mrlang import _choices

    raw = subprocess.check_output(["git", "show", f"{SOURCE}:{PATH}"])
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("unexpected archive")
    rows = [json.loads(line) for line in lzma.decompress(raw).splitlines()]
    pairs = {(r["id"], r["block"]): r for r in rows}
    for (name, block), row in sorted(pairs.items()):
        labels = unique(row["trial_ms"].items())
        if len(labels) <= _choices.MANY:
            continue
        other = pairs[name, 3 - block]
        if row["hashes"] != other["hashes"]:
            raise ValueError("different inputs")
        public = unique(row["public"]["routes"].items())
        if missing := labels.keys() - public.keys():
            print(json.dumps(dict(id=name, source=block, missing=sorted(missing))))
            continue
        samples = {n: public[n]["ms"] for n in labels}
        goal = target(other)
        result = {
            mode: replay(_choices, samples, goal, t)
            for mode, t in [("single", 0), ("brief", _choices.BRIEF), ("all", math.inf)]
        }
        for mode, threshold in [("stored", 0), ("retry", _choices.BRIEF)]:
            result[mode] = replay(_choices, samples, goal, threshold, labels)
        for mode, first in [("tail", None), ("stored_tail", labels)]:
            result[mode] = replay(
                _choices, samples, goal, _choices.BRIEF, first, tail=True
            )
        print(
            json.dumps(
                dict(id=name, source=block, n=len(labels), goal=sorted(goal), **result)
            )
        )


if __name__ == "__main__":
    main()
