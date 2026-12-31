"""Replay the eight-coil A40 column table with the native plan score."""

import argparse
import json
import math
import re
import subprocess
from pathlib import Path

HEADER = Path(__file__).parents[1] / "runtime/cuda/lines/planes.h"


def table():
    """Only numeric cells are observed. Asterisks mark single-block layouts."""
    text = HEADER.read_text()
    start = "A40, 8 coils, ms with 16, 8, 6 and 4 columns, and by passes:"
    section = text.split(start, 1)[1].split("/// 12, 7 and 5", 1)[0]
    rows = {}
    for items, n, values in re.findall(r"/// +(\d+) x (\d+)\^2 +(.+)", section):
        cells = values.split("(*")[0].replace("*", "").split()
        key = (int(items), int(n))
        if key in rows:
            raise ValueError("duplicate table row")
        rows[key] = {
            k: float(v)
            for k, v in zip(("16", "8", "6", "4", "passes"), cells, strict=True)
            if v != "-"
        }
    if len(rows) != 7:
        raise ValueError("expected seven development rows")
    return rows


def compare(observed, predicted, rule):
    if not observed or not observed.keys() <= predicted.keys() or rule not in predicted:
        raise ValueError("incomplete native score")
    if any(
        not math.isfinite(t) or t <= 0
        for t in (*observed.values(), *predicted.values())
    ):
        raise ValueError("invalid time")
    # Do not let missing measurements change the order of the shortlist.
    order = sorted(predicted, key=predicted.get)
    pick = order[0]
    best = min(observed, key=observed.get)
    if pick not in observed or rule not in observed:
        raise ValueError("unmeasured selection")
    return dict(
        observed_ms=observed,
        predicted_ms=predicted,
        rule=rule,
        selected=pick,
        best_observed=best,
        rank=order.index(best) + 1,
        loss=observed[pick] / observed[best] - 1,
        rule_loss=observed[rule] / observed[best] - 1,
        shortlist=list(dict.fromkeys([pick, rule])),
    )


def replay(binary):
    rows = table()
    data = "".join(f"{items} {n}\n" for items, n in rows)
    out = subprocess.check_output([str(binary.resolve())], input=data, text=True)
    results = []
    for ((items, n), observed), line in zip(
        rows.items(), out.splitlines(), strict=True
    ):
        a, b, rule, passes, *cells = line.split()
        if (int(a), int(b)) != (items, n):
            raise ValueError("wrong shape")
        scores = {"passes": float(passes)}
        calls = {}
        for name, value, count in zip(
            cells[::3], cells[1::3], cells[2::3], strict=True
        ):
            if name in scores:
                raise ValueError("duplicate candidate")
            scores[name] = float(value)
            calls[name] = int(count)
        results.append(
            dict(items=items, n=n, calls=calls, **compare(observed, scores, rule))
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    print(json.dumps(replay(parser.parse_args().binary), indent=2, allow_nan=False))
