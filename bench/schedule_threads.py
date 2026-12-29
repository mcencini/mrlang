"""What if one reused a measured choice after changing CPU thread count?

python -m bench.schedule_threads
Existing _choices.name already distinguishes threads. This is a counterfactual
on the fit archive only. Restrict both variants to exactly the same slab and
require complete observations at all three thread counts. Ignore peak memory.
"""

import gzip
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

THREADS = (1, 2, 4)
WAYS = ("plain", "lines")


def matched(rows):
    groups = defaultdict(dict)
    for row in rows:
        if row.get("split") != "fit" or row.get("variant") not in WAYS:
            continue
        if row["threads"] not in THREADS:
            continue
        values = row.copy()
        value = values.pop("ms")
        if not math.isfinite(value) or value <= 0 or isinstance(value, bool):
            raise ValueError("invalid timing")
        values.pop("working_MiB")
        slot = (values.pop("threads"), values.pop("variant"))
        for field in ("draw", "case", "shape", "coils", "slab", "device"):
            if field not in values:
                raise ValueError(f"missing {field}")
        key = json.dumps(values, sort_keys=True, allow_nan=False)
        if slot in groups[key]:
            raise ValueError("ambiguous timing")
        groups[key][slot] = value
    for key, group in groups.items():
        if len(group) == len(THREADS) * len(WAYS):
            yield json.loads(key), {
                n: group[n, "lines"] / group[n, "plain"] for n in THREADS
            }


def transfer(pairs, source=1, target=4):
    """Choose plain at source ties and use the faster target time as baseline."""
    loss = []
    flips = clear = clear_flips = 0
    for _, times in pairs:
        a, b = times[source], times[target]
        changed = (a < 1) != (b < 1)
        separated = min(max(a, 1 / a), max(b, 1 / b)) > 1.05
        flips += changed
        clear += separated
        clear_flips += changed and separated
        loss.append(max(b, 1 / b) - 1 if changed else 0)
    if not loss:
        raise ValueError("no matched observations")
    return {
        "matched": len(loss),
        "flips": flips,
        "clear": clear,
        "clear_flips": clear_flips,
        "mean_loss": statistics.mean(loss),
        "p95_loss": sorted(loss)[math.ceil(len(loss) * 0.95) - 1],
    }


def cross_model(pairs, threads):
    """Compare equal recorded configurations. Draws can have different data."""
    groups = defaultdict(lambda: defaultdict(list))
    for fields, times in pairs:
        key = fields.copy()
        model = key.pop("device")
        key.pop("draw")
        groups[json.dumps(key, sort_keys=True)][model].append(times[threads])
    repeated = [
        [statistics.median(samples) for samples in models.values()]
        for models in groups.values()
        if len(models) > 1
    ]
    return {
        "configurations": len(repeated),
        "opposite": sum(min(v) < 1 < max(v) for v in repeated),
        "opposite_over_5pct": sum(
            min(v) < 1 / 1.05 and max(v) > 1.05 for v in repeated
        ),
    }


if __name__ == "__main__":
    path = Path(__file__).with_name("timings-cpu.jsonl.gz")
    with gzip.open(path, "rt", encoding="utf-8") as file:
        data = list(matched(map(json.loads, file)))
    print("1 to 4", transfer(data))
    print("2 to 4", transfer(data, 2))
    for threads in THREADS:
        print("across models", threads, cross_model(data, threads))
    for label in sorted({record["case"] for record, _ in data}):
        print(label, transfer(pair for pair in data if pair[0]["case"] == label))
