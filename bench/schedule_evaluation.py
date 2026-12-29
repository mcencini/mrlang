"""Evaluate the proposed #412 points 3 and 4 for one frozen plan suite.

python -m bench.schedule_evaluation manifest.json < decisions.jsonl

The manifest {"cases":["a","b"],"handwritten":["a"]} must be fixed in
advance. Use exact #413 case identities, including target, build, input,
precision and memory budget. Run each target and split separately.

Input is schedule_experiment.evaluate_native output, one automatic choice
per case, with independent forced evaluation_ms and wrong_results ({} if
all images checked and correct). Never supply the choice's own trial times.
For handwritten cases add a reference to that same row, e.g.

"reference":{"paired":true,"ms":[1.1,1.0,1.2],"image_ok":true,
             "peak_measured":true,"picked_peak_bytes":64,"peak_bytes":80}

Interleave the reference with every evaluation round on the same input.
image_ok records agreement at single precision. Measure both peaks with
the same scope. Do not mark estimated work or host placeholders measured.
One MAD of paired ratios is the scatter allowance proposed here, reported
alongside the raw gap. No fixed percentage allowance applies to point 4.
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

from bench.schedule_experiment import _mad
from bench.schedule_regret import _median
from bench.schedule_resources import integer
from bench.schedule_trace import decision


def _reference(samples, ref):
    """Report each condition separately. Unknown evidence cannot pass."""
    if not isinstance(ref, dict):
        raise ValueError("expected a handwritten reference object")
    result = {"image_ok": ref.get("image_ok") is True}
    for key in ("picked_peak_bytes", "peak_bytes"):
        value = ref.get(key)
        if value is not None and (not integer(value) or value < 0):
            raise ValueError(f"invalid {key}")
    picked, baseline = ref.get("picked_peak_bytes"), ref.get("peak_bytes")
    if ref.get("peak_measured") is True and None not in (picked, baseline):
        result["extra_peak_bytes"] = picked - baseline
        result["memory_ok"] = picked <= baseline
    times = ref.get("ms")
    if times is not None:
        _median(times)
        if ref.get("paired") is True and samples:
            if len(samples) != len(times):
                raise ValueError("unmatched handwritten rounds")
            if len(times) >= 3:
                ratios = [a / b for a, b in zip(samples, times, strict=True)]
                center, scatter = statistics.median(ratios), _mad(ratios)
                result.update(
                    rounds=len(times),
                    picked_vs_hand=center - 1,
                    scatter_mad=scatter,
                    time_ok=center <= 1 + scatter,
                )
    result["passes"] = all(result.get(k) for k in ("image_ok", "memory_ok", "time_ok"))
    return result


def _controls(row, result, samples):
    """Compare separately timed calls without entering them in the named set."""
    controls = dict(row.get("controls", {}))
    if "automatic" in row:
        if "unforced" in controls:
            raise ValueError("duplicate unforced control")
        controls["unforced"] = row["automatic"]
    output = {}
    for name, control in controls.items():
        if "reason" in control:
            output[name] = {"reason": control["reason"]}
            continue
        times = control["ms"]
        center = _median(times)
        if len(times) < 2 or any(len(v) != len(times) for v in samples.values()):
            raise ValueError("unmatched control rounds")
        entry = dict(median_ms=center, vs_best_named=None)
        if not result["problems"]:
            entry["vs_best_named"] = center / result["best_ms"] - 1
            ratios = [
                a / b for a, b in zip(times, samples[result["selected"]], strict=True)
            ]
            entry["paired_vs_selected"] = statistics.median(ratios) - 1
            entry["scatter_mad"] = _mad(ratios)
        output[name] = entry
    return output


def evaluate(row):
    """Recompute all timing gaps from samples, ignoring any saved summaries."""
    if row["level"] != "plan" or row["decision"] == "forced":
        raise ValueError("expected an automatic plan decision")
    trace = decision(row, row.get("evaluation_ms", {}))
    selected = trace["selected"]
    samples = trace["evaluation_ms"]
    wrong = row.get("wrong_results")
    missing = trace["missing"]
    problems = []
    if "no_reference" in row:
        problems.append("missing independent image check")
    if row.get("enumeration_complete", True) is not True:
        problems.append("incomplete enumeration")
    if selected is None:
        problems.append("no selection")
    if wrong is None:
        problems.append("missing numerical checks")
    elif wrong:
        problems.append("wrong results")
    if missing:
        problems.append("missing forced times")
    if len({len(v) for v in samples.values()}) != 1 or any(
        len(v) < 2 for v in samples.values()
    ):
        problems.append("incomplete rounds")
    result = dict(
        case=row["case"],
        selected=selected,
        policy=row["decision"],
        missing=missing,
        refusals=[
            {key: c[key] for key in ("name", "state", "reason")}
            for c in trace["candidates"]
            if c["state"] != "eligible"
        ],
        wrong_results=wrong,
        problems=problems,
        trials=len(row["trial_ms"]),
        picked_vs_best=None,
    )
    if not problems:
        best = min(trace["median_ms"].values())
        result.update(
            best=[n for n, t in trace["median_ms"].items() if t == best],
            best_ms=best,
            picked_ms=trace["median_ms"][selected],
            picked_vs_best=trace["time_gap"],
        )
    if "controls" in row or "automatic" in row:
        result["controls"] = _controls(row, result, samples)
    if "reference" in row:
        result["handwritten"] = _reference(
            (
                samples.get(selected)
                if wrong is not None and selected not in wrong
                else None
            ),
            row["reference"],
        )
    return result


def _key(case):
    return json.dumps(case, sort_keys=True, allow_nan=False)


def _identities(values):
    if not isinstance(values, list):
        raise ValueError("expected a list of case identities")
    identities = {_key(v): v for v in values}
    if len(identities) != len(values):
        raise ValueError("duplicate manifest case")
    return identities


def report(manifest, rows):
    """Give each declared case one vote, including missing and refused cases."""
    expected = _identities(manifest["cases"])
    hand = _identities(manifest["handwritten"])
    if not expected or not hand.keys() <= expected.keys():
        raise ValueError("need a nonempty suite containing all handwritten cases")
    seen = {}
    parents = set()
    for row in rows:
        key = _key(row["case"])
        if key not in expected or key in seen:
            raise ValueError("unexpected or repeated case")
        parents.add(_key(row["parent"]))
        if len(parents) > 1:
            raise ValueError("mixed plan parents")
        seen[key] = evaluate(row)
    gaps = sorted(
        r["picked_vs_best"] for r in seen.values() if r["picked_vs_best"] is not None
    )
    count = len(expected)
    # Inclusive bounds, allowing only floating-point roundoff.
    within = sum(
        g <= 0.05 or math.isclose(g, 0.05, abs_tol=1e-14, rel_tol=0) for g in gaps
    )
    worst = max(gaps) if len(gaps) == count else None
    failed = [
        v
        for k, v in hand.items()
        if not seen.get(k, {}).get("handwritten", {}).get("passes")
    ]
    return dict(
        expected=count,
        complete=len(gaps),
        missing_cases=[v for k, v in expected.items() if k not in seen],
        within_5pct=within,
        p95_loss=gaps[math.ceil(0.95 * count) - 1] if worst is not None else None,
        max_loss=worst,
        point3=worst is not None
        and within * 100 >= 95 * count
        and worst <= 0.2 + 1e-14,
        over_three_trials=[r["case"] for r in seen.values() if r["trials"] > 3],
        handwritten_count=len(hand),
        handwritten_failures=failed,
        point4=not failed if hand else None,
        cases=list(seen.values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    suite = json.loads(args.manifest.read_text(encoding="utf-8"))
    print(json.dumps(report(suite, map(json.loads, sys.stdin)), allow_nan=False))
