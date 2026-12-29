"""Replay a fixed trial budget on paired development traces.

python -m bench.schedule_trials --width 2 --trials 3 < runs.jsonl
One record per product. The first rounds choose, the remaining rounds
evaluate. These simulated trials do not reproduce the runtime's policy.
"""

import argparse
import json
import re
import statistics
import sys

from bench.schedule_resources import integer
from bench.schedule_search import retention
from bench.schedule_trace import decision


def replay(row, width, trials):
    """Distinguish pruning loss from noisy selection within retained plans."""
    if not integer(trials) or trials < 1:
        raise ValueError("need a positive number of trial rounds")
    observed = decision(row, row["evaluation_ms"])
    if observed["missing"] or observed["selected_wrong"] or row["level"] != "plan":
        raise ValueError("need complete plan measurements and a valid default")
    samples = observed["evaluation_ms"]
    rounds = {len(values) for values in samples.values()}
    if len(rounds) != 1 or min(rounds) < trials + 2:
        raise ValueError("need aligned trials and at least two evaluation rounds")
    candidates = [
        c
        for c in row["candidates"]
        if c["state"] == "eligible" and c["name"] in samples
    ]
    evaluation = {k: v[trials:] for k, v in samples.items()}
    result = {}
    for policy in ("rank", "greedy", "exact"):
        keep = retention(
            candidates,
            fallback=row["selected"],
            width=width,
            policy=policy,
            score=lambda c: c.get("moved_bytes"),
            # Pass kinds and axes from compose::name_of. Repetitions and
            # weight counts do not represent additional kinds of pass.
            structure=lambda c: re.findall(r"[a-z]+[0-9]*", c["name"]),
            pressure={"work_bytes": [0]},
        )
        names = keep["retained"]
        times = {k: statistics.median(samples[k][:trials]) for k in names}
        picked = min(names, key=times.get)
        simulated = dict(
            row,
            candidates=candidates,
            shortlist=names,
            trial_ms=times,
            decision="trial",
            selected=picked,
            retained=False,
            wrong_results={},
            skip_reason=None,
        )
        audit = decision(simulated, evaluation)
        result[policy] = {
            **keep,
            "selected": picked,
            "pruning": audit["ranking_loss"],
            "selection": audit["selection_loss"],
            "total": audit["time_gap"],
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=2)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    for line in sys.stdin:
        row = json.loads(line)
        print(
            json.dumps(
                dict(case=row["case"], results=replay(row, args.width, args.trials))
            )
        )
