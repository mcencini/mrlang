"""Rows of runner.py by #618's own scorer, public mode, each for itself:
score_rows.py MANIFEST.json RAW.jsonl[.xz] ...   (run where bench/schedule_v2_score.py lies)

Nothing is decided here: a row is what ``schedule_v2_score.start`` says of it.  Which
library files the rows ran with is looked at too (``provenance.py``): with a fault there
the numbers stand for nothing, and the exit code is 1.  ``--old`` leaves that out, for
archives of runners that did not record it."""

import collections
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), "bench"]
import schedule_v2_score as score  # noqa: E402
from provenance import faults, sidecar  # noqa: E402
from table import read  # noqa: E402

old = "--old" in sys.argv
sys.argv = [a for a in sys.argv if a != "--old"]
cases = {c["id"]: c for c in json.loads(Path(sys.argv[1]).read_text())["cases"]}
count, shown, most = collections.Counter(), [], []
for row in read(sys.argv[2:]):
    case, name = cases[row["id"]], f"{row['block']} {row['id']} {row['name']}, {row['way']}"
    cell = case["cell"] if case["suite"] == "core" else "composition"
    try:
        found = score.start(row, case)
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        why = row.get("reason") or row.get("public_absent_reason") or ""
        shown.append(f"UNRESOLVED {name}: {type(e).__name__} {e} {why}")
        count[cell, "unresolved"] += 1
        continue
    if "miss" in found:
        shown.append(f"MISS {name}: {found['miss']} {found['reason']}")
        count[cell, "miss"] += 1
        continue
    hits = [found[k]["hit"] for k in ("strict", "zero_allowance", "sensitivity")]
    count[cell, "hit" if hits[0] else "miss"] += 1
    most.append((found["strict"]["C_B"], name))
    if len(set(hits)) > 1 or not hits[0]:
        s = found["strict"]
        shown.append(
            f"{'hit ' if hits[0] else 'MISS'} {name}: C/B {s['C_B']:.3f}, best {s['winner']}, "
            f"fits {s['fits']}; without the 2 MiB {hits[1]}, with 1 % {hits[2]}"
        )
print("\n".join(sorted(shown)))
for (cell, what), n in sorted(count.items()):
    print(f"{cell}: {n} {what}")
print("largest C/B:", ", ".join(f"{v:.3f} {n}" for v, n in sorted(most, reverse=True)[:5]))
if old:
    print("provenance not looked at: historical rows, no evidence for a freeze")
else:
    wrong = [f"{Path(n).name}: {v}" for n in sys.argv[2:] for v in faults(sidecar(n), read([n]))]
    print(*(f"PROVENANCE {v}" for v in wrong), sep="\n") if wrong else None
    print(f"NO VERDICT: {len(wrong)} faults of provenance" if wrong else "provenance: no fault")
    sys.exit(bool(wrong))
