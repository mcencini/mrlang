"""Rows of runner.py by #618's own scorer, public mode, each for itself:
score_rows.py MANIFEST.json RAW.jsonl[.xz] ...   (run where bench/schedule_v2_score.py lies)

Nothing is decided here: a row is what ``schedule_v2_score.start`` says of it."""

import collections
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), "bench"]
import schedule_v2_score as score  # noqa: E402
from table import read  # noqa: E402

cases = {c["id"]: c for c in json.loads(Path(sys.argv[1]).read_text())["cases"]}
count, shown = collections.Counter(), []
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
    if len(set(hits)) > 1 or not hits[0]:
        s = found["strict"]
        shown.append(
            f"{'hit ' if hits[0] else 'MISS'} {name}: C/B {s['C_B']:.3f}, best {s['winner']}, "
            f"fits {s['fits']}; without the 2 MiB {hits[1]}, with 1 % {hits[2]}"
        )
# That the libraries a process had open are the files whose hashes the run took down.
for name in sys.argv[2:]:
    about = Path(name.removesuffix(".xz") + ".run.json")
    stamps = json.loads(about.read_text()) if about.exists() else {}
    stamps = stamps.get("libraries_stamp") or stamps.get("about", {}).get("libraries_stamp")
    for row in read([name]) if stamps else ():
        for lib, at in (row.get("libraries_loaded") or {}).items():
            if stamps.get(lib) != at:
                shown.append(f"OTHER LIBRARY {row['id']}: {lib} is not the file that was hashed")
print("\n".join(sorted(shown)))
for (cell, what), n in sorted(count.items()):
    print(f"{cell}: {n} {what}")
