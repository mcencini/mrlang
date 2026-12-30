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
# That the libraries both processes of a row had open are the files whose hashes the run
# took down, before and behind it, and that the rows off the grid had gridding's.
OFF_GRID = range(50, 56)  # the core's cases
for name in sys.argv[2:]:
    about = Path(name.removesuffix(".xz") + ".run.json")
    told = json.loads(about.read_text()) if about.exists() else {}
    told = told.get("about", told) if "libraries_stamp" not in told else told
    stamps, places = told.get("libraries_stamp"), told.get("libraries_place")
    if places and told.get("libraries_sha256_after") != told["libraries_sha256"]:
        shown.append(f"OTHER LIBRARY {about.name}: hashes behind the run missing or others")
    for row in read([name]) if stamps else ():
        both = dict(first=row, watched=row.get("watched") or {})
        for which, r in both.items() if places else (("first", row),):
            loaded, mapped = r.get("libraries_loaded") or {}, r.get("libraries_mapped") or {}
            wrong = [n for n, at in loaded.items() if stamps.get(n) != at]
            for n, at in mapped.items():
                same = {k: at.get(k) for k in places[n]} == places[n] if n in places else False
                if not same or not at["is_the_file"]:
                    wrong.append(n)
            if places and not mapped:
                wrong.append("nothing recorded")
            core = row["id"][0] == "c" and int(row["id"][-2:]) in OFF_GRID
            if core and row["device"] == "A40" and "nufft_cuda.so" not in loaded:
                wrong.append("nufft_cuda.so missing")
            for n in sorted(set(wrong)):
                shown.append(f"OTHER LIBRARY {row['id']}, {which} process: {n}")
print("\n".join(sorted(shown)))
for (cell, what), n in sorted(count.items()):
    print(f"{cell}: {n} {what}")
print("largest C/B:", ", ".join(f"{v:.3f} {n}" for v, n in sorted(most, reverse=True)[:5]))
