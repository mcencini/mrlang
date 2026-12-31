"""Panel 2C, the schedule that the compiler took against the fastest admissible one,
from the scorer's output of a final test of issue 412 (bench/schedule_data/final-*.scorer-*).

    python paper/mrm/selection.py SCORER.json[.xz] OUT.json --revision SHA

Every row of the test is drawn: a place is the median of its cold starts.  Hits and
misses are the scorer's, nothing is judged here, and the footer says whether the test
passed.
"""

import argparse
import json
import lzma
import pathlib
import statistics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scorer", type=pathlib.Path)
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    given = args.scorer.read_bytes()
    if args.scorer.suffix == ".xz":
        given = lzma.decompress(given)
    (card, said), *others = json.loads(given).items()
    if others or said["problems"]:
        raise ValueError("one card and no open problems are expected")
    series = {"Within 5%": [], "Slower": [], "Over the memory limit": []}
    for row in said["rows"]:
        starts = [s["strict"] for s in row["starts"]]
        ratio = statistics.median(s["C_B"] for s in starts)
        best = statistics.median(s["B_ms"] for s in starts)
        kind = "Within 5%" if row["strict"]["hit"] else "Slower"
        if not row["strict"]["hit"] and ratio <= 1.05:
            kind = "Over the memory limit"
        series[kind].append({"x": best, "y": ratio, "status": "ok"})
        if kind != "Within 5%":
            print(row["id"], kind, round(best, 3), round(ratio, 3))
    hits, count = said["strict"]["hits"], said["strict"]["denominator"]
    if (len(series["Within 5%"]), len(said["rows"])) != (hits, count):
        raise ValueError("the rows do not add up to the scorer's count")
    ratios = [p["y"] for points in series.values() for p in points]
    print(hits, "of", count, "median", statistics.median(ratios), max(ratios))
    verdict = "passed" if said["passed"] else "not passed"
    panel = {
        "kind": "xy",
        "connect": False,
        "provenance": {
            "dataset": f"Final test of #412, {verdict}: {hits} of {count}",
            "revision": args.revision,
            "configuration": f"{card}; three cold starts; equal memory limits",
            "source": args.scorer.name,
            "scope": "development",
        },
        "xLabel": "Fastest admissible schedule (ms)",
        "xScale": "log",
        "yLabel": "Chosen / fastest",
        "series": [{"label": k, "points": v} for k, v in series.items() if v],
    }
    text = json.dumps({"schemaVersion": 1, "panels": {"2C": panel}}, indent=1)
    args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
