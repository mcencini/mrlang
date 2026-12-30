"""Cross-check the e74adb02 *development* ledger independently of the runner."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

EVENTS = "32e49e8c217122fc3e5bc78d51dbd7f7c18091481736de4b240867d305c4b9a9"
REPORT = "a081c76ed2d8d1c271d98d68d1bde57a4c01580bcbe12cd05e94faa59354af8f"
RAW = "7e8ae4aebae4ed3db15bb015d82c86958bfaea6d39937fc8f87b4c2477c43f71"
SCORE = "6fe1eb1635d0839d5b0014930ba67dc70e51890a9ba271f0d71041bbe11f1d54"


def checked(path, expected, parse=json.loads):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"unexpected development artifact: {path}")
    return parse(data)


def window(event):
    a, b = event["start"], event["end"]
    return (
        a["between"][0] if isinstance(a, dict) else a,
        b["between"][1] if isinstance(b, dict) else b,
    )


def overlaps(span, periods):
    a, b = span
    return any(a < end and start < b for start, end in periods)


def best(row):
    public = row["public"]
    routes = public["routes"]
    peaks = {k: median(r["peak_bytes"]) for k, r in routes.items()}
    rule = public["aliases"].get(row["rules"], row["rules"])
    cap = max(peaks["H"], peaks.get(rule, 0)) + (2 << 20)
    times = {k: median(v["ms"]) for k, v in routes.items()}
    b, name = min((times[k], k) for k in routes if peaks[k] <= cap)
    return name, b, times["C"]


def details(row, periods, winner):
    p = row["phases"]
    routes = row["public"]["routes"]

    def counts(v):
        return sum(
            overlaps((a, a + ms / 1000), periods)
            for a, ms in zip(v["ms_at"], v["ms"], strict=True)
        )

    t = p["first call"]
    watched = row["began_at"] + row["process_s"]
    return dict(
        touched=sum(map(counts, routes.values())),
        total=sum(len(v["ms"]) for v in routes.values()),
        C_calls=counts(routes["C"]),
        B_calls=counts(routes[winner]),
        peaks=sum(
            overlaps(pair, periods) for v in routes.values() for pair in v["peak_at"]
        ),
        first=overlaps((t, t + row["first_s"]), periods),
        choice_window=overlaps((t, p["warm call"]), periods),
        watched_process=overlaps(
            (watched, watched + row["watched"]["process_s"]), periods
        ),
    )


def compare(report, other):
    published = Counter(
        tuple(line.split(" | ")[:4])
        for line in report.splitlines()
        if line and line[0].isdigit() and " | " in line
    )
    computed = Counter(
        (
            "{:.1f} {:.1f}".format(*d["window"]),
            f"{d['block']} {d['id']}",
            f"{d['touched']}/{d['total']}",
            str(d["first"]),
        )
        for d in other
    )
    if published != computed:
        raise ValueError("nonroutine overlap report disagrees")


def audit(folder):
    events = checked(folder / "events.json", EVENTS)["events"]
    score = checked(folder / "result.json", SCORE)["A40"]
    paths = [folder / f"r{i}.jsonl" for i in range(1, 4)]
    digest = hashlib.sha256()
    for path in paths:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
    if digest.hexdigest() != RAW:
        raise ValueError("expected the three e74adb02 development starts in order")
    scores = {r["id"]: r["starts"] for r in score["rows"]}
    looks = Counter()
    other = []
    measurements = defaultdict(list)
    end = 0
    for i, path in enumerate(paths):
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["block"] != i + 1:
                    raise ValueError("wrong development file boundary")
                name = row["id"]
                begin = row["began_at"]
                if begin < end:
                    raise ValueError("overlapping row processes")
                end = begin + row["process_s"] + row["watched"]["process_s"]
                winner, b, c = best(row)
                strict = scores[name][i]["strict"]
                if (winner, b, c / b) != (
                    strict["winner"],
                    strict["B_ms"],
                    strict["C_B"],
                ):
                    raise ValueError(f"public comparison differs for {name}")
                data = dict(
                    block=i + 1,
                    C=c,
                    B=b,
                    ratio=c / b,
                    winner=winner,
                    hit=strict["hit"],
                    first_s=row["first_s"],
                    plan=row["first"]["plan"],
                    selected=row["selected"],
                    trial_names=sorted(row["trial_ms"]),
                    cold_bytes=row["cold_peak_bytes"],
                )
                measurements[name].append(data)
                packing = []
                for event in events:
                    interval = window(event)
                    if not overlaps((begin, end), [interval]):
                        continue
                    d = details(row, [interval], winner)
                    if event["what"].startswith("regular look:"):
                        looks.update(
                            pairs=1,
                            calls=d["touched"],
                            first=d["first"],
                            choice_window=d["choice_window"],
                        )
                    else:
                        other.append(dict(window=interval, block=i + 1, id=name, **d))
                        if event["what"].startswith(("start 1:", "start 2:")):
                            packing.append(interval)
                if packing:
                    # Count each call once even when it straddles two transfers.
                    data["overlap"] = details(row, packing, winner)
    affected = {k: v for k, v in measurements.items() if any("overlap" in d for d in v)}
    compare(checked(folder / "overlaps.txt", REPORT, bytes.decode), other)
    for starts in affected.values():
        for d in starts:
            if "overlap" in d:
                for key in ("C", "B"):
                    baseline = sum(s[key] for s in starts if s is not d) / 2
                    d[key + "_delta_pct"] = 100 * (d[key] / baseline - 1)
    return dict(looks=looks, other=other, affected=affected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(audit(parser.parse_args().directory), indent=2))
