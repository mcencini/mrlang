"""Time and memory of the Deli-CS case from raw data to T1 and T2 (6D, S8C).

    python paper/mrm/delics_performance.py WORK MAPS OUT --revision SHA \
        --machine "4 cores, Xeon" [--against AGAINST/cpu.json]

``WORK/recon.json`` is ``delics_recon.py``'s, ``MAPS/manifest.json`` that of
``delics_maps.py``; ``AGAINST`` holds the same problem by all libraries
(``delics_against.py``).  A step's memory is the peak of the whole process, data
included.  Left out of the total, and listed with the reason: the shift onto the
published volume, only there to compare, and one product run to time it.
"""

import argparse
import csv
import json
import pathlib

LEFT_OUT = {
    "shift of the field of view": "only to lie on the published volume",
    "one iteration": "one product by itself",
}
NAMES = {
    "trajectory": "Trajectory",
    "whitening and ROVir": "Whitening, ROVir",
    "compression": "Coil compression",
    "sensitivities": "Coil maps",
    "operator": "Encoding set-up",
    "adjoint": "Adjoint",
    "largest eigenvalue": "Step size",
    "fista": "FISTA",
    "matching": "Matching",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("work", type=pathlib.Path)
    ap.add_argument("maps", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--machine", required=True)
    ap.add_argument("--label", default="MRLang, 2 min")
    ap.add_argument("--against", type=pathlib.Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    recon = json.loads((args.work / "recon.json").read_text())
    volume = json.loads((args.maps / "manifest.json").read_text())["volumes"]
    steps = dict(recon["steps"]) | {"matching": volume[args.label]["matching"]}
    head = ["step", "s", "process_peak_mib", "in_total", "note", "card_peak_mib"]
    rows = []
    points, card, total, most = [], [], 0.0, 0
    for name, r in steps.items():
        counts = name not in LEFT_OUT
        note = LEFT_OUT.get(name, "")
        if name == "fista":
            note = f"{r['iterations']} iterations"
        rows.append([name, r["s"], r["process_peak_mib"], counts, note])
        rows[-1].append(r.get("card_peak_mib", ""))
        if counts:
            total, most = total + r["s"], max(most, r["process_peak_mib"])
            point = {"x": total / 60, "y": r["process_peak_mib"] / 1024}
            points.append(point | {"status": "ok"})
            if "card_peak_mib" in r:
                held = {"y": r["card_peak_mib"] / 1024}
                card.append(points[-1] | held)
    rows.append(["total", round(total, 1), most, "", "", ""])
    with open(args.out / "steps.csv", "w", newline="") as f:
        csv.writer(f).writerows([head, *rows])
    for r in rows:
        print(*r)
    series = [{"label": "MRLang", "points": points}]
    if card:
        series = [{"label": "Host", "points": points}, {"label": "GPU", "points": card}]
    provenance = {
        "dataset": "Deli-CS case000, not APULEIO",
        "revision": args.revision,
        "configuration": f"256^3, 10 coils, rank 5, LLR, {recon['iters']} iterations; "
        + args.machine,
        "source": "delics_recon.py, delics_maps.py; Zenodo 7703200, 7734431",
        "scope": "public-reference",
        "stand_in": True,
    }
    panels = {
        "6D": {
            "kind": "xy",
            "provenance": provenance,
            "xLabel": "Time since raw data (min)",
            "yLabel": "Peak of the step (GiB)",
            "connect": True,
            "series": series,
        }
    }
    said = None
    if args.against:
        said = json.loads(args.against.read_text())
        short = {k.split(", overflowing")[0]: r for k, r in said["rows"].items()}
        said["rows"] = {k: r for k, r in short.items() if "failed" not in r}
        good = said["rows"]
        memory = "card MiB" if "card MiB" in next(iter(good.values())) else "peak MiB"

        def bars(key):
            out = []
            for k in list(good)[:4]:
                family = "MRLang" if k.startswith("MRLang") else "reference"
                row = {"label": k, "family": family, "status": "ok"}
                less = 1024 if key.endswith("MiB") else 1
                out.append(row | {"value": good[k][key] / less})
            return out

        case = said["case"]
        holder = "Peak of the " + ("card" if "card" in memory else "process")
        how = f"{case['matrix']}^3, {case['coils']} coils, rank {case['rank']}, "
        how += f"LLR, {said['iters']} iterations; {said['machine']}"
        panels["S8C"] = {
            "kind": "bars",
            "provenance": provenance
            | {"configuration": how, "source": "delics_against.py; Zenodo 7703200"},
            "metrics": [
                {"label": "Reconstruction", "unit": "s", "values": bars("total s")},
                {"label": holder, "unit": "GiB", "values": bars(memory)},
            ],
        }
    text = json.dumps({"schemaVersion": 1, "panels": panels}, indent=1, allow_nan=False)
    (args.out / "panels.json").write_text(text + "\n")
    figure(rows, said, args.out / "performance")


def figure(rows, said, to) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7})
    plt.rcParams.update(
        {"font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]}
    )
    plt.rcParams.update({"pdf.fonttype": 42})
    parts = [([NAMES[r[0]] for r in rows if r[3] is True], "Deli-CS, raw data to maps")]
    memory = "peak MiB"
    values = [[[r[i] for r in rows if r[3] is True] for i in (1, 2)]]
    if said:
        good = {k: r for k, r in said["rows"].items() if "failed" not in r}
        memory = "card MiB" if "card MiB" in next(iter(good.values())) else "peak MiB"
        n = said["case"]["matrix"]
        parts.append((list(good), f"Same problem, {n}³"))
        values.append([[r[k] for r in good.values()] for k in ("total s", memory)])
    sizes = [len(p[0]) for p in parts]
    fig, axes = plt.subplots(
        len(parts),
        2,
        figsize=(7.1, 0.22 * sum(sizes) + 0.75 * len(parts)),
        height_ratios=sizes,
        layout="constrained",
        squeeze=False,
    )
    for line, (names, title), columns in zip(axes, parts, values, strict=True):
        card = names[-1] != "Matching" and memory == "card MiB"
        held = f"Peak of the {'card' if card else 'process'} (GiB)"
        for ax, label, v in zip(line, ("Time (s)", held), columns, strict=True):
            v = [a / 1024 for a in v] if "GiB" in label else v
            color = ["#257de0"] * len(v)
            if names[-1] != "Matching":
                mine = [k.startswith("MRLang") for k in names]
                color = ["#257de0" if m else "#f47230" for m in mine]
            ax.barh(range(len(v)), v, color=color, height=0.62)
            for i, a in enumerate(v):
                ax.annotate(f"{a:.3g}" if a < 1000 else f"{a:.0f}", (a, i), (3, 0),
                            textcoords="offset points", va="center")  # fmt: skip
            ax.set_yticks(range(len(v)), names if ax is line[0] else [""] * len(v))
            ax.set_ylim(len(v) - 0.5, -0.5)
            ax.set_xlim(0, max(v) * 1.15)
            ax.set_xlabel(label)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(axis="y", length=0)
        line[0].set_title(title, loc="left", fontweight="bold", fontsize=7.5)
    for end in ("pdf", "png"):
        fig.savefig(f"{to}.{end}", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
