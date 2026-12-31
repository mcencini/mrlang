"""One ``A^H A x`` in less and less memory (S5A or S5B, and S5C).

    python paper/mrm/budgets.py run OUT --revision SHA --base RESULTS/ablation
    python paper/mrm/budgets.py panels OUT

The encodings, inputs, reference and ways of measuring are those of ``ablation.py``.
A budget is for what the product works in beside its result, so the result is taken off
everywhere here.  The budgets are shares of what the compiled product held there without
one, which is ``--base``, and at least 1 MiB.  One that is too small is not kept: rows
tell what was asked for and what was held.
"""

import argparse
import json
import math
import pathlib
import statistics
import subprocess
import sys
import tempfile
import types

import ablation as ab

SHARES = (1, 1 / 2, 1 / 4, 1 / 8, 1 / 16)
CASES = ("lines3d", "subspace", "radial", "field")
LABELS = {  # the storyboard's legend holds two dozen letters
    "lines3d": "Cartesian 3-D",
    "subspace": "Cartesian subspace",
    "radial": "Radial subspace",
    "field": "Radial, field map",
}


def result(configuration) -> int:
    """Bytes of the image that comes out, in complex64."""
    return 8 * configuration["rank"] * math.prod(configuration["shape"])


def beside(row, said) -> float:
    """MiB held beside the result."""
    return (row["applying_bytes"] - result(said["configuration"])) / 2**20


def run(args) -> None:
    args.dir.mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        base = json.loads((args.base / f"{case}.compiled.json").read_text())
        if base["revision"] != args.revision:
            raise SystemExit("the base is of another revision")
        free = base["applying_bytes"] - result(base["configuration"])
        said = {"case": case, "revision": args.revision, "rows": []}
        said |= {"configuration": base["configuration"], "beside the result": free}
        with tempfile.TemporaryDirectory() as work:
            ref = pathlib.Path(work) / "reference.pt"
            make = [sys.executable, ab.__file__, "reference", str(args.dir)]
            make += ["--case", case, "--reference", str(ref), "--device", args.device]
            subprocess.run([*make, "--threads", str(args.threads)], check=True)
            for share in (None, *SHARES):
                budget = None if share is None else max(int(free * share), 1 << 20)
                row = {"share": share, "budget_bytes": budget, "status": "ok"}
                child = types.SimpleNamespace(**vars(args))
                times = []
                for what in ("time",) * args.starts + ("memory",):
                    row |= ab._child(child, case, "compiled", what, ref, budget)
                    if row["status"] != "ok":
                        break
                    if what == "time":
                        times.append(statistics.median(row.pop("evaluation_ms")))
                row.pop("plan", None)
                if row["status"] == "ok":
                    row |= {"starts_ms": times, "median_ms": statistics.median(times)}
                    allowed = base["configuration"]["rtol"]
                    if not row["relative_l2"] <= allowed:
                        row |= {"status": "incorrect", "reason": "above the tolerance"}
                said["rows"].append(row)
                print(case, row, flush=True)
        (args.dir / f"{case}.json").write_text(json.dumps(said, indent=1) + "\n")


def panels(args) -> None:
    found = [args.dir / f"{c}.json" for c in CASES]
    rows = [json.loads(p.read_text()) for p in found if p.is_file()]
    where = rows[0]["configuration"]["processor"]

    def panel(label, value):
        series = []
        for s in rows:
            points = []
            for r in s["rows"]:
                if r["share"] is None:
                    continue
                if r["status"] == "ok":
                    points.append({"x": r["share"], "y": value(r, s), "status": "ok"})
                else:
                    points.append({"status": r["status"], "reason": r["reason"]})
            series.append({"label": LABELS[s["case"]], "points": points[::-1]})
        return {
            "kind": "xy",
            "provenance": {
                "dataset": f"{len(rows)} encodings",
                "revision": rows[0]["revision"],
                "configuration": f"compiled A^H A x; {where}; ablation.py's sizes",
                "source": "paper/mrm/budgets.py",
                "scope": "development",
            },
            "xLabel": "Budget / memory without one",
            "yLabel": label,
            "xScale": "log",
            "yScale": "log",
            "connect": True,
            "series": series,
        }

    def held(r, s):
        return beside(r, s)

    def slower(r, s):
        return r["median_ms"] / s["rows"][0]["median_ms"]

    # The renderer has a panel for a card's memory and one for a processor's.
    card = "S5A" if where.startswith(("NVIDIA", "AMD Radeon")) else "S5B"
    out = {
        card: panel("Held beside the result (MiB)", held),
        "S5C": panel("Time / time without a budget", slower),
    }
    text = json.dumps({"schemaVersion": 1, "panels": out}, indent=1, allow_nan=False)
    (args.dir / "panels.json").write_text(text + "\n")
    figure(rows, args.dir / "budgets")


def figure(rows, to) -> None:
    """Time against what was really held, a line per encoding."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
    plt.rcParams.update(
        {"font.family": "sans-serif", "font.size": 7, "pdf.fonttype": 42}
    )
    plt.rcParams.update(
        {"font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]}
    )
    fig, axes = plt.subplots(1, len(rows), figsize=(7.1, 2.1), layout="constrained")
    for ax, s, c in zip(axes, rows, colours, strict=False):
        good = [r for r in s["rows"] if r["status"] == "ok"]
        good.sort(key=lambda r: r["applying_bytes"])
        x = [beside(r, s) for r in good]
        ax.plot(x, [r["median_ms"] for r in good], "o-", ms=4, lw=1.2, color=c)
        for r, at in zip(good, x, strict=True):
            if r["share"] is None:
                ax.plot(at, r["median_ms"], "o", ms=8, mfc="none", color="#191919")
        ax.set_title(ab.CASES[s["case"]][0].replace(", ", ",\n"), fontsize=7.5)
        ax.set_xlim(0, 1.12 * max(x))
        ax.set_ylim(0, 1.12 * max(r["median_ms"] for r in good))
        ax.set_xlabel("Held beside result (MiB)")
        ax.grid(color="#e4e4e4", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Time of one $A^HA\\,x$ (ms)")
    for end in ("pdf", "svg", "png"):
        fig.savefig(f"{to}.{end}", dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("do", choices=["run", "panels"])
    ap.add_argument("dir", type=pathlib.Path)
    ap.add_argument("--revision", default="")
    ap.add_argument("--base", type=pathlib.Path)
    ap.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    ap.add_argument("--starts", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--lock", default="", help="file that a card's users lock")
    args = ap.parse_args()
    if args.do == "run" and not (args.revision and args.base):
        ap.error("--revision and --base are needed")
    {"run": run, "panels": panels}[args.do](args)


if __name__ == "__main__":
    main()
