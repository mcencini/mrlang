"""Random encodings against the same sums written out in double precision (figure S3).

    PYTHONPATH=src:src/tests python paper/mrm/validation.py run RESULTS/validation \
        --revision SHA --first 7300000 --count 1000 --gradients 300
    python paper/mrm/validation.py panels RESULTS/validation

The cases, the written-out reference and what is allowed are those of the test suite
(``src/tests/test_random_encodings.py``): Cartesian masks, grid positions, trajectories
and wave encoding in 2-D and 3-D with any of bases, items, sets of maps, coil kernels,
segments, phases, a small memory budget and a schedule asked for by name. The seeds are
this figure's own. Every seed that was drawn is in the file, also what is refused or
wrong.

Errors are relative L2.  Off the grid that of the solve and of gradients through it is
divided by how much the solve enlarges an error of its operator, as in the test.
"""

import argparse
import collections
import concurrent.futures
import json
import multiprocessing
import os
import pathlib
import re
import tempfile

KINDS = {"mask": "Cartesian mask", "positions": "Grid positions"}
KINDS |= {"wave": "Wave encoding", "traj": "Non-Cartesian"}


def one(seed: int, gradients: bool) -> dict:
    import test_random_encodings as cases
    import torch

    from mrlang import _wisdom

    # Nothing remembered: every case times its ways anew, and runs behind its trials.
    os.environ["MRLANG_WISDOM"] = f"{tempfile.gettempdir()}/validation{os.getpid()}"
    _wisdom.forget()
    torch.set_num_threads(1)
    at, a = cases.draw(seed)
    row = {"seed": seed, "what": "gradients" if gradients else "values"}
    row |= {"kind": at["kind"], "spatial": at["spatial"], "image": at["image"]}
    row |= {"fine": bool(at.get("fine")), "half": at["half"], "budget": at["budget"]}
    has = [k for k in ("phase", "slice_phase", "b", "weights", "mask") if k in a]
    has += [k for k in ("kernels", "sets") if at[k]]
    has += ["basis"] if any(B is not None for B in a["basis"]) else []
    row["has"] = ["segments" if k == "b" else k for k in has]
    try:
        if gradients:
            off, close, says = cases.gradients(seed)
            off = {"/".join(k): v for k, v in off.items()}
            row["refused"] = {"/".join(k): v[:200] for k, v in says.items()}
            other = [
                v for v in says.values() if not v.startswith("NotImplementedError")
            ]
        else:
            (off, close), other = cases.differences(seed), []
        row |= {"off": off, "allowed": close, "status": "ok"}
        if other:
            row |= {"status": "failed", "reason": other[0][:300]}
        elif not max(off.values(), default=0.0) < close:
            row |= {"status": "incorrect", "reason": "above what the test allows"}
    except NotImplementedError as e:
        row |= {"status": "unsupported", "reason": str(e)[:300]}
    except Exception as e:  # kept as a row: a fault is a result here
        row |= {"status": "failed", "reason": f"{type(e).__name__}: {e}"[:300]}
    return row


def run(args) -> None:
    args.dir.mkdir(parents=True, exist_ok=True)
    seeds = [(args.first + i, False) for i in range(args.count)]
    seeds += [(args.first + args.count + i, True) for i in range(args.gradients)]
    path = args.dir / "rows.jsonl"  # goes on behind the rows that are there
    had = {r["seed"] for r in read(args.dir)} if path.exists() else set()
    seeds = [s for s in seeds if s[0] not in had]
    context = multiprocessing.get_context("spawn")
    with (
        concurrent.futures.ProcessPoolExecutor(args.jobs, mp_context=context) as pool,
        open(path, "a") as out,
    ):
        for row in pool.map(one, *zip(*seeds, strict=True), chunksize=1):
            row["revision"] = args.revision
            out.write(json.dumps(row) + "\n")
            out.flush()
    rows = read(args.dir)
    print(collections.Counter((r["what"], r["status"]) for r in rows))
    for r in rows:
        if r["status"] in ("failed", "incorrect"):
            print(r["seed"], r["what"], r["status"], r["reason"])


def read(folder) -> list[dict]:
    return [json.loads(r) for r in (folder / "rows.jsonl").read_text().splitlines()]


def spread(rows, what, names) -> dict:
    """``{kind: sorted errors}``, the largest of a case where it has several."""
    out = {}
    for kind in KINDS:
        found = []
        for r in rows:
            if r["kind"] == kind and r["what"] == what and r.get("off"):
                v = [r["off"][n] for n in names or r["off"] if n in r["off"]]
                found += [max(v)] if v else []
        out[kind] = sorted(found)
    return out


def panels(args) -> None:
    """The renderer's S3A to S3C and one finished figure: the share of the cases whose
    error is below a value."""
    rows = read(args.dir)
    provenance = {
        "dataset": "Random encodings, own seeds",
        "revision": rows[0]["revision"],
        "configuration": f"{len(rows)} seeds from {min(r['seed'] for r in rows)}; cpu",
        "source": "paper/mrm/validation.py, rows.jsonl",
        "scope": "development",
    }

    def curve(v):
        at = sorted({round(i * (len(v) - 1) / 49) for i in range(50)}) if v else []
        return [
            {"x": max(v[i], 1e-9), "y": (i + 1) / len(v), "status": "ok"} for i in at
        ]

    def panel(series, label):
        out = {"kind": "xy", "provenance": provenance, "xLabel": label, "xScale": "log"}
        out |= {"yLabel": "Share of cases below", "connect": True, "series": series}
        return out

    normal, solve = spread(rows, "values", ["normal"]), spread(
        rows, "values", ["solve"]
    )
    slope = spread(rows, "gradients", None)
    head = ["Encoding", "Drawn", "Within the limit", "Refused", "Wrong or failed"]
    body = []
    for what, title in (("values", "values"), ("gradients", "gradients")):
        for kinds, name in (
            (("mask", "positions", "wave"), "On the grid"),
            (("traj",), "Off it"),
        ):
            of = [r for r in rows if r["what"] == what and r["kind"] in kinds]
            count = collections.Counter(r["status"] for r in of)
            bad = count["failed"] + count["incorrect"]
            line = [len(of), count["ok"], count["unsupported"], bad]
            body.append([f"{name}, {title}", *map(str, line)])
    series = [{"label": KINDS[k], "points": curve(v)} for k, v in normal.items() if v]
    both = [
        {
            "label": f"{name}, {place}",
            "points": curve(sorted(sum((of[k] for k in kinds), []))),
        }
        for name, of in (("Solve", solve), ("Gradients", slope))
        for place, kinds in (
            ("on the grid", ("mask", "positions", "wave")),
            ("off it", ("traj",)),
        )
    ]
    out = {
        "S3A": panel(series, "Relative L2 error of the normal operator"),
        "S3B": panel([s for s in both if s["points"]], "Relative L2 error"),
        "S3C": {
            "kind": "table",
            "provenance": provenance,
            "columns": head,
            "rows": body,
        },
    }
    text = json.dumps({"schemaVersion": 1, "panels": out}, indent=1)
    (args.dir / "panels.json").write_text(text + "\n")
    figure(rows, args.dir / "validation")


def figure(rows, to) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = dict(
        zip(KINDS, ("#2a78d6", "#eb6834", "#1baf7a", "#eda100"), strict=True)
    )
    plt.rcParams.update(
        {"font.family": "sans-serif", "font.size": 7, "pdf.fonttype": 42}
    )
    plt.rcParams.update(
        {"font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]}
    )
    what = [("Forward", "values", ["forward"]), ("Adjoint", "values", ["adjoint"])]
    what += [("Normal", "values", ["normal"]), ("Solve", "values", ["solve"])]
    what += [("Gradients", "gradients", None)]
    fig, axes = plt.subplots(
        1, 5, figsize=(7.1, 2.1), sharey=True, layout="constrained"
    )
    for ax, (title, of, names) in zip(axes, what, strict=True):
        for kind, v in spread(rows, of, names).items():
            y = [(i + 1) / len(v) for i in range(len(v))]
            ax.step(
                [max(a, 1e-9) for a in v], y, where="post", lw=1.4, color=colours[kind]
            )
        ax.set_xscale("log")
        ax.set_xlim(1e-8, 1e-1)
        ax.set_xticks([1e-8, 1e-6, 1e-4, 1e-2])
        ax.minorticks_off()
        ax.set_ylim(0, 1.02)
        ax.set_title(
            f"{title}\n{sum(r['what'] == of for r in rows)} cases", fontsize=7.5
        )
        ax.grid(color="#e4e4e4", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Share of cases below")
    fig.supxlabel(
        "Relative L2 error against the sums written out in double precision", fontsize=7
    )
    names = [plt.Line2D([], [], color=c, lw=1.4) for c in colours.values()]
    fig.legend(
        names, KINDS.values(), loc="outside upper center", ncols=4, frameon=False
    )
    for end in ("pdf", "svg", "png"):
        fig.savefig(f"{to}.{end}", dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("do", choices=["run", "panels"])
    ap.add_argument("dir", type=pathlib.Path)
    ap.add_argument("--revision", default="")
    ap.add_argument("--first", type=int, default=7300000)
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--gradients", type=int, default=300)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    if args.do == "run" and not re.fullmatch(r"[0-9a-f]{7,40}", args.revision):
        ap.error("--revision: the exact commit")
    run(args) if args.do == "run" else panels(args)


if __name__ == "__main__":
    main()
