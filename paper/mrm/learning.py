"""Networks and the encoding together, by MRLang and by PyTorch alone (figure 5).

    export PYTHONPATH=src:src/tests:bench
    python paper/mrm/learning.py inr OUT --revision SHA --n 64
    python paper/mrm/learning.py unrolled OUT --revision SHA --n 32
    python paper/mrm/learning.py panels OUT

Both comparisons are the repository's own: an image as a small network of the place
(``bench/inr.py``, its PyTorch twin ``src/tests/inr_torch.py``) and one training step
of an unrolled network (``src/tests/bench_unrolled.py``).  Same data, loss, start,
optimizer and steps; every time and peak comes from a process of its own.  The scans are
simulated, and the unrolled network has random weights: its times and gradients count,
its image does not.
"""

import argparse
import json
import pathlib
import re
import statistics
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
UNROLLED = {
    "plain": "PyTorch",
    "careful": "PyTorch, checkpoints",
    "mrlang": "MRLang",
}


def asked(*command) -> str:
    done = subprocess.run(
        [sys.executable, *map(str, command)], capture_output=True, text=True
    )
    if done.returncode:
        last = (done.stderr.strip().splitlines() or ["no message"])[-1]
        raise RuntimeError(last[:300])
    return done.stdout


def inr(args) -> None:
    n, out = args.n, {"n": args.n, "coils": args.coils, "steps": {}}
    for name, more in (("PyTorch", ["--torch"]), ("MRLang", [])):
        rows = []
        for _ in range(args.starts):
            how = ["step", n, "--coils", args.coils, *more]
            said = asked(ROOT / "bench/inr.py", *how)
            rows.append(json.loads(said.splitlines()[-1]))
        out["steps"][name] = rows
        print(name, rows, flush=True)
    out["descent"] = descent(args)
    out |= {"revision": args.revision, "step": args.step}
    (args.dir / "inr.json").write_text(json.dumps(out, indent=1) + "\n")


def descent(args) -> dict:
    """The error of the image after equal numbers of steps from the same start."""
    import inr as bench
    import torch

    import mrlang as mr

    n = args.n
    _, (A, y), x = bench.scan(n, args.coils, n * n // 4, 0.01, 1.0, "cpu")
    scale = float(A.H(y).abs().max()) / mr.max_eig(A.N, A.H(y))
    G = mr.INR(x.shape, scale=scale)
    misfit, start = mr.Misfit(A @ G, y), G.start()
    go = bench.in_pytorch(A, G, y, start, args.step)

    def off(z):
        return float((z - x).norm() / x.norm())

    out, done = {"steps": [], "MRLang": [], "PyTorch": [], "between": []}, 0
    for k in args.at:
        while done < k:
            go()
            done += 1
        theirs = go.image()
        ours = G(mr.adam(misfit, start.clone(), step=args.step, iters=k))
        theirs = theirs.view_as(ours)
        out["steps"].append(k)
        out["MRLang"].append(off(ours))
        out["PyTorch"].append(off(theirs))
        out["between"].append(float((ours - theirs).norm() / theirs.norm()))
        print({k: v[-1] for k, v in out.items()}, flush=True)
    mid = n // 2
    said = {"truth": x, "MRLang": ours, "PyTorch": theirs}
    slices = {k: v.detach()[mid].cpu().numpy() for k, v in said.items()}
    np.savez_compressed(args.dir / "inr.npz", **slices)
    out["threads"] = torch.get_num_threads()
    return out


def unrolled(args) -> None:
    bench = ROOT / "src/tests/bench_unrolled.py"
    size = {"n": args.n, "coils": args.coils, "iters": 4, "cg": 10, "patch": 16}
    size = [f"{k}={v}" for k, v in size.items()]
    grads, rows = args.dir / "grads.pt", {}
    for how in UNROLLED:
        keep = f"save={grads}" if how == "plain" else f"like={grads}"
        said = asked(bench, "cpu", f"how={how}", keep, "repeats=3", *size)
        got = re.search(
            r"\| ([\d.]+) \+ ([\d.]+) s \| kept (\d+) \| peak (\d+) MiB \| loss (\S+)",
            said,
        )
        row = dict(
            zip(
                ("forward_s", "backward_s", "kept_mib", "peak_mib", "loss"),
                map(float, got.groups()),
                strict=True,
            )
        )
        if off := re.search(r"gradients differ by (\S+)", said):
            row["gradient_off"] = float(off[1])
        rows[how] = row
        print(how, row, flush=True)
    grads.unlink()
    said = {"settings": size, "rows": rows, "revision": args.revision}
    (args.dir / "unrolled.json").write_text(json.dumps(said, indent=1) + "\n")


def bar(label, value) -> dict:
    family = "MRLang" if label.startswith("MRLang") else "reference"
    return {"label": label, "family": family, "status": "ok", "value": value}


def panels(args) -> None:
    said = json.loads((args.dir / "inr.json").read_text())
    two = json.loads((args.dir / "unrolled.json").read_text())
    slices, n = np.load(args.dir / "inr.npz"), said["n"]
    provenance = {
        "dataset": f"Simulated head, {n}^3, {said['coils']} coils",
        "revision": said["revision"],
        "configuration": f"INR, Adam {said['step']}, cpu",
        "source": "paper/mrm/learning.py on bench/inr.py",
        "scope": "simulation",
    }
    of = {
        k: {
            "s": statistics.median(r["s_a_step"] for r in v),
            "mib": statistics.median(r["peak_mib"] for r in v),
        }
        for k, v in said["steps"].items()
    }
    whole = {
        UNROLLED[how]: (r["forward_s"] + r["backward_s"], r["peak_mib"])
        for how, r in two["rows"].items()
    }
    out = {
        "5C": {
            "kind": "images",
            "provenance": provenance,
            "tiles": tiles(args.dir, slices),
        },
        "5D": {
            "kind": "bars",
            "provenance": provenance
            | {
                "dataset": "Unrolled network, one training step",
                "configuration": ", ".join(two["settings"]) + ", cpu",
                "source": "paper/mrm/learning.py on src/tests/bench_unrolled.py",
            },
            "metrics": [
                {
                    "label": label,
                    "unit": unit,
                    "values": [bar(k, v[i]) for k, v in whole.items()],
                }
                for i, (label, unit) in enumerate(
                    (("Forward and backward", "s"), ("Peak memory", "MiB"))
                )
            ],
        },
    }
    text = json.dumps({"schemaVersion": 1, "panels": out}, indent=1, allow_nan=False)
    (args.dir / "panels.json").write_text(text + "\n")
    figure(said, two, of, slices, args.dir / "learning")


def style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fonts = ["Arial", "Liberation Sans", "DejaVu Sans"]
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": fonts})
    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42})
    return plt


def tiles(folder, slices) -> list[dict]:
    plt, out = style(), []
    top = float(np.percentile(abs(slices["truth"]), 99.8))
    for i, (key, label) in enumerate(
        {"truth": "Truth", "PyTorch": "INR, PyTorch", "MRLang": "INR, MRLang"}.items()
    ):
        fig, ax = plt.subplots(figsize=(3, 3), dpi=220)
        seen = ax.imshow(abs(slices[key]), cmap="gray", vmin=0, vmax=top)
        ax.set_axis_off()
        fig.colorbar(seen, ax=ax, fraction=0.045, pad=0.02, label="a.u.")
        fig.savefig(folder / f"tile{i}.png", facecolor="white", bbox_inches="tight")
        plt.close(fig)
        tile = dict(path=f"tile{i}.png", label=label, group="image", unit="a.u.")
        out.append(tile | dict(vmin=0, vmax=top, cmap="gray", status="ok"))
    return out


def figure(said, two, of, slices, to) -> None:
    plt = style()
    colours = {"PyTorch": "#f47230", "MRLang": "#257de0"}
    top = float(np.percentile(abs(slices["truth"]), 99.8))
    fig = plt.figure(figsize=(7.1, 4.4), layout="constrained")
    up, low = fig.subfigures(2, 1, height_ratios=[1.25, 1])
    axes = up.subplots(1, 4, width_ratios=[1, 1, 1, 1.25])
    names = {"truth": "Truth", "PyTorch": "INR, PyTorch", "MRLang": "INR, MRLang"}
    for ax, (key, label) in zip(axes, names.items(), strict=False):
        ax.imshow(abs(slices[key]), cmap="gray", vmin=0, vmax=top)
        ax.set_title(label, fontsize=7.5)
        ax.set_axis_off()
    curve, ax = said["descent"], axes[3]
    for k, dash in (("PyTorch", "-"), ("MRLang", "--")):
        ax.plot(curve["steps"], [100 * v for v in curve[k]], dash, color=colours[k],
                marker="o", ms=3, lw=1.3, label=k)  # fmt: skip
    ax.set_xlabel("Steps of Adam")
    ax.set_ylabel("Error of the image (%)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    whole = {
        UNROLLED[k]: (r["forward_s"] + r["backward_s"], r["peak_mib"])
        for k, r in two["rows"].items()
    }
    small = {k: (v["s"], v["mib"]) for k, v in of.items()}
    plots = low.subplots(1, 4)
    for pair, title, rows in (
        (plots[:2], "INR, one step", small),
        (plots[2:], "Unrolled network, one step", whole),
    ):
        for j, (ax, unit) in enumerate(
            zip(pair, ("Time (s)", "Peak (MiB)"), strict=True)
        ):
            v = [r[j] for r in rows.values()]
            c = [colours[k.split(",")[0]] for k in rows]
            ax.barh(range(len(v)), v, color=c, height=0.6)
            for i, a in enumerate(v):
                text = f"{a:.2g}" if a < 10 else f"{a:.0f}"
                ax.annotate(text, (a, i), (3, 0), textcoords="offset points",
                            va="center")  # fmt: skip
            names = [k.replace(", ", ",\n") for k in rows]
            ax.set_yticks(range(len(v)), names if j == 0 else [""] * len(v))
            ax.set_ylim(len(v) - 0.5, -0.5)
            ax.set_xlim(0, max(v) * 1.3)
            ax.set_xlabel(unit)
            ax.tick_params(axis="y", length=0)
            if j == 0:
                ax.set_title(title, fontsize=7.5, loc="left")
    for ax in (axes[3], *plots):
        ax.spines[["top", "right"]].set_visible(False)
    for end in ("pdf", "png", "svg"):
        fig.savefig(f"{to}.{end}", dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("do", choices=["inr", "unrolled", "panels"])
    ap.add_argument("dir", type=pathlib.Path)
    ap.add_argument("--revision", default="")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--coils", type=int, default=6)
    ap.add_argument("--starts", type=int, default=3)
    ap.add_argument("--step", type=float, default=1e-2)
    ap.add_argument("--at", type=int, nargs="+", default=[10, 25, 50, 100, 200])
    args = ap.parse_args()
    if args.do != "panels" and not args.revision:
        ap.error("--revision: the exact version")
    args.dir.mkdir(parents=True, exist_ok=True)
    {"inr": inr, "unrolled": unrolled, "panels": panels}[args.do](args)


if __name__ == "__main__":
    main()
