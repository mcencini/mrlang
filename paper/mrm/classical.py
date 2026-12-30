"""The same 3-D radial subspace reconstruction by BART, bartorch and mrlang (figure 3).

    BART=/path/to/bart python paper/mrm/classical.py run OUT --revision SHA --n 64
    python paper/mrm/classical.py panels OUT

Everything is measured by ``src/tests/bench_against_bart.py``: conjugate gradients with
an l2 penalty on simulated samples that none of the three made, the same number of
iterations, one process per solve, the best of the repeats.  This program runs its rows
one by one, keeps the middle slice of each image, and draws.  Errors are against the
same iterate in double precision with FINUFFT at 1e-9.  Memory: the process's peak.
"""

import argparse
import json
import pathlib
import shutil
import subprocess
import sys

import numpy as np

BENCH = pathlib.Path(__file__).resolve().parents[2] / "src/tests/bench_against_bart.py"
#: name there: name here
ROWS = {
    "BART, defaults": "BART",
    "BART, low memory (-U)": "BART, -U",
    "bartorch, defaults": "bartorch",
    "mrlang, defaults": "MRLang",
    "mrlang, A^H y at 1e-5": "MRLang, finer",
    "mrlang, low memory, A^H y at 1e-5": "MRLang, lean",
}

FOUR = ("BART, defaults", "BART, low memory (-U)", "mrlang, defaults")
FOUR += ("mrlang, A^H y at 1e-5",)


def middle(x: np.ndarray) -> np.ndarray:
    """The first coefficient's axial slice."""
    return x[0, x.shape[1] // 2]


def read_cfl(path: pathlib.Path) -> np.ndarray:
    dims = path.with_suffix(".hdr").read_text().splitlines()[1].split()
    a = np.fromfile(path.with_suffix(".cfl"), dtype=np.complex64)
    return a.reshape([int(d) for d in dims][::-1]).squeeze()


def run(args) -> None:
    how = ["--threads", str(args.threads), "--iters", str(args.iters)]
    size = ["--n", str(args.n), "--coils", str(args.coils)]
    work = args.dir / "work"
    base = [sys.executable, str(BENCH)]
    subprocess.run([*base, "data", str(work), *how, *size], check=True)
    subprocess.run([*base, "exact", str(work), *how], check=True, capture_output=True)
    slices = {"exact": middle(np.load(work / f"exact{args.iters}.npy"))}
    failed = {}
    for name in args.only or ROWS:
        more = ["--only", name, "--repeats", str(args.repeats)]
        done = subprocess.run(
            [*base, "run", str(work), *how, *more], capture_output=True, text=True
        )
        if done.returncode:
            last = (done.stderr.strip().splitlines() or ["no message"])[-1]
            failed[name] = last[:300]
            print(name, "failed", last, flush=True)
            continue
        bart = name.startswith("BART")
        image = read_cfl(work / "out") if bart else np.load(work / "out.npy")
        slices[name] = middle(image)
        print(name, done.stdout.splitlines()[-1], flush=True)
    old = args.dir / "classical.json"
    before = json.loads(old.read_text())["rows"] if args.only else {}
    if args.only:  # the other rows stay as they were measured, on the same data
        kept = np.load(args.dir / "slices.npz")
        if not np.allclose(kept["exact"], slices["exact"], rtol=1e-6):
            raise ValueError("another case than the rows that are there")
        slices = dict(kept) | slices
    np.savez_compressed(args.dir / "slices.npz", **slices)
    said = {"case": json.loads((work / "case.json").read_text())}
    said["rows"] = before | json.loads(
        (work / f"results{args.threads}.json").read_text()
    )
    said |= {"failed": failed, "revision": args.revision, "bart": args.bart}
    (args.dir / "classical.json").write_text(json.dumps(said, indent=1) + "\n")
    shutil.rmtree(work)  # simulated: the bench makes it again from its seed


def panels(args) -> None:
    said = json.loads((args.dir / "classical.json").read_text())
    slices, case = np.load(args.dir / "slices.npz"), said["case"]
    n = case["n"]
    provenance = {
        "dataset": f"Simulated radial, {n}^3, {case['coils']} coils",
        "revision": said["revision"],
        "configuration": f"rank {case['rank']}, {case['iters']} steps, cpu",
        "source": "classical.py on bench_against_bart.py; BART " + said["bart"],
        "scope": "simulation",
    }
    good = [k for k in ROWS if k in said["rows"]]
    four = [k for k in good if k in FOUR]  # the renderer's bars

    def bars(key):
        out = []
        for k in four:
            family = "MRLang" if k.startswith("mrlang") else "reference"
            row = {"label": ROWS[k], "family": family, "status": "ok"}
            out.append(row | {"value": said["rows"][k][key]})
        return out

    metrics = [
        {"label": "Whole solve", "unit": "s", "values": bars("total s")},
        {"label": "Peak of the process", "unit": "MiB", "values": bars("peak MiB")},
    ]
    points = [
        {
            "label": ROWS[k],
            "points": [
                {
                    "x": said["rows"][k]["total s"],
                    "y": said["rows"][k]["peak MiB"],
                    "status": "ok",
                }
            ],
        }
        for k in good
    ]
    out = {
        "3A": {
            "kind": "images",
            "provenance": provenance,
            "tiles": tiles(args.dir, slices, good),
        },
        "3B": {"kind": "bars", "provenance": provenance, "metrics": metrics},
        "3D": {
            "kind": "xy",
            "provenance": provenance,
            "xLabel": "Whole solve (s)",
            "yLabel": "Peak of the process (MiB)",
            "connect": False,
            "series": points,
        },
    }
    text = json.dumps({"schemaVersion": 1, "panels": out}, indent=1, allow_nan=False)
    (args.dir / "panels.json").write_text(text + "\n")
    figure(said, slices, good, args.dir / "classical")


def tiles(folder, slices, good) -> list[dict]:
    """Magnitudes of three and their errors, these at 1/100 of the scale."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    exact, out = slices["exact"], []
    top = float(np.percentile(abs(exact), 99.8))
    show = [k for k in good if k in ("BART, defaults", "mrlang, A^H y at 1e-5")]
    pictures = [("Exact iterate", abs(exact), 1)]
    pictures += [(ROWS[k], abs(slices[k]), 1) for k in show]
    pictures += [(f"{ROWS[k]}, error", abs(slices[k] - exact), 100) for k in show]
    for i, (label, v, less) in enumerate(pictures):
        fig, ax = plt.subplots(figsize=(3, 3), dpi=220)
        seen = ax.imshow(v, cmap="gray", vmin=0, vmax=top / less)
        ax.set_axis_off()
        fig.colorbar(seen, ax=ax, fraction=0.045, pad=0.02, label="a.u.")
        fig.savefig(folder / f"tile{i}.png", facecolor="white", bbox_inches="tight")
        plt.close(fig)
        tile = dict(path=f"tile{i}.png", label=label, unit="a.u.", cmap="gray")
        tile |= dict(group="image" if less == 1 else "error", vmin=0, vmax=top / less)
        out.append(tile | {"status": "ok"})
    return out


def figure(said, slices, good, to) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7})
    plt.rcParams.update(
        {"font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]}
    )
    plt.rcParams.update({"pdf.fonttype": 42})
    exact = slices["exact"]
    top = float(np.percentile(abs(exact), 99.8))
    fig = plt.figure(figsize=(7.1, 4.6), layout="constrained")
    up, low = fig.subfigures(2, 1, height_ratios=[1.55, 1])
    axes = up.subplots(2, len(good) + 1)
    for j, k in enumerate(["exact", *good]):
        axes[0][j].imshow(abs(slices[k]), cmap="gray", vmin=0, vmax=top)
        axes[0][j].set_title("Exact iterate" if j == 0 else ROWS[k], fontsize=7.5)
        if j:
            off = abs(slices[k] - exact)
            axes[1][j].imshow(off, cmap="gray", vmin=0, vmax=top / 100)
            error = 100 * said["rows"][k]["to the exact iterate"]
            axes[1][j].set_xlabel(f"{error:.2g} % (volume)")
    axes[1][0].text(1, 0.5, "Difference\n× 100", ha="right", va="center")
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    parts = [("Whole solve (s)", "total s"), ("One iteration (s)", "iteration s")]
    parts += [("Peak of the process (MiB)", "peak MiB")]
    for ax, (label, key) in zip(low.subplots(1, 3, sharey=True), parts, strict=True):
        v = [said["rows"][k][key] for k in good]
        c = ["#257de0" if k.startswith("mrlang") else "#f47230" for k in good]
        ax.barh(range(len(good)), v, color=c, height=0.6)
        for i, a in enumerate(v):
            ax.annotate(f"{a:.3g}" if a < 100 else f"{a:.0f}", (a, i), (3, 0),
                        textcoords="offset points", va="center")  # fmt: skip
        ax.set_yticks(range(len(good)), [ROWS[k] for k in good])
        ax.set_ylim(len(good) - 0.5, -0.5)
        ax.set_xlim(0, max(v) * 1.18)
        ax.set_xlabel(label)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    for end in ("pdf", "png"):
        fig.savefig(f"{to}.{end}", dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("do", choices=["run", "panels"])
    ap.add_argument("dir", type=pathlib.Path)
    ap.add_argument("--revision", default="")
    ap.add_argument("--bart", default="", help="version of BART, as it says itself")
    ap.add_argument("--only", nargs="+", choices=list(ROWS), help="these rows again")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--coils", type=int, default=8)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if args.do == "run" and not (args.revision and args.bart):
        ap.error("--revision and --bart: the exact versions")
    args.dir.mkdir(parents=True, exist_ok=True)
    {"run": run, "panels": panels}[args.do](args)


if __name__ == "__main__":
    main()
