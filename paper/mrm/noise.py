"""Standard deviations of whole reconstructions, by a derivative and by repetition.

    python paper/mrm/noise.py run RESULTS/noise --revision SHA
    python paper/mrm/noise.py panels RESULTS/noise

The programs are those of ``bench/uncertainty.py``, simulated: ``echoes`` (conjugate
gradients for each of 8 echoes, then a fit of R2 and water), ``irgnm`` (the same maps
straight from the samples) and ``admm`` (one image with total variation).  Truth here is
what noise does to the program when all of it runs again: ``--reference`` full runs with
independent noise.  Against it stand ``mrlang.uncertainty.covariance`` by random probes
of the derivative, and fewer full runs with other noise.

Relative errors are root mean squares over the object's voxels. The reference has one of
its own, ``1 / sqrt(2 n)``, that no estimate can be seen to fall below; it is in the
file. First-order noise is not bias: what a prior or an early stop changes in the image
is in neither, and nothing here says how far the maps are from the object.

Every way runs in a process of its own; its first run of the program is not counted.
"""

import argparse
import json
import math
import pathlib
import subprocess
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve()
sys.path.append(str(HERE.parents[2] / "bench"))

PROGRAMS = {
    "echoes": ("CG per echo, then R2 fit", ["R2", "Water"], ["1/s", "a.u."]),
    "irgnm": ("R2 straight from k-space", ["R2", "Water"], ["1/s", "a.u."]),
    "admm": ("Total variation, ADMM", ["Image"], ["a.u."]),
}
#: The programs return R2 in units of 20 per second (``scale`` in bench/uncertainty.py).
SCALE = {"R2": 20.0}
COUNTS = (5, 10, 20, 50, 100, 200)
WAYS = {"probes": "Derivative (MRLang)", "replicas": "Repeated runs"}
COILS, ECHOES, STD = 8, 8, 2e-3


def one(args) -> None:
    import uncertainty as bench  # bench/uncertainty.py

    from mrlang.uncertainty import Noisy, covariance, replicas

    torch.set_num_threads(args.threads)
    y, program = bench.programs(args.program, args.size, COILS, ECHOES, args.device)
    y = y + Noisy(y, STD).draw(1, 0, 0)  # data as measured
    noise = Noisy(y, STD)
    with torch.no_grad():
        made = program(y)
    with bench.Peak(args.device) as peak:
        if args.way == "probes":
            how = {"probes": args.count, "method": "probes", "check": False}
            found = covariance(program, noise, seed=args.seed, **how)
        else:
            found = replicas(program, noise, count=args.count, seed=args.seed)
    made = torch.stack(made if isinstance(made, tuple) else (made,))
    std = found.maps.clamp(min=0).sqrt()
    np.savez(args.save, std=std.cpu().numpy(), made=made.cpu().numpy())
    print(json.dumps({"s": peak.seconds, "added_mib": peak.added}))


def _child(args, program, way, count, seed, save) -> dict:
    run = [sys.executable, str(HERE), "one", str(args.dir), "--program", program]
    run += [
        "--way",
        way,
        "--count",
        str(count),
        "--seed",
        str(seed),
        "--save",
        str(save),
    ]
    run += [
        "--size",
        str(args.size),
        "--threads",
        str(args.threads),
        "--device",
        args.device,
    ]
    done = subprocess.run(run, capture_output=True, text=True)
    if done.returncode:
        last = (done.stderr.strip().splitlines() or [f"exit {done.returncode}"])[-1]
        return {"status": "failed", "reason": last[:300]}
    return {"status": "ok"} | json.loads(done.stdout.splitlines()[-1])


def inside(n: int) -> np.ndarray:
    axis = np.linspace(-1, 1, n)
    return axis[:, None] ** 2 + axis[None] ** 2 < 0.7  # the object of bench.scan


def pooled(files, to) -> dict:
    """One reference from runs that went side by side, each with a seed of its own:
    the variances about their own means, averaged."""
    parts = [np.load(f) for f in files]
    std = np.sqrt(np.mean([p["std"] ** 2 for p in parts], 0))
    np.savez(to, std=std, made=parts[0]["made"])
    return {"status": "ok", "side_by_side": len(files)}


def run(args) -> None:
    args.dir.mkdir(parents=True, exist_ok=True)
    keep = inside(args.size)
    for program in args.programs:
        at = args.dir / f"{program}.reference.npz"
        said = {
            "program": program,
            "revision": args.revision,
            "size": args.size,
            "coils": COILS,
            "std": STD,
            "threads": args.threads,
            "device": args.device,
            "torch": torch.__version__,
            "reference_runs": args.reference,
            "reference_error": 1 / math.sqrt(2 * args.reference),
        }
        if args.parts:
            said["reference"] = pooled(args.parts, at)
        else:
            full = "replicas", args.reference, 0, at
            said["reference"] = _child(args, program, *full)
        print(program, said["reference"], flush=True)
        rows = said["rows"] = []
        if said["reference"]["status"] == "ok":
            want = np.load(at)["std"]
            for way in WAYS:
                for count in COUNTS:
                    to = args.dir / f"{program}.{way}.{count}.npz"
                    row = {"way": way, "count": count}
                    row |= _child(args, program, way, count, 1, to)
                    if row["status"] == "ok":
                        ratio = (np.load(to)["std"] / want)[:, keep]
                        row["relative_rms"] = np.sqrt(
                            ((ratio - 1) ** 2).mean(1)
                        ).tolist()
                        row["median_ratio"] = np.median(ratio, 1).tolist()
                        if count != max(COUNTS):
                            to.unlink()
                    rows.append(row)
                    print(program, row, flush=True)
        (args.dir / f"{program}.json").write_text(json.dumps(said, indent=1) + "\n")


def panels(args) -> None:
    said = {p: json.loads((args.dir / f"{p}.json").read_text()) for p in args.programs}
    first = next(iter(said))
    revision = said[first]["revision"]
    n = said[first]["size"]

    def provenance(what):
        return {
            "dataset": f"Simulated ellipse {n}x{n}, {COILS} coils",
            "revision": revision,
            "configuration": what,
            "source": "paper/mrm/noise.py on the programs of bench/uncertainty.py",
            "scope": "simulation",
        }

    def cost(program, x):
        series = []
        for way, label in WAYS.items():
            points = []
            for r in said[program]["rows"]:
                if r["way"] != way:
                    continue
                if r["status"] == "ok":
                    points.append(
                        {"x": r[x], "y": 100 * r["relative_rms"][0], "status": "ok"}
                    )
                else:
                    points.append({"status": r["status"], "reason": r["reason"]})
            series.append({"label": label, "points": points})
        return series

    rng, keep = np.random.default_rng(0), inside(n)
    some = rng.permutation(int(keep.sum()))[:150]
    agree = []
    for program in said:
        want = np.load(args.dir / f"{program}.reference.npz")["std"][0][keep][some]
        got = np.load(args.dir / f"{program}.probes.{max(COUNTS)}.npz")["std"][0][keep][
            some
        ]
        scale = float(np.median(want))
        points = [
            {"x": float(a / scale), "y": float(b / scale), "status": "ok"}
            for a, b in zip(want, got, strict=True)
        ]
        agree.append({"label": PROGRAMS[program][0], "points": points})
    log = {"xScale": "log", "yScale": "log", "connect": True}
    out = {
        "7A": {
            "kind": "xy",
            "provenance": provenance(
                f"{max(COUNTS)} probes; {said[first]['reference_runs']} runs"
            ),
            "xLabel": "SD by repeated runs (of the median)",
            "yLabel": "SD by the derivative",
            "connect": False,
            "series": agree,
        },
        "7C": {
            "kind": "xy",
            "provenance": provenance(first),
            "xLabel": "Time (s)",
            "yLabel": "Error of the SD (%)",
            "series": cost(first, "s"),
        }
        | log,
        "S10B": {
            "kind": "xy",
            "provenance": provenance(first),
            "xLabel": "Probes or runs",
            "yLabel": "Error of the SD (%)",
            "series": cost(first, "count"),
        }
        | log,
    }
    out["S10A"] = out["7A"]
    out["7B"] = {
        "kind": "images",
        "provenance": provenance(first),
        "tiles": tiles(args.dir, first),
    }
    text = json.dumps({"schemaVersion": 1, "panels": out}, indent=1, allow_nan=False)
    (args.dir / "panels.json").write_text(text + "\n")
    figure(args.dir, said, args.dir / "noise")


def shown_maps(folder, program):
    """``(title, unit, map, limits, colours)``: the map and its noise, twice."""
    ref = np.load(folder / f"{program}.reference.npz")
    got = np.load(folder / f"{program}.probes.{max(COUNTS)}.npz")["std"][0]
    _, names, units = PROGRAMS[program]
    keep, scale = inside(got.shape[-1]), SCALE.get(names[0], 1.0)
    got, std, made = got * scale, ref["std"][0] * scale, ref["made"][0] * scale
    top = float(np.percentile(std[keep], 99))
    high = float(np.percentile(made[keep], 99.5))
    noise = "SD of " + names[0]
    return [
        (names[0], units[0], made * keep, (0, high), "viridis"),
        (f"{noise}, repeated runs", units[0], std * keep, (0, top), "magma"),
        (f"{noise}, derivative", units[0], got * keep, (0, top), "magma"),
    ]


def tiles(folder, program) -> list[dict]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = []
    for i, (title, unit, v, limits, cmap) in enumerate(shown_maps(folder, program)):
        fig, ax = plt.subplots(figsize=(3, 3), dpi=220)
        seen = ax.imshow(v, cmap=cmap, vmin=limits[0], vmax=limits[1])
        ax.set_axis_off()
        fig.colorbar(seen, ax=ax, fraction=0.045, pad=0.02, label=unit)
        fig.savefig(folder / f"tile{i}.png", facecolor="white", bbox_inches="tight")
        plt.close(fig)
        tile = dict(
            path=f"tile{i}.png", label=title, group="map" if i == 0 else "noise"
        )
        tile |= dict(unit=unit, vmin=limits[0], vmax=limits[1], cmap=cmap, status="ok")
        out.append(tile)
    return out


def figure(folder, said, to) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.family": "sans-serif", "font.size": 7, "pdf.fonttype": 42}
    )
    plt.rcParams.update(
        {"font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]}
    )
    first = next(iter(said))
    fig = plt.figure(figsize=(7.1, 4.3), layout="constrained")
    top, low = fig.subfigures(2, 1, height_ratios=[1.05, 1])
    for ax, (title, unit, v, limits, cmap) in zip(
        top.subplots(1, 3), shown_maps(folder, first), strict=True
    ):
        seen = ax.imshow(v, cmap=cmap, vmin=limits[0], vmax=limits[1])
        ax.set_axis_off()
        ax.set_title(title, fontsize=7.5)
        top.colorbar(seen, ax=ax, fraction=0.045, pad=0.02, label=unit)
    colours = {"probes": "#257de0", "replicas": "#f47230"}
    axes = low.subplots(1, len(said), sharey=True, squeeze=False)[0]
    for ax, (program, s) in zip(axes, said.items(), strict=True):
        for way, label in WAYS.items():
            rows = [r for r in s["rows"] if r["way"] == way and r["status"] == "ok"]
            x, y = [r["s"] for r in rows], [100 * r["relative_rms"][0] for r in rows]
            ax.plot(x, y, "o-", ms=4, lw=1.4, color=colours[way], label=label)
            dy = 5 if way == "replicas" else -11
            for r, a, b in zip(rows, x, y, strict=True):
                if r["count"] in (COUNTS[0], COUNTS[-1]):
                    ax.annotate(
                        str(r["count"]),
                        (a, b),
                        (0, dy),
                        textcoords="offset points",
                        ha="center",
                    )
        floor = 100 * s["reference_error"]
        ax.axhline(floor, color="#666666", lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_yticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
        ax.minorticks_off()
        ax.set_title(PROGRAMS[program][0], fontsize=7.5)
        ax.set_xlabel("Time (s)")
        ax.grid(color="#e4e4e4", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Error of the SD (%)")
    axes[0].annotate(
        "error of the reference",
        (1, floor),
        (0, 3),
        xycoords=("axes fraction", "data"),
        textcoords="offset points",
        ha="right",
        color="#666666",
        fontsize=6,
    )
    axes[0].legend(frameon=False, loc="upper right")
    for end in ("pdf", "svg", "png"):
        fig.savefig(f"{to}.{end}", dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("do", choices=["run", "one", "panels"])
    ap.add_argument("dir", type=pathlib.Path)
    ap.add_argument("--revision", default="")
    ap.add_argument(
        "--programs", nargs="+", default=list(PROGRAMS), choices=list(PROGRAMS)
    )
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--reference", type=int, default=1000, help="full runs")
    ap.add_argument(
        "--parts",
        nargs="+",
        help="the reference's runs, made by ``one`` side by side with different seeds",
    )
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--program", choices=list(PROGRAMS))
    ap.add_argument("--way", choices=list(WAYS))
    ap.add_argument("--count", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", type=pathlib.Path)
    args = ap.parse_args()
    if args.do == "run" and not args.revision:
        ap.error("--revision: the exact commit")
    {"run": run, "one": one, "panels": panels}[args.do](args)


if __name__ == "__main__":
    main()
