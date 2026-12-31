"""Which solver a least-squares problem gets, and when timing them pays (4B, 4C, S6).

    python paper/mrm/solvers.py run RESULTS/solvers --revision SHA
    python paper/mrm/solvers.py panels RESULTS/solvers

Every method of ``mr.least_squares`` solves ``min |A x - b|^2 + damp^2 |x|^2`` to the
same tolerance of the normal equations' residual, which is computed again from ``x``.
``auto`` chooses by rules, ``mr.tune_least_squares`` by timing whole solves once on a
first acquisition.  Other data are solved then, the ways in shuffled order.

``curve``: a solve stopped after so many iterations, timed as a whole.  Problems are
simulated: Cartesian SENSE with random and with regular samples, with weights, radial
samples of one coil, and mixtures by a matrix.  A method that says no stays in the file
with its reason.  ``peak_bytes`` is what one solve holds above the encoding and the
data.  ``panels`` with ``--card DIR`` draws the results of a card beside them.
"""

import argparse
import ctypes
import gc
import json
import pathlib
import random
import re
import statistics
import time

import torch

METHODS = ("lsqr", "lsmr", "cg", "direct")
SAID = {"lsqr": "LSQR", "lsmr": "LSMR", "cg": "CG", "direct": "Direct"}
DAMP, TOL, ITERS, COILS = 0.1, 1e-4, 400, 8


def problems(n: int, device: str):
    """``{name: (what it is, operator)}``."""
    from ablation import CASES, problem

    import mrlang as mr

    CASES["solvers"] = ("", (n, n), COILS, 1, 1, 1, True)
    maps = problem("solvers")["maps"]
    g = torch.Generator().manual_seed(4)
    near = torch.linspace(-1, 1, n).abs()
    dense = (torch.rand(n, 1, generator=g) < 0.25 + (near[:, None] < 0.1)).float()
    regular = torch.zeros(n, n)
    regular[::2, ::2] = 1
    angle = torch.arange(n) * torch.pi * (5**0.5 - 1) / 2
    r = torch.arange(2 * n) / 2 - n / 2
    traj = torch.stack([angle.cos()[:, None] * r, angle.sin()[:, None] * r], -1)
    weights = dense * (0.2 + near[:, None]).sqrt()
    mix = torch.randn(48, 12, dtype=torch.complex64, generator=g)
    mix *= torch.logspace(0, -2, 12)
    given = (maps, dense, regular, traj, weights, mix)
    maps, dense, regular, traj, weights, mix = (v.to(device) for v in given)
    E = mr.FFT((COILS, n, n), (1, 2)) @ mr.Coils(maps, (n, n))
    return {
        "random": ("SENSE, random lines", mr.Sense(maps, mask=dense)),
        "regular": ("SENSE, regular 2 x 2", mr.Sense(maps, mask=regular)),
        "weighted": ("SENSE, weighted", mr.Diagonal(weights.expand(COILS, n, n)) @ E),
        "radial": ("Radial, one coil", mr.NUFFT(traj, (n, n), toeplitz=False)),
        "mix": ("Mixture of 12 images", mr.Mix(mix, (12, n * n // 4))),
    }


def residual(A, x, b) -> float:
    g = A.H(b)
    return float((A.H(A(x) - b) + DAMP**2 * x).norm() / g.norm())


def timed(call, b):
    wait = torch.cuda.synchronize if b.is_cuda else lambda: None
    wait()
    start = time.perf_counter()
    out = call(b)
    wait()
    return out, 1e3 * (time.perf_counter() - start)


def held(what: str) -> int:
    """``VmRSS`` or ``VmHWM`` of this process, in bytes."""
    said = pathlib.Path("/proc/self/status").read_text()
    return 1024 * int(re.search(rf"{what}:\s*(\d+)", said)[1])


def peak(call, b) -> int:
    """The bytes that one solve holds above what is there before it.

    On a processor this is the growth of the process, after its freed memory went back
    to the system."""
    if not b.is_cuda:
        gc.collect()
        ctypes.CDLL(None).malloc_trim(0)
        before = held("VmRSS")
        pathlib.Path("/proc/self/clear_refs").write_text("5")
        call(b)
        return held("VmHWM") - before
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    call(b)
    return torch.cuda.max_memory_allocated() - before


def measure(name, title, A, rounds, rng, g, device) -> dict:
    import mrlang as mr

    how = {"damp": DAMP, "tol": TOL, "iters": ITERS}

    def by(method, **more):
        return lambda b: mr.least_squares(A, b, method=method, **(how | more))

    clean = A(torch.randn(A.ishape, dtype=torch.complex64, generator=g).to(device))
    level = 0.02 * float(clean.abs().square().mean().sqrt())

    def data():
        noise = torch.randn(clean.shape, dtype=clean.dtype, generator=g)
        return clean + level * noise.to(device)

    first, row = data(), {"problem": name, "title": title, "methods": {}}
    for method in METHODS:
        said = row["methods"][method] = {}
        try:
            found = by(method)(first)
            said |= {"iterations": found.iterations, "state_bytes": found.state_bytes}
            said["residual"] = residual(A, found.x, first)
            said["status"] = "ok" if found.converged else "nonconverged"
            if not found.converged:
                said["reason"] = f"above the tolerance after {ITERS} iterations"
        except (ValueError, MemoryError) as e:
            said |= {"status": "unsupported", "reason": str(e)[:200]}
    ways = {m: by(m) for m in METHODS if row["methods"][m]["status"] == "ok"}
    ways["auto"] = by("auto", allow_normal=True)
    row["auto"] = ways["auto"](first).method
    plan, row["tuning_ms"] = timed(
        lambda b: mr.tune_least_squares(A, b, allow_normal=True, **how), first
    )
    ways["tuned"] = plan.solve
    row |= {"tuned": plan.method, "ms": {w: [] for w in ways}}
    row["trials"] = {
        f"{t.method}/{t.check}": (
            t.median_ns / 1e6 if t.median_ns is not None else t.rejection
        )
        for t in plan.trials
    }
    row["peak_bytes"] = {w: peak(call, first) for w, call in ways.items()}
    worst = 0.0
    for _ in range(rounds):
        b = data()
        for way in rng.sample(list(ways), len(ways)):
            found, ms = timed(ways[way], b)
            row["ms"][way].append(ms)
            worst = max(worst, residual(A, found.x, b))
    row |= {"worst_residual": worst, "curve": {}}
    for m in ("lsqr", "lsmr", "cg"):
        if m not in ways:
            continue
        last = row["methods"][m]["iterations"]
        points = row["curve"][m] = []
        for k in sorted({max(1, round(last * i / 8)) for i in range(1, 9)}):
            runs = [timed(by(m, tol=1e-12, iters=k), first) for _ in range(5)]
            ms = statistics.median(t for _, t in runs)
            points.append([k, ms, residual(A, runs[0][0].x, first)])
    return row


def run(args) -> None:
    from ablation import processor

    torch.set_num_threads(args.threads)
    args.dir.mkdir(parents=True, exist_ok=True)
    rng, g = random.Random(5), torch.Generator().manual_seed(5)
    for name, (title, A) in problems(args.size, args.device).items():
        if args.problems and name not in args.problems:
            continue
        row = measure(name, title, A, args.rounds, rng, g, args.device)
        row |= {"revision": args.revision, "threads": args.threads, "size": args.size}
        row |= {"damp": DAMP, "tol": TOL, "torch": torch.__version__}
        card = args.device != "cpu"
        row["processor"] = torch.cuda.get_device_name() if card else processor()
        (args.dir / f"{name}.json").write_text(json.dumps(row, indent=1) + "\n")
        times = {w: round(statistics.median(v), 1) for w, v in row["ms"].items()}
        worst = row["worst_residual"]
        print(name, row["auto"], row["tuned"], round(row["tuning_ms"]), times, worst)
        for m, said in row["methods"].items():
            if said["status"] != "ok":
                print("  ", m, said["reason"], flush=True)


def read(folder) -> list[dict]:
    order = ("random", "regular", "weighted", "radial", "mix")
    rows = [folder / f"{n}.json" for n in order]
    return [json.loads(p.read_text()) for p in rows if p.is_file()]


def middle(row, way) -> float:
    return statistics.median(row["ms"][way])


def panels(args) -> None:
    rows = read(args.dir)
    sets = [("processor", rows)]
    if args.card:
        sets.append((args.card_name, read(args.card)))

    def provenance(what, sets):
        first = sets[0][1][0]
        where = "; ".join(rows[0].get("processor", "cpu") for _, rows in sets)
        return {
            "dataset": what,
            "revision": ", ".join(dict.fromkeys(r[0]["revision"] for _, r in sets)),
            "configuration": f"{first['size']}^2; tol {TOL}; damp {DAMP}; {where}",
            "source": "paper/mrm/solvers.py, one JSON file per problem",
            "scope": "development",
        }

    shape = {"kind": "xy", "connect": True, "yScale": "log"}

    def curves(where, rows, i):
        row = rows[i]
        return shape | {
            "xLabel": "Time (ms)",
            "yLabel": "Relative normal residual",
            "provenance": provenance(f"{row['title']}, {where}", [(where, rows)]),
            "series": [
                {
                    "label": SAID[m],
                    "points": [{"x": t, "y": r, "status": "ok"} for _, t, r in points],
                }
                for m, points in row["curve"].items()
            ],
        }

    ways = (("Rules", "auto"), ("Timed", "tuned"))
    reuse, chosen, name = [], [], "random"
    for where, some in sets:
        one = next(r for r in some if r["problem"] == name)
        for label, way in ways:
            start = one["tuning_ms"] if way == "tuned" else 0
            counts = [1, 2, 5, 10, 20, 50, 100, 200, 500]
            points = [(n, (start + n * middle(one, way)) / 1e3) for n in counts]
            points = [{"x": n, "y": t, "status": "ok"} for n, t in points]
            reuse.append({"label": f"{label}, {where}", "points": points})
            points = []
            for i, r in enumerate(some):
                best = min(middle(r, m) for m in r["ms"] if m in METHODS)
                points.append({"x": i + 1, "y": middle(r, way) / best, "status": "ok"})
            chosen.append({"label": f"{label}, {where}", "points": points})

    def said(rows, i, m):
        r = rows[i]
        return f"{middle(r, m):.3g}" if m in r["ms"] else "no"

    body = []
    for i, r in enumerate(rows):
        times = [" / ".join(said(some, i, m) for _, some in sets) for m in METHODS]
        times = ["not supported" if set(t) <= set("no /") else t for t in times]
        body.append([r["problem"], *times])
    title = rows[0]["title"]
    out = {
        "4B": curves(*sets[0], 0),
        "4C": shape
        | {
            "provenance": provenance(title, sets),
            "xLabel": "Acquisitions solved",
            "xScale": "log",
            "yLabel": "Time with tuning (s)",
            "series": reuse,
        },
        "S6A": curves(*sets[-1], -2),
        "S6B": {
            "kind": "xy",
            "connect": False,
            "provenance": provenance(f"{len(rows)} problems", sets),
            "xLabel": "Problem",
            "yLabel": "Time / fastest method",
            "series": chosen,
        },
        "S6C": {
            "kind": "table",
            "provenance": provenance(
                f"{len(rows)} problems, ms, {' / '.join(w for w, _ in sets)}", sets
            ),
            "columns": ["Problem", *(SAID[m] for m in METHODS)],
            "rows": body,
        },
    }
    if args.card:
        out["4D"] = curves(*sets[1], 0)
    text = json.dumps({"schemaVersion": 1, "panels": out}, indent=1, allow_nan=False)
    (args.dir / "panels.json").write_text(text + "\n")
    figure(rows, args.dir / "solvers")


def figure(rows, to) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {
        "lsqr": "#eb6834",
        "lsmr": "#1baf7a",
        "cg": "#2a78d6",
        "direct": "#4a3aa7",
    }
    plt.rcParams.update(
        {"font.family": "sans-serif", "font.size": 7, "pdf.fonttype": 42}
    )
    plt.rcParams.update(
        {"font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]}
    )
    fig, axes = plt.subplots(2, len(rows), figsize=(7.1, 3.8), layout="constrained")
    for (top, low), row in zip(axes.T, rows, strict=True):
        for m, points in row["curve"].items():
            top.plot(
                *zip(*[(t, r) for _, t, r in points], strict=True),
                color=colours[m],
                lw=1.4,
            )
        if "direct" in row["ms"]:
            at = (middle(row, "direct"), row["methods"]["direct"]["residual"])
            top.plot(*at, "D", ms=5, color=colours["direct"], clip_on=False)
        top.axhline(TOL, color="#666666", lw=0.8, ls=":")
        top.set_yscale("log")
        top.set_xlim(left=0)
        top.set_title(row["title"].replace(", ", ",\n"), fontsize=7)
        top.set_xlabel("Time (ms)")
        count = [1, 3, 10, 30, 100, 300]
        one = [n * middle(row, "auto") / 1e3 for n in count]
        two = [(row["tuning_ms"] + n * middle(row, "tuned")) / 1e3 for n in count]
        low.plot(count, one, "o-", ms=3, lw=1.4, color="#666666")
        low.plot(count, two, "o-", ms=3, lw=1.4, color="#2a78d6")
        low.set_xscale("log")
        low.set_yscale("log")
        low.set_xticks([1, 10, 100], ["1", "10", "100"])
        low.set_xlabel("Acquisitions")
        said = f"rules: {SAID[row['auto']]}\ntimed: {SAID[row['tuned']]}"
        low.text(0.05, 0.95, said, transform=low.transAxes, va="top")
        for ax in (top, low):
            ax.minorticks_off()
            ax.grid(color="#e4e4e4", lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Relative normal residual")
    axes[1][0].set_ylabel("Total time (s)")
    lines = [plt.Line2D([], [], color=c, lw=1.4) for c in colours.values()]
    lines[-1] = plt.Line2D([], [], color=colours["direct"], marker="D", ls="", ms=5)
    lines += [
        plt.Line2D([], [], color=c, marker="o", ms=3) for c in ("#666666", "#2a78d6")
    ]
    names = [*SAID.values(), "Chosen by rules", "Chosen by timing, tuning included"]
    fig.legend(lines, names, loc="outside upper center", ncols=6, frameon=False)
    for end in ("pdf", "svg", "png"):
        fig.savefig(f"{to}.{end}", dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("do", choices=["run", "panels"])
    ap.add_argument("dir", type=pathlib.Path)
    ap.add_argument("--revision", default="")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--problems", nargs="+", help="some of them, by name")
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--card", type=pathlib.Path, help="panels: results of a card")
    ap.add_argument("--card-name", default="A40")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if args.do == "run" and not args.revision:
        ap.error("--revision: the exact commit")
    {"run": run, "panels": panels}[args.do](args)


if __name__ == "__main__":
    main()
