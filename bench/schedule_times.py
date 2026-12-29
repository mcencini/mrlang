"""Every way through every case of bench/groups.py, timed in one process (#412).

    PYTHONPATH=src python -m bench.schedule_times --device cuda --size 256 \\
        --out times.jsonl [--manifest cases.json] [--only lines]
    python -m bench.schedule_evaluation cases.json < times.jsonl

For each case: the way that the compiler takes by itself, every way that it can name,
each made by its name, and what mrlang takes without the passes (the kernels written by
hand), all on one input and in shuffled rounds.  One line of JSON a case, a decision
that ``schedule_trace`` and ``schedule_evaluation`` read, with the numbers a score may
use.  Images are compared with those by hand, and peak memory is measured on a card,
both before anything is timed.  A way that fails is named with its reason, not left out.

``--held-out RUN.json`` takes the cases that were fixed before any score was fitted
(``schedule_holdout``) instead of ``--size`` and ``--coils``.  Only for a frozen score:
RUN.json names it.
"""

import argparse
import gc
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import torch
from mrlang import _apply, _choices, _composed, _lattice, _packed, _runtime

from bench import groups, schedule_holdout
from bench.schedule_experiment import _mad, measure
from bench.schedule_trace import decision

HAND = "by hand"
#: The passes as they come without a name, and a plain call, which may take kernels.
UNFORCED, CALLED = "unforced", "called"
#: Further from the image by hand than this, relative, a way is wrong.
CLOSE = 2e-6
#: What a library may not tell of a way.
UNKNOWN = dict.fromkeys(("launches", "predicted_s", "counts", "ran"))


def _told(made, device) -> dict:
    """What a library says of a way before it runs: on a card also its launches, what
    each of them does (runtime/common/score.h) and the time that this should take."""
    told = {"work_bytes": 8 * made.work, "moved_bytes": made.moved}
    if device.type != "cuda" or not hasattr(made._lib, "mrlang_lines_any_counts"):
        return told
    passes = made.counted()
    if passes is not None:
        told["counts"] = [p._asdict() for p in passes]
        told["predicted_s"] = made.seconds(_choices.machine(device))
    return told | {"launches": made.launches}


def _ran(run, x) -> list[dict]:
    """The launches of one run on a card, as the profiler tells them: the kernel, whose
    name finds registers, stack and spills in the library, threads and shared bytes of a
    block, and blocks.  What it does not tell is None."""
    kinds = [torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=kinds) as seen:
        run(x)
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as d:
        seen.export_chrome_trace(f"{d}/trace.json")
        events = json.loads(Path(f"{d}/trace.json").read_text())["traceEvents"]
    ran = [e for e in events if e.get("cat") == "kernel"]
    out = []
    for e in sorted(ran, key=lambda e: e["ts"]):
        a = e.get("args", {})
        grid, block = a.get("grid"), a.get("block")
        out.append(
            {
                "kernel": e["name"],
                "us": e["dur"],
                "blocks": grid and math.prod(grid),
                "threads": block and math.prod(block),
                "shared_bytes": a.get("shared memory"),
                "registers": a.get("registers per thread"),
            }
        )
    return out


class Ways:
    """The ways of one operator, in each form that mrlang has for it."""

    def __init__(self, forms: dict, device) -> None:
        self.made, self.candidates, self.why, self.selected = {}, [], [], None
        self.unforced, self.complete = None, True
        for form, op in forms.items():
            taken = _composed.composed(op, device)
            if isinstance(taken, str):
                self.why.append(f"{form}: {taken}")
                continue
            first = self.unforced is None
            if first:
                self.unforced = taken  # a control of its own, whatever the list says
            # The first is the one taken.  An older library cannot name them.
            named = {"by the rules": taken}
            if hasattr(_composed, "ways"):
                named = _composed.ways(op, device)
            else:
                self.complete = False
            for k, (way, made) in enumerate(named.items()):
                name = f"{form} / {way}"
                if isinstance(made, str):
                    refused = {"name": name, "state": "not_compiled", "reason": made}
                    self.candidates.append(refused)
                    continue
                if k == 0 and first:
                    self.selected = name
                self.made[name] = made
                self.candidates.append(
                    {"name": name, "state": "eligible", "reason": ""}
                    | UNKNOWN
                    | {"passes": made.passes}
                    | _told(made, device)
                )


def _off(got, want) -> float:
    return float((got.reshape(want.shape) - want).norm() / want.norm())


def _peak(run, x, card: bool):
    """The output, and the bytes at the highest beside what was held: those of PyTorch,
    and those that the libraries take from the card by themselves and keep between runs
    (volumes, plans of transforms), which the driver tells.  None on a processor."""
    run(x)  # a kernel is loaded with its first run
    if not card:
        return run(x), None
    gc.collect()
    torch.cuda.synchronize()
    _runtime._give_back()
    held, free = torch.cuda.memory_reserved(), torch.cuda.mem_get_info()[0]
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    y = run(x)
    torch.cuda.synchronize()
    most = torch.cuda.max_memory_allocated() - before
    taken = free - torch.cuda.mem_get_info()[0]
    return y, most + max(0, taken - (torch.cuda.memory_reserved() - held))


def timed(op, x, forms: dict, case: dict, device, clock, rounds: int) -> dict:
    """One case as a decision, with the time of every way and that by hand."""
    hand = groups._by_hand(getattr(op, "by_hand", op))
    ways, wrong, off = Ways(forms, device), {}, {}
    runs = {HAND: lambda: hand(x)}
    try:
        want, hand_peak = _peak(hand, x, clock.card)
    except (RuntimeError, _apply.MissingKernel) as e:
        if ways.selected is None:
            raise
        # Nothing by hand to compare with: the images are those of the way taken.
        want, hand_peak, runs = ways.made[ways.selected]._apply_native(x), None, {}
        lacks = f"{type(e).__name__}: {e}"[:300]
    row = {"case": case, "level": "plan", "parent": "passes", "trial_ms": {}}
    row |= {"candidates": ways.candidates, "selected": ways.selected}
    row |= {"decision": "formula" if ways.selected else "none"}
    row["skip_reason"] = " / ".join(ways.why) or "the plan by the rules"
    for way in ways.candidates:
        if way["state"] != "eligible":
            continue
        name = way["name"]
        try:
            made = ways.made[name]
            got, way["peak_bytes"] = _peak(made._apply_native, x, clock.card)
            off[name] = _off(got, want)
            del got
            if not math.isfinite(off[name]):
                wrong[name], off[name] = f"{off[name]}: an image without numbers", None
            elif not off[name] < CLOSE:
                wrong[name] = f"{off[name]:.1e} from the image by hand"
            else:
                runs[name] = lambda made=made: made._apply_native(x)
        except Exception as e:  # the next way is worth a run
            wrong[name] = f"{type(e).__name__}: {e}"[:300]
    row["wrong_results"], row["off"] = wrong, off
    row["enumeration_complete"] = ways.complete
    row["controls"] = {}
    for name, run in ((UNFORCED, ways.unforced), (CALLED, op)):
        if run is None or (name == CALLED and hasattr(op, "by_hand")):
            continue  # ShotSense calls the kernel of a shot itself
        run = run._apply_native if name == UNFORCED else run
        try:
            got, peak = _peak(run, x, clock.card)
            apart = _off(got, want)
            del got
            if not apart < CLOSE:
                raise ArithmeticError(f"{apart:.1e} from the image by hand")
            row["controls"][name] = {"peak_bytes": peak, "off": apart}
            runs[name] = lambda run=run: run(x)
        except Exception as e:
            row["controls"][name] = {"reason": f"{type(e).__name__}: {e}"[:300]}
    synchronize = torch.cuda.synchronize if clock.card else lambda: None
    ms = measure(runs, check=lambda *_: None, synchronize=synchronize, repeats=rounds)
    for way in ways.candidates if clock.card else ():
        if way["name"] in runs:  # after the times, which a profiler would change
            way["ran"] = _ran(ways.made[way["name"]]._apply_native, x)
    for name, control in row["controls"].items():
        control["ms"] = ms.pop(name, None)
    if HAND not in runs:
        return decision(row, ms) | {"no_reference": lacks}
    by_hand = ms.pop(HAND)
    picked = next((w for w in ways.candidates if w["name"] == ways.selected), {})
    row["reference"] = {
        "paired": True,
        "ms": by_hand,
        "image_ok": ways.selected in off and ways.selected not in wrong,
        "peak_measured": clock.card,
        "peak_bytes": hand_peak,
        "peak_scope": "PyTorch's peak and what the libraries hold after the run",
        "picked_peak_bytes": picked.get("peak_bytes"),
    }
    made = decision(row, ms)
    made["reference"]["ms_mad"] = _mad(by_hand)
    return made


def _said(row: dict) -> str:
    text, median = f"none by hand: {row.get('no_reference')}", row["median_ms"]
    if "reference" in row:
        text = f"by hand {statistics.median(row['reference']['ms']):8.2f} ms"
    if row["selected"] in median:
        text += f"   picked {median[row['selected']]:8.2f}"
    if median:
        best = min(median, key=median.get)
        text += f"   best of {len(median)} {median[best]:8.2f}  {best}"
    else:
        text += f"   no passes: {row['skip_reason']}"
    return text + "".join(
        f"\n      WRONG {n}: {w}" for n, w in row["wrong_results"].items()
    )


def cases_of(module, run, size, coils, seed, only) -> list[dict]:
    """What is timed, named before anything of it is made."""
    if module is not groups:
        cases = schedule_holdout.manifest(run)["cases"]
        cases = [c for c in cases if c["size"] == size]
    else:
        cases = [
            {"run": run, "generator": "bench/groups.py", "size": size, "coils": coils}
            | {"seed": seed, "group": group, "ordinal": j, "way": way}
            for group, encodings in schedule_holdout.GROUPS.items()
            for j, directions in enumerate(encodings)
            for way in directions.split()
        ]
    return [c for c in cases if c["group"] in only]


def _held_out(index: int):
    """bench/groups.py with the seeds of the cases kept out."""
    source = Path(groups.__file__).read_bytes()
    module = types.ModuleType("groups_held_out")
    exec(schedule_holdout.seeded_source(source, index), module.__dict__)
    return module


def _machine(device) -> dict:
    """Which machine, commit and library, where the caller does not say."""
    card = device.type == "cuda"
    lib = _composed._library(device)
    commit = ["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"]
    found = subprocess.run(commit, capture_output=True, text=True, check=False)
    return {
        "target": device.type,
        "device": torch.cuda.get_device_name() if card else platform.processor(),
        "threads": None if card else torch.get_num_threads(),
        "build": None if lib is None else _packed.content(Path(lib._name)),
        "commit": found.stdout.strip() or None,
        "torch": torch.__version__,
        "precision": "complex64",
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--device", default="cpu")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--coils", type=int, default=8)
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--only", default=",".join(groups.GROUPS))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--manifest", type=Path, help="a file that gets the list of cases")
    p.add_argument("--held-out", type=Path, metavar="RUN.json")
    args = p.parse_args()
    card = args.device == "cuda"
    device = torch.device("cuda", torch.cuda.current_device()) if card else "cpu"
    device, clock = torch.device(device), groups._Clock(card, args.rounds)
    todo = [(groups, args.size, args.coils, "as written")]
    run = _machine(device)
    if args.held_out:
        run = json.loads(args.held_out.read_text())
        todo = [
            (_held_out(i), *pair, schedule_holdout.seed(i))
            for i, pair in enumerate(schedule_holdout.PAIRS)
        ]
    only = args.only.split(",")
    suites = [(t[0], *t[1:3], cases_of(t[0], run, *t[1:], only)) for t in todo]
    if args.manifest:
        cases = [c for *_, some in suites for c in some]
        args.manifest.write_text(json.dumps({"cases": cases, "handwritten": cases}))
    args.out.write_text("")
    start = time.perf_counter()
    for module, size, coils, cases in suites:
        named = {(c["group"], c["ordinal"], c["way"]): c for c in cases}
        for group in only:
            made = module.GROUPS[group](size, coils, lambda t: t.to(device))
            for j, (name, A, directions) in enumerate(made):
                for way in directions:
                    case = named[group, j, way]
                    op = {"N": lambda A=A: A.N, "A": lambda A=A: A}.get(
                        way, lambda A=A: A.H
                    )()
                    try:
                        short = _lattice.stand_in(op, device)
                        forms = {"given": op} if short is op else {"short": short}
                        forms.setdefault("given", op)
                        if hasattr(A, "by_passes"):
                            forms = {"given": A.by_passes[way]}
                            op.by_hand = groups._shot_by_hand(op)
                        x = module._cplx(*op.ishape, seed=3).to(device)
                        row = timed(op, x, forms, case, device, clock, args.rounds)
                        row["name"] = name
                        said = _said(row)
                        with args.out.open("a") as f:
                            f.write(json.dumps(row, allow_nan=False) + "\n")
                    except Exception as e:  # the next case is worth a run
                        said = f"STOPPED {type(e).__name__}: {e}"[:300]
                    print(f"{size} {group:8} {name:34} {way:2} {said}", flush=True)
                    del op
                gc.collect()
                if card:
                    torch.cuda.empty_cache()
    print(f"{time.perf_counter() - start:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    os.environ.setdefault("MRLANG_WISDOM", "off")
    main()
