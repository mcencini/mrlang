"""Where a case takes more of the card than it uses: large arrays that were freed, cut
up by PyTorch for a small one, and then taken from the card once more.

    python bench/taken_twice.py cg-radial-192x192x192-c6-r4-k24-in1G [...] [--left 8]
    python bench/taken_twice.py all            # each case in a process of its own

``--left`` leaves that many GiB of the card, as on a smaller one.  For the setup (the
operator and its first call) and for a later call it prints

used     the most that was allocated at one time
taken    the most that PyTorch held of the card
holes    what lay free when most was held: ``whole`` blocks, which go back to the card
         when it runs out, and ``cut`` ones, which cannot, because a part is in use

then the line of code that asked for the block that led to it, and for each cut block
what is in use inside.  Read from PyTorch's own record of every allocation.
"""

import argparse
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src" / "tests")]
MIB = 2**20
#: Smaller holes and gaps are not worth a line.
LEAST = 8 * MIB


def where(frames: list[dict], depth: int = 3) -> str:
    """The innermost lines that are ours, the innermost first."""
    ours = [f for f in frames if "/torch/" not in f["filename"] and f["line"] > 0]
    ours = [f for f in ours if f["filename"].endswith(".py")]
    names = [f"{pathlib.Path(f['filename']).name}:{f['line']}" for f in ours[:depth]]
    return " < ".join(names) or "?"


def walk(segments: list[dict], trace: list[dict]) -> dict:
    """Follow a record from the ``segments`` there at its start: the most used and
    held, and the state of all blocks at the moment when most was held."""
    held = {s["address"]: s["total_size"] for s in segments}
    live = {}
    for s in segments:
        for b in s["blocks"]:
            if b["state"] != "inactive":
                live[b["address"]] = (b["size"], "there before")
    out = {"used": 0, "taken": 0, "asked": "there before", "state": (held, live)}
    asked = "there before"

    def look():
        out["used"] = max(out["used"], sum(size for size, _ in live.values()))
        if sum(held.values()) > out["taken"]:
            state = (dict(held), dict(live))
            out.update(taken=sum(held.values()), asked=asked, state=state)

    look()
    for e in trace:
        what, at = e["action"], e["addr"]
        if what == "segment_alloc":
            # Before the array that it is for is there: its holes are those that array
            # did not fit into.
            held[at], asked = e["size"], where(e["frames"])
        elif what == "segment_free":
            held.pop(at, None)
        elif what == "alloc":
            live[at] = (e["size"], where(e["frames"]))
        elif what == "free_completed":
            live.pop(at, None)
        look()
        if what == "segment_alloc":
            out.setdefault("newest", at)
            if out["asked"] == asked and out["taken"] == sum(held.values()):
                out["newest"] = at
    return out


def holes(state: tuple[dict, dict], newest: int | None) -> list[tuple]:
    """``(free bytes, block's size, what is in use in it)``, the largest first."""
    held, live = state
    found = []
    for at, size in held.items():
        if at == newest:
            continue
        inside = [x for a, x in live.items() if at <= a < at + size]
        free = size - sum(s for s, _ in inside)
        if free >= LEAST:
            found.append((free, size, sorted(inside, reverse=True)))
    return sorted(found, key=lambda h: -h[0])


def report(title: str, segments: list[dict], trace: list[dict]) -> None:
    r = walk(segments, trace)
    found = holes(r["state"], r.get("newest"))
    whole = sum(free for free, _, inside in found if not inside)
    cut = sum(free for free, _, inside in found if inside)
    print(
        f"  {title}: used {r['used'] / MIB:.0f}, taken {r['taken'] / MIB:.0f} MiB; "
        f"holes {whole / MIB:.0f} whole, {cut / MIB:.0f} cut"
    )
    if r["taken"] - r["used"] < LEAST:
        return
    print(f"    most was held after {r['asked']}")
    for free, size, inside in found[:8]:
        print(f"    {free / MIB:.0f} of {size / MIB:.0f} MiB free", end="")
        print(", in use:" if inside else "")
        for s, line in inside[:4]:
            print(f"      {s / MIB:.2f} MiB  {line}")


def extra() -> dict:
    """Sizes beyond those of every merge."""
    from cases import KERNEL, Case

    more = (
        Case("cg-radial", (256, 256, 256), 6, 4, 5, KERNEL),
        Case("fista-llr-lines", (256, 256, 256), 8, 4, 5, KERNEL),
        Case("train-unet-lines", (160, 160, 160), 6, 4),
    )
    return {c.name: c for c in more}


def one(name: str, left: float) -> None:
    import contextlib

    import mrlang as mr
    import torch
    from card_memory import Taken
    from cases import CASES

    case = (CASES | extra())[name]
    data = case.data("cuda")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info()[0]
    ballast = Taken(free - left * 2**30 if left else 0)
    print(f"{name}" + (f", {left:g} GiB left" if left else ""), flush=True)
    memory = torch.cuda.memory
    given = mr.memory(budget=case.budget) if case.budget else contextlib.nullcontext()

    def recorded(title, f):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        before = memory._snapshot()["segments"]
        memory._record_memory_history(
            enabled="all", context="alloc", stacks="python", max_entries=1 << 22
        )
        try:
            out = f()
            torch.cuda.synchronize()
            trace = memory._snapshot()["device_traces"][0]
        finally:
            memory._record_memory_history(enabled=None)
        report(title, before, trace)
        return out

    def setup():
        run = case.build(data)
        run.apply()
        return run

    with given:
        run = recorded("setup", setup)
        recorded("call ", run.apply)
    del ballast


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("names", nargs="+")
    p.add_argument("--left", type=float, default=0.0)
    a = p.parse_args()
    from cases import CASES

    names = list(CASES | extra()) if a.names == ["all"] else a.names
    if len(names) == 1:
        one(names[0], a.left)
        return 0
    failed = 0
    for name in names:
        ask = [sys.executable, "-u", __file__, name, "--left", str(a.left)]
        failed |= subprocess.run(ask).returncode
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
