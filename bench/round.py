"""The benchmark of every merge: the cases of bench/cases.py with their time, peak
memory and error, and what got worse since an earlier round.

    python bench/round.py run --lock ~/a40.lock --against bench/rounds/<earlier>.jsonl
    python bench/round.py run ... --before EARLIER/src   # what looks slower again
    python bench/round.py compare bench/rounds/<earlier>.jsonl bench/rounds/<this>.jsonl
    python bench/round.py run --device cpu --small --only normal     # a try

``run`` writes bench/rounds/<commit>.jsonl, a line a case; ``--src`` measures
another copy of the code with these cases.  Every case runs in ``--turns``
processes, all cases once and then all again, so that what the card does otherwise
at some moment does not hit both.  The lock is given back every minute.

ms           the best call of all processes, an iteration for solves
runs         the best call of each process
spread       how far those are apart, or half of a process's calls if that is more
peak_mib     what PyTorch adds in a call beside all that is there before it, its result
             included; not the work space kernels ask the driver for (own_mib has it)
held_mib     what the operator keeps on the card between calls beside the user's data: a
             Toeplitz function, for one.  Two ways are compared by the sum of both: one
             that keeps nothing may take more in a call and yet need less
setup_mib    the peak of making the operator and of its first call, beside the data
reserved_mib the most PyTorch took from the card, the user's data included: grows where
             an array is taken twice because a freed one was cut up
own_mib      the most the whole process had of the card, plans and CUDA's own included,
             by the driver's list of processes (rounds to 8789f1d: ``card_mib``, all
             programs together, which moved by 270 MiB with a service of the server)
error        relative, against ``reference``
sketch       64 random sums of the result: the distance between those of two rounds is
             that of their images, to some 10 %
noise        the same distance between two processes of one round

A case without a reference (training) has got worse if its result moved by more than
1e-2.  Where the result got worse, less time or memory is not listed as better.

The peak of a call or what is kept is worse only where their sum is larger too: what
only moved from one to the other is listed under "Also".

A time counts as slower beyond 3 % and beyond twice the spread of either round.  With
``--before`` (the ``src`` of the earlier code) such a case then runs in turns with the
earlier code, now, on the same card, and only that decides.
"""

import argparse
import ctypes
import json
import math
import os
import pathlib
import subprocess
import sys
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src" / "tests")]
MIB = 2**20
#: Below these a change is not reported: relative, and in ms, MiB or as an error.
SLOWER, LARGER, WORSE = (0.03, 0.02), (0.03, 4), (0.02, 1e-6)
MOVED = 1e-4
IN_ALL = ("peak_mib", "held_mib")
OTHER = 1e-2  # for a case without an error; training moves by 1e-3 between rounds
MEMORY = ("peak_mib", "held_mib", "setup_mib", "reserved_mib", "own_mib")


# --- one case, in a process of its own ---


def sketch(x, size: int = 64) -> list[float]:
    """``size`` sums over the entries, each entry in one of them and with a random sign,
    both by a hash of its index: ``|S x - S y|`` is ``|x - y|`` on average."""
    import torch

    x = x.detach().flatten()
    x = torch.view_as_real(x) if x.is_complex() else x[:, None]
    out = torch.zeros(size, x.shape[1], dtype=torch.float64, device=x.device)
    for first in range(0, len(x), 1 << 24):
        part = x[first : first + (1 << 24)].double()
        h = torch.arange(first, first + len(part), device=x.device)
        for _ in range(2):  # the mixing steps of a 32-bit hash
            h = ((h >> 16) ^ h) * 0x45D9F3B & 0xFFFFFFFF
        h = (h >> 16) ^ h
        sign = 1.0 - 2.0 * ((h >> 8) & 1)
        out.index_add_(0, h % size, part * sign[:, None])
    return [float(f"{v:.9g}") for v in out.flatten().tolist()]


def distance(a: list[float], b: list[float]) -> float:
    return math.dist(a, b) / (math.hypot(*b) or 1.0)


class _Process(ctypes.Structure):  # nvmlProcessInfo_v2_t
    _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong)]
    _fields_ += [("instance", ctypes.c_uint), ("compute", ctypes.c_uint)]


class Own:
    """The most this process had of the card, asked of the driver over and over.  Not
    what is gone from the card: other programs come and go there."""

    def __init__(self) -> None:
        self.most, self.done = 0, threading.Event()
        self.thread = threading.Thread(target=self._watch, daemon=True)
        try:
            import torch

            self.ml = ctypes.CDLL("libnvidia-ml.so.1")
            self.at = ctypes.c_void_p()
            name = f"GPU-{torch.cuda.get_device_properties(0).uuid}".encode()
            find = self.ml.nvmlDeviceGetHandleByUUID
            if self.ml.nvmlInit_v2() or find(name, ctypes.byref(self.at)):
                return
            self.now()
        except (AttributeError, OSError):  # no such library, or an old one
            return
        self.thread.start()

    def now(self) -> int:
        """Bytes, 0 where the driver does not say."""
        rows, count = (_Process * 256)(), ctypes.c_uint(256)
        ask = self.ml.nvmlDeviceGetComputeRunningProcesses_v3
        if ask(self.at, ctypes.byref(count), rows):
            return 0
        mine = [p.used for p in rows[: count.value] if p.pid == os.getpid()]
        return sum(used for used in mine if used < 2**63)  # all ones: not known

    def _watch(self) -> None:
        while not self.done.wait(1e-3):
            self.most = max(self.most, self.now())

    def stop(self) -> float:
        """MiB, 0 where it is not known."""
        self.done.set()
        if self.thread.is_alive():
            self.thread.join()
        return self.most / MIB


def measure(name: str, device: str, small: bool, seconds: float) -> dict:
    import contextlib

    import mrlang as mr
    import torch
    from card_memory import host_peak, peak
    from cases import CASES

    case = CASES[name].small() if small else CASES[name]
    card = device == "cuda"
    wait = torch.cuda.synchronize if card else lambda: None
    held = torch.cuda.memory_allocated if card else lambda: 0
    row = {"case": name}
    data = case.data(device)
    wait()
    if card:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        watch = Own()
    start = held()
    given = mr.memory(budget=case.budget) if case.budget else contextlib.nullcontext()
    with given:
        begun = time.perf_counter()
        run = case.build(data)
        run.apply()
        wait()
        row["setup_s"] = round(time.perf_counter() - begun, 2)
        if card:
            row["setup_mib"] = round((torch.cuda.max_memory_allocated() - start) / MIB)
            row["held_mib"] = round((held() - start) / MIB)
            pool = torch.cuda.max_memory_reserved()  # ``peak`` counts from zero again
        taken = peak(run.apply)[0] if card else host_peak(run.apply)
        row["peak_mib"] = round(taken, 1)
        if card:  # before the timed calls: asking the driver could slow them
            pool = max(pool, torch.cuda.max_memory_reserved())
            row["reserved_mib"] = round(pool / MIB)
            own = round(watch.stop())
            row |= {"own_mib": own} if own else {}
        times: list[float] = []
        while len(times) < 3 or (sum(times) < seconds and len(times) < 50):
            begun = time.perf_counter()
            run.apply()
            wait()
            times.append(time.perf_counter() - begun)
        x = run.apply()
    if card:
        clock = asked("--query-gpu=clocks.sm", "--id=0")
        row |= {"clock_mhz": int(clock)} if clock.isdigit() else {}
    times = sorted(1e3 * t / case.iters for t in times)
    middle = times[len(times) // 2]
    row |= {"ms": times[0], "calls": len(times), "within": middle / times[0] - 1}
    row["sketch"] = sketch(x)
    row["error"] = run.error(x) if run.error else None
    row["card"] = torch.cuda.get_device_name() if card else mr.cpu_level()
    return row


# --- all of them ---


def asked(*what: str) -> str:
    """What nvidia-smi says, nothing where there is none."""
    ask = ["nvidia-smi", *what, "--format=csv,noheader,nounits"]
    try:
        return subprocess.run(ask, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def commit_of(src: pathlib.Path) -> str:
    """The commit a copy was made of (its COMMIT file), or that of the repository."""
    file = src.parent / "COMMIT"
    if file.exists():
        return file.read_text().strip()[:8]
    ask = ["git", "-C", str(src), "describe", "--always", "--dirty", "--abbrev=8"]
    ask += ["--exclude", "*"]
    return subprocess.run(ask, capture_output=True, text=True).stdout.strip()


def one(name: str, a, src: pathlib.Path, lock) -> dict:
    """``measure`` in a process that has the card for itself."""
    command = [sys.executable, "-u", __file__, "one", name, "--device", a.device]
    command += ["--seconds", str(a.seconds)] + ["--small"] * a.small
    env = os.environ | {"PYTHONPATH": str(src), "MRLANG_WISDOM": "0"}
    lock.take()
    try:
        done = subprocess.run(
            command, capture_output=True, text=True, env=env, timeout=a.limit
        )
    except subprocess.TimeoutExpired:
        return {"case": name, "failed": f"took more than {a.limit} s"}
    finally:
        lock.give()
    for line in reversed(done.stdout.splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    said = [s for s in done.stderr.splitlines() if s.strip()][-1:] or ["no output"]
    return {"case": name, "failed": f"exit {done.returncode}: {said[0][:200]}"}


def joined(rows: list[dict], commit: str, small: bool) -> dict:
    """The processes of one case as a line."""
    from cases import CASES

    case = CASES[rows[0]["case"]]
    out = {"case": case.name, "commit": commit}
    good = [r for r in rows if "failed" not in r]
    if len(good) < len(rows):
        out["failed"] = next(r["failed"] for r in rows if "failed" in r)
    if not good:
        return out
    ms = [r["ms"] for r in good]
    best = min(good, key=lambda r: r["ms"])
    out |= {"card": best["card"], "ms": round(min(ms), 4), "of": case.whole}
    out["runs"] = [round(v, 4) for v in ms]
    apart = max(ms) / min(ms) - 1
    out["spread"] = round(max(apart, *(r["within"] for r in good)), 4)
    for key in (*MEMORY, "setup_s", "clock_mhz"):
        if any(key in r for r in good):
            out[key] = max(r[key] for r in good if key in r)
    out |= {"error": best["error"], "reference": case.reference}
    out["noise"] = max(distance(r["sketch"], good[0]["sketch"]) for r in good)
    out["sketch"] = good[0]["sketch"]
    return out | ({"small": True} if small else {})


class Lock:
    """The lock file of the card, as flock(1) takes it.  Processes follow each other
    under it for up to ``HOLD`` seconds; then it is free for a moment for others."""

    HOLD = 60

    def __init__(self, path) -> None:
        self.file, self.since = path and open(path.expanduser(), "a"), None
        self.held = 0.0

    def take(self) -> None:
        if self.file and self.since is None:
            import fcntl  # not on Windows

            fcntl.flock(self.file, fcntl.LOCK_EX)
            self.since = time.monotonic()

    def give(self, now: bool = False) -> None:
        if self.since and (now or time.monotonic() - self.since > self.HOLD):
            import fcntl

            fcntl.flock(self.file, fcntl.LOCK_UN)
            self.held += time.monotonic() - self.since
            self.since = None
            time.sleep(0 if now else 2)


def others(lock) -> None:
    """Says who else is on the card: the times are then not to be trusted."""
    said = asked("--query-compute-apps=pid,name")
    if said:
        print(f"# on the card before the start: {said.replace(chr(10), '; ')}")
        if not lock:
            print("# and no --lock was given")


def run(a) -> int:
    from cases import CASES

    names = [n for n in CASES if not a.only or any(w in n for w in a.only)]
    commit = commit_of(a.src)
    out = a.out or HERE / "rounds" / f"{commit}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.device == "cuda":
        others(a.lock)
    lock = Lock(a.lock)
    # Some cases again: the others of that commit stay.
    kept = read(out) if a.only and out.exists() else {}
    begun, rows = time.time(), {n: [] for n in names}
    for turn in range(a.turns):
        for name in names:
            row = one(name, a, a.src, lock)
            rows[name].append(row)
            said = row.get("failed") or f"{row['ms']:.2f} ms, {row['peak_mib']:.0f} MiB"
            print(f"# {turn + 1}/{a.turns} {name}: {said}", flush=True)
            made = [joined(r, commit, a.small) for r in rows.values() if r]
            kept |= {r["case"]: r for r in made}
            found = [kept[n] for n in CASES if n in kept]
            out.write_text("".join(json.dumps(r) + "\n" for r in found))
    lock.give(now=True)
    took = f"{time.time() - begun:.0f} s, {lock.held:.0f} of them under the lock"
    print(f"# {took}, {out}")
    if not a.against:
        return any("failed" in r for r in found)
    old, new = read(a.against), read(out)
    whole = new
    if a.only:
        old, new = ({n: r[n] for n in names if n in r} for r in (old, new))
    if a.before:
        for name in slower(old, new):
            pairs = [
                (one(name, a, a.before, lock), one(name, a, a.src, lock))
                for _ in range(3)
            ]
            ms = [
                [r["ms"] for r in side if "ms" in r]
                for side in zip(*pairs, strict=True)
            ]
            if all(ms):
                new[name]["again"] = [round(min(m), 4) for m in ms]
                new[name]["again_spread"] = round(
                    max(max(m) / min(m) - 1 for m in ms), 4
                )
        out.write_text("".join(json.dumps(r) + "\n" for r in whole.values()))
    lock.give(now=True)
    return report(old, new)


# --- two rounds ---


def read(path) -> dict:
    lines = pathlib.Path(path).read_text().splitlines()
    return {r["case"]: r for r in map(json.loads, filter(None, lines))}


def beyond(before, after, least) -> bool:
    """Whether a number grew by more than a share and an amount."""
    share, amount = least
    return after - before > max(share * before, amount)


def times(old: dict, new: dict) -> tuple[float, float, float]:
    """ms before and after, and the share that is noise."""
    if "again" in new:  # both of the same moment
        return *new["again"], max(SLOWER[0], 2 * new["again_spread"])
    return old["ms"], new["ms"], max(SLOWER[0], 2 * old["spread"], 2 * new["spread"])


def both(old: dict, new: dict) -> list[str]:
    return [n for n in new if n in old and "ms" in old[n] and "ms" in new[n]]


def slower(old: dict, new: dict) -> list[str]:
    found = []
    for name in both(old, new):
        before, after, noise = times(old[name], new[name])
        if beyond(before, after, (noise, SLOWER[1])):
            found.append(name)
    return found


def report(old: dict, new: dict) -> int:
    """What changed, the bad first.  1 if something got worse, else 0."""
    cards = {r["card"] for rows in (old, new) for r in rows.values() if "card" in r}
    if len(cards) > 1:
        print(f"Not the same card, times do not compare: {', '.join(sorted(cards))}\n")
    if (
        len(
            {
                bool(r.get("small"))
                for rows in (old, new)
                for r in rows.values()
                if "ms" in r
            }
        )
        > 1
    ):
        raise SystemExit("one of the rounds is of small grids")
    worse, better, other = [], [], []
    for name, r in new.items():
        if "failed" in r:
            worse.append(f"{name} FAILED: {r['failed']}")
        if name not in old:
            other.append(f"{name}: new, nothing to compare with")
    worse += [f"{name}: no longer there" for name in old if name not in new]
    for name in both(old, new):
        was, now = old[name], new[name]
        # The result first: how fast a worse one comes is no gain.
        far = distance(now["sketch"], was["sketch"])
        differs = f"{name}: the result differs by {far:.1e}"
        wrong = False
        known = was["error"] is not None and now["error"] is not None
        if known:
            text = f"{name}: error {was['error']:.3g} to {now['error']:.3g}"
            text += f" (against {now['reference']})"
            # Not a number is worse than any number.
            wrong = not now["error"] <= was["error"] + max(
                WORSE[0] * was["error"], WORSE[1]
            )
            if wrong:
                worse.append("less accurate  " + text)
            elif beyond(now["error"], was["error"], WORSE):
                better.append("more accurate  " + text)
        if not known and not far <= OTHER:
            wrong = True
            worse.append(f"another result  {differs}, and nothing tells which is right")
        elif not far <= max(MOVED, 5 * was["noise"], 5 * now["noise"]):
            other.append(differs)
        gains = [] if wrong else better
        before, after, noise = times(was, now)
        text = f"{name}: {before:.2f} to {after:.2f} ms"
        text += f" ({100 * (after / before - 1):+.0f} %, noise {100 * noise:.0f} %)"
        text += ", timed in turns" if "again" in now else ""
        peaks = f"; peak {was['peak_mib']:.0f} to {now['peak_mib']:.0f} MiB"
        if beyond(before, after, (noise, SLOWER[1])):
            worse.append("slower  " + text + peaks)
        elif beyond(after, before, (noise, SLOWER[1])):
            gains.append("faster  " + text + peaks)
        more = needs(now) - needs(was)
        for key in MEMORY:
            if key in was and key in now:
                text = f"{name}: {key[:-4]} {was[key]:.0f} to {now[key]:.0f} MiB"
                if beyond(was[key], now[key], LARGER):
                    if key in IN_ALL and not beyond(was[key], was[key] + more, LARGER):
                        text += f", in all {needs(was):.0f} to {needs(now):.0f}"
                        other.append(text)
                    else:
                        worse.append("larger  " + text)
                elif beyond(now[key], was[key], LARGER):
                    gains.append("smaller " + text)
    for title, lines in (("Worse", worse), ("Better", better), ("Also", other)):
        if lines:
            print(f"{title}:", *lines, sep="\n  ")
    if not worse:
        print("Nothing got worse.")
    table(old, new)
    return int(bool(worse))


def needs(row: dict) -> float:
    """MiB beside the user's data while a call runs."""
    return sum(row.get(key, 0) for key in IN_ALL)


def memory(row: dict) -> str:
    return f"{row['peak_mib']:.0f} + {row.get('held_mib', 0):.0f}"


def table(old: dict, new: dict) -> None:
    limits = HERE / "limits.jsonl"  # counted without a card, by bench/limits.py
    least = read(limits) if limits.exists() else {}
    print("\n| case | ms before | ms | noise | peak + held, MiB before "
          "| peak + held, MiB | process, MiB | error | ms / least ms |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|---|")
    for name, now in new.items():
        if "ms" not in now:
            continue
        was, bound = old.get(name, {}), least.get(name, {}).get("least_ms")
        cells = [name, f"{was['ms']:.2f}" if "ms" in was else "", f"{now['ms']:.2f}"]
        cells += [f"{100 * now['spread']:.1f} %"]
        cells += [memory(was) if "ms" in was else ""]
        cells += [memory(now), str(now.get("own_mib", ""))]
        if now["error"] is not None:
            cells += [f"{now['error']:.2g}"]
        else:
            far = distance(now["sketch"], was["sketch"]) if "ms" in was else None
            cells += ["" if far is None else f"({far:.1e} from before)"]
        cells += [f"{now['ms'] / bound:.1f}" if bound else ""]
        print("| " + " | ".join(cells) + " |")


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="what", required=True)
    r, o = sub.add_parser("run"), sub.add_parser("one")
    c = sub.add_parser("compare")
    for q in (r, o):
        q.add_argument("--device", default="cuda")
        q.add_argument("--small", action="store_true", help="small grids, for a try")
        q.add_argument("--seconds", type=float, default=2, help="of timed calls")
    o.add_argument("name")
    r.add_argument("--only", nargs="+", help="cases whose name has one of these in it")
    r.add_argument("--turns", type=int, default=2, help="processes a case")
    r.add_argument(
        "--lock",
        type=pathlib.Path,
        help="taken as by flock(1), given back every minute",
    )
    r.add_argument("--limit", type=int, default=180, help="seconds a process may take")
    r.add_argument("--src", type=pathlib.Path, default=HERE.parent / "src")
    r.add_argument("--out", type=pathlib.Path)
    r.add_argument("--against", type=pathlib.Path, help="an earlier round")
    r.add_argument("--before", type=pathlib.Path, help="the src of its code")
    c.add_argument("old", type=pathlib.Path)
    c.add_argument("new", type=pathlib.Path)
    a = p.parse_args()
    if a.what == "one":
        print(json.dumps(measure(a.name, a.device, a.small, a.seconds)))
        return 0
    return run(a) if a.what == "run" else report(read(a.old), read(a.new))


if __name__ == "__main__":
    sys.exit(main())
