"""Random products, solves and gradients on a card, at sizes its kernels are for.

``test_random_encodings.py`` and ``test_random_solves.py`` draw a few places an axis,
for which a card has hardly a kernel, and ran on processors: the ninth round passed
them and gave images of zeros on every card, as the driver had refused its kernels for
slices.

Here the same written-out sums, in double precision by ``torch.fft`` on the card, and
the same solvers and networks meet slices, cine, stacks of stars, waves and volumes,
with lengths, coils and coefficients on both sides of what each kernel takes::

    python random_on_card.py                        # the fixed ones: every round
    python random_on_card.py 1000 100000 --minutes 60 --lock ~/a40.lock   # a night
    python random_on_card.py 1234                   # one case again

Beside wrong numbers a case fails where the driver reports an error, which is how it
refuses a kernel, and where a line kernel hands its product to the slower plain one.
The exit code is 1 if anything failed.  ``--device cpu`` tries the cases on small grids.
"""

import argparse
import collections
import ctypes
import os
import pathlib
import random
import re
import subprocess
import sys
import tempfile
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
if __name__ == "__main__":
    # The driver writes every error of a call here (CUDA's error log management); it
    # reads the name as it starts.
    LOG = os.path.join(tempfile.mkdtemp(prefix="mrlang-"), "driver.log")
    os.environ["CUDA_LOG_FILE"] = LOG
    # The formulas choose, not a trial: a case takes the same kernels every time.
    os.environ.setdefault("MRLANG_WISDOM", "0")

import torch  # noqa: E402

sys.path.insert(0, str(HERE))
import test_random_encodings as encodings  # noqa: E402
import test_random_solves as solves  # noqa: E402

DEVICE = "cuda"
#: Also test thin volumes, coils as kernels with unsupported lengths or ranks,
#: and packed readout weights when plane callbacks are disabled (700652).
FIXED = [*range(72), 615166, 615164, 700043, 700652]
#: Cases that were wrong with a switch only, right without it.  A library reads its
#: switches once, so each runs in a process of its own.
SWITCHED = {700652: {"MRLANG_PLANES": "0"}}
KINDS = ["slices", "cine", "volume", "stack", "lines", "basis", "cine", "radial"]
KINDS += ["slices", "wave", "lines", "coefficients", "shots", "stack", "volume", "flat"]

#: Lengths the card's own transform takes: a power of two, and that by an odd factor of
#: one stage, of two and of three.
TAKEN = [16, 32, 64, 128, 256, 48, 80, 96, 112, 160, 192, 224, 240, 144, 208, 176, 180]
TAKEN += [250, 336, 384, 320, 210, 270]
#: Odd ones, and those with a prime that is too long: other kernels, or cuFFT.
OTHERS = [33, 45, 65, 74, 82, 129, 135, 172, 231, 255, 257, 262]
#: Entries of all coils and frames together, in double precision, and the exponentials
#: of samples off the grid: how many are aimed at, and the most where one spoke is more
#: than that (4 GiB, and three times as much while they are made).
MOST, EXPONENTIALS, LARGEST = 1 << 23, 1 << 25, 1 << 28


def draw(seed):
    """A case, as ``test_random_encodings.draw`` gives it, on the card."""
    r, g = random.Random(-seed - 1), torch.Generator().manual_seed(seed)
    of = {"dtype": torch.float64, "generator": g}

    def cplx(*shape):
        return torch.randn(*shape, dtype=torch.complex128, generator=g)

    def unit(*shape):
        return torch.polar(torch.ones(shape).double(), 6 * torch.rand(*shape, **of))

    small = 8 if DEVICE == "cpu" else 1
    what = KINDS[seed % len(KINDS)]

    def length(most, least=8):
        fits = TAKEN if r.random() < 0.8 else OTHERS
        fits = [n for n in fits if least <= n <= most] or [least]
        return max(4, r.choice(fits) // small)

    planar = what in ("cine", "flat")
    # Few items leave a card half empty and many fill it, which is another kernel.
    count = r.choice([1, 2, 3, 6, 12, 24, 40])
    coils = r.choice([1, 2, 4, 5, 8, 8, 12, 17, 33])
    rank = r.choice([1, 2, 3, 4, 4, 6, 8, 9])
    frames = 1
    if planar:
        n = (length(384), length(384))
    elif what == "slices":  # alike along z: a volume that is one slice after the other
        n = (count, length(256), length(256))
    elif what == "stack":
        n = (r.choice([2, 4, 6, 12, 15, 16]), length(128), length(128))
    elif what == "coefficients":  # up to 16 meet in a block
        n, rank = (length(32), length(48), length(48)), r.choice([12, 16, 17])
    else:
        n = tuple(length(128) for _ in range(3))
    if r.random() < 0.25 and len(n) == 3:
        n = n[1:] + n[:1] if r.random() < 0.5 else (n[0], n[2], n[2])
    a, at = {}, {"what": what, "spatial": n, "kind": "mask", "sets": 0}
    d, basis = len(n), []
    if what == "cine":
        frames, basis = count, [None]
    elif what in ("basis", "coefficients", "flat") or (
        what in ("stack", "radial", "shots") and r.random() < 0.6
    ):
        frames = rank + r.choice([0, 1, 4])
        B = cplx(frames, rank) if r.random() < 0.2 else cplx(frames, rank).real
        basis = [torch.linalg.qr(B)[0].T.contiguous().resolve_conj()]
    points = max(frames, 1)
    for v in n:
        points *= v
    while coils > 1 and coils * points > MOST // small:
        coils //= 2
    while points > MOST // small and max(n) > 16:  # the longest is halved
        long = n.index(max(n))
        n = (*n[:long], n[long] // 2, *n[long + 1 :])
        points = max(frames, 1) * int(torch.tensor(n).prod())
    if what in ("stack", "radial"):  # one spoke of 32 samples, in every slice

        def least():
            return points * 32 * (n[0] if what == "stack" else 1)

        while least() > LARGEST // small and max(n) > 16:
            long = n.index(max(n))
            n = (*n[:long], n[long] // 2, *n[long + 1 :])
            points = max(frames, 1) * int(torch.tensor(n).prod())
    at["spatial"] = n
    lead = [len(B) if B is not None else frames for B in basis]
    at["image"], at["single"] = (*lead, *n), basis != [] and basis != [None]
    at["same"] = same = r.random() < 0.2
    a["basis"] = basis

    def patterns(make):
        each = [make() for _ in range(frames if not same else 1)]
        each = each * (frames // len(each))
        return torch.stack(each) if basis else each[0]

    at["kernels"] = what != "slices" and r.random() < 0.25
    size = tuple(min(v, r.choice([3, 6, 12, 24])) for v in n) if at["kernels"] else n
    a["maps"] = cplx(coils, *size)
    at["samples"] = n
    if what == "wave":
        at["kind"] = "wave"
        at["readout"] = r.choice([n[-1], 2 * n[-1], 3 * n[-1], n[-1] + 16])
        a["psf"] = unit(*n[:-1], at["readout"])
        at["samples"] = (*n[:-1], at["readout"])
    if what in ("stack", "radial"):
        at["kind"], at["fine"] = "traj", True
        at["toeplitz"] = r.choice([True, True, "sets", "lines", "grid", False])
        read = r.choice([16, 32])
        room = EXPONENTIALS // small // (int(torch.tensor(n).prod()) * frames * read)
        spokes = max(1, min(room // (n[0] if what == "stack" else 1), 24))
        along = (torch.arange(read).double() + 0.5) / read - 0.5

        def tracks():
            axes = torch.tensor([v - 0.1 for v in reversed(n)]).double()
            if what == "radial":
                way = torch.nn.functional.normalize(torch.randn(spokes, d, **of), dim=1)
                return along[:, None] * way[:, None] * axes
            way = 6.3 * torch.rand(spokes, 1, **of)
            k = along[:, None] * torch.stack([way.cos(), way.sin()], -1) * axes[:2]
            z = torch.arange(n[0]).double().repeat_interleave(spokes) - n[0] // 2
            z = z[:, None, None].expand(-1, read, 1)
            return torch.cat([k.repeat(n[0], 1, 1), z], -1)

        a["traj"] = patterns(tracks)
        at["samples"] = tuple(a["traj"].shape[-3:-1])
        if r.random() < 0.5:
            same_ = a["traj"].shape[:-1]
            a["weights"] = 0.5 + torch.rand(*same_, **of)
    elif what == "shots":
        at["kind"], p = "positions", r.choice([2, 3])
        many = int(torch.tensor(n[:p]).prod())
        shots = max(1, many // r.choice([2, 4, 9]))

        def places():
            flat = torch.randperm(many, generator=g)[:shots]
            return torch.stack(torch.unravel_index(flat, n[:p]), -1)

        a["positions"] = patterns(places)
        at["samples"] = (shots, *n[p:])
    else:
        # Points, lines along the readout, or every so many lines.
        way = r.choice(["points", "lines", "regular"])
        way = "lines" if what in ("lines", "wave") else way
        shape = [*n[:-1], n[-1] if way == "points" else 1]
        if what == "slices":
            shape[0] = 1
        step = [r.choice([1, 2, 3, 4]) if v > 4 else 1 for v in shape]

        def pattern():
            if way != "regular":
                return (torch.rand(*shape, **of) < 0.4).double()
            p = torch.zeros(*shape).double()
            p[tuple(slice(r.randrange(s), None, s) for s in step)] = 1
            return p

        a["mask"] = patterns(pattern)
    if at["kind"] != "wave" and r.random() < 0.15:
        a["phase"] = unit(*n)
    at["half"] = not at["kernels"] and r.random() < 0.15
    at["form"], at["budget"] = "auto", None
    if r.random() < 0.2:
        at["budget"] = r.choice([2.0, 8.0]) * coils
    at["lines"] = r.choice(["", "", "", "", "1", "0"])
    at["places"] = r.choice(["", "", "", "0", "1", "2"])
    at["short"] = r.choice(["", "", "", "0", "1"])
    at["threads"], at["scattered"], at["together"] = 4, None, None
    there = {k: v.to(DEVICE) for k, v in a.items() if k != "basis"}
    there["basis"] = [None if B is None else B.to(DEVICE) for B in basis]
    return at, there


# --- what the numbers do not show -----------------------------------------------------


def faults(log: str) -> list[str]:
    """The errors in the driver's ``log``, each once, without what it says of a healthy
    run: a thread that asks whether it has a card yet, and routines inside a kernel
    (their names begin with $), which are looked up as if they were kernels."""
    # Long lines are cut with their end, and the next one follows at once.
    lines = re.split(r"(?=\[\d\d:\d\d:\d\d\.\d+\]\[\d+\])", log)
    said = [line.split("]", 2)[1:] for line in lines if line.count("]") > 1]
    asked, out = "from cuCtxGetDevice", {}
    for at, (thread, text) in enumerate(said):
        later = [t for who, t in said[at + 1 :] if who == thread][:1]
        if asked in text or "Kernel ($" in text:
            continue
        if "No CUDA context is current" in text and later and asked in later[0]:
            continue
        out[text.replace("[CUDA][E]", "").strip()] = True
    return [*out]


class Driver:
    """The errors that the card's driver reported since the last look."""

    def __init__(self):
        self.read = 0

    def said(self) -> list[str]:
        if not os.path.exists(LOG):
            return []
        with open(LOG, errors="replace") as f:
            f.seek(self.read)
            new = f.read()
            self.read = f.tell()
        return faults(new)

    def proved(self) -> bool:
        """Whether it reports a kernel that it refuses: one that is no kernel."""
        torch.zeros(1, device="cuda")
        self.said()
        cuda, module = ctypes.CDLL("libcuda.so.1"), ctypes.c_void_p()
        text = b".version 6.0\n.target sm_60\n.address_size 64\nnot a kernel\n\0"
        code = cuda.cuModuleLoadData(ctypes.byref(module), text)
        return code != 0 and bool(self.said())


def handed_over():
    """How often a line kernel ran, and how often the plain one in its place."""
    from mrlang import _runtime

    return _runtime.LINE_CALLS["fused"], _runtime.LINE_CALLS["plain"]


def not_taken(at) -> str:
    """Why no line kernel takes a case, so that the plain one is right: a length that
    none transforms, such as 82 = 2 x 41, or more coefficients than meet in a block."""
    from mrlang import _runtime

    lengths = {*at["spatial"], at.get("readout", at["spatial"][-1])} - {1}
    if long := sorted(n for n in lengths if not _runtime.transforms(n)):
        return f"lengths {long}"
    rank = at["image"][0] if len(at["image"]) > len(at["spatial"]) else 1
    many = at["single"] and rank > 16  # MRLANG_LINES_MOST
    return f"{rank} coefficients" if many else ""


class Turn:
    """The card for ourselves, for some cases of a minute together: others wait for it
    too, and every turn is another wait."""

    def __init__(self, lock):
        self.lock, self.file, self.since = lock, None, 0.0

    def take(self):
        if self.lock and self.file is None:
            import fcntl  # not on Windows

            self.file = open(os.path.expanduser(self.lock), "a")
            fcntl.flock(self.file, fcntl.LOCK_EX)
            self.since = time.time()

    def give(self, least=0.0):
        if self.file is not None and time.time() - self.since >= least:
            torch.cuda.empty_cache()
            self.file.close()
            self.file = None


def lacking(seed):
    """The switches of a case that this process was not started with."""
    asked = SWITCHED.get(seed, {})
    return {k: v for k, v in asked.items() if os.environ.get(k) != v}


def switched(seed):
    """A case in a process that has its switches: whether it passed."""
    here = [sys.executable, os.path.abspath(__file__)]
    env = {**os.environ, **lacking(seed)}
    print(f"{seed} with {lacking(seed)}:", flush=True)
    run = [*here, str(seed), "--device", DEVICE]
    return subprocess.run(run, env=env).returncode == 0


def told(seed):
    """What a case that failed is.  This makes its reference again, for which the card
    may have no memory: that may be why it failed, and must not end the run."""
    try:
        return solves.told(seed, draw)
    except Exception as e:  # noqa: BLE001
        why = f"{type(e).__name__}: {str(e)[:200]}"
    try:
        return f"{encodings.said(seed, draw)} (its solve cannot be told, {why})"
    except Exception:  # noqa: BLE001
        return f"case {seed} cannot be told, {why}"


def off_by(seed):
    """Every number of a case that is further off than allowed."""
    parts = [("encoding", encodings.differences), ("solve", solves.gap)]
    at, a = draw(seed)
    entries = a["maps"].shape[0] * int(torch.tensor(at["image"]).prod())
    if seed % 3 == 0 and entries <= 1 << 19:  # by every array, one at a time
        parts.append(("gradient", encodings.gradients))
    wrong, says, seconds = {}, [], {}
    for name, part in parts:
        t = time.perf_counter()
        try:
            off, close, *more = part(seed, draw)
        except NotImplementedError as e:  # says that it does not exist
            says.append(f"{name}: {str(e)[:80]}")
            continue
        for k, v in off.items():
            if not v < close:
                wrong[f"{name} {k}"] = f"{v:.1e}, allowed {close:.0e}"
        for k, why in (more[0] if more else {}).items():
            if not why.startswith("NotImplementedError"):
                wrong[f"{name} {k}"] = why[:160]
        seconds[name] = round(time.perf_counter() - t, 1)
    if seed % 6 == 0:  # an implicit gradient against that of 40 to 150 steps
        t = time.perf_counter()
        far, most, how = solves.long_gap(seed, 2, sides=(64, 80, 96), device=DEVICE)
        if not far < most:
            wrong["gradient of a long solve"] = f"{far:.2f}, allowed {most:.2f}: {how}"
        seconds["long"] = round(time.perf_counter() - t, 1)
    return wrong, says, seconds


def main():
    global DEVICE
    parser = argparse.ArgumentParser(description="Random cases on a card.")
    parser.add_argument("seeds", nargs="*", type=int, help="one, or the first and end")
    parser.add_argument("--minutes", type=float, help="begin no case after so many")
    parser.add_argument("--lock", help="a file to lock, for a minute at a time")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()
    DEVICE = args.device
    seeds = range(*args.seeds) if len(args.seeds) == 2 else args.seeds or FIXED
    card, driver = DEVICE == "cuda", Driver()
    turn = Turn(args.lock if card else None)
    turn.take()
    if card and not driver.proved():
        sys.exit("the driver's errors cannot be read here: a refusal would go unseen")
    began, busy, done = time.time(), 0.0, 0
    failed, kernels = {}, collections.Counter()
    for seed in seeds:
        if args.minutes and time.time() - began > 60 * args.minutes:
            break
        turn.take()
        if lacking(seed):
            done += 1
            if not switched(seed):
                failed[seed] = "in a process of its own, above"
            continue
        fused, plain = handed_over()
        t, says, seconds = time.perf_counter(), [], {}
        try:
            wrong, says, seconds = off_by(seed)
        except Exception as e:  # noqa: BLE001
            last = traceback.extract_tb(e.__traceback__)[-1]
            where = f"{os.path.basename(last.filename)}:{last.lineno}"
            wrong = {type(e).__name__: f"{where} {str(e)[:200]}"}
        now, took = handed_over(), time.perf_counter() - t
        turn.give(60)
        fused, plain = now[0] - fused, now[1] - plain
        for line in driver.said()[:3] if card else ():
            wrong[f"driver {len(wrong)}"] = line[:200]
        if card and plain:
            handed = f"{plain} products to the plain kernel, {fused} not"
            if others := not_taken(draw(seed)[0]):
                says = [*says, f"({handed}: {others})"]
            else:
                wrong["handed over"] = handed
        what = KINDS[seed % len(KINDS)]
        kernels[what] += fused
        done += 1
        busy += took
        print(f"{seed} {what} {took:.1f} s {seconds} {fused} by line kernels", *says)
        if wrong:
            failed[seed] = wrong
            print("  FAILED", wrong, "\n  ", told(seed))
        sys.stdout.flush()
    turn.give()
    never = [k for k in dict.fromkeys(KINDS) if card and done >= 72 and not kernels[k]]
    if never:
        failed["kernels"] = f"no line kernel ran for {', '.join(never)}"
        print("FAILED", failed["kernels"])
    if card:
        print(f"{torch.cuda.max_memory_allocated() >> 20} MiB at most")
    print(f"{done} cases in {busy / 60:.1f} minutes, {len(failed)} failed: {[*failed]}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
