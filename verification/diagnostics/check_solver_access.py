"""Check CPU solver image accesses with Valgrind Lackey and Lean."""

import argparse
import subprocess
import tempfile
from itertools import combinations
from pathlib import Path


def check(ok, *message):
    if not ok:
        raise AssertionError(message)


def parse(text):
    parts = text.splitlines()
    base, room, stride, pad, size, tag = map(int, parts[0].split()[1:])
    check(size == 8, "expected complex64")
    cases = []
    for line in parts[1:]:
        kind, *fields = line.split()
        if kind == "case":
            number, n, start, apart, donated, inverse, fail, seg, count, total = map(
                int, fields
            )
            check(number == len(cases), "case order")
            steps, events, lives = [], [], {}
            cases.append(
                (
                    n * size,
                    start,
                    apart,
                    donated,
                    inverse,
                    fail,
                    seg,
                    count,
                    total,
                    steps,
                    events,
                    lives,
                )
            )
        elif kind == "event":
            events.append(list(map(int, fields)))
        elif kind == "life":
            v, *row = map(int, fields)
            check(v not in lives, "duplicate lifetime")
            lives[v] = tuple(row)
        else:
            at, name, *indices = fields
            check(kind == "step" and int(at) == len(steps), "step order")
            steps.append((name, *map(int, indices)))
    check(len(cases) == 24, "incomplete metadata")
    return (base, room, stride, pad, tag), cases


def records(lines, addresses):
    base, room, stride, pad, tag = addresses
    seen = None
    for line in lines:
        if line[:2] not in (b" L", b" M", b" S"):
            continue
        item, num = line[3:].split(b",")
        address = int(item, 16)
        n = int(num)
        if tag <= address < tag + 64:
            check(line[1:2] == b"S" and n == 1, "unexpected marker", line)
            at = address - tag
            if at == 0:
                check(seen is None, "nested trace")
                seen = []
            elif at == 1:
                check(seen is not None, "missing start")
                yield seen
                seen = None
            else:
                check(seen is not None, "marker outside trace", line)
                seen.append(at)
        elif seen is not None and address < base + room and address + n > base:
            cell, off = divmod(address - base, stride)
            seen.append((chr(line[1]), cell, off - pad, n))
    check(seen is None, "missing end")


def covers(events, length, count):
    masks = {}
    for event in events:
        if isinstance(event, int):
            continue
        kind, cell, off, n = event
        check(
            0 <= cell < count and 0 <= off <= off + n <= length,
            "storage overrun",
            event,
            length,
            count,
        )
        for action in "LS" if kind == "M" else kind:
            key = action, cell
            masks[key] = masks.get(key, 0) | (((1 << n) - 1) << off)
    for key, mask in masks.items():
        check(
            mask == (1 << length) - 1,
            "incomplete byte coverage",
            key,
            mask.bit_count(),
            length,
        )
    return set(masks)


def expected(loads, stores):
    return {("L", i) for i in loads} | {("S", i) for i in stores}


def verify(case, events):
    (
        length,
        start,
        apart,
        donated,
        inverse,
        fail,
        seg,
        count,
        total,
        steps,
        events_meta,
        lives,
    ) = case
    check(total == len(steps) == len(events_meta), "missing steps")
    check(set(lives) == {v for row in events_meta for v in row}, "missing lifetime")
    for step, ids in zip(steps, events_meta, strict=True):
        kind, out, *inputs = step
        slots = [lives[v][3] for v in ids]
        want = [0, 1, 2, 3] if kind == "solve" else [*inputs, out]
        check(slots == want, "event to physical slot", slots, want)
    actual = covers(events, length, count)

    def require(seq, want, what):
        got = covers(seq, length, count)
        check(got == want, what, case, got - want, want - got)

    # The actual SCALE program reads exactly the named image, writes
    # only its output and cannot dereference staged X during the normal.
    # The preconditioner requires R to be available to the operator.
    calls = [(4, 0 if start and not apart else 2, 3)]
    if not fail:
        if inverse:
            calls.append((6, 1, 3))
        if start:
            calls.append((4, 2, 3))
        for kind, out, *inputs in steps:
            if kind == "run":
                calls.append((8, inputs[0], out))
    tags = [(i, x) for i, x in enumerate(events) if isinstance(x, int) and x < 16]
    check(len(tags) == 2 * len(calls) - fail, "call count", case, tags)
    for j, (tag, x, y) in enumerate(calls):
        pos, at = tags[2 * j]
        check(at == tag, "operator begin")
        if fail:
            check(not events[pos + 1 :], "touch after failed operator", case)
            break
        end, close = tags[2 * j + 1]
        check(close == tag + 1, "operator end")
        require(events[pos + 1 : end], expected([x], [y]), "operator")
    if seg:
        markers = [
            (i, x - 16) for i, x in enumerate(events) if isinstance(x, int) and x >= 16
        ]
        check(
            [v for _, v in markers] == list(range(3 if fail else total)), "step markers"
        )
        for (lo, i), (hi, _) in zip(
            markers, markers[1:] + [(len(events), None)], strict=True
        ):
            kind, out, *inputs = steps[i]
            body = events[lo + 1 : hi]
            if kind == "solve":
                first = body.index(4)
                if start:
                    require(
                        body[:first], expected([0], [2]) if apart else set(), "staging"
                    )
                if not fail:
                    require(body, expected(range(4), range(4)), "CG cells")
                    # Each scratch byte must be initialized before its first read.
                    unset = {2: (1 << length) - 1, 3: (1 << length) - 1}
                    for event in body:
                        if isinstance(event, int):
                            continue
                        action, cell, offset, n = event
                        if cell in unset:
                            mask = ((1 << n) - 1) << offset
                            if action != "S":
                                check(
                                    not (unset[cell] & mask),
                                    "scratch read before write",
                                    event,
                                )
                            if action != "L":
                                unset[cell] &= ~mask
            else:
                want = (
                    set()
                    if inputs == [out] and kind == "sum"
                    else expected(inputs, [out])
                )
                require(body, want, kind)
                if out in inputs and len(inputs) > 1:
                    # In-place handoff must read the old value first, byte by byte.
                    read = 0
                    for action, cell, offset, n in body:
                        if cell == out:
                            mask = ((1 << n) - 1) << offset
                            if action != "S":
                                read |= mask
                            if action != "L":
                                check(read & mask == mask, "premature overwrite")
    return actual


def controls(cases, samples):
    """Reject malformed traces without executing a bad memory access."""

    def wrong(i, marker, action, cell, offset, why):
        case = cases[i]
        insert = samples[i].index(marker) + 1
        fake = samples[i].copy()
        fake.insert(insert, (action, cell, offset, case[0]))
        try:
            verify(case, fake)
        except AssertionError as error:
            check(error.args[0][0] == why, "missed negative control", error)
            return
        raise AssertionError(("accepted malformed trace", why))

    wrong(12, 18, "L", 2, 0, "scratch read before write")
    wrong(12, 18, "L", 2, 1, "storage overrun")
    wrong(13, 16, "S", 1, 0, "sum")
    wrong(13, 19, "S", 4, 0, "premature overwrite")
    wrong(16, 18, "L", 1, 0, "staging")
    wrong(16, 4, "L", 0, 0, "operator")
    wrong(20, 4, "S", 3, 0, "touch after failed operator")


def staged_views(proofs, addresses, length, cells):
    """Prove disjoint machine address ranges for the observed X/R/P/Q views."""
    base, room, stride, pad, _ = addresses
    views = []
    for cell in cells:
        offset = cell * stride + pad
        view = f"⟨0, {offset}, 8, [({length//8}, 1)]⟩"
        views.append(view)
        proofs.add(
            f"""example {{i b r}} (h : MriVerification.ViewBounds.Access {view} i b r) :
    {base} + r.2 < 2 ^ 64 :=
  MriVerification.ViewBounds.address_fits (capacity := {room}) (by decide) h"""
        )
    for x, y in combinations(views, 2):
        proofs.add(
            f"""example {{i j b c r t}}
    (a : MriVerification.ViewBounds.Access {x} i b r)
    (z : MriVerification.ViewBounds.Access {y} j c t) : r ≠ t :=
  MriVerification.ViewBounds.disjoint (by decide) a z"""
        )


def witness(cases, addresses):
    """Check concrete lifetime equalities and physical handoffs with Lean."""
    proofs = set()
    counts = dict(retire=0, ordinary=0, spent=0, overlay=0, staged=0)
    for case in cases:
        length, _, apart, *_, total, steps, events, lives = case
        (solve,) = (i for i, op in enumerate(steps) if op[0] == "solve")
        if apart:
            counts["staged"] += 1
            staged_views(
                proofs, addresses, length, [lives[v][3] for v in events[solve]]
            )
        for v, (a, b, slot, physical, kept) in lives.items():
            counts["retire"] += 1
            keep = "true" if kept else "false"
            proofs.add(
                f"""example : retire (scan {v} {events} 1 0) {total+1}
                {keep} = {b+1} := by decide"""
            )
            if slot == physical:
                continue
            counts["overlay"] += 1
            owners = [(x, y) for x, y, k, _, _ in lives.values() if k == physical]
            check(len(owners) == 1, "expected one lender")
            x, y = owners[0]
            m, n = f"⟨{a}, {b}⟩", f"⟨{x}, {y}⟩"
            entries = length // 8
            proofs.add(
                f"""example (t : Int) (live : Live {m} t) : ¬ Live {n} t :=
  disjoint {solve} t {m} {n} [{m}] [{n}]
    (by unfold Fits; decide) (by simp) (by simp) (by decide) live
example : capacity 1 {entries} [{entries}] = {entries} := by decide
example (i j : Nat) (hi : i < {entries}) (hj : j < 8) :
    (0 + i) * 8 + j < {entries} * 8 :=
  byte_bound 0 {entries} {entries} i 8 j (by decide) hi hj"""
            )
        for (u, left), (v, right) in combinations(lives.items(), 2):
            if left[3] != right[3]:
                continue
            if left[0] > right[0]:
                u, v, left, right = v, u, right, left
            a, b, *_ = left
            c, d, *_ = right
            if b < c:
                continue
            check(0 <= c < total and a < b, "bad handoff")
            allowed = "True" if steps[c][0] == "sum" else "False"
            if a == -1 and v in events[solve]:
                counts["spent"] += 1
                proofs.add(
                    f"""example : {allowed} ∧ ({c}:Int) = {b} ∧ ({c}:Int) = {c} :=
  spent_overlap_is_sum {b} {c} {c} {allowed}
    (by unfold spentInputFits; decide) (by decide) (by decide)"""
                )
            else:
                counts["ordinary"] += 1
                proofs.add(
                    f"""example : {allowed} ∧ ({a}:Int) < {b} ∧
    ({c}:Int) = {b} ∧ ({c}:Int) = {c} :=
  overlap_is_handoff ({a}) {b} {c} {d} {c} {allowed}
    (by unfold ordinaryFits; decide) (by decide) (by decide)"""
                )
    check(all(counts.values()), "missing proof class", counts)
    header = """import MriVerification.SolverLastUse
import MriVerification.SolverOverlay
import MriVerification.OverlayCapacity
import MriVerification.ViewBounds
set_option warningAsError true
open MriVerification.SolverLastUse MriVerification.SolverOverlay
open MriVerification.OverlayCapacity
"""
    subprocess.run(
        ["lean", "--stdin"],
        text=True,
        input=header + "\n".join(sorted(proofs)),
        check=True,
    )
    print("Lean witnesses", counts, "with identical obligations shared")


def tensor_views(cases):
    """Check that the CPU tensor pool realizes the native physical aliases."""
    import torch
    from mrlang._tape import _Cells

    total = 0
    for case in cases:
        length, *_, count, _, _, _, lives = case
        n = length // 8
        over = [(s, k, 1) for _, _, s, k, _ in lives.values() if s != k]
        shapes = [(n,)] * count
        # The only non-vector value in this fixture is the rank-changing RUN.
        for slot, _, _ in over:
            shapes[slot] = (1, n)
        inputs = {
            k: torch.ones(n, dtype=torch.complex64, device="cpu")
            for start, _, k, _, _ in lives.values()
            if start == -1
        }
        views = _Cells(shapes, torch.complex64, "cpu", over).filled(inputs)
        owners = {s: k for _, _, s, k, _ in lives.values()}
        check(len(owners) == len(views) == count, "missing physical cell")
        for slot, v in enumerate(views):
            p = v.data_ptr()
            check(
                tuple(v.shape) == shapes[slot]
                and v.nbytes == length
                and v.is_contiguous(),
                "wrong extent",
            )
            if slot in inputs:
                check(p == inputs[slot].data_ptr(), "caller ownership")
            for other, w in enumerate(views):
                shared = owners[slot] == owners[other]
                distance = abs(p - w.data_ptr())
                check(
                    distance == 0 if shared else distance >= length, "unexpected alias"
                )
            total += 1
    print(total, "CPU tensor bindings")


def replay(metadata, trace, lean=True, views=False):
    addresses, cases = parse(metadata)
    with trace.open("rb") as stream:
        samples = list(records(stream, addresses))
    check(len(samples) == len(cases), "missing trace")
    whole = {}
    for i, (case, events) in enumerate(zip(cases, samples, strict=True)):
        accesses = verify(case, events)
        if i < 12:
            whole[i] = accesses
        else:
            check(accesses == whole[i - 12], "whole list differs", i)
    controls(cases, samples)
    if lean:
        witness(cases, addresses)
    if views:
        tensor_views(cases)
    images = sum(not isinstance(e, int) for events in samples for e in events)
    print(len(samples), "traces,", images, "image accesses, 7 bad traces rejected")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("executable", type=Path)
    p.add_argument("--valgrind", default="valgrind")
    p.add_argument("--trace-only", action="store_true")
    p.add_argument("--tensor-views", action="store_true")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as work:
        trace = Path(work) / "access.log"
        result = subprocess.run(
            [
                args.valgrind,
                "--tool=lackey",
                "--trace-mem=yes",
                f"--log-file={trace}",
                args.executable.resolve(),
            ],
            text=True,
            stdout=subprocess.PIPE,
            check=True,
        )
        replay(result.stdout, trace, lean=not args.trace_only, views=args.tensor_views)
