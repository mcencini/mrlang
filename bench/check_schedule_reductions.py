"""Differential check of compose::groups and compose::beside on a host.

c++ -std=c++17 -O0 -I. bench/check_schedule_reductions.cpp -o check_reductions
python bench/check_schedule_reductions.py ./check_reductions

A term is (input, load map, store map, output, add). Compare the uncompressed
list with the addresses representable by each native group. Also compare the
DC coefficient of an unnormalised eight-point transform, with constant maps.
Exact small complex integers avoid a tolerance or a floating reduction order
assumption. This checks packing, not FFT implementation or device execution.
"""

import argparse
import subprocess
from collections import Counter
from itertools import product
from pathlib import Path


def cases():
    # Exhaust every two-by-two table of offsets in [0,3] for each address
    # channel separately. The other channels are dense, with distinct outputs.
    for field, table in product(range(3), product(range(4), repeat=4)):
        rows = []
        for i, index in enumerate(table):
            term = [i, i, i, i // 2, i % 2]
            term[field] = index
            rows.append(tuple(term))
        for axis, cap in product((0, 1), (1, 2, 3, 4)):
            yield ("input", "load", "store")[field], axis, cap, rows

    # Signed, gapped and broadcast strides. Three rows expose errors beyond
    # the initial pair. Include tails, reversed outputs and initial adds.
    for width, step, change, add in product((2, 3, 4), range(-2, 3), range(5), (0, 1)):
        rows = []
        for i, j in product(range(3), range(width)):
            x = 8 + 6 * i + step * j
            u, v, y = 16 - i * 3 - step * j, 1 + j, 4 - 2 * i
            if i == 2:
                if change == 1:
                    x += j
                elif change == 2:
                    u -= j
                elif change == 3:
                    v += j
                elif change == 4:
                    y = 1
            rows.append((x, u, v, y, int(add or j > 0)))
        for cap in (width - 1, width, width * 2 - 1, width * 2, width * 3):
            yield "tail", 1, cap, rows


def values(rows, accumulate=False):
    out = [complex(31 + y, -13) for y in range(32)]
    for x, u, v, y, add in rows:
        dc = sum(complex(x + 1, j - x) * complex(2 + u, 1) for j in range(8))
        out[y] = (out[y] if add or accumulate else 0) + dc * complex(1, v + 3)
    return out


def decode(rows, cap, groups):
    # Many::item / Twice::item and AnyLine::move / go (lines/any.cuh).
    # Decode indices only, never dereference a potentially wrong pointer.
    seen = []
    for first, width, times in groups:
        size = width * times
        if (
            first != len(seen)
            or min(width, times) < 1
            or size > cap
            or first + size > len(rows)
        ):
            raise ValueError(f"invalid group {first, width, times}")
        a = rows[first]
        b = rows[first + 1] if width > 1 else a
        c = rows[first + width] if times > 1 else a
        if times > 1 and (width < 2 or a[3] != b[3] or a[3] == c[3]):
            raise ValueError("parallel blocks lack independent reductions")
        for i, j in product(range(times), range(width)):
            at = tuple(
                x + i * (z - x) + j * (y - x)
                for x, y, z in zip(a[:4], b[:4], c[:4], strict=True)
            )
            add = b[4] if j else (c[4] if i else a[4])
            seen.append((*at, add))
    if len(seen) != len(rows):
        raise ValueError("incomplete group list")
    return seen


def compare(rows, cap, groups):
    got = decode(rows, cap, groups)
    if any(min(t[:4]) < 0 or max(t[:4]) >= 32 for t in got):
        return "out of range"
    if any(values(rows, add) != values(got, add) for add in (False, True)):
        return "wrong value"
    return None if got == rows else "wrong trace"


def parse(s):
    it = iter(map(int, s.split()))
    return list(zip(it, it, it, strict=True))


def controls():
    # Deliberately corrupt each channel to prove the checker sees it.
    joined = [(0, 2, 2)]
    rows = [(i, i, i, i // 2, i % 2) for i in range(4)]
    if compare(rows, 4, joined) is not None:
        raise RuntimeError("affine control")
    for field in range(5):
        bad = list(rows[-1])
        bad[field] += 1 if field < 4 else -1
        if compare([*rows[:-1], tuple(bad)], 4, joined) != "wrong value":
            raise RuntimeError(f"undetected corruption in field {field}")
    # Swap the final two addends. The sum agrees but the trace must fail.
    swap = [(i, i, i, i // 3, int(i % 3 != 0)) for i in (0, 1, 2, 3, 5, 4)]
    if compare(swap, 6, [(0, 3, 2)]) != "wrong trace":
        raise RuntimeError("missed cancellation")
    for invalid in ([], [(0, 2, 1)], [(1, 2, 2)], [(0, 5, 1)]):
        try:
            decode(rows, 4, invalid)
        except ValueError:
            continue
        raise RuntimeError(f"accepted invalid groups {invalid}")


def run(exe):
    inputs = list(cases())
    data = "".join(
        " ".join(map(str, [axis, cap, len(rows), *(x for r in rows for x in r)])) + "\n"
        for _, axis, cap, rows in inputs
    )
    proc = subprocess.run(
        [str(exe.resolve())], input=data, capture_output=True, text=True, check=True
    )
    counts, failures = Counter(), Counter()
    for case, line in zip(inputs, proc.stdout.splitlines(), strict=True):
        field, axis, cap, rows = case
        stages = zip(("groups", "beside"), line.split("|"), strict=True)
        for stage, group_text in stages:
            groups = parse(group_text)
            counts[stage] += 1
            if any(g[2] > 1 for g in groups):
                counts["joined"] += 1
            err = compare(rows, cap, groups)
            if err:
                key = (stage, field, err)
                if not failures[key]:
                    print(key, axis, cap, "terms", rows, "groups", groups)
                failures[key] += 1
    print(dict(counts), "failures", dict(failures))
    if not counts["joined"]:
        raise RuntimeError("no joined reductions exercised")
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    controls()
    raise SystemExit(run(parser.parse_args().adapter))
