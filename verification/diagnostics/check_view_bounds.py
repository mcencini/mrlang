"""Compare CPU _call.memref words and enumerated byte spans with Lean (#173).

Run with the built runtime on PYTHONPATH and lean on PATH. Only metadata of
live nonempty views is inspected. Short capacities are supplied to Lean alone.
"""

import os
import subprocess
import tempfile
from itertools import combinations, pairwise, product
from pathlib import Path

import torch
from mrlang import _call

ROOT = Path(__file__).resolve().parents[1]


def views(dtype):
    x = torch.empty((4, 6), device="cpu", dtype=dtype)
    yield x
    yield x[-1, -1]
    yield x[:2]
    yield x[2:]
    yield x[1:, 1::2].T
    yield x[1:2, 2:5].expand(5, 3)
    yield x.as_strided((2, 1, 3), (6, 4096, 1), 2)
    yield x.unfold(1, 3, 1)
    # Disjoint elements, overlapping spans. A separation test based on
    # bounding intervals must conservatively reject this pair.
    yield x[:, ::2]
    yield x[:, 1::2]
    if x.is_complex():
        yield x.real
        yield x.imag


def observe(t, ids):
    storage = t.untyped_storage()
    base, capacity = storage.data_ptr(), storage.nbytes()
    key = ids.setdefault(base, len(ids))
    width = t.element_size()
    at = base + t.storage_offset() * width
    words = _call.memref(t)
    if words != [at, at, 0, *t.shape, *t.stride()]:
        raise AssertionError((t.dtype, t.shape, t.stride(), at, words))

    # Obtain physical addresses by indexing PyTorch, independently of
    # both the native descriptor decoder and Lean's stride arithmetic.
    addresses = [t[i].data_ptr() for i in product(*map(range, t.shape))]
    lo, hi = min(addresses), max(addresses) + width
    if not base <= lo == at < hi <= base + capacity:
        raise AssertionError((base, capacity, at, lo, hi))

    split = 3 + t.ndim
    axes = list(zip(words[3:split], words[split:], strict=True))
    start = words[1] - base + words[2] * width
    view = f"⟨{key}, {start}, {width}, {axes}⟩"
    # Strict increase in row-major visit order implies distinct bytes.
    # An injective transpose need not meet this stronger condition.
    ordered = all(a + width <= b for a, b in pairwise(addresses))
    return view, capacity, hi - base, (lo, hi), ordered


def comparisons():
    source = ["import MriVerification.ViewBounds", "open MriVerification.ViewBounds"]
    ids, spans = {}, {}
    # Keep every allocation alive across groups so base addresses identify
    # storage even when different precisions use the same relative offsets.
    groups = [
        list(views(dtype))
        for dtype in (
            torch.int8,
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
            torch.complex64,
            torch.complex128,
        )
    ]
    pairs = []
    for group in groups:
        names = []
        for t in group:
            name = f"v{len(spans)}"
            view, capacity, stop, spans[name], ordered = observe(t, ids)
            names.append(name)
            source.extend(
                [
                    f"def {name} : View := {view}",
                    f"#guard {name}.stop == {stop}",
                    f"#guard {name}.writable == {str(ordered).lower()}",
                    f"#guard {name}.fits {capacity} {stop}",
                    f"#guard !({name}.fits {stop - 1} {stop})",
                    f"#guard !({name}.fits {capacity} {stop - 1})",
                ]
            )
        pairs.extend(combinations(names, 2))
        if names[0] != "v0":
            pairs.append(("v0", names[0]))
    for a, b in pairs:
        lo, hi = spans[a]
        other_lo, other_hi = spans[b]
        disjoint = hi <= other_lo or other_hi <= lo
        source.extend(
            [
                f"#guard separate {a} {b} == {str(disjoint).lower()}",
                f"#guard compatible {a} {b} false false",
                f"#guard compatible {a} {b} true false == {str(disjoint).lower()}",
                f"#guard compatible {a} {b} false true == {str(disjoint).lower()}",
                f"#guard compatible {a} {b} true true == {str(disjoint).lower()}",
            ]
        )
    return source, len(spans), len(pairs)


def compare():
    source, count, pairs = comparisons()
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        env = dict(os.environ, LEAN_PATH=temp)
        (path / "MriVerification").mkdir()
        for name in ("PlanOwnership", "ViewBounds"):
            module = Path("MriVerification") / f"{name}.lean"
            obj = (path / module).with_suffix(".olean")
            subprocess.run(["lean", "-o", obj, module], cwd=ROOT, env=env, check=True)
        probe = path / "Probe.lean"
        probe.write_text("\n".join(source) + "\n")
        subprocess.run(["lean", probe], env=env, check=True)
    print(
        f"{count} CPU views, {pairs} span pairs and "
        f"{5 * (count + pairs)} Lean guards passed"
    )


if __name__ == "__main__":
    compare()
