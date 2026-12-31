"""Check actual CPU compose.h factor bindings with Lean before native calls.

Run with CPU lines, lean on PATH, and PYTHONPATH=src. Only ordinary Cartesian
SENSE normals with direct weights and transforms are in scope. All deliberately
invalid bindings exist solely as Lean expressions.
"""

import os
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

import mrlang as mr
import torch
from mrlang import _composed

ROOT = Path(__file__).resolve().parents[1]


def allocation(tensor):
    storage = tensor.untyped_storage()
    return storage.data_ptr(), storage.nbytes()


def owner(pair):
    return f"⟨{pair[0]}, {pair[1]}⟩"


def binding(address, width, shape, strides):
    axes = list(zip(shape, strides, strict=True))
    if address <= 0 or any(n <= 0 or s < 0 for n, s in axes):
        raise ValueError("unsupported address or axis")
    return f"⟨{address}, {width}, {axes}⟩"


def image(t):
    if t.dtype != torch.complex64 or not t.is_contiguous():
        raise ValueError("expected contiguous complex64 image")
    return binding(t.data_ptr(), 8, t.shape, t.stride())


def factors(records):
    # Factor in runtime/common/compose.h. Use out_rank and out even on
    # adjoints. The unit of the strides is one whole complex pair for PAIRS.
    widths = {0: 8, 2: 4, 4: 4}
    reads = []
    for record in records:
        if len(record) != 44:
            raise ValueError("unexpected Factor size")
        kind, _, flags, number, address = record[:5]
        if kind == 2 and not address:  # transform
            continue
        rank = record[14]
        if kind != 0 or flags or number not in widths or not 1 <= rank <= 8:
            raise ValueError("unsupported Factor")
        reads.append(
            binding(
                address, widths[number], record[15 : 15 + rank], record[23 : 23 + rank]
            )
        )
    if not reads:
        raise ValueError("no weight factors")
    return reads


def capture(op):
    original = _composed._told_of
    records = []

    def observe(op, device):
        result = original(op, device)
        if isinstance(result, str):
            raise RuntimeError(result)
        _, given, count, _ = result
        if records or len(given) != 44 * count.value:
            raise ValueError("unexpected factor buffer")
        records.extend(given[i : i + 44] for i in range(0, len(given), 44))
        return result

    # Copy the words of the same buffer handed to the native enumerator.
    # Do not keep a second list of tensor owners via a mock's call history.
    with patch.object(_composed, "_told_of", observe):
        ways = _composed.ways(op, torch.device("cpu"), lacking=False)
    if not ways:
        raise RuntimeError("no generated plans")
    return ways, factors(records)


def guards(ways, reads, x, out, number):
    # All named schedules of a product share one set of factor records.
    # Verify owner equivalence separately for every returned handle.
    def retained(way):
        arrays = _composed._arrays(way._held, "cpu")
        return sorted({allocation(t) for t in arrays})

    owners = retained(next(iter(ways.values())))
    if not owners or any(retained(w) != owners for w in ways.values()):
        raise ValueError("missing or inconsistent owners")
    prefix = f"pass{number}"
    start = f"accepts {owner(allocation(x))} {image(x)}"
    end = f"{owner(allocation(out))} {image(out)}"
    held = ", ".join(map(owner, owners))
    yield f"def {prefix} : List Binding := [{', '.join(reads)}]"
    yield f"example : {start} [{held}] {prefix} {end} := by decide"
    # A read-only view over the last four bytes of the destination is
    # itself in bounds. A store there would break the separation rule.
    last = out.data_ptr() + out.nbytes - 4
    overlap = f"⟨{last}, 4, []⟩"
    extra = f"[{held}, {owner(allocation(out))}]"
    yield f"example : ¬ ({start} {extra} ({overlap} :: {prefix}) {end}) := by decide"
    # A missing allocation, one byte too few at the output, and a store
    # into the input. Neither an allocation nor a native pointer is edited.
    for i in range(len(owners)):
        fewer = ", ".join(map(owner, owners[:i] + owners[i + 1 :]))
        yield f"example : ¬ ({start} [{fewer}] {prefix} {end}) := by decide"
    base, size = allocation(out)
    short = f"⟨{base}, {size - 1}⟩ {image(out)}"
    yield f"example : ¬ ({start} [{held}] {prefix} {short}) := by decide"
    alias = f"{owner(allocation(x))} {image(x)}"
    yield f"example : ¬ ({start} [{held}] {prefix} {alias}) := by decide"


def check():
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(173)
    source = [
        "import MriVerification.PassBindings",
        "open MriVerification.PassBindings",
    ]
    jobs = []
    for n in (16, 128):
        maps = torch.randn(8, n, n + 1, generator=rng, dtype=torch.complex64)[:, :, 1:]
        j = torch.arange(n)
        grid = (j[:, None] % 2 == 0) & (j % 2 == 1)
        for mask in (
            (j % 2 == 0).expand(n, n),
            grid,
            ~grid,
            torch.rand(n, n, generator=rng) < 0.4,
        ):
            for dtype in (torch.complex64, torch.bfloat16):
                op = mr.Sense(maps, mask=mask, storage=dtype).N
                ways, reads = capture(op)
                # Two adjacent, non-overlapping views in a single allocation.
                buffer = torch.randn(2, n, n, generator=rng, dtype=torch.complex64)
                x, out = buffer.unbind()
                source.extend(guards(ways, reads, x, out, len(jobs)))
                jobs.append((ways, x, out))

    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, LEAN_PATH=tmp)
        (Path(tmp) / "MriVerification").mkdir()
        for name in ("PlanOwnership", "ViewBounds", "PassBindings"):
            module = Path("MriVerification") / f"{name}.lean"
            obj = (Path(tmp) / module).with_suffix(".olean")
            subprocess.run(["lean", "-o", obj, module], cwd=ROOT, env=env, check=True)
        probe = Path(tmp) / "Bindings.lean"
        probe.write_text("\n".join(source) + "\n")
        subprocess.run(["lean", probe], env=env, check=True)

    count = 0
    for ways, x, out in jobs:
        before = x.clone()
        expected = None
        for way in ways.values():
            out.fill_(float("nan"))
            way._apply_native(x, out)
            torch.testing.assert_close(x, before, atol=0, rtol=0)
            if expected is None:
                expected = out.clone()
            torch.testing.assert_close(out, expected, atol=2e-5, rtol=2e-5)
            count += 1
    checks = sum(s.startswith("example") for s in source)
    print(f"{len(jobs)} bindings, {count} CPU plans, {checks} Lean checks passed")


if __name__ == "__main__":
    check()
