"""Compare the Lean packet model with real CPU launch arguments (#814).

Use the runtime checkout on PYTHONPATH. No kernel is run for a synthetic
packet. The public operators at the end run normally with CPU libraries.
"""

import gc
import os
import subprocess
import tempfile
import weakref
from pathlib import Path

import mrlang as mr
import torch
from mrlang import _apply, _call, _composed
from mrlang._linop import Later, Spread

ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")


def tensors(x):
    return _composed._arrays(x, "cpu")


def observe(temporary):
    # Two distinct views of one allocation, a scalar and a weight created
    # only at packing time. No other owner keeps the late tensor alive.
    base = torch.arange(8.0)
    late = []

    def make():
        x = torch.arange(3.0)
        late.append(weakref.ref(x))
        return x

    op = mr.Diagonal(torch.ones(3, dtype=torch.complex64))
    weights = [base[1:4], 7, Later(make), base[2:5]]
    if temporary:
        weights.append(Spread(torch.ones(1), (3,), brief=True))
    step = _apply.Step(op, None, weights)
    held = []
    words, end = step.words(CPU, held)
    plan = _apply.Plan([step], False)
    gc.collect()
    assert len(late) == 1 and late[0]() is not None
    assert (step.packed is None) == temporary
    if not temporary:
        assert step.words(CPU, []) == (words, end) and len(late) == 1

    # Decode the two address words of each one-dimensional ABI memref.
    # Label live allocations independently of the addresses being decoded.
    sources = [weights[0], None, late[0](), weights[3]]
    if temporary:
        sources.append(weights[-1].make())
    ids = {}

    def location(t):
        start = t.untyped_storage().data_ptr()
        return ids.setdefault(start, len(ids)), t.data_ptr() - start

    args, reads = [], []
    i = len(_call.blank(op.ishape))
    for value in sources:
        if value is None:
            assert words[i] == 7
            args.append("none")
            i += 1
            continue
        key, offset = location(value)
        args.append(f"some ({key}, {offset})")
        at, aligned, shift, size, stride = words[i : i + 5]
        assert at == aligned and (shift, size, stride) == (0, 3, 1)
        reads.append((key, at - value.untyped_storage().data_ptr()))
        i += 5
    assert i == end
    pins = [location(t)[0] for t in tensors(plan.made)]
    temps = [location(t)[0] for t in tensors(held)]
    return (
        f"([{', '.join(args)}], {str(temporary).lower()})",
        reads,
        pins,
        temps,
        late[0],
    )


def cleanup(bits):
    # Only the ownership metadata of these handles is read by _leave.
    # No synthetic launch is executed. Do not retain native resources.
    op = mr.Diagonal(torch.ones(3, dtype=torch.complex64))
    arrays = [torch.arange(6.0) for _ in range(3)]
    groups = [[0, 1], [1], [2], [2, 0]]
    used = [i for i in range(3) if bits & (1 << i)]
    taken = object.__new__(_composed.Composed)
    taken._held = [arrays[i][2:] for i in used]
    step = _apply.Step(op, None, [arrays[0][:3]])
    step.words(CPU, [])
    names = ("plan", "again", "ready")
    cache = op._kept
    cache["plan"] = _apply.Plan([step], False)
    cache["again"] = (None, None, CPU, [[arrays[1][:3]]])
    cache["ready"] = (None, (), (), None, [[arrays[2][:3]]])
    before = [(cache, dict(cache))]
    for j, group in enumerate(groups):
        cache[j] = [arrays[i][1:] for i in group]
    _composed._leave(before, op, taken, CPU)
    removed = [i for j, group in enumerate(groups) if j not in cache for i in group]
    survivors = [i for i, key in enumerate(names) if key in cache]
    dropped = f"(discard {used} {groups})"
    return [
        f"example : {dropped} = {removed} := by decide",
        f"example : (sweep {dropped} (roots [0,1,2])) = roots {survivors} := by decide",
    ]


def compare():
    fixed, one = observe(False), observe(True)
    gc.collect()
    assert fixed[-1]() is None and one[-1]() is None
    source = [
        "import MriVerification.PlanOwnership",
        "open MriVerification.PlanOwnership",
    ]
    for steps in [[], [fixed], [one], [fixed, one], [one, fixed], [fixed, fixed]]:
        spec = ", ".join(step[0] for step in steps)
        reads, owns, temps = ([v for step in steps for v in step[k]] for k in (1, 2, 3))
        packet = f"⟨{reads}, {owns}, {temps}⟩"
        source.append(f"example : plan [{spec}] = {packet} := by decide")
        result = "none" if temps else f"some {packet}"
        source.append(f"example : persist (plan [{spec}]) = {result} := by decide")
    source.append(
        "def roots (ids : List Nat) : List Packet := "
        "ids.map fun i => ⟨[(i, 0)], [i], []⟩"
    )
    for bits in range(8):
        source.extend(cleanup(bits))
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        module = Path("MriVerification/PlanOwnership.lean")
        obj = (path / module).with_suffix(".olean")
        obj.parent.mkdir()
        subprocess.run(["lean", "-o", obj, module], cwd=ROOT, check=True)
        probe = path / "Probe.lean"
        probe.write_text("\n".join(source) + "\n")
        subprocess.run(
            ["lean", probe], env=dict(os.environ, LEAN_PATH=temp), check=True
        )


def check_handles(op):
    op(torch.ones(op.ishape, dtype=torch.complex64))
    (plan,) = _composed._keepers(op)[1]
    expected = [id(t) for t in tensors(plan.made)]
    assert expected
    for name in ("ready", "again"):
        handle = op._kept[name]
        assert [id(t) for t in tensors(handle[-1])] == expected


if __name__ == "__main__":
    os.environ["MRLANG_COMPOSED"] = "0"
    if not hasattr(_apply.Plan, "made"):
        raise RuntimeError(
            "select the runtime from #814 or its successor on PYTHONPATH"
        )
    compare()
    check_handles(mr.Diagonal(torch.ones(5, dtype=torch.complex64)))
    check_handles(
        mr.Sense(torch.ones(2, 6, 5, dtype=torch.complex64), mask=torch.ones(6, 5))
    )
    print(
        "6 plan layouts, 8 cleanup cases, 28 Lean comparisons and 4 CPU handles passed"
    )
