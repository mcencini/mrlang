"""Follow every branch and direct pulse-table read in the EPG profile worker."""

import ast
import re
from collections import defaultdict

import pytest
import test_indirect_certificate as indirect
from test_indirect_certificate import change, match

pytestmark = indirect.pytestmark
CHECKED = (
    indirect.parallel.ROOT / "verification/MriVerification/ProfileFlowProducts.lean"
)
HOST = indirect.parallel.ROOT / "src/mrlang/_epg_profile.py"


def columns(source):
    functions = {
        f.name: f.body for f in ast.parse(source).body if isinstance(f, ast.FunctionDef)
    }
    pulses = functions["_profile_pulses"]
    if (
        len(pulses) != 4
        or ast.unparse(pulses[0])
        != "ids = "
        "_profile_input(fixed[0], 2, torch.int32, 'pulse indices', device=device)"
        or ast.unparse(pulses[1])
        != "values = "
        "_profile_input(fixed[1], 2, torch.float32, 'pulse values', device=device)"
        or not isinstance(pulses[2], ast.If)
        or pulses[2].orelse
        or len(pulses[2].body) != 1
        or not isinstance(pulses[2].body[0], ast.Raise)
        or ast.unparse(pulses[3]) != "return (ids, values)"
        or ast.unparse(functions["_check_profile"][5])
        != "ids, values = _profile_pulses(fixed, device)"
    ):
        raise ValueError("unexpected pulse guard")
    return match(
        r"ids\.shape\[1\] < (\d+) or values\.shape\[1\] < (\d+) or "
        r"ids\.shape\[0\] != values\.shape\[0\]",
        ast.unparse(pulses[2].test),
    )


def blocks(text):
    # The descriptor signature and all gather addresses have their own check.
    indirect.extract_profile(text)
    worker = text.split("define internal void @mrlang_kernel_voxels(")[1]
    result = {86: []}  # unnamed entry, after arguments 0..85
    pc = 86
    for line in worker.split("\n}", 1)[0].splitlines()[1:]:
        line = line.partition(";")[0].strip()
        if line.endswith(":"):
            pc = int(line[:-1])
            if pc in result:
                raise ValueError("duplicate block")
            result[pc] = []
        elif line:
            result[pc].append(line)
    return result


def graph(body):
    edges = []
    for pc, lines in body.items():
        for line in lines[:-1]:
            if not re.match(r"(%[.\w]+ = |store |call )", line):
                raise ValueError("unexpected instruction before terminator")
        term = lines[-1]
        if term == "ret void":
            continue
        if term.startswith("br label"):
            targets = match(r"br label %(\d+)", term)
        else:
            targets = match(r"br i1 %[.\w]+, label %(\d+), label %(\d+)", term)
        for dest in targets:
            if int(dest) not in body:
                raise ValueError("unknown successor")
            edges.append(f"({pc}, {dest})")
    return edges


def reads(body):
    # Follow the full use lists so a new alias or a differently sized
    # access cannot disappear from the certificate.
    uses = defaultdict(list)
    definitions = {}
    gathers = []
    for pc, lines in body.items():
        for line in lines:
            if "@llvm.masked.gather." in line:
                gathers.append(pc)
            name, sep, rhs = line.partition(" = ")
            if sep:
                definitions[name] = rhs
            for operand in re.findall(r"%[.\w]+", rhs if sep else line):
                uses[operand].append((pc, line))
    if gathers != [387] * 16 or uses["%2"] or uses["%9"]:
        raise ValueError("unexpected gather block or allocation pointer use")
    loads = []

    def fields(ptr, kind, column=None):
        for pc, line in uses[ptr]:
            if column is None and "getelementptr" in line:
                name, index = match(
                    rf"(%\d+) = getelementptr {kind}, ptr {ptr}, i64 (\d+)", line
                )
                fields(name, kind, index)
            else:
                match(rf"%\d+ = load {kind}, ptr {ptr}, align 4", line)
                ids = "true" if kind == "i32" else "false"
                loads.append(f"⟨{pc}, {ids}, {column or 0}⟩")

    for base, kind, stride in (("%3", "i32", "%7"), ("%10", "float", "%14")):
        for _, line in uses[base]:
            row, index = match(
                rf"(%\d+) = getelementptr {kind}, ptr {base}, i64 (%\d+)", line
            )
            if definitions.get(index) != f"mul i64 %245, {stride}":
                raise ValueError("unexpected pulse stride or induction variable")
            fields(row, kind)
    if len(loads) != 13:
        raise ValueError("unexpected pulse load count")
    return loads


def extract(text, host):
    body = blocks(text)
    if (
        len(body[244]) != 3
        or body[244][1:]
        != ["%246 = icmp slt i64 %245, %5", "br i1 %246, label %247, label %1439"]
        or body[231][-1] != "br label %244"
        or len(body[1437]) != 2
        or body[1437][-1] != "br label %244"
    ):
        raise ValueError("unexpected pulse loop control")
    (initial,) = match(
        r"%245 = phi i64 \[ %1438, %1437 \], \[ (\d+), %231 \]", body[244][0]
    )
    (step,) = match(r"%1438 = add i64 %245, (\d+)", body[1437][0])
    ids, values = columns(host)
    return dict(
        initial=initial,
        step=step,
        idColumns=ids,
        valueColumns=values,
        edges=graph(body),
        reads=reads(body),
    )


def certificates():
    yield """-- Generated by compiler/test/test_profile_flow_certificate.py
import MriVerification.ProfileFlow

namespace MriVerification.ProfileFlowProducts
open ProfileFlow

def worker : Flow where"""
    text, host = indirect.profile(), HOST.read_text()
    record = extract(text, host)
    for field, value in record.items():
        if isinstance(value, list):
            value = (
                "["
                + ",\n     ".join(
                    ", ".join(value[i : i + 5]) for i in range(0, len(value), 5)
                )
                + "]"
            )
        yield f"  {field} := {value}"
    yield "\nexample : worker.accepts := by decide"
    for old, new in (
        ("[ 0, %231 ]", "[ 1, %231 ]"),
        ("add i64 %245, 1", "add i64 %245, 2"),
        ("ids.shape[1] < 6", "ids.shape[1] < 5"),
        ("values.shape[1] < 9", "values.shape[1] < 8"),
        ("label %228, label %231", "label %228, label %387"),
        ("label %228, label %231", "label %228, label %244"),
        ("ptr %249, i64 4", "ptr %249, i64 6"),
        ("ptr %254, i64 7", "ptr %254, i64 9"),
    ):
        changed = (
            extract(text, change(host, old, new))
            if old in host
            else extract(change(text, old, new), host)
        )
        (field,) = (k for k in record if record[k] != changed[k])
        value = changed[field]
        if isinstance(value, list):
            (i,) = (i for i, x in enumerate(value) if x != record[field][i])
            value = f"worker.{field}.set {i} {value[i]}"
        update = f"{{ worker with {field} := {value} }}"
        yield f"example : ¬ Flow.accepts {update} := by decide"
    yield "\nend MriVerification.ProfileFlowProducts"


def test_profile_flow_products():
    assert "\n".join(certificates()) + "\n" == CHECKED.read_text()


def test_refuse_mutated_control_and_pointers():
    text, host = indirect.profile(), HOST.read_text()
    for old, new in (
        ("icmp slt i64 %245, %5", "icmp sle i64 %245, %5"),
        ("icmp slt i64 %245, %5", "icmp slt i64 %245, %6"),
        ("label %247, label %1439", "label %1439, label %247"),
        ("[ %1438, %1437 ]", "[ %245, %1437 ]"),
        ("mul i64 %245, %14", "mul i64 %245, %7"),
        ("load float, ptr %254", "load double, ptr %254"),
        ("load i32, ptr %249", "load i32, ptr %2"),
        ("ids.shape[0] != values.shape[0]", "ids.shape[0] < values.shape[0]"),
        ('raise ValueError("invalid EPG profile pulse columns or rows")', "pass"),
    ):
        with pytest.raises(ValueError):
            if old in host:
                extract(text, change(host, old, new))
            else:
                extract(change(text, old, new), host)


if __name__ == "__main__":
    print("\n".join(certificates()))
