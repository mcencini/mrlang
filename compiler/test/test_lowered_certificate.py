"""Reproduce LLVM-dialect address certificates from the complete CPU pipeline."""

import re
from collections import deque

import pytest
from test_parallel_certificate import CASES, OPT, ROOT, WIDTH, lower

CHECKED = ROOT / "verification/MriVerification/LoweredProducts.lean"
COMPLEX = "!llvm.struct<(f32, f32)>"
TYPES = {COMPLEX: 8, "bf16": 2, "f16": 2, "f32": 4}
pytestmark = pytest.mark.skipif(not OPT.is_file(), reason="needs mrlang-opt")


def descriptors(types):
    # Check every ABI slot and descriptor insertion. Only extract field 1,
    # the aligned pointer to the start of the corresponding allocation.
    args, structs, bases = [], [], {}
    for arg, spec in enumerate(types):
        shape, elem = re.fullmatch(r"((?:\d+x)+)(.+)", spec).groups()
        rank = shape.count("x")
        array = f"array<{rank} x i64>"
        desc = f"!llvm.struct<(ptr, ptr, i64, {array}, {array})>"
        first = len(args)
        for t in ["!llvm.ptr"] * 2 + ["i64"] * (1 + 2 * rank):
            args.append(f"%arg{len(args)}: {t}")
        structs.append(f"%{len(structs)} = llvm.mlir.undef : {desc}")
        fields = [(0, "0"), (1, "1"), (2, "2")]
        for i in range(rank):
            fields.extend([(3 + i, f"3, {i}"), (3 + rank + i, f"4, {i}")])
        for offset, field in fields:
            n = len(structs)
            structs.append(
                f"%{n} = llvm.insertvalue %arg{first+offset}, %{n-1}[{field}] : {desc}"
            )
        bases[f"%{len(structs)-1}[1] : {desc}"] = (arg, WIDTH[elem])
    return ["module {", f"llvm.func @product({', '.join(args)}) {{", *structs], bases


def extract(text, types):
    """Recognize only a perfect OpenMP / LLVM loop nest with scalar GEPs."""
    lines = deque(s for line in text.splitlines() if (s := line.split("//")[0].strip()))

    def take(pattern):
        line = lines.popleft() if lines else ""
        m = re.fullmatch(pattern, line)
        if not m:
            raise ValueError(f"unexpected CPU lowering: {line}")
        return m.groups()

    def exact(line):
        take(re.escape(line))

    prelude, bases = descriptors(types)
    for line in prelude:
        exact(line)
    constants = {}
    literal = r"(%\d+) = llvm\.mlir\.constant\((\d+) : index\) : i64"

    def constant():
        var, n = take(literal)
        if int(n) >= 2**63:
            raise ValueError("out-of-range index")
        constants[var] = int(n)

    while lines and lines[0] != "omp.parallel {":
        if re.fullmatch(r"%\d+ = llvm\.mlir\.constant\(16 : i32\) : i32", lines[0]):
            lines.popleft()
        else:
            constant()
    exact("omp.parallel {")
    iv, start, end, step = take(
        r"omp\.wsloop for +\((%arg\d+)\) : i64 = \((%\d+)\) "
        r"to \((%\d+)\) step \((%\d+)\) \{"
    )
    if constants[start] != 0 or constants[step] != 1:
        raise ValueError("unsupported OpenMP range")
    dims, ivs = [constants[end]], [iv]
    # Check both edges of each serial loop, including the backedge below.
    rank = types[2].split("complex")[0].count("x")
    for k in range(1, rank):
        head = 2 * k - 1
        exact(f"llvm.br ^bb{head}({start} : i64)")
        (var,) = take(rf"\^bb{head}\((%\d+): i64\):")
        cond, bound = take(rf'(%\d+) = llvm\.icmp "slt" {var}, (%\d+) : i64')
        exact(f"llvm.cond_br {cond}, ^bb{head+1}, ^bb{3*(rank-1)-k+1}")
        exact(f"^bb{head+1}:")
        ivs.append(var)
        dims.append(constants[bound])

    def index(var):
        if var in constants:
            return f".lit {constants[var]}"
        return f".iv {ivs.index(var)}"

    def terms(var):
        return expressions[var] if var in expressions else [(index(var), 1)]

    expressions = {}
    loads = []
    while lines:
        line = lines[0]
        if m := re.fullmatch(r"(%\d+) = llvm\.extractvalue (.+)", line):
            if m[2].endswith(COMPLEX):
                take(r"%\d+ = llvm\.extractvalue %\d+\[[01]\] : " + re.escape(COMPLEX))
                continue
            lines.popleft()
            if m[2] not in bases:
                raise ValueError("unexpected descriptor field")
            base = m[1]
            arg, width = bases[m[2]]
            while lines and "llvm.getelementptr" not in lines[0]:
                if re.fullmatch(literal, lines[0]):
                    constant()
                else:
                    out, op, a, b = take(
                        r"(%\d+) = llvm\.(mul|add) (%\w+), (%\w+) +: i64"
                    )
                    expressions[out] = (
                        [(index(a), constants[b])]
                        if op == "mul"
                        else terms(a) + terms(b)
                    )
            ptr, offset, t = take(
                rf"(%\d+) = llvm\.getelementptr {base}\[(%\w+)\] : "
                r"\(!llvm\.ptr, i64\) -> !llvm\.ptr, (.+)"
            )
            if TYPES.get(t) != width:
                raise ValueError("wrong element width")
            parts = ", ".join(f"({v}, {k})" for v, k in terms(offset))
            pointer = f"⟨{arg}, {width}, [{parts}]⟩"
            if lines[0].startswith("llvm.store"):
                take(
                    r"llvm\.store %\d+, " + ptr + " : " + re.escape(t) + r", !llvm\.ptr"
                )
                store = pointer
                break
            take(r"%\d+ = llvm\.load " + ptr + r" : !llvm\.ptr -> " + re.escape(t))
            loads.append(pointer)
        else:
            take(
                r"%\d+ = llvm\.(?:bitcast|zext|shl|fmul|fsub|fadd|fpext|"
                r"mlir\.undef|insertvalue) [%,\w :!<>()\[\].]+"
            )
    else:
        raise ValueError("missing store")

    for k in reversed(range(1, rank)):
        (nxt,) = take(rf"(%\d+) = llvm\.add {ivs[k]}, {step} +: i64")
        exact(f"llvm.br ^bb{2*k-1}({nxt} : i64)")
        exact(f"^bb{3*(rank-1)-k+1}:")
    if list(lines) != [
        "omp.yield",
        "}",
        "omp.terminator",
        "}",
        "llvm.return",
        "}",
        "}",
    ]:
        raise ValueError("unexpected exit")
    reads = ",\n   ".join(loads)
    return f"{dims}\n  [{reads}]\n  {store}"


def certificates():
    yield """-- Generated by compiler/test/test_lowered_certificate.py
import MriVerification.LoweredAccess
import MriVerification.ParallelProducts

namespace MriVerification.LoweredProducts
open LoweredAccess ParallelProducts
"""
    for name, *case in CASES:
        text, types = lower(*case, final=True)
        yield f"example : agrees {name} {extract(text,types)} := by decide\n"
    text, types = lower(*CASES[0][1:], final=True)
    for old, new in (
        # Changed BF16 stride, destination pointer and inner loop trip count.
        ("constant(6 : index)", "constant(7 : index)"),
        ("llvm.extractvalue %25[1]", "llvm.extractvalue %17[1]"),
        ('"slt" %31, %30', '"slt" %31, %28'),
    ):
        changed = text.replace(old, new, 1)
        assert changed != text
        yield f"example : ¬ agrees pairBF16 {extract(changed,types)} := by decide\n"
    yield "end MriVerification.LoweredProducts"


def test_final_products():
    assert "\n".join(certificates()) + "\n" == CHECKED.read_text()


def test_reject_unmodeled_lowering():
    text, types = lower(*CASES[0][1:], final=True)
    for old, new in (
        ("llvm.store", "%999 = llvm.load %80 : !llvm.ptr -> f32\nllvm.store"),
        ("llvm.cond_br %32, ^bb2, ^bb3", "llvm.cond_br %32, ^bb3, ^bb2"),
        ("llvm.add %31, %29", "llvm.add %31, %28"),
        ("llvm.extractvalue %25[1]", "llvm.extractvalue %25[0]"),
        ("!llvm.ptr, bf16", "!llvm.ptr, f32"),
        ("step (%29)", "step (%28)"),
    ):
        changed = text.replace(old, new, 1)
        assert changed != text
        with pytest.raises(ValueError):
            extract(changed, types)


if __name__ == "__main__":
    print("\n".join(certificates()))
