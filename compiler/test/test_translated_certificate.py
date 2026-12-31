"""Reproduce the CPU address certificates from unoptimized LLVM 18 IR."""

import os
import re
import shutil
import subprocess
from collections import deque
from pathlib import Path
from string import Template

import pytest
from test_parallel_certificate import CASES, OPT, ROOT, WIDTH, lower

CHECKED = ROOT / "verification/MriVerification/TranslatedProducts.lean"
TRANSLATE = (
    os.environ.get("MLIR_TRANSLATE")
    or shutil.which("mlir-translate-18")
    or shutil.which("mlir-translate")
)
pytestmark = pytest.mark.skipif(
    not OPT.is_file() or not TRANSLATE, reason="needs mrlang-opt and mlir-translate"
)
SHELL = Template(Path(__file__).with_name("product-llvm.ll.in").read_text())
INNER = Template(
    """br label %omp.wsloop.region5
omp.wsloop.region5:
%14 = phi i64 [ $NEXT, %omp.wsloop.region6 ], [ 0, %omp.wsloop.region4 ]
%15 = icmp slt i64 %14, $DEPTH
br i1 %15, label %omp.wsloop.region6, label %omp.wsloop.region7
omp.wsloop.region7:
%16 = add i64 %12, 1
br label %omp.wsloop.region3
omp.wsloop.region6:
"""
)
ELEMENT = {
    "complex<f32>": "{ float, float }",
    "bf16": "bfloat",
    "f16": "half",
    "f32": "float",
}


def translate(case):
    text, types = lower(*case, final=True)
    result = subprocess.run(
        [TRANSLATE, "--mlir-to-llvmir", "-"],
        input=text,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout, types


def descriptors(types, *, named_entry=False):
    # Rebuild the ABI from the declared shapes. A capture is a pointer to a
    # complete descriptor. The outlined function loads image, weights, output.
    args, decls, values, fields, bases = [], [], [], [], {}
    for arg, spec in enumerate(types):
        shape, elem = re.fullmatch(r"((?:\d+x)+)(.+)", spec).groups()
        rank = shape.count("x")
        array = f"[{rank} x i64]"
        decls.append(f"{{ ptr, ptr, i64, {array}, {array} }}")
        first = len(args)
        for ty in ["ptr"] * 2 + ["i64"] * (2 * rank + 1):
            args.append(f"{ty} %{len(args)}")
        insert = [(0, "0"), (1, "1"), (2, "2")]
        for i in range(rank):
            insert.extend([(3 + i, f"3, {i}"), (3 + rank + i, f"4, {i}")])
        fields.append([(args[first + pos], idx) for pos, idx in insert])
        capture = (3, 2, 4)[arg]
        bases[f"{decls[arg]} %{capture}, 1"] = (arg, ELEMENT[elem], WIDTH[elem])
    lines = []
    for arg, desc in enumerate(decls):
        previous = "undef"
        for value, field in fields[arg]:
            dest = f"%{len(args)+(not named_entry)+len(lines)}"
            lines.append(f"{dest} = insertvalue {desc} {previous}, {value}, {field}")
            previous = dest
        values.append(previous)
    return (
        dict(
            ARGS=", ".join(args),
            DESCRIPTORS="\n".join(lines),
            W=decls[0],
            I=decls[1],
            O=decls[2],
            WEIGHTS=values[0],
            INPUT=values[1],
            OUTPUT=values[2],
        ),
        bases,
    )


def extract(text, types):
    # Normalize only whitespace and printer comments. Keep the module,
    # including global declarations and every edge around the scalar body.
    lines = [
        s
        for line in text.splitlines()
        if (s := line.split("; preds =")[0].strip()) and not s.startswith(";")
    ]
    dims = list(map(int, types[-1].removesuffix("xcomplex<f32>").split("x")))
    volume = len(dims) == 3
    ivs = ["%11", "%12", "%14"][: len(dims)]
    begin = lines.index("omp.wsloop.region6:" if volume else "omp.wsloop.region4:") + 1
    end = lines.index("omp.par.outlined.exit.exitStub:") - 2
    nxt = lines[end].split()[0]
    abi, bases = descriptors(types)
    # LLVM 18 numbers the runtime calls and reload slots after region labels.
    thread = 9 if volume else 6
    expected = SHELL.substitute(
        **abi,
        SLOT1=thread + 2,
        SLOT2=thread + 3,
        T0=thread,
        T1=thread + 1,
        LAST=dims[0] - 1,
        COLS=dims[1],
        BACK="%16" if volume else nxt,
        LATCH=7 if volume else 4,
        EXIT=8 if volume else 5,
        INNER=INNER.substitute(NEXT=nxt, DEPTH=dims[2]) if volume else "",
        NEXT=nxt,
        IV=ivs[-1],
        HEAD=5 if volume else 3,
        BODY="\n".join(lines[begin:end]),
    )
    if expected.splitlines() != lines:
        raise ValueError("unexpected LLVM ABI, capture or loop")
    return accesses(lines[begin:end], dims, ivs, bases)


def accesses(lines, dims, ivs, bases):
    # Early CSE can reuse either the extracted pointer or an offset.
    # Trace the two chains separately from the actual GEP operands.
    body = deque(lines)
    origins = {}
    expressions = {}
    loads = []

    def terms(x):
        if x in expressions:
            return expressions[x]
        if x in ("0", "1"):
            return [(f".lit {x}", 1)]
        return [(f".iv {ivs.index(x)}", 1)]

    def take(pattern):
        line = body.popleft() if body else ""
        if not (match := re.fullmatch(pattern, line)):
            raise ValueError(f"unexpected LLVM access: {line}")
        return match.groups()

    while body:
        if "extractvalue { ptr" in body[0]:
            base, field = take(r"(%\d+) = extractvalue (.+)")
            if field not in bases:
                raise ValueError("unexpected captured field")
            origins[base] = bases[field]
            continue
        if re.match(r"%\d+ = (mul|add) ", body[0]):
            out, op, a, b = take(r"(%\d+) = (mul|add) i64 (%?\d+), (%?\d+)")
            if op == "mul":
                expressions[out] = [(f".iv {ivs.index(a)}", int(b))]
            else:
                expressions[out] = terms(a) + terms(b)
            continue
        if "getelementptr" not in body[0]:
            # Arithmetic on loaded values cannot be a GEP index or base.
            take(
                r"%\d+ = (?:fmul|fsub|fadd|fpext|bitcast|shl|zext|extractvalue|"
                r"insertvalue) [%,{}\w ]+"
            )
            continue
        ptr, element, base, offset = take(
            r"(%\d+) = getelementptr (.+), ptr (%\d+), i64 (%\d+)"
        )
        if base not in origins:
            raise ValueError("unknown pointer origin")
        arg, ty, width = origins[base]
        if element != ty:
            raise ValueError("unexpected GEP element")
        ty = re.escape(ty)
        parts = ", ".join(f"({v}, {k})" for v, k in terms(offset))
        pointer = f"⟨{arg}, {width}, [{parts}]⟩"
        destination = rf"ptr {ptr}, align {min(width,4)}"
        if body and body[0].startswith("store "):
            take(rf"store {ty} %\d+, {destination}")
            if body:
                raise ValueError("unexpected instructions after output")
            reads = ",\n   ".join(loads)
            return f"{dims}\n  [{reads}]\n  {pointer}"
        take(rf"%\d+ = load {ty}, {destination}")
        loads.append(pointer)
    raise ValueError("missing output")


def certificates():
    yield """-- Generated by compiler/test/test_translated_certificate.py
import MriVerification.LoweredAccess
import MriVerification.ParallelProducts

namespace MriVerification.TranslatedProducts
open LoweredAccess ParallelProducts
"""
    for name, *case in CASES:
        text, types = translate(case)
        yield f"example : agreesIR {name} {extract(text,types)} := by decide\n"
        if name == "pairBF16":
            for old, new in (
                ("mul i64 %11, 6", "mul i64 %11, 7"),
                ("} %4, 1", "} %2, 1"),
            ):
                changed = text.replace(old, new, 1)
                assert changed != text
                bad = extract(changed, types)
                yield f"example : ¬ agreesIR {name} {bad} := by decide\n"
    yield "end MriVerification.TranslatedProducts"


def test_translated_products():
    assert "\n".join(certificates()) + "\n" == CHECKED.read_text()


def test_reject_unmodeled_translation():
    text, types = translate(CASES[0][1:])
    for old, new in (
        ("ptr %.reloaded, ptr %gep_", "ptr %.reloaded9, ptr %gep_"),
        ("i64 1, ptr %p.upperbound", "i64 2, ptr %p.upperbound"),
        ("icmp ult", "icmp ule"),
        ("add i64 %omp_loop.iv, %5", "add i64 %omp_loop.iv, %6"),
        ("add i64 %12, 1", "add i64 %12, 2"),
        ("call void @__kmpc_barrier(ptr @2, i32 %omp_global_thread_num7)", ""),
        ("getelementptr bfloat", "getelementptr float"),
        ("load bfloat, ptr %24, align 2", "load bfloat, ptr %24, align 4"),
        ("mul i64 %11, 6", "mul nsw i64 %11, 6"),
        ("store { float", "%extra = load float, ptr %14\nstore { float"),
    ):
        changed = text.replace(old, new, 1)
        assert changed != text
        with pytest.raises(ValueError):
            extract(changed, types)


if __name__ == "__main__":
    print("\n".join(certificates()))
