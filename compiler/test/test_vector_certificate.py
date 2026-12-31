"""Reproduce the lane certificates from actual LLVM 18 vectorized products."""

import difflib
import re
import subprocess
from pathlib import Path
from string import Template

import pytest
import test_parallel_certificate as parallel
from test_optimized_certificate import LLVM_OPT
from test_translated_certificate import TRANSLATE, translate

CHECKED = parallel.ROOT / "verification/MriVerification/VectorProducts.lean"
pytestmark = pytest.mark.skipif(
    not parallel.OPT.is_file() or not TRANSLATE or not LLVM_OPT,
    reason="needs mrlang-opt, mlir-translate and opt",
)
CASES = (("packedBF16", "bf16", 3), ("packedFP16", "f16", 7))


def vectorize(case, *flags):
    text, _ = translate(case)
    return subprocess.run(
        [
            LLVM_OPT,
            "-S",
            "-passes=default<O2>",
            "-verify-each",
            "-disable-loop-unrolling",
            "-force-vector-width=4",
            "-force-vector-interleave=1",
            "-enable-interleaved-mem-accesses",
            *flags,
            "-",
        ],
        input=text,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def template(suffix=""):
    return Template(
        Path(__file__).with_name(f"product-vector{suffix}.ll.in").read_text().rstrip()
    )


def reverse_products(expected, *, reversed_input=False):
    """The GCC build emits the second independent product first.

    Swap SSA definitions in the checked template only, with each use still
    reading the same product. Keep subtraction and addition operand order.
    """
    pattern = re.compile(
        r"^(%\d+) = fmul (<4 x float>|float) ([^\n]+)\n"
        r"(%\d+) = fmul \2 ([^\n]+)\n"
        r"(%\d+ = (?:fsub|fadd) \2 )" + (r"\4, \1$" if reversed_input else r"\1, \4$"),
        re.MULTILINE,
    )

    def swap(match):
        first, kind, a, second, b, use = match.groups()
        for name in (first, second):
            if len(re.findall(rf"{name}\b", expected)) != 2:
                raise ValueError(f"unverified additional use of {name}")
        return f"{first} = fmul {kind} {b}\n{second} = fmul {kind} {a}\n" + (
            f"{use}{first}, {second}" if reversed_input else f"{use}{second}, {first}"
        )

    other, n = pattern.subn(swap, expected)
    if n != 4:
        raise ValueError("expected four independent product pairs")
    return other


def check_worker(expected, clean, label, ty):
    """Report changed instructions even when pytest abbreviates the module."""
    if expected == clean or reverse_products(expected) == clean:
        return
    diff = difflib.unified_diff(
        expected.splitlines(),
        clean.splitlines(),
        fromfile=f"checked {ty} worker",
        tofile=f"emitted {ty} worker",
        n=1,
        lineterm="",
    )
    raise ValueError(f"unexpected {label}\n" + "\n".join(diff))


def extract(text, ty):
    # The checked wrapper places image, weights, output in those three
    # captures, loading field 1 (the aligned pointer) of each descriptor.
    bases = {"%.unpack2": 1, "%.unpack17": 0, "%.unpack36": 2}
    lines = [
        s
        for line in text.splitlines()
        if (s := line.split("; preds =")[0].strip()) and not s.startswith(";")
    ]
    clean = "\n".join(lines)

    def field(pattern):
        m = re.search(pattern, clean)
        if not m:
            raise ValueError(f"unrecognized vector address: {pattern}")
        return m[1]

    image = field(
        r"%23 = getelementptr \{ float, float \}, ptr (%\.unpack\d+), i64 %22"
    )
    weights = field(r"%invariant\.gep = getelementptr \w+, ptr (%\.unpack\d+), i64 %15")
    output = field(
        r"getelementptr \{ float, float \}, ptr (%\.unpack\d+), i64 %22\n%interleaved"
    )
    last = field(r"store i64 (\d+), ptr %p.upperbound")
    # Extract the two exits and the optional scalar resume point separately.
    # Lean checks that the endpoints agree with each other and the parallel loop.
    vector_end = field(r"icmp eq i64 %index.next, (\d+)")
    scalar_last = field(r"icmp ult i64 %\d+, (\d+)")
    op = field(r"%14 = (shl|mul) i64 %13,")
    image_factor = int(field(rf"%14 = {op} i64 %13, (\d+)"))
    weight_factor = int(field(rf"%15 = {op} i64 %13, (\d+)"))
    if op == "shl":
        if image_factor != 5 or weight_factor >= 64:
            raise ValueError("unexpected stride shift")
        cols, weights_per_row = 1 << image_factor, 1 << weight_factor
        preheader = ""
        fallback = "%omp.wsloop.region4"
        vector_exit = "%omp_loop.inc"
        resume = "0, %omp_loop.body"
        tail = "none"
    else:
        cols, weights_per_row = image_factor, weight_factor
        if cols not in (33, 34, 35):
            raise ValueError("unexpected row width")
        start = field(
            r"%\.ph = phi i64 \[ 0, %omp_loop.body \], \[ (\d+), %vector.body \]"
        )
        fallback = vector_exit = "%omp.wsloop.region4.preheader"
        preheader = (
            "\nomp.wsloop.region4.preheader:"
            f"\n%.ph = phi i64 [ 0, %omp_loop.body ], [ {start}, %vector.body ]"
            "\nbr label %omp.wsloop.region4"
        )
        resume = "%.ph, %omp.wsloop.region4.preheader"
        tail = f"some {start}"
    body = template("-" + ty).substitute(
        IMAGE=image,
        WEIGHTS=weights,
        OUTPUT=output,
        ADDRESS_ADD="add" if preheader else "add nuw nsw",
        VECTOR_END=vector_end,
        VECTOR_EXIT=vector_exit,
        RESUME=resume,
        SCALAR_LAST=scalar_last,
    )
    expected = template().substitute(
        BODY=body,
        ENTRY=template("-entry").substitute(LAST=last),
        OP=op,
        IMAGE_FACTOR=image_factor,
        WEIGHT_FACTOR=weight_factor,
        IMAGE_SCALE=cols * 8 if preheader else 8,
        WEIGHT_SCALE=cols * 4 if preheader else 7,
        IMAGE_BYTES=cols * 8,
        WEIGHT_BYTES=cols * 4,
        LAST_OFFSET=(cols - 1) * 8,
        FALLBACK=fallback,
        PREHEADER=preheader,
    )
    # This includes the scalar fallback, branch guards, vector trip
    # count, shuffles, GEP element widths, alignments and barrier.
    check_worker(expected, clean, "vector or scalar access", ty)
    if any(v not in bases for v in (image, weights, output)):
        raise ValueError(f"unexpected vector descriptors {image}, {weights}, {output}")
    return (
        f"⟨{int(last)+1}, {bases[image]}, {bases[weights]}, {bases[output]}, "
        f"{cols}, {weights_per_row}, {int(scalar_last) + 1}, {vector_end}, {tail}⟩"
    )


def product(ty, rows, cols=32):
    shape = f"{rows}x{cols}"
    return f"{shape}x2x{ty}", shape, shape, "pairs"


def certificates():
    yield """-- Generated by compiler/test/test_vector_certificate.py
import MriVerification.VectorAccess

namespace MriVerification.VectorProducts
open ParallelAccess VectorAccess
"""
    for name, ty, rows in CASES:
        case = product(ty, rows)
        loop = parallel.extract(*parallel.lower(*case))
        text = vectorize(case)
        yield f"def {name} : Loop :=\n  {loop}"
        yield f"example : Layout.matchesLoop {extract(text,ty)} {name} := by decide\n"
        for old, new in (
            ("shl i64 %13, 6", "shl i64 %13, 5"),
            ("i64 %index.next, 32", "i64 %index.next, 36"),
            (
                "store i64 " + str(rows - 1) + ", ptr %p.upperbound",
                "store i64 9, ptr %p.upperbound",
            ),
            ("{ float, float }, ptr %.unpack36,", "{ float, float }, ptr %.unpack2,"),
        ):
            changed = text.replace(old, new)
            assert changed != text
            layout = extract(changed, ty)
            yield f"example : ¬ Layout.matchesLoop {layout} {name} := by decide"
        yield ""
        for cols in (33, 34, 35):
            case = product(ty, rows, cols)
            loop = parallel.extract(*parallel.lower(*case))
            text = vectorize(case)
            label = f"{name}Cols{cols}"
            yield f"def {label} : Loop :=\n  {loop}"
            layout = extract(text, ty)
            yield f"example : Layout.matchesLoop {layout} {label} := by decide"
            counter = "%39" if ty == "bf16" else "%35"
            for old, new in (
                ("[ 32, %vector.body ]", "[ 31, %vector.body ]"),
                ("[ 32, %vector.body ]", "[ 33, %vector.body ]"),
                ("i64 %index.next, 32", "i64 %index.next, 36"),
                (
                    f"icmp ult i64 {counter}, {cols - 1}",
                    f"icmp ult i64 {counter}, {cols}",
                ),
            ):
                changed = text.replace(old, new)
                assert changed != text
                layout = extract(changed, ty)
                yield f"example : ¬ Layout.matchesLoop {layout} {label} := by decide"
            yield ""
    yield "end MriVerification.VectorProducts"


def test_vector_products():
    assert "\n".join(certificates()) + "\n" == CHECKED.read_text()


@pytest.mark.parametrize("name,ty,rows", CASES)
def test_reject_vector_mutations(name, ty, rows):
    text = vectorize(product(ty, rows))
    for old, new in (
        ("ptr %10, ptr %.fca.1.gep18", "ptr %1, ptr %.fca.1.gep18"),
        ("add nuw i64 %index, 4", "add nuw i64 %index, 8"),
        ("icmp eq i64 %index.next", "icmp ult i64 %index.next"),
        ("<8 x float>, ptr %23", "<16 x float>, ptr %23"),
        ("ptr %23, align 4", "ptr %23, align 16"),
        ("%.unpack = load float", "%.unpack = load double"),
        ("or disjoint i64", "and i64"),
        ("i32 0, i32 2, i32 4, i32 6", "i32 0, i32 2, i32 4, i32 7"),
        ("i32 2, i32 6, i32 3, i32 7", "i32 2, i32 7, i32 3, i32 6"),
        ("shl nuw nsw i64 %index, 1", "shl nuw nsw i64 %index, 2"),
        ("ptr %.unpack36, i64 %22", "ptr %.unpack2, i64 %22"),
        (
            "%.unpack = load float",
            "%extra = load float, ptr %.unpack2\n%.unpack = load float",
        ),
        ("call void @__kmpc_barrier(ptr nonnull @2, i32 %omp_global_thread_num7)", ""),
    ):
        changed = text.replace(old, new, 1)
        assert changed != text, (name, old)
        with pytest.raises(ValueError):
            extract(changed, ty)


@pytest.mark.parametrize("name,ty,rows", CASES)
def test_reject_tail_mutations(name, ty, rows):
    text = vectorize(product(ty, rows, 35))
    counter = "%39" if ty == "bf16" else "%35"
    for old, new in (
        ("[ 0, %omp_loop.body ]", "[ 1, %omp_loop.body ]"),
        (
            "[ %.ph, %omp.wsloop.region4.preheader ]",
            "[ 0, %omp.wsloop.region4.preheader ]",
        ),
        (
            "label %omp.wsloop.region4.preheader, label %vector.body,",
            "label %omp_loop.inc, label %vector.body,",
        ),
        (f"icmp ult i64 {counter}", f"icmp ule i64 {counter}"),
        (f"add nuw nsw i64 {counter}, 1", f"add nuw nsw i64 {counter}, 2"),
        ("%.unpack = load float", "%.unpack = load <8 x float>"),
    ):
        changed = text.replace(old, new, 1)
        assert changed != text, (name, old)
        with pytest.raises(ValueError):
            extract(changed, ty)


def test_worker_mismatch_reports_changed_instruction():
    text = vectorize(product("bf16", 3))
    original = "%wide.vec = load <8 x float>, ptr %23, align 4"
    altered = original.replace("align 4", "align 16")
    with pytest.raises(ValueError) as error:
        extract(text.replace(original, altered, 1), "bf16")
    lines = str(error.value).splitlines()
    assert "-" + original in lines
    assert "+" + altered in lines


if __name__ == "__main__":
    print("\n".join(certificates()))


@pytest.mark.parametrize("name,ty,rows", CASES)
def test_product_order(name, ty, rows):
    worker = vectorize(product(ty, rows, 33))
    # Exercise the other exact worker on either compiler build.
    clean = "\n".join(
        s
        for line in worker.splitlines()
        if (s := line.split("; preds =")[0].strip()) and not s.startswith(";")
    )
    try:
        other = reverse_products(clean)
    except ValueError:
        # Operand numbering already reversed. Generate the canonical template
        # from this worker with the same operation on the reversed ordering.
        other = reverse_products(clean, reversed_input=True)
    assert extract(other, ty) == extract(worker, ty)
    for opname in ("fsub", "fadd"):
        changed, n = re.subn(
            rf"({opname} <4 x float> )(%\d+), (%\d+)", r"\1\3, \2", other, count=1
        )
        assert n == 1
        with pytest.raises(ValueError, match="unexpected vector"):
            extract(changed, ty)
