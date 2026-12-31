"""Check CPU T1/T2 profile signal and Jacobian writes, including tails."""

import functools
from collections import deque
from re import findall

import pytest
import test_indirect_certificate as indirect
import test_profile_launch_certificate as launch
from test_indirect_certificate import change
from test_profile_store_certificate import projected_reads

pytestmark = indirect.pytestmark
CHECKED = launch.CHECKED.with_name("ProfileDerivativeProducts.lean")


@functools.cache
def compiled(lanes, projected):
    from mrlang._epg import epg_form

    form = epg_form((0, 1), True, True, projected, 0, "profile")
    return indirect.compile_cpu(form, f"--mri-lower-epg=lanes={lanes}")


class Slice:
    """Consume one contiguous block sequence, including all computed pointers."""

    def __init__(self, worker, base, lanes):
        self.start = worker.index(f"%{base} = shl i64 %0, 1")
        self.lines = deque(worker[self.start :])
        self.n = base
        self.lanes = lanes
        self.vec = f"<{lanes} x float>"

    def check(self, expected):
        got = self.lines.popleft() if self.lines else None
        if expected != got:
            raise ValueError(f"expected {expected}, found {got}")

    def value(self, expression):
        name = f"%{self.n}"
        self.n += 1
        self.check(f"{name} = {expression}")
        return name

    def label(self):
        self.check(f"{self.n}:")
        self.n += 1

    def pair(self, re, im):
        v = self.vec
        indices = ", ".join(
            f"i32 {i}" for k in range(self.lanes) for i in (k, k + self.lanes)
        )
        return self.value(
            f"shufflevector {v} {re}, {v} {im}, <{2*self.lanes} x i32> <{indices}>"
        )

    def read(self, indices, ptr, stride):
        base = self.value(f"getelementptr float, ptr %{ptr}, i64 %{ptr+1}")
        addresses = []
        out = "poison"
        for i, k in enumerate(indices):
            offset = self.value(f"mul i64 %{k}, %{stride}")
            addr = self.value(f"getelementptr float, ptr {base}, i64 {offset}")
            addresses.append(addr)
            out = self.insert(i, addr, out)
        return out, addresses

    def insert(self, i, addr, previous):
        x = self.value(f"load float, ptr {addr}, align 4")
        # LLVM 18 seeds six high lanes with zeros for the 16-wide list.
        # All lanes are overwritten before this vector is consumed.
        if not i and self.lanes == 16:
            previous = (
                "<"
                + ", ".join(["float poison"] * 10 + ["float 0.000000e+00"] * 6)
                + ">"
            )
        return self.value(f"insertelement {self.vec} {previous}, float {x}, i64 {i}")

    def reload(self, addresses, chain=False):
        result = "poison"
        for i, addr in enumerate(addresses):
            if chain:
                addr = self.value(f"getelementptr float, ptr {addr}, i64 %101")
            result = self.insert(i, addr, result)
        return result

    def write(self, data, row, start, left, full, suffix, column=None):
        words = 2 * self.lanes
        vec = f"<{words} x float>"
        ints = f"<{words} x i32>"
        first = self.n
        tail = first + 5 + int(column == 1)
        end = tail + 9 + int(column == 1)
        self.check(f"br i1 {full}, label %{first}, label %{tail}")
        for short in (False, True):
            self.label()
            if short:
                tr = f"%.tr{suffix}"
                self.check(f"{tr} = trunc i64 {left} to i32")
                shift = self.value(f"shl i32 {tr}, 1")
                x = self.value(f"insertelement {ints} poison, i32 {shift}, i64 0")
                y = self.value(
                    f"shufflevector {ints} {x}, {ints} poison, {ints} zeroinitializer"
                )
                entries = ", ".join(f"i32 {n}" for n in range(words))
                mask = self.value(f"icmp sgt {ints} {y}, <{entries}>")
            base, pitch = (80, 84) if column is None else (104, 109)
            p = self.value(f"getelementptr float, ptr %{base}, i64 %{base+1}")
            step = self.value(f"mul i64 %{row}, %{pitch}")
            p = self.value(f"getelementptr float, ptr {p}, i64 {step}")
            if column == 1:
                p = self.value(f"getelementptr float, ptr {p}, i64 %110")
            p = self.value(f"getelementptr float, ptr {p}, i64 {start}")
            if short:
                self.check(
                    f"call void @llvm.masked.store.v{words}f32.p0({vec} {data}, "
                    f"ptr {p}, i32 4, <{words} x i1> {mask})"
                )
            else:
                self.check(f"store {vec} {data}, ptr {p}, align 4")
            self.check(f"br label %{end}")
        self.label()


def extract(text, lanes, projected):
    packet = launch.route(text, lanes, derivative=True)
    worker = list(launch.function(text, "define internal void @mrlang_kernel_voxels("))[
        1:
    ]
    delta = 26 * (lanes - 4)
    base = (2636 if projected else 2563) + delta
    row = base - (7 if projected else 36)
    s = Slice(worker, base, lanes)
    indices = [114] + [115 + 6 * k for k in range(1, lanes)]
    required = ["%113 = add i64 %1, -1"]
    for i, k in enumerate(indices):
        if i:
            required.append(f"%{k-1} = add i64 %0, {i}")
        x = k - 1 if i else 0
        required.append(f"%{k} = call i64 @llvm.smin.i64(i64 %{x}, i64 %113)")
    if projected:
        scratch, imag_signal = projected_reads(
            worker, s.start, base, lanes, 272 + delta
        )
        real_signal = scratch + 1
        required += [
            f"%{271+delta} = mul i64 %34, 6",
            f"%{272+delta} = alloca {s.vec}, i64 %{271+delta}, align {4*lanes}",
            f"%{280+delta} = udiv i64 %82, %34",
            f"%{283+delta} = icmp slt i64 %{282+delta}, %{280+delta}",
            f"%{2626+delta} = icmp slt i64 %{2625+delta}, %34",
            f"%{row-1} = mul i64 %{2625+delta}, %{280+delta}",
            f"%{row} = add i64 %{row-1}, %{282+delta}",
            f"%{base-6} = mul i64 %{2625+delta}, 6",
        ]
    else:
        real_signal, imag_signal = base - 16, base - 13
        required += [
            f"%{2338+delta} = mul i64 %{2335+delta}, %21",
            f"%{2339+delta} = getelementptr i32, ptr %17, i64 %{2338+delta}",
            f"%{row-2} = getelementptr i32, ptr %{2339+delta}, i64 2",
            f"%{row-1} = load i32, ptr %{row-2}, align 4",
            f"%{row} = sext i32 %{row-1} to i64",
        ]
    for line in required:
        if line not in worker:
            raise ValueError(f"missing {line}")

    start = s.value("shl i64 %0, 1")
    signal = s.pair(f"%{real_signal}", f"%{imag_signal}")
    left = s.value("sub i64 %1, %0")
    full = s.value(f"icmp sgt i64 {left}, {lanes-1}")
    s.write(signal, row, start, left, full, "")
    ar, real = s.read(indices, 87, 90)
    ai, imag = s.read(indices, 92, 95)
    slope, chain = s.read(indices, 97, 102)
    v = s.vec

    def mul(x, y):
        return s.value(f"fmul contract {v} {x}, {y}")

    # GCC and Clang evaluate independent builder arguments in different
    # orders. Preserve exact SSA dependence and the order of subtraction.
    def real_part(x, y, re, im):
        if s.lines[0] == f"%{s.n} = fmul contract {v} {y}, {im}":
            ii, rr = mul(y, im), mul(x, re)
        else:
            rr, ii = mul(x, re), mul(y, im)
        return s.value(f"fsub contract {v} {rr}, {ii}")

    def imag_part(x, y, re, im):
        ir, ri = mul(y, re), mul(x, im)
        return s.value(f"fadd contract {v} {ri}, {ir}")

    for col in range(2):
        if col:
            if not projected:
                ar, ai = s.reload(real), s.reload(imag)
            slope = s.reload(chain, True)
        if projected:
            scaled = []
            for field in [2 + 2 * col, 3 + 2 * col]:
                ptr = s.value(f"getelementptr {v}, ptr %{scratch}, i64 {field}")
                num = s.value(f"load {v}, ptr {ptr}, align {4*lanes}")
                scaled.append(mul(num, slope))
            re, im = scaled
            x, y = ar, ai
        else:
            x, y = mul(ar, slope), mul(ai, slope)
            re, im = f"%{base-10+6*col}", f"%{base-7+6*col}"

        if projected and imag_signal < real_signal:
            b, a = imag_part(x, y, re, im), real_part(x, y, re, im)
        else:
            a, b = real_part(x, y, re, im), imag_part(x, y, re, im)
        s.write(
            s.pair(a, b), row, start, left, full, (1 if projected else 14) + col, col
        )
    iv, init, entry = (2625, 0, 2623) if projected else (2335, 2330, 2252)
    initial = "0" if projected else f"%{init+delta}"
    phi = f"%{iv+delta} = phi i64 [ %{s.n}, %{s.n-1} ], [ {initial}, %{entry+delta} ]"
    if phi not in worker:
        raise ValueError("unexpected loop latch")
    s.value(f"add i64 %{iv+delta}, 1")
    s.check(f"br label %{iv-1+delta}")
    protected = {79, 80, 81, 84, *range(86, 112), *range(base, s.n)}
    for line in worker[: s.start] + list(s.lines):
        if line == phi:
            continue
        if any(int(ref) in protected for ref in findall(r"%(\d+)\b", line)):
            raise ValueError(f"unexpected derivative access or branch {line}")
    return packet


def certificates():
    yield """-- Generated by compiler/test/test_profile_derivative_certificate.py
import MriVerification.ProfileDerivative

namespace MriVerification.ProfileDerivativeProducts
open ProfileLaunch ProfileStore

def packet : Route where"""
    packet = extract(compiled(4, False), 4, False)
    for field, value in packet.items():
        if isinstance(value, list):
            value = (
                "["
                + ",\n     ".join(
                    ", ".join(map(str, value[i : i + 15]))
                    for i in range(0, len(value), 15)
                )
                + "]"
            )
        yield f"  {field} := {value}"
    yield "\nexample : packet.matchesPacket 111 := by decide"
    text = compiled(4, False)
    for old, new in (
        ("ptr %loadgep_66, i64 %71", "ptr %loadgep_62, i64 %71"),
        ("i64 %75, i64 %76, i64 %77) #0", "i64 %76, i64 %75, i64 %77) #0"),
    ):
        changed = extract(change(text, old, new), 4, False)
        diff = [
            (i, k)
            for i, k in enumerate(changed["reloads"])
            if k != packet["reloads"][i]
        ]
        assert diff
        reloads = "packet.reloads"
        for i, k in diff:
            reloads = f"({reloads}.set {i} {k})"
        yield (
            "example : ¬ Route.matchesPacket "
            f"{{ packet with reloads := {reloads} }} 111 := by decide"
        )
    yield ""
    widths = sorted(set(indirect.parallel._compile._LANES.values()))
    assert widths == [4, 8, 16]
    for n in widths:
        for projected in (False, True):
            assert extract(compiled(n, projected), n, projected) == packet
        yield (
            f"example : Layout.accepts ⟨{n}, {n.bit_length()-1}, 1, "
            f"{n-1}, 1, {list(range(2*n))}⟩ := by decide"
        )
    yield "\nend MriVerification.ProfileDerivativeProducts"


def test_derivative_products():
    assert "\n".join(certificates()) + "\n" == CHECKED.read_text()


@pytest.mark.parametrize("lanes", [4, 8, 16])
@pytest.mark.parametrize("projected", [False, True])
def test_refuse_mutated_derivative(lanes, projected):
    text = compiled(lanes, projected)
    extract(text, lanes, projected)
    base = (2636 if projected else 2563) + 26 * (lanes - 4)
    row = base - (7 if projected else 36)
    tail = 2 if projected else 15
    if projected:
        with pytest.raises(ValueError):
            extract(change(text, "mul i64 %34, 6", "mul i64 %34, 4"), lanes, projected)
        scratch = (
            base - 2
            if f"%{base-5} = or disjoint i64 %{base-6}, 1" in text
            else base - 5
        )
        with pytest.raises(ValueError):
            extract(
                change(
                    text,
                    f"or disjoint i64 %{base-6}, 1",
                    f"or disjoint i64 %{base-6}, 2",
                ),
                lanes,
                projected,
            )
        for k in (2, 3, 4, 5):
            slot = f"ptr %{scratch}, i64 {k}"
            with pytest.raises(ValueError):
                extract(change(text, slot, f"ptr %{scratch}, i64 6"), lanes, projected)
    for old, new in (
        ("%114 = call i64 @llvm.smin.i64", "%114 = call i64 @llvm.smax.i64"),
        ("mul i64 %114, %90", "mul i64 %114, %95"),
        ("mul i64 %121, %102", "mul i64 %121, %101"),
        ("ptr %104, i64 %105", "ptr %80, i64 %105"),
        (f"mul i64 %{row}, %109", f"mul i64 %{row}, %110"),
        (", i64 %110\n", ", i64 %109\n"),
        (f"shl i32 %.tr{tail}, 1", f"shl i32 %.tr{tail}, 2"),
        (f"br i1 %{base+3}, label %{base+4}", f"br i1 %{base+3}, label %{base+9}"),
        ("shl i64 %0, 1", "shl i64 %0, 2"),
        ("%113 = add i64 %1, -1", "store float 0.0, ptr %104\n  %113 = add i64 %1, -1"),
        ("shl i64 %87, ", "lshr i64 %87, "),
    ):
        with pytest.raises(ValueError):
            extract(change(text, old, new), lanes, projected)


if __name__ == "__main__":
    print("\n".join(certificates()))
