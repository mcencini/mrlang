"""Follow the CPU EPG packet through OpenMP's captured structure."""

import re
from collections import deque
from pathlib import Path

import pytest
import test_indirect_certificate as indirect
from test_indirect_certificate import change, match

pytestmark = indirect.pytestmark
CHECKED = (
    indirect.parallel.ROOT / "verification/MriVerification/ProfileLaunchProducts.lean"
)


def function(text, header, words=85):
    record = "{ " + ", ".join(["ptr"] * words) + " }"
    if text.count(header) != 1:
        raise ValueError(f"expected exactly one {header}")
    body = text.split(header)[1].split("\n}", 1)[0].replace(record, "record")
    return deque(
        line.partition(";")[0].strip() for line in body.splitlines() if line.strip()
    )


def expect(lines, line):
    if lines.popleft() != line:
        raise ValueError(f"expected {line}")


def field(lines, base, ordinal):
    if not ordinal:
        return base
    flag = "inbounds " if base == "%structArg" else ""
    (name,) = match(
        rf"(%[.\w]+) = getelementptr {flag}record, ptr {base}, i64 0, i32 {ordinal}",
        lines.popleft(),
    )
    return name


def capture(text, *, derivative=False):
    # The derivative worker appends amplitude real and imaginary vectors,
    # chain matrix and complex Jacobian, flattened into rank-1/1/2/3 memrefs.
    extra = ["ptr", "ptr", "i64", "i64", "i64"] * 2
    for rank in (2, 3):
        extra += ["ptr", "ptr"] + ["i64"] * (1 + 2 * rank)
    baseline = indirect.fixture("profile.ll").splitlines()[0]
    if derivative:
        more = ", ".join(f"{ty} %{i+86}" for i, ty in enumerate(extra))
        baseline = baseline.removesuffix(") {") + ", " + more + ") {"
    words_count = 111 if derivative else 85
    integers = 77 if derivative else 59
    lines = function(text, "define void @mrlang_kernel(", words_count)
    (signature,) = match(r"(.*)\) \{", lines.popleft())
    # Every width must have the exact same descriptor argument types.
    types = [arg.split()[0] for arg in signature.split(", ")]
    args = [f"{kind} %{i}" for i, kind in enumerate(types)]
    worker = ["i64 %0", "i64 %1"] + [f"{kind} %{i+2}" for i, kind in enumerate(types)]
    header = "define internal void @mrlang_kernel_voxels(" + ", ".join(worker) + ") {"
    if (
        signature != ", ".join(args)
        or len(args) != words_count - 1
        or header != baseline
        or header not in text
    ):
        raise ValueError("unexpected entry packet")
    expect(lines, "%structArg = alloca record, align 8")
    allocated = set()
    for _ in range(integers):
        (temp,) = match(r"(%\.reloaded\d*) = alloca i64, align 8", lines.popleft())
        allocated.add(temp)
    expect(lines, "br label %entry")
    expect(lines, "entry:")
    width, shift = match(rf"%{words_count} = lshr i64 %(\d+), (\d+)", lines.popleft())
    expect(
        lines,
        "%omp_global_thread_num = call i32 @__kmpc_global_thread_num(ptr nonnull @1)",
    )
    words = {f"%{i}": i + 1 for i, kind in enumerate(types) if kind == "ptr"}
    for _ in range(integers):
        source, temp = match(
            r"store i64 %(\d+), ptr (%\.reloaded\d*), align 4", lines.popleft()
        )
        if temp not in allocated:
            raise ValueError("missing or duplicate integer temporary")
        allocated.remove(temp)
        words[temp] = 0 if int(source) == words_count else int(source) + 1
    expect(lines, "br label %omp_parallel")
    expect(lines, "omp_parallel:")
    slots = []
    for i in range(words_count):
        target = field(lines, "%structArg", i)
        (src,) = match(
            rf"store ptr (%[.\w]+), ptr {re.escape(target)}, align 8", lines.popleft()
        )
        if src not in words:
            raise ValueError("unknown capture")
        slots.append((words[src], "i64" if src.startswith("%.") else "ptr"))
    expect(
        lines,
        "call void (ptr, i32, ptr, ...) @__kmpc_fork_call(ptr nonnull @1, "
        "i32 1, ptr nonnull @mrlang_kernel..omp_par, ptr nonnull %structArg)",
    )
    return int(width), int(shift), slots, types


def extract(text):
    indirect.extract_profile(text)
    return route(text, 4)


def route(text, lanes, *, derivative=False):
    if lanes not in (4, 8, 16):
        raise ValueError("unexpected EPG vector width")
    width, shift, slots, types = capture(text, derivative=derivative)
    lines = function(text, "define internal void @mrlang_kernel..omp_par(", len(slots))
    expect(lines, "ptr noalias %tid.addr, ptr noalias %zero.addr, ptr %0) #0 {")
    expect(lines, "omp.par.entry:")
    sources = {}
    for i in range(len(slots)):
        address = field(lines, "%0", i)
        (name,) = match(
            rf"(%[.\w]+) = load ptr, ptr {re.escape(address)}, align 8", lines.popleft()
        )
        sources[name] = i
    for _ in range(types.count("i64") + 1):
        name, pointer = match(
            r"(%\d+) = load i64, ptr (%[.\w]+), align 4", lines.popleft()
        )
        if pointer not in sources or slots[sources[pointer]][1] != "i64":
            raise ValueError("invalid integer reload")
        sources[name] = sources[pointer]
    # The packet is now SSA. Only the starting voxel is loop-local.
    calls = [line for line in lines if "@mrlang_kernel_voxels(" in line]
    if len(calls) != 1 or text.count("call void @mrlang_kernel_voxels(") != 1:
        raise ValueError("unexpected worker calls")
    loop = Path(__file__).with_name("profile-launch.ll.in").read_text()
    loop = loop.replace("$SMALL", str(lanes + 1)).replace(
        "$SHIFT", str(lanes.bit_length() - 1)
    )
    if derivative:
        # Eighteen more integer reloads precede the same static loop.
        loop = re.sub(
            r"%(\d+)", lambda m: f"%{int(m[1])+18}" if int(m[1]) >= 60 else m[0], loop
        )
    start = 88 if derivative else 70
    if list(lines) != loop.replace("$WORKER", calls[0]).splitlines():
        raise ValueError("unexpected group schedule or worker call site")
    (given,) = match(
        rf"call void @mrlang_kernel_voxels\(i64 %{start}, (.*)\) #0", calls[0]
    )
    reloads = []
    for arg, kind in zip(given.split(", "), ["i64", *types], strict=True):
        (name,) = match(rf"{kind} (%[.\w]+)", arg)
        if name not in sources or slots[sources[name]][1] != kind:
            raise ValueError("invalid worker operand")
        reloads.append(sources[name])
    return dict(
        width=width, shift=shift, captures=[v for v, _ in slots], reloads=reloads
    )


def certificates():
    yield """-- Generated by compiler/test/test_profile_launch_certificate.py
import MriVerification.ProfileLaunch

namespace MriVerification.ProfileLaunchProducts
open ProfileLaunch

def packet : Route where"""
    text = indirect.profile()
    packet = extract(text)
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
    yield "\nexample : packet.accepts := by decide"
    for old, new in (
        ("lshr i64 %81, 1", "lshr i64 %80, 1"),
        ("lshr i64 %81, 1", "lshr i64 %81, 2"),
        ("store i64 %3, ptr %.reloaded8", "store i64 %4, ptr %.reloaded8"),
        ("store ptr %68, ptr %gep_87", "store ptr %67, ptr %gep_87"),
        ("ptr %loadgep_46, i64 %47", "ptr %loadgep_42, i64 %47"),
        ("ptr %loadgep_2, i64 %2", "ptr %loadgep_2, i64 %3"),
    ):
        altered = extract(change(text, old, new))
        (name,) = (k for k in packet if packet[k] != altered[k])
        value = altered[name]
        if isinstance(value, list):
            (i,) = (i for i, x in enumerate(value) if x != packet[name][i])
            value = f"packet.{name}.set {i} {value[i]}"
        update = f"{{ packet with {name} := {value} }}"
        yield f"example : ¬ Route.accepts {update} := by decide"
    yield "\nend MriVerification.ProfileLaunchProducts"


def test_profile_launch_products():
    assert "\n".join(certificates()) + "\n" == CHECKED.read_text()


def test_refuse_mutated_wrapper():
    text = indirect.profile()
    for old, new in (
        ("lshr i64 %61, 2", "lshr i64 %61, 1"),
        ("shl i64 %69, 2", "shl i64 %69, 3"),
        ("icmp ult i64 %omp_loop.iv, %68", "icmp ule i64 %omp_loop.iv, %68"),
        ("ptr %structArg, i64 0, i32 1", "ptr %structArg, i64 0, i32 0"),
        ("store i64 %3, ptr %.reloaded8", "store i64 %3, ptr %.reloaded7"),
        ("ptr nonnull %structArg)", "ptr nonnull %.reloaded)"),
        ("ptr %0, i64 0, i32 60", "ptr %0, i64 0, i32 61"),
        ("load i64, ptr %loadgep_.reloaded7", "load i64, ptr %loadgep_2"),
        ("ptr %loadgep_46, i64 %47", "ptr %loadgep_.reloaded7, i64 %47"),
    ):
        with pytest.raises(ValueError):
            extract(change(text, old, new))


if __name__ == "__main__":
    print("\n".join(certificates()))
