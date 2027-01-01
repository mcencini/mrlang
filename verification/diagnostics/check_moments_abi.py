"""Actual-source host ctypes/layout and moment loop correspondence, #173/#230.

Run from a source checkout with Python stdlib, a C++17 compiler and OpenMP:
    python verification/diagnostics/check_moments_abi.py
Add --lean to compare compiled descriptor guards, packed counters and
nonlinear centred sums with Lean 4.19 on PATH. No packaged/GPU claim.
"""

import argparse
import ast
import ctypes as C
import itertools
import math
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def declarations():
    tree = ast.parse((ROOT / "src/mrlang/uncertainty.py").read_text())
    selected = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in ("_Draw", "_Sums", "_Group"):
            selected.append(node)
        if isinstance(node, ast.Assign):
            targets = node.targets
            if any(
                isinstance(t, ast.Name) and t.id == "OUTPUTS" for t in targets
            ) or any(
                isinstance(t, ast.Tuple)
                and [getattr(x, "id", None) for x in t.elts]
                == ["PRODUCTS", "CENTRED", "MERGE"]
                for t in targets
            ):
                selected.append(node)
    env = {"ctypes": C}
    exec(
        compile(ast.Module(body=selected, type_ignores=[]), "<actual ctypes>", "exec"),
        env,
    )
    return env


def layout_code(types):
    code = [
        '#include "runtime/moments.h"',
        "#include <cstddef>",
        "using namespace mrlang_moments;",
        'extern "C" int draw_ok(const Draw *d, int back) { return valid(*d, back); }',
        'extern "C" int sum_ok(const Sums *s) { return valid(*s, PRODUCTS); }',
        'extern "C" uint64_t word(uint64_t n, int k) { return counter_word(n, k); }',
    ]
    values = ["OUTPUTS", "PRODUCTS", "CENTRED", "MERGE"]
    for native, py in types:
        values += [f"sizeof({native})", f"alignof({native})"]
        for name, _ in py._fields_:
            values += [
                f"offsetof({native}, {name})",
                f"sizeof((({native}*)nullptr)->{name})",
            ]
    code += [
        'extern "C" long layout(int i) {',
        " static const long data[] = {" + ", ".join(values) + "};",
        " return data[i];",
        "}",
    ]
    return "\n".join(code)


def layout_expected(env, types):
    out = [env[x] for x in ("OUTPUTS", "PRODUCTS", "CENTRED", "MERGE")]
    for _, py in types:
        out += [C.sizeof(py), C.alignment(py)]
        for name, typ in py._fields_:
            out += [getattr(py, name).offset, C.sizeof(typ)]
    return out


def moments(run, desc, way, count, n, pairs, stride, draws, threads):
    total = (C.c_float * (len(pairs) * n))()
    mean = (C.c_float * (count * n))()
    inds = (C.c_int32 * (2 * len(pairs)))(*itertools.chain.from_iterable(pairs))
    d = desc(
        voxels=n,
        count=len(pairs),
        outputs=count,
        more=1,
        sum=C.addressof(total),
        pairs=C.addressof(inds),
    )
    if way == 1:
        d.mean = C.addressof(mean)
    for k, values in enumerate(draws):
        arrays = []
        for i, vs in enumerate(values):
            a = (C.c_float * (n * stride[i]))()
            for j, v in enumerate(vs):
                a[j * stride[i]] = v
            arrays.append(a)
            d.v[i] = C.addressof(a)
            d.step[i] = stride[i]
        d.before = k
        assert run(C.byref(d), way, threads) == 0
    return list(total), list(mean)


def grouped(run, desc, n, pairs, stride, draws, threads):
    lanes = len(draws)
    total = (C.c_float * (len(pairs) * n))()
    inds = (C.c_int32 * (2 * len(pairs)))(*itertools.chain.from_iterable(pairs))
    g = desc()
    s = g.sums
    s.outputs, s.voxels, s.count, s.more = len(stride), n, len(pairs), lanes
    s.sum, s.pairs = C.addressof(total), C.addressof(inds)
    buffers = []
    for i, step in enumerate(stride):
        # Independent row padding, deliberately unrelated to the pixel stride.
        jump = n * step + i + 3
        data = (C.c_float * (jump * lanes))()
        buffers.append(data)
        for k, values in enumerate(draws):
            for j, value in enumerate(values[i]):
                data[jump * k + j * step] = value
        s.step[i], g.stride[i], s.v[i] = step, jump, C.addressof(data)
    for bad in (1, lanes - 1, 9):
        assert run(C.byref(g), bad, threads) != 0
    legal = g.stride[0]
    for bad in (-1, 2**63 - 1):
        g.stride[0] = bad
        assert run(C.byref(g), lanes, threads) != 0
    g.stride[0] = legal
    assert run(C.byref(g), lanes, threads) == 0
    return list(total)


def joined(run, desc, n, count, pairs, left, right, threads):
    # The native merge descriptor consumes the other means as its views.
    total = (C.c_float * len(left[0]))(*left[0])
    mean = (C.c_float * len(left[1]))(*left[1])
    other = (C.c_float * len(right[0]))(*right[0])
    other_mean = (C.c_float * len(right[1]))(*right[1])
    inds = (C.c_int32 * (2 * len(pairs)))(*itertools.chain.from_iterable(pairs))
    d = desc(
        voxels=n,
        count=len(pairs),
        outputs=count,
        before=2,
        more=2,
        sum=C.addressof(total),
        mean=C.addressof(mean),
        other=C.addressof(other),
        pairs=C.addressof(inds),
    )
    for i in range(count):
        d.v[i] = C.addressof(other_mean) + i * n * C.sizeof(C.c_float)
        d.step[i] = 1
    assert run(C.byref(d), 2, threads) == 0
    return list(total), list(mean)


def guard_witnesses(env, lib, run, tmp):
    """The actual C++ guards run on bounded and deliberately extreme
    descriptors. No pointer from an extreme descriptor is dereferenced."""
    draw, sums = env["_Draw"], env["_Sums"]
    lib.draw_ok.argtypes = [C.POINTER(draw), C.c_int]
    lib.sum_ok.argtypes = [C.POINTER(sums)]
    lib.word.restype = C.c_uint64
    lib.word.argtypes = [C.c_uint64, C.c_int]
    checks = []

    def guard(test, result):
        checks.append(f"#guard ({test}) == {str(bool(result)).lower()}")

    dummy = C.c_float(0)
    ptr = C.addressof(dummy)
    top = 2**63 - 1
    base = dict(outer=3, inner=7, C=5, first=1, channels=4, parts=2, number=7)
    changes = [
        {},
        {"outer": 0},
        {"inner": 0},
        {"outer": top},
        {"inner": top},
        {"outer": top // 56},
        {"outer": top // 56 + 1},
        {"first": 0, "channels": 5},
        {"first": 5},
        {"channels": 0},
        {"parts": 0},
        {"parts": 3},
        {"number": 2**44 - 1},
        {"number": 2**44},
        {"offset": top - 21},
        {"offset": top - 20},
        {"C": 32768},
        {"C": 32769},
        {"C": 2**21},
        {"C": 2**21 + 1},
        {"step": (top // 4, 0, 0)},
        {"step": (0, top, 1)},
        {"step": (0, 0, top // 24)},
        {"step": (0, 0, top // 24 + 1)},
    ]
    for more, mixed, back in itertools.product(changes, (False, True), (False, True)):
        fields = base | more
        steps = fields.pop("step", (35, 7, 1))
        offset = fields.pop("offset", 0)
        d = draw(**fields, out=ptr, factor=ptr if mixed else None, scale=ptr)
        setattr(d, "from", offset)
        d.step[:] = steps
        numbers = " ".join(
            map(
                str,
                [
                    d.outer,
                    d.inner,
                    d.C,
                    d.first,
                    d.channels,
                    d.parts,
                    offset,
                    d.number,
                    *steps,
                ],
            )
        )
        args = f"{numbers} {mixed} {back} true".lower()
        guard(f"accepts {args}", lib.draw_ok(C.byref(d), back))

    for n, step in itertools.product((1, 2, 1025, top // 4, top), (0, 1, 2, 3, top)):
        s = sums(outputs=1, count=1, voxels=n, more=1, sum=ptr, pairs=ptr)
        s.v[0], s.step[0] = ptr, step
        guard(
            f"decide ({n} ≤ room+1) && fits room ({n}-1) {step}", lib.sum_ok(C.byref(s))
        )

    for number, k in itertools.product((0, 1, 2**44 - 1), (0, 1, 2, 32767, 2**21 - 1)):
        checks.append(f"#guard (counter {number} {k}).1 == {lib.word(number, k)}")

    for law in ([-1, 1] * 4, [-2, 2] + [0] * 6):
        draws = [[[x * x], [2 * x * x]] for x in law]
        total, _ = moments(run, sums, 1, 2, 1, [(0, 1)], [1, 1], draws, 1)
        rounded = round(total[0])
        assert abs(rounded - total[0]) < 1e-5
        checks.append(f"#guard cross {law} 1 2 == {rounded}")

    source = ROOT / "verification/MriVerification/SourcePartition.lean"
    out = tmp / "MomentEvidence.lean"
    out.write_text(
        source.read_text()
        + "\nopen MriVerification.SourcePartition\n"
        + "\n".join(checks)
    )
    subprocess.run(["lean", str(out)], check=True)
    print(f"{len(checks)} native guard, counter and centred-law comparisons with Lean")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lean", action="store_true")
    args = parser.parse_args()
    env = declarations()
    types = [("Draw", env["_Draw"]), ("Sums", env["_Sums"]), ("Group", env["_Group"])]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        layout = tmp / "layout.cpp"
        layout.write_text(layout_code(types))
        so = tmp / "moments.so"
        subprocess.run(
            [
                os.environ.get("CXX", "g++"),
                "-std=c++17",
                "-O2",
                "-shared",
                "-fPIC",
                "-fopenmp",
                "-fsanitize=undefined",
                "-fno-sanitize-recover=all",
                "-I",
                str(ROOT),
                str(layout),
                str(ROOT / "runtime/cpu/moments.cpp"),
                "-o",
                str(so),
            ],
            check=True,
        )
        lib = C.CDLL(str(so))
        lib.layout.argtypes = [C.c_int]
        lib.layout.restype = C.c_long
        expected = layout_expected(env, types)
        assert [lib.layout(i) for i in range(len(expected))] == expected
        print(
            f"{len(expected)} layout/enum comparisons: Draw={C.sizeof(env['_Draw'])}, "
            f"Sums={C.sizeof(env['_Sums'])}, Group={C.sizeof(env['_Group'])} bytes"
        )
        run = lib.mrlang_cpu_moments
        run.argtypes = [C.POINTER(env["_Sums"]), C.c_int32, C.c_int32]
        run.restype = C.c_int64
        if args.lean:
            guard_witnesses(env, lib, run, tmp)
        group = lib.mrlang_cpu_probe_group
        group.argtypes = [C.POINTER(env["_Group"]), C.c_int32, C.c_int32]
        group.restype = C.c_int64
        checks = 0
        for n, count in [(1, 1), (17, 32), (1025, 3), (2049, 7)]:
            pairs = list(itertools.combinations_with_replacement(range(count), 2))
            stride = [1 + i % 3 for i in range(count)]
            draws = [
                [
                    [((j * 3 + i * 5 + k * 7) % 17) - 8 for j in range(n)]
                    for i in range(count)
                ]
                for k in range(4)
            ]
            expect_mean = [
                sum(v[i][j] for v in draws) / len(draws)
                for i in range(count)
                for j in range(n)
            ]
            expect_prod = [
                sum(v[i][j] * v[m][j] for v in draws)
                for i, m in pairs
                for j in range(n)
            ]
            expect_center = [
                sum(
                    (v[i][j] - expect_mean[i * n + j])
                    * (v[m][j] - expect_mean[m * n + j])
                    for v in draws
                )
                for i, m in pairs
                for j in range(n)
            ]
            for threads in (1, 4):
                prod, _ = moments(
                    run, env["_Sums"], 0, count, n, pairs, stride, draws, threads
                )
                cent, mean = moments(
                    run, env["_Sums"], 1, count, n, pairs, stride, draws, threads
                )
                assert prod == expect_prod
                assert (
                    grouped(group, env["_Group"], n, pairs, stride, draws, threads)
                    == prod
                )
                checks += len(prod)
                assert all(
                    math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-5)
                    for a, b in zip(cent, expect_center, strict=True)
                )
                assert all(
                    math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-5)
                    for a, b in zip(mean, expect_mean, strict=True)
                )
                left = moments(
                    run, env["_Sums"], 1, count, n, pairs, stride, draws[:2], threads
                )
                right = moments(
                    run, env["_Sums"], 1, count, n, pairs, stride, draws[2:], threads
                )
                merged, merged_mean = joined(
                    run, env["_Sums"], n, count, pairs, left, right, threads
                )
                assert all(
                    math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-5)
                    for a, b in zip(merged, expect_center, strict=True)
                )
                assert all(
                    math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-5)
                    for a, b in zip(merged_mean, expect_mean, strict=True)
                )
                checks += (
                    len(prod) + len(cent) + len(mean) + len(merged) + len(merged_mean)
                )
        print(f"{checks} actual native float product/centred/merge/mean comparisons")


if __name__ == "__main__":
    main()
