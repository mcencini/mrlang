"""Actual-source host ctypes/layout and moment loop correspondence, #173/#230.

Run from a source checkout with Python stdlib, a C++17 compiler and OpenMP:
    python verification/diagnostics/check_moments_abi.py
Only valid bounded descriptors; no packaged/GPU or general proof claim.
"""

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
        if isinstance(node, ast.ClassDef) and node.name in ("_Draw", "_Sums"):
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


def main():
    env = declarations()
    types = [("Draw", env["_Draw"]), ("Sums", env["_Sums"])]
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
            f"Sums={C.sizeof(env['_Sums'])} bytes"
        )
        run = lib.mrlang_cpu_moments
        run.argtypes = [C.POINTER(env["_Sums"]), C.c_int32, C.c_int32]
        run.restype = C.c_int64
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
