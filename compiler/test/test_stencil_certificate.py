"""Finite exact signed incidence certificates for routed complex CPU stencils."""

import functools
import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPT = Path(os.environ.get("MRLANG_OPT", ROOT / "build/compiler/mrlang-opt"))
CHECKED = ROOT / "verification/MriVerification/StencilProducts.lean"
pytestmark = pytest.mark.skipif(not OPT.is_file(), reason="needs mrlang-opt")
CASES = (
    ("zero", 3, False, [(0, 1, 1, -1), (0, 1, 1, -1), (1, 0, 0, 1)]),
    ("periodic", 3, True, [(0, 1, 0, -(2**63)), (1, 0, 1, 2**63 - 1)]),
    ("clamp", 4, True, [(1, 0, 0, 2), (0, 1, 1, -1), (1, 0, 0, 2)]),
)
VAR = r"%[-\w]+"
MASK = 2**64 - 1


def types(case):
    _, n, varying, _ = case
    return (
        f"tensor<2x{n}xcomplex<f64>>",
        "tensor<2x" + (f"{n}x" if varying else "") + "complex<f64>>",
    )


def source(k, adj):
    case = CASES[k]
    mode, _, _, terms = case
    grid, weights = types(case)
    routes = ", ".join(str(a) for *r, _ in terms for a in r)
    shifts = ", ".join(str(d) for *_, d in terms)
    op = f"!mri.linop<{grid} -> {grid}>"
    text = f"""
    func.func @stencil(%x: {grid}, %w: {weights}) -> {grid} {{
      %a = mri.stencil %w {{routes = array<i64: {routes}>,
        offsets = array<i64: {shifts}>, clamp = array<i1: {str(mode=="clamp").lower()}>,
        periodic = array<i1: {str(mode=="periodic").lower()}>}} : {weights} as {op}
      %b = mri.adjoint %a : {op}
      %y = mri.apply {"%b" if adj else "%a"}, %x : {op}, {grid}
      return %y : {grid}
    }}
    """
    return text


@functools.cache
def lowered(k, adj):
    text = source(k, adj)
    return subprocess.run(
        [OPT, "--mri-lower-to-linalg", "--canonicalize", "--cse", "-"],
        input=text,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout


def neg(poly):
    return [(not sign, variables) for sign, variables in poly]


def value(rhs, env, shape, index):
    """Interpret scalar SSA over 64-bit indices and signed formal monomials."""
    if m := re.fullmatch(r"arith.constant (-?\d+) : index", rhs):
        return int(m[1]) & MASK
    if rhs == "arith.constant 0.000000e+00 : f64":
        return []
    if m := re.fullmatch(r"linalg.index ([01]) : index", rhs):
        return index[int(m[1])]
    loads = env.get(None)
    instruction = r"tensor\.extract" if loads is None else r"memref\.load"
    dtype = "tensor" if loads is None else "memref"
    if m := re.fullmatch(instruction + r" (%arg[01])\[([^]]+)\] : (.+)", rhs):
        a = int(m[1][-1])
        dims = shape[a]
        assert m[3] == dtype + "<" + "".join(f"{n}x" for n in dims) + "complex<f64>>"
        i = 0
        for n, key in zip(dims, m[2].split(", "), strict=True):
            assert 0 <= env[key] < n, "speculative extract outside the grid"
            i = i * n + env[key]
        if loads is not None:
            loads.add((a, tuple(env[key] for key in m[2].split(", "))))
        return tuple([(False, [(a, 2 * i + part)])] for part in range(2))
    op, _, tail = rhs.partition(" ")
    args, _, ty = tail.partition(" : ")
    cond = ""
    if op == "arith.cmpi":
        cond, _, args = args.partition(", ")
    v = [env[key] for key in args.split(", ")]
    match op, ty, cond, v:
        case "arith.addi", "index", "", [x, y]:
            return (x + y) & MASK
        case "arith.cmpi", "index", "ult", [x, y]:
            return x < y
        case "arith.cmpi", "index", "eq", [x, y]:
            return x == y
        case "arith.select", "index" | "complex<f64>", "", [p, x, y]:
            return x if p else y
        case "complex.create", "complex<f64>", "", [real, imag]:
            return real, imag
        case "complex.re", "complex<f64>", "", [z]:
            return z[0]
        case "complex.im", "complex<f64>", "", [z]:
            return z[1]
        case "arith.negf", "f64", "", [x]:
            return neg(x)
        case "arith.mulf", "f64", "", [x, y]:
            return [(a != b, sorted(u + v)) for a, u in x for b, v in y]
        case "arith.addf", "f64", "", [x, y]:
            return x + y
        case "arith.subf", "f64", "", [x, y]:
            return x + neg(y)
    raise ValueError(f"unrecognized instruction {rhs}")


def region(lines):
    block = []
    for line in lines:
        if line in ("}", "} else {"):
            return block, line
        if line.endswith("{"):
            body, end = region(lines)
            other = None
            if end == "} else {":
                other, end = region(lines)
            assert end == "}"
            block.append((line, body, other))
        else:
            block.append((line, None, None))
    return block, None


def evaluate(block, env, shape, index, kind):
    env = env.copy()
    for pos, (line, body, other) in enumerate(block):
        if m := re.fullmatch(rf"{kind}\.yield ({VAR}) : complex<f64>", line):
            assert pos == len(block) - 1
            return env[m[1]]
        name, rhs = line.split(" = ", 1)
        if body is None:
            env[name] = value(rhs, env, shape, index)
        elif m := re.fullmatch(rf"scf\.if ({VAR}) -> \(complex<f64>\) [{{]", rhs):
            assert other is not None
            env[name] = evaluate(body if env[m[1]] else other, env, shape, index, "scf")
        else:
            m = re.fullmatch(
                rf"scf\.for ({VAR}) = ({VAR}) to ({VAR}) step ({VAR}) "
                rf"iter_args\(({VAR}) = ({VAR})\) -> \(complex<f64>\) [{{]",
                rhs,
            )
            assert m and other is None, rhs
            i, lo, hi, step, acc, start = m.groups()
            assert env[step] == 1 and env[lo] <= env[hi] <= shape[0][1]
            state = env[start]
            for j in range(env[lo], env[hi]):
                state = evaluate(body, env | {i: j, acc: state}, shape, index, "scf")
            env[name] = state
    raise ValueError("missing yield")


def extract(case, ir):
    """Every selected path of the concrete lowered tensor program."""
    _, n, varying, _ = case
    grid, weights = types(case)
    shape = ((2, n), (2, n) if varying else (2,))
    lines = [line.strip() for line in ir.splitlines() if line.strip()]
    assert lines[:3] == [
        "#map = affine_map<(d0, d1) -> (d0, d1)>",
        "module {",
        f"func.func @stencil(%arg0: {grid}, %arg1: {weights}) -> {grid} {{",
    ]
    assert lines[-4:] == [f"}} -> {grid}", f"return %1 : {grid}", "}", "}"]
    k = lines.index(f"%0 = tensor.empty() : {grid}")
    assert lines[k + 1 : k + 3] == [
        "%1 = linalg.generic {indexing_maps = [#map], iterator_types = "
        '["parallel", "parallel"]} '
        f"outs(%0 : {grid}) {{",
        "^bb0(%out: complex<f64>):",
    ]
    block, end = region(iter(lines[3:k] + lines[k + 3 : -4]))
    assert end is None
    atoms = []
    for channel in range(2):
        for i in range(n):
            pair = evaluate(block, {}, shape, (channel, i), "linalg")
            for part, poly in enumerate(pair):
                for sign, variables in poly:
                    (x, src), (w, weight) = variables
                    assert (x, w) == (0, 1)
                    atoms.append((2 * (channel * n + i) + part, src, weight, sign))
    return atoms


def generate():
    lines = [
        "import MriVerification.StencilEdges",
        "",
        "-- Generated by compiler/test/test_stencil_certificate.py.",
        "namespace MriVerification.StencilEdges",
        "",
        "set_option maxHeartbeats 4000000",
        "",
    ]
    for k, case in enumerate(CASES):
        mode, n, varying, terms = case
        for adj, label in [(False, "Forward"), (True, "Adjoint")]:
            atoms = extract(case, lowered(k, adj))
            rows = [f"⟨{y},{x},{w},{str(s).lower()}⟩" for y, x, w, s in atoms]
            lines.append(f"def {mode}{label} : List Atom :=")
            text = ",\n   ".join(
                ", ".join(rows[i : i + 4]) for i in range(0, len(rows), 4)
            )
            lines += ["  [" + text + "]", ""]
        lines += [
            f"theorem {mode}Lowering :",
            f"    accepts (spec .{mode} {n} {str(varying).lower()}",
            f"      {terms}) {mode}Forward {mode}Adjoint := by",
            "  decide +kernel",
            "",
        ]
    return "\n".join([*lines, "end MriVerification.StencilEdges", ""])


def test_stencil_certificate():
    assert generate() == CHECKED.read_text()


@pytest.mark.parametrize(
    "k,adj,old,new",
    [
        (2, True, "arith.negf %28 : f64", "arith.addf %28, %cst : f64"),
        (2, True, "to %11 step", "to %7 step"),
        (0, False, "tensor.extract %arg0[%c1,", "tensor.extract %arg0[%c0,"),
        (0, False, "arith.cmpi ult, %5, %c3", "arith.cmpi ult, %5, %c1"),
        (1, True, "tensor.extract %arg1[%c0,", "tensor.extract %arg1[%c1,"),
    ],
)
def test_mutations(k, adj, old, new):
    ir = lowered(k, adj)
    assert old in ir
    original = extract(CASES[k], ir)
    changed = extract(CASES[k], ir.replace(old, new, 1))
    # Even a certificate allowing permutations of the arithmetic must reject.
    assert sorted(original) != sorted(changed)


def test_speculative_read_checked():
    ir = lowered(0, False)
    with pytest.raises(AssertionError, match="outside the grid"):
        extract(CASES[0], ir.replace("%arg0[%c1, %7]", "%arg0[%c1, %5]", 1))
