"""Generate and independently replay rank-two Gram pass witnesses.

The translation template accepts a narrowly defined MLIR fragment. No
unrecognized operation, extra use or floating type can enter the proof.
"""

import argparse
import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEAN = HERE.parents[1] / "MriVerification/SubspaceGram.lean"
IMAGE = "tensor<?x?xcomplex<f32>>"


@dataclass(frozen=True)
class Guard:
    axis: int
    mask_rank: int
    once: bool
    real: bool

    def theorem(self):
        if (
            isinstance(self.axis, bool)
            or not isinstance(self.axis, int)
            or self.axis not in (0, 1)
            or isinstance(self.mask_rank, bool)
            or not isinstance(self.mask_rank, int)
            or not 1 <= self.mask_rank <= 2 - self.axis
            or not isinstance(self.once, bool)
            or not isinstance(self.real, bool)
            or self.once
            and not self.real
        ):
            raise ValueError("outside verified Gram scope")
        return (
            "MriVerification.gram_" + ("once" if self.once else "paired") + "_rewrite"
        )

    def modules(self):
        self.theorem()
        mask = (
            "tensor<"
            + "?x" * self.mask_rank
            + ("f32" if self.real else "complex<f32>")
            + ">"
        )
        result = "tensor<" + "?x" * (2 - self.axis) + "complex<f32>>"
        header = f"""!op = !mri.linop<{IMAGE} -> {IMAGE}>
func.func @f(%x: {IMAGE}, %basis: {IMAGE}, %mask: {mask}) -> {IMAGE} {{
"""

        def finish(a):
            return f""" %y = mri.apply {a}, %x : !op, {IMAGE}
 return %y : {IMAGE}
}}
"""

        attrs = " {varies = 3 : i64}" if self.once else ""
        source = (
            header
            + f""" %b = mri.mix %basis {{axis = {self.axis} : i64}} : {IMAGE} as !op
 %bh = mri.adjoint %b : !op
 %m = mri.multiply %mask{attrs} : {mask} as !op
"""
        )
        if self.once:
            source += " %a = mri.compose %bh, %m, %b : !op, !op, !op\n"
        else:
            source += " %mh = mri.adjoint %m : !op\n"
            source += " %a = mri.compose %bh, %mh, %m, %b : !op, !op, !op, !op\n"
        single = " {once}" if self.once else ""
        target = (
            header
            + f""" %g = mri.gram %mask, %basis{single} : {mask}, {IMAGE} -> {result}
 %p = mri.mix %g {{axis = {self.axis} : i64, packed = true}} : {result} as !op
"""
        )
        return source + finish("%a"), target + finish("%p")


def run(opt, module, *flags):
    return subprocess.run(
        [opt, "--verify-each", *flags, "-"],
        input=module,
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    ).stdout


def emit(opt, guard):
    source, _ = guard.modules()
    return dict(
        guard=asdict(guard),
        theorem=guard.theorem(),
        before=source,
        after=run(opt, source, "--mri-simplify-products=normal=true"),
    )


def verify(opt, certificate):
    guard = Guard(**certificate["guard"])
    before, expected = guard.modules()
    theorem = guard.theorem()
    if (
        certificate["theorem"] != theorem
        or "theorem " + theorem.split(".")[1] + " " not in LEAN.read_text()
        or ("#print axioms " + theorem)
        not in (HERE.parents[1] / "MriVerification.lean").read_text().splitlines()
    ):
        raise ValueError("invalid theorem")
    if certificate["before"] != before:
        raise ValueError("input does not establish the guards")
    canonical = run(opt, expected)
    if (
        certificate["after"] != canonical
        or run(opt, before, "--mri-simplify-products=normal=true") != canonical
    ):
        raise ValueError("emitted program disagrees with proved target")


def check_indices(z3, rank, stride, sites):
    """Fixed extents for contiguous site lanes, arbitrary triangle indices."""
    if not all(
        isinstance(n, int) and not isinstance(n, bool) for n in (rank, stride, sites)
    ):
        raise ValueError("invalid extent")
    if not (
        1 <= rank <= 65536
        and 1 <= sites <= stride
        and ((rank * (rank + 1) // 2 - 1) * stride + sites) * 8 <= 2**63 - 1
    ):
        raise ValueError("invalid extent or byte size")
    # Prove distinct upper-triangle elements and site lanes cannot alias.
    # The emitter computes a 32-bit unsigned triangle before widening.
    query = f"""
(set-logic QF_NIA)
(declare-const h Int)
(declare-const l Int)
(declare-const s Int)
(define-fun product () Int (* h (+ h 1)))
(define-fun tri () Int (div product 2))
(define-fun slot () Int (+ (* (+ tri l) {stride}) s))
(assert (and (<= 0 l h) (< h {rank}) (<= 0 s) (< s {sites})))
(assert (or (>= product 4294967296) (< slot 0)
    (>= slot {rank*(rank+1)//2*stride})
    (>= slot (* (+ tri h 1) {stride}))
    (and (< l h) (>= slot (* (+ tri l 1) {stride})))))
(check-sat)
"""

    def solve(s):
        return subprocess.run(
            [z3, "-in", "-T:5"],
            input=s,
            text=True,
            capture_output=True,
            check=True,
            timeout=10,
        ).stdout.strip()

    if (
        solve(query) != "unsat"
        or solve(
            query.replace("(< s ", "(<= s ").replace(
                f"(<= s {sites})", f"(<= s {stride})"
            )
        )
        != "sat"
    ):
        raise ValueError("bounds proof or overrun control failed")


def check_shift(alive):
    import tempfile

    def check(file):
        p = subprocess.run(
            [
                alive,
                "-disable-undef-input",
                "-disable-poison-input",
                "-smt-to:5000",
                file,
            ],
            text=True,
            capture_output=True,
            timeout=20,
        )
        return p.stdout + p.stderr

    emitter = HERE.parents[2] / "compiler/lib/Dialect/MRI/EmitLines.cpp"
    if "[(size_t)(lo + hi * (hi + 1) / 2) * r.entry + at]" not in emitter.read_text():
        raise ValueError("review packed address expression after emitter change")
    source = HERE / "packed.opt"
    with tempfile.TemporaryDirectory() as work:
        wrong = Path(work) / "wrong.opt"
        wrong.write_text(
            source.read_text().replace("lshr i32 %prod, 1", "lshr i32 %prod, 2")
        )
        good = check(source)
        if (
            "ERROR" in good
            or "Transformation seems to be correct!" not in good
            or "ERROR: Value mismatch" not in check(wrong)
        ):
            raise ValueError("shift proof or mutation failed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--opt", required=True)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--z3", required=True)
    parser.add_argument("--alive", required=True)
    args = parser.parse_args()
    for rank in [1, 8, 32, 256, 65536]:
        check_indices(args.z3, rank, 256, 253)
    check_shift(args.alive)
    if args.replay:
        entries = args.replay.read_text().splitlines()
        if not entries:
            raise ValueError("empty certificate stream")
        for entry in entries:
            verify(args.opt, json.loads(entry))
        return
    for axis, rank in [(0, 1), (0, 2), (1, 1)]:
        for once, real in [(False, False), (False, True), (True, True)]:
            cert = emit(args.opt, Guard(axis, rank, once, real))
            verify(args.opt, cert)
            print(json.dumps(cert))


if __name__ == "__main__":
    main()
