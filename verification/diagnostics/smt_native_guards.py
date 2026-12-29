"""Standalone SMT feasibility diagnostic for selected native arithmetic guards.

Uses the installed Z3 C API through stdlib ctypes, not a reconstruction-time
dependency. The models are hand-translated; they do not parse or verify C++.
Every proof obligation is posed as a counterexample query. 'unknown' fails.
"""

from ctypes import CDLL, c_char_p, c_void_p
from ctypes.util import find_library

TIMEOUT_MS = 5000

FP = """
(define-fun zero () (_ FloatingPoint 11 53) ((_ to_fp 11 53) #x0000000000000000))
(define-fun one () (_ FloatingPoint 11 53) ((_ to_fp 11 53) #x3ff0000000000000))
(define-fun two () (_ FloatingPoint 11 53) ((_ to_fp 11 53) #x4000000000000000))
(define-fun lim63 () (_ FloatingPoint 11 53) ((_ to_fp 11 53) #x43e0000000000000))
(define-fun lim64 () (_ FloatingPoint 11 53) ((_ to_fp 11 53) #x43f0000000000000))
(declare-const left (_ FloatingPoint 11 53))
(declare-const h (_ FloatingPoint 11 53))
(declare-const a (_ FloatingPoint 11 53))
(declare-const b (_ FloatingPoint 11 53))
(declare-const c (_ FloatingPoint 11 53))
"""


class Solver:
    def __init__(self):
        library = find_library("z3")
        if not library:
            raise RuntimeError("system libz3 required for this optional diagnostic")
        self.z3 = CDLL(library)
        signatures = (
            ("Z3_mk_config", [], c_void_p),
            ("Z3_mk_context", [c_void_p], c_void_p),
            ("Z3_del_config", [c_void_p], None),
            ("Z3_del_context", [c_void_p], None),
            ("Z3_eval_smtlib2_string", [c_void_p, c_char_p], c_char_p),
            ("Z3_get_full_version", [], c_char_p),
        )
        for name, args, result in signatures:
            fn = getattr(self.z3, name)
            fn.argtypes = args
            fn.restype = result
        print("Z3", self.z3.Z3_get_full_version().decode())

    def check(self, name, formula, expected="unsat", witness=""):
        config = self.z3.Z3_mk_config()
        ctx = self.z3.Z3_mk_context(config)
        self.z3.Z3_del_config(config)
        try:
            prefix = f"(set-option :timeout {TIMEOUT_MS})\n"
            query = prefix + formula + "\n(check-sat)\n"
            result = self.z3.Z3_eval_smtlib2_string(ctx, query.encode()).decode()
            if result.strip() != expected:
                raise AssertionError(f"{name}: expected {expected}, got {result}")
            message = f"{name}: {expected}"
            if witness:
                values = self.z3.Z3_eval_smtlib2_string(
                    ctx, f"(get-value ({witness}))".encode()
                ).decode()
                message += " " + " ".join(values.split())
            print(message)
        finally:
            self.z3.Z3_del_context(ctx)


def check_scratch(solver):
    # Input is uint64_t, size_t is an unsigned 32- or 64-bit word. Model the
    # mathematical addition exactly with 65 bits, before narrowing.
    for width in (32, 64):
        limit = (1 << width) - 1
        narrow = "bytes" if width == 64 else "((_ extract 31 0) bytes)"
        base = f"""
(declare-const bytes (_ BitVec 64))
(define-fun accepted () Bool (bvule bytes (_ bv{limit - 64} 64)))
(define-fun exact () (_ BitVec 65) (bvadd ((_ zero_extend 1) bytes) (_ bv64 65)))
(define-fun addressable () Bool (bvule exact (_ bv{limit} 65)))
(define-fun size () (_ BitVec {width}) (bvadd {narrow} (_ bv64 {width})))
"""
        solver.check(
            f"scratch {width}: acceptance iff exact sum representable",
            base + "(assert (not (= accepted addressable)))",
        )
        solver.check(
            f"scratch {width}: accepted narrowing+addition exact",
            base
            + f"""
(assert accepted)
(assert (not (= ((_ zero_extend {65 - width}) size) exact)))
""",
        )
        solver.check(
            f"scratch {width}: every valid payload offset in allocation",
            base
            + """
(declare-const i (_ BitVec 64))
(assert accepted)
(assert (bvult i bytes))
(assert (not (bvult (bvadd ((_ zero_extend 1) i) (_ bv64 65)) exact)))
""",
        )
        solver.check(
            f"scratch {width}: mutant accepts bytes without header",
            base
            + f"""
(assert (bvule bytes (_ bv{limit} 64)))
(assert (not addressable))
""",
            "sat",
            "bytes",
        )
        if width == 32:
            solver.check(
                "scratch 32: mutant checks after narrowing",
                base
                + f"""
(assert (bvule {narrow} (_ bv{limit - 64} 32)))
(assert (not addressable))
""",
                "sat",
                "bytes",
            )


def check_counts(solver):
    prefix = """
(declare-const n Int)
(declare-const s Int)
(assert (<= 1 n))
(assert (<= 1 s))
(assert (<= n 9223372036854775807))
(assert (<= s 9223372036854775807))
"""
    # On a positive int64_t prefix and positive int64_t extent, use exact
    # integers to show the guard is equivalent to representable multiplication.
    solver.check(
        "entries: accepted product <= INT64_MAX",
        prefix
        + """
(assert (<= n (div 9223372036854775807 s)))
(assert (> (* n s) 9223372036854775807))
""",
    )
    solver.check(
        "entries: rejected product > INT64_MAX",
        prefix
        + """
(assert (> n (div 9223372036854775807 s)))
(assert (<= (* n s) 9223372036854775807))
""",
    )
    solver.check(
        "entries: mutant rejects equality",
        prefix
        + """
(assert (>= n (div 9223372036854775807 s)))
(assert (<= (* n s) 9223372036854775807))
""",
        "sat",
        "n s",
    )
    half = """
(declare-const n (_ BitVec 64))
(assert (bvsge n (_ bv0 64)))
(define-fun got () (_ BitVec 64)
  (bvadd (bvsdiv n (_ bv2 64)) (bvsrem n (_ bv2 64))))
(define-fun exact () (_ BitVec 65)
  (bvudiv (bvadd ((_ zero_extend 1) n) (_ bv1 65)) (_ bv2 65)))
"""
    solver.check(
        "half_entries: signed division/remainder matches exact ceil",
        half + "(assert (not (= ((_ zero_extend 1) got) exact)))",
    )
    solver.check(
        "half_entries: mutant (n+1)/2 overflows",
        half
        + """
(define-fun mutated () (_ BitVec 64) (bvsdiv (bvadd n (_ bv1 64)) (_ bv2 64)))
(assert (not (= ((_ zero_extend 1) mutated) exact)))
""",
        "sat",
        "n",
    )


def check_budget(solver):
    # Compositional binary64/RNE range proof. In guards below, comparisons
    # against finite endpoints also exclude NaNs and infinities.
    obligations = (
        (
            "conversion",
            """(declare-const native (_ BitVec 64))
(assert (bvsge native (_ bv0 64)))
(assert (= left ((_ to_fp 11 53) RNE native)))
(assert (not (and (fp.geq left zero) (fp.leq left lim63))))""",
        ),
        (
            "sum",
            """(assert (and (fp.geq left zero) (fp.leq left lim63)))
(assert (and (fp.geq a zero) (fp.leq a lim63)))
(assert (= b (fp.add RNE left a)))
(assert (not (and (fp.geq b zero) (fp.leq b lim64))))""",
        ),
        (
            "product by share",
            """(assert (and (fp.geq a zero) (fp.leq a lim64)))
(assert (and (fp.geq h zero) (fp.leq h one)))
(assert (= b (fp.mul RNE a h)))
(assert (not (and (fp.geq b zero) (fp.leq b lim64))))""",
        ),
        (
            "difference finite",
            """(assert (and (fp.geq left zero) (fp.leq left lim63)))
(assert (and (fp.geq a zero) (fp.leq a lim64)))
(assert (= b (fp.sub RNE left a)))
(assert (or (fp.isNaN b) (fp.isInfinite b)))""",
        ),
        (
            "possible contraction finite",
            """(assert (and (fp.geq left zero) (fp.leq left lim63)))
(assert (and (fp.geq a zero) (fp.leq a lim64)))
(assert (and (fp.geq h zero) (fp.leq h one)))
(assert (= b (fp.fma RNE (fp.neg h) a left)))
(assert (or (fp.isNaN b) (fp.isInfinite b)))""",
        ),
        (
            "half nonnegative and finite",
            """(assert (and (fp.geq left zero) (fp.leq left lim63)))
(assert (= b (fp.div RNE left two)))
(assert (not (and (fp.geq b zero) (fp.leq b lim63))))""",
        ),
        (
            "complement share",
            """(assert (and (fp.geq h zero) (fp.leq h one)))
(assert (= b (fp.sub RNE one h)))
(assert (not (and (fp.geq b zero) (fp.leq b one))))""",
        ),
        (
            "min/max nonnegative and finite",
            """(assert (not (or (fp.isNaN a) (fp.isInfinite a))))
(assert (and (fp.geq b zero) (fp.leq b lim63)))
(assert (and (fp.geq c zero) (fp.leq c lim64)))
(define-fun maxab () (_ FloatingPoint 11 53) (ite (fp.lt a b) b a))
(define-fun most () (_ FloatingPoint 11 53) (ite (fp.lt c maxab) c maxab))
(assert (not (and (fp.geq most zero) (fp.leq most lim64))))""",
        ),
        (
            "else-branch conversion representable",
            """(assert (fp.geq a zero))
(assert (fp.leq a lim64))
(assert (and (fp.geq left zero) (fp.leq left lim63)))
(assert (not (fp.geq a left)))
(assert (not (fp.lt a lim63)))""",
        ),
        (
            "else-branch conversion <= free",
            """(declare-const free (_ BitVec 64))
(assert (bvsge free (_ bv0 64)))
(assert (= left ((_ to_fp 11 53) RNE free)))
(assert (fp.geq a zero))
(assert (fp.lt a left))
(assert (fp.lt a lim63))
(define-fun room () (_ BitVec 64) ((_ fp.to_sbv 64) RTZ a))
(assert (not (and (bvsge room (_ bv0 64)) (bvsle room free))))""",
        ),
    )
    for name, formula in obligations:
        solver.check(f"budget: {name}", FP + formula)
    solver.check(
        "budget: requested cap preserves output bounds",
        """
(declare-const room (_ BitVec 64))
(declare-const free (_ BitVec 64))
(declare-const asked (_ BitVec 64))
(assert (bvsge room (_ bv0 64)))
(assert (bvsle room free))
(define-fun got () (_ BitVec 64)
  (ite (bvslt asked (_ bv0 64)) room (ite (bvslt room asked) room asked)))
(assert (not (and (bvsge got (_ bv0 64)) (bvsle got free)
  (or (bvslt asked (_ bv0 64)) (bvsle got asked)))))
""",
    )
    solver.check(
        "budget: mutant unguarded cast can reach 2^63",
        FP
        + """
(declare-const free (_ BitVec 64))
(assert (bvsge free (_ bv0 64)))
(assert (= left ((_ to_fp 11 53) RNE free)))
(assert (fp.geq left lim63))
""",
        "sat",
        "free left",
    )


if __name__ == "__main__":
    solver = Solver()
    check_scratch(solver)
    check_counts(solver)
    check_budget(solver)
