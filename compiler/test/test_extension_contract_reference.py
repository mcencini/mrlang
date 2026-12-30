"""Independent acceptance examples for the future extension contract (#295).

This is a small standard-library oracle for extension boundaries, not an
MRLang API, extension registry, IR, lowering path, or property prover.
Run directly with Python; no MRLang build is needed.
"""

import math
import random
import unittest
from dataclasses import dataclass, replace
from fractions import Fraction


@dataclass(frozen=True)
class Port:
    shape: tuple[int, ...]
    axes: tuple[str, ...]
    dtype: str
    unit: str
    device: str = "cpu"
    layout: str = "dense"


@dataclass(frozen=True)
class Value:
    port: Port
    entries: tuple


def validate_port(port):
    if any(not isinstance(n, int) or isinstance(n, bool) or n < 0 for n in port.shape):
        raise ValueError("invalid shape")
    if len(port.axes) != len(port.shape) or len(set(port.axes)) != len(port.axes):
        raise ValueError("invalid axes")
    if port.dtype not in ("real64", "complex128", "complex64"):
        raise ValueError("undeclared dtype")
    if port.layout not in ("dense", "strided") or not port.device or not port.unit:
        raise ValueError("invalid layout, target, or unit")


def checked(value: Value, expected: Port):
    validate_port(expected)
    validate_port(value.port)
    for name in ("shape", "axes", "dtype", "unit", "device", "layout"):
        if getattr(value.port, name) != getattr(expected, name):
            raise ValueError(f"{name} mismatch")
    if len(value.entries) != math.prod(expected.shape):
        raise ValueError("extent mismatch")
    # These are Python reference values, not a physical tensor storage layout.
    if expected.dtype == "real64" and any(
        isinstance(v, complex) for v in value.entries
    ):
        raise ValueError("real coordinate required")
    return value


@dataclass(frozen=True)
class Spec:
    identity: str
    revision: int
    source: Port
    result: Port


@dataclass(frozen=True)
class Implementation:
    spec: Spec
    kind: str
    derivatives: frozenset[str]
    effects: str
    available: bool = True
    abi_ok: bool = True

    @property
    def compiler_visible(self):
        # Even a declared-pure opaque implementation is a visibility boundary.
        return self.kind == "transparent" and self.effects == "pure"


def choose(spec, selected, reference, derivative=None, permit_reference=False):
    """Illustrate an explicit capability/refusal contract, not execution."""
    validate_port(spec.source)
    validate_port(spec.result)
    if selected.spec != spec:
        raise ValueError("selected implementation differs from requested contract")
    if not selected.abi_ok:
        raise ValueError("unsafe ABI")
    if selected.available:
        if derivative is not None and derivative not in selected.derivatives:
            raise ValueError("derivative unavailable")
        return selected, "selected"
    if not permit_reference or reference is None:
        raise ValueError("selected implementation unavailable")
    if reference.spec != spec or not reference.abi_ok or not reference.available:
        raise ValueError("no compatible reference on requested target")
    if derivative is not None and derivative not in reference.derivatives:
        raise ValueError("reference derivative unavailable")
    return reference, "explicit reference permission"


def invoke(impl, source, callback):
    """Do not hide exceptions from the chosen implementation or change target."""
    if not impl.available or not impl.abi_ok:
        raise ValueError("invalid execution capability")
    checked(source, impl.spec.source)
    return checked(callback(source), impl.spec.result)


@dataclass(frozen=True)
class Fact:
    proposition: str
    scope: tuple[str, int]
    provenance: str


def structural_use(fact, spec, permit_assumption=False):
    if fact.scope != (spec.identity, spec.revision):
        return "reject: stale scope"
    if fact.provenance == "derived":
        return "derived"
    if fact.provenance == "asserted" and permit_assumption:
        return "user assumption, not proof"
    return "reject: unproved"


def combine_allowed(left, right, locked):
    """Eligibility only: the actual optimization must still preserve semantics."""
    return (
        not locked
        and left.compiler_visible
        and right.compiler_visible
        and left.spec.result == right.spec.source
    )


def real_inner(a, b):
    return sum((complex(x).conjugate() * y).real for x, y in zip(a, b, strict=True))


def local_forward(x):
    # Three columns, two rows; clamp-to-first-column duplicates a contribution.
    return (2 * x[max(0, -1)] + 1j * x[0] - x[1], (1 - 1j) * x[1] + 3 * x[2])


def local_adjoint(y):
    return (2 * y[0] - 1j * y[0], -y[0] + (1 + 1j) * y[1], 3 * y[1])


# Independent dense oracle uses a structural representation, not the two
# explicit formulas above. Its transpose includes all duplicate contributions.
DENSE = ((2 + 1j, -1, 0), (0, 1 - 1j, 3))


def dense_forward(a, x):
    return tuple(sum(w * v for w, v in zip(row, x, strict=True)) for row in a)


def dense_adjoint(a, y):
    return tuple(
        sum(complex(w).conjugate() * v for w, v in zip(col, y, strict=True))
        for col in zip(*a, strict=True)
    )


def signal(x):
    # Toy complex contrast model, not a validated physical MR equation.
    # x = amplitude, dimensionless detuning. No spatial mixing.
    a, d = x
    return (a * (1 + 1j * d), a * (d * d - 1j * d))


def signal_jvp(x, direction):
    a, d = x
    da, dd = direction
    return (
        da * (1 + 1j * d) + 1j * a * dd,
        da * (d * d - 1j * d) + a * (2 * d - 1j) * dd,
    )


def signal_vjp(x, cotangent):
    a, d = x
    return (
        real_inner((1 + 1j * d, d * d - 1j * d), cotangent),
        real_inner((1j * a, a * (2 * d - 1j)), cotangent),
    )


def encoded(x):
    y = signal(x)
    return y[0] + (1 + 2j) * y[1]


def relaxed_steps(initial, count, monitor):
    # The user selected this finite update, not its fixed point or the variant
    # that moves projection past relaxation.
    x = initial
    for k in range(count):
        w = x - Fraction(1, 4) * (2 * x - 4)
        projected = max(Fraction(0), w)
        x = (x + projected) / 2
        monitor(k, x)
    return x


class TestExtensionContract(unittest.TestCase):
    def setUp(self):
        self.x = Port((3,), ("sample",), "complex128", "a.u.")
        self.y = Port((2,), ("channel",), "complex128", "a.u.")
        self.spec = Spec("clamped_local_demo", 2, self.x, self.y)
        self.transparent = Implementation(
            self.spec, "transparent", frozenset({"adjoint"}), "pure"
        )
        self.opaque = replace(self.transparent, kind="opaque")
        self.reference = replace(self.transparent, kind="reference")

    def test_signature_and_output_validation(self):
        valid = Value(self.x, (1j, 2j, 3j))

        def run(v):
            return Value(self.y, local_forward(v.entries))

        found = invoke(self.transparent, valid, run)
        self.assertEqual(found.entries, dense_forward(DENSE, valid.entries))
        for patch in (
            {"shape": (1, 3)},
            {"axes": ("channel",)},
            {"dtype": "complex64"},
            {"device": "cuda"},
            {"layout": "strided"},
            {"unit": "Hz"},
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                bad = replace(valid, port=replace(self.x, **patch))
                invoke(self.transparent, bad, run)
        for bad in (
            replace(self.x, shape=(-3,)),
            replace(self.x, axes=()),
            replace(self.x, dtype="mystery"),
            replace(self.x, layout="unspecified"),
        ):
            spec = replace(self.spec, source=bad)
            with self.assertRaises(ValueError):
                choose(spec, replace(self.transparent, spec=spec), None)
        real = Port((1,), ("tissue",), "real64", "scaled detuning")
        with self.assertRaisesRegex(ValueError, "real coordinate"):
            checked(Value(real, (1 + 1j,)), real)
        with self.assertRaisesRegex(ValueError, "extent"):
            invoke(self.opaque, valid, lambda _: Value(self.y, (1j,)))
        with self.assertRaisesRegex(ValueError, "dtype"):
            invoke(
                self.opaque,
                valid,
                lambda _: Value(replace(self.y, dtype="complex64"), (1j, 2j)),
            )

    def test_explicit_target_reference_and_derivative_choices(self):
        self.assertEqual(
            choose(self.spec, self.opaque, None), (self.opaque, "selected")
        )
        with self.assertRaisesRegex(ValueError, "derivative"):
            choose(self.spec, self.opaque, self.reference, "jvp", True)
        with self.assertRaisesRegex(ValueError, "ABI"):
            unsafe = replace(self.opaque, abi_ok=False)
            choose(self.spec, unsafe, self.reference, None, True)
        unavailable = replace(self.transparent, available=False)
        with self.assertRaisesRegex(ValueError, "unavailable"):
            choose(self.spec, unavailable, self.reference)
        self.assertEqual(
            choose(self.spec, unavailable, self.reference, "adjoint", True),
            (self.reference, "explicit reference permission"),
        )
        for other in (
            replace(self.spec, identity="different_algorithm"),
            replace(self.spec, revision=3),
            replace(self.spec, source=replace(self.x, device="cuda")),
            replace(self.spec, result=replace(self.y, dtype="complex64")),
        ):
            with self.subTest(other=other):
                with self.assertRaisesRegex(ValueError, "compatible"):
                    choose(
                        self.spec,
                        unavailable,
                        replace(self.reference, spec=other),
                        None,
                        True,
                    )
        with self.assertRaisesRegex(ValueError, "reference derivative"):
            choose(self.spec, unavailable, self.reference, "higher", True)

        def raised(_):
            raise RuntimeError("external callback failure")

        with self.assertRaisesRegex(RuntimeError, "external callback"):
            invoke(self.opaque, Value(self.x, (1j, 2j, 3j)), raised)

    def test_visibility_locks_and_fact_provenance(self):
        next_spec = Spec("encoding", 1, self.y, self.y)
        after = replace(self.transparent, spec=next_spec)
        self.assertTrue(combine_allowed(self.transparent, after, False))
        self.assertFalse(combine_allowed(self.transparent, after, True))
        self.assertFalse(combine_allowed(self.opaque, after, False))
        for effect in ("state", "rng", "unknown", "writes"):
            self.assertFalse(
                combine_allowed(replace(self.transparent, effects=effect), after, False)
            )
        fact = Fact("unitary", (self.spec.identity, self.spec.revision), "asserted")
        self.assertEqual(structural_use(fact, self.spec), "reject: unproved")
        self.assertEqual(
            structural_use(fact, self.spec, True), "user assumption, not proof"
        )
        self.assertEqual(
            structural_use(fact, replace(self.spec, revision=3), True),
            "reject: stale scope",
        )
        self.assertEqual(
            structural_use(replace(fact, provenance="checked"), self.spec, True),
            "reject: unproved",
        )
        # The assertion really is false for this operator. A true identity
        # would give back x after its normal, which does not happen here.
        x = (1, 0, 0)
        self.assertNotEqual(local_adjoint(local_forward(x)), x)

    def test_custom_rectangular_operator_and_composition(self):
        rng = random.Random(295)
        diagonal = (1 + 1j, -2j, 3 - 1j)
        for _ in range(100):
            x = tuple(
                complex(rng.randrange(-3, 4), rng.randrange(-3, 4)) for _ in range(3)
            )
            y = tuple(
                complex(rng.randrange(-3, 4), rng.randrange(-3, 4)) for _ in range(2)
            )
            self.assertEqual(local_forward(x), dense_forward(DENSE, x))
            self.assertEqual(local_adjoint(y), dense_adjoint(DENSE, y))
            self.assertEqual(
                real_inner(local_forward(x), y), real_inner(x, local_adjoint(y))
            )
            weighted = tuple(w * v for w, v in zip(diagonal, x, strict=True))
            composed = local_forward(weighted)
            composed_h = tuple(
                w.conjugate() * v
                for w, v in zip(diagonal, local_adjoint(y), strict=True)
            )
            self.assertEqual(real_inner(composed, y), real_inner(x, composed_h))

    def test_custom_signal_and_rule_oracles(self):
        rng = random.Random(295)
        h = 1e-5
        for _ in range(100):
            x = (rng.uniform(0.5, 2), rng.uniform(-0.5, 0.5))
            dx = (rng.uniform(-1, 1), rng.uniform(-1, 1))
            dy = tuple(
                complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(2)
            )
            plus = tuple(v + h * d for v, d in zip(x, dx, strict=True))
            minus = tuple(v - h * d for v, d in zip(x, dx, strict=True))
            exact_jvp = signal_jvp(x, dx)
            finite = tuple(
                (p - m) / (2 * h)
                for p, m in zip(signal(plus), signal(minus), strict=True)
            )
            for actual, expected in zip(exact_jvp, finite, strict=True):
                self.assertLess(abs(actual - expected), 1e-8)
            self.assertAlmostEqual(
                real_inner(exact_jvp, dy), real_inner(dx, signal_vjp(x, dy))
            )
            # The derivative of the subsequent complex encoding must pull back
            # its cotangent by the Hermitian adjoint, then by a real-coordinate
            # rule, not by an arbitrary transpose or complex parameter update.
            v = complex(rng.uniform(-1, 1), rng.uniform(-1, 1))
            pulled = signal_vjp(x, (v, (1 - 2j) * v))
            fd = (encoded(plus) - encoded(minus)) / (2 * h)
            self.assertLess(abs(real_inner(dx, pulled) - real_inner((fd,), (v,))), 1e-8)

        # A supplied sign error can be diagnosed on this smooth example by
        # independent finite differences and adjoint duality. This is a
        # correspondence check, not a proof over all possible user functions.
        x, dx, dy = (1.0, 0.25), (0.0, 1.0), (1j, 0j)
        wrong = tuple(-v for v in signal_jvp(x, dx))
        self.assertNotEqual(real_inner(wrong, dy), real_inner(dx, signal_vjp(x, dy)))

    def test_finite_algorithm_and_effectful_boundary(self):
        history = []
        end = relaxed_steps(Fraction(-2), 3, lambda k, x: history.append((k, x)))
        self.assertEqual(
            history, [(0, Fraction(-1)), (1, Fraction(-1, 4)), (2, Fraction(5, 16))]
        )
        self.assertEqual(end, Fraction(5, 16))
        # Moving the projection past relaxation changes the chosen algorithm.
        # Neither an exactly converged solution nor a changed order is allowed.
        moved = Fraction(-2)
        for _ in range(3):
            w = moved - Fraction(1, 4) * (2 * moved - 4)
            moved = max(Fraction(0), (moved + w) / 2)
        self.assertNotEqual(moved, end)

        calls = []

        def effect(v):
            calls.append(v.entries)
            return Value(self.y, (complex(len(calls)), 0j))

        effectful = replace(self.opaque, effects="state")
        given = Value(self.x, (0j, 0j, 0j))
        first = invoke(effectful, given, effect)
        second = invoke(effectful, given, effect)
        self.assertEqual(len(calls), 2)
        self.assertNotEqual(first, second)
        self.assertFalse(combine_allowed(effectful, self.transparent, False))


if __name__ == "__main__":
    unittest.main()
