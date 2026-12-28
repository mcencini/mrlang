"""Small executable dependency/invalidation contract for #257, not a cache API.

Run standalone with Python or collect with pytest. Exact rational arithmetic
isolates stale-value errors from floating-point and device choices. The two
cold evaluators never use the dependency graph or its signatures.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import count
import random


@dataclass(frozen=True)
class Observed:
    key: tuple
    value: object
    data_free: bool = False
    volatile: bool = False


def literal(value, data_free=False):
    # All literals in this fixture are exact integers, rationals, strings, or
    # tuples thereof. A real float token needs its precise representation.
    return Observed(("literal", type(value), value), value, data_free)


class Storage:
    """One observable allocation generation, shared by every alias/view."""

    generations = count()

    def __init__(self, values, address=0, observable=True):
        self.values = list(values)
        self.address = address  # deliberately irrelevant, can be reused
        self.uid = next(self.generations)
        self.version = 0
        self.observable = observable

    def write(self, offset, value):
        self.values[offset] = value
        self.version += 1

    def view(self, offset, length, stride=1, dtype="f32", device="cpu"):
        key = (
            "view",
            self.uid,
            self.version,
            (length,),
            (stride,),
            offset,
            dtype,
            device,
        )
        values = tuple(self.values[offset + i * stride] for i in range(length))
        return Observed(key, values, volatile=not self.observable)


def noise(source, generation, value):
    # An explicitly materialized immutable sample, not a random draw inside
    # the cache. Replicates must have independent or intentionally shared IDs.
    return Observed(("noise", source, generation), value)


@dataclass(frozen=True)
class Node:
    deps: tuple
    operation: object
    kind: str = "value"  # value, plan, live, barrier


class Reference:
    """Test oracle only: one last entry per node, one memo per evaluation.

    A real implementation uses native list dependencies and the shared memory
    planner; the point here is which signatures are equal, not machinery.
    """

    def __init__(self, nodes):
        self.nodes = nodes
        self.saved = {}
        self.serial = count()

    def evaluate(self, targets, inputs, scope):
        execution = next(self.serial)
        now = {}
        hits, executed = set(), set()

        def visit(name):
            if name in now:
                return now[name]
            if name in inputs:
                source = inputs[name]
                key = source.key
                if source.volatile:
                    key = ("volatile", execution, key)
                if not source.data_free:
                    key = ("scope", scope, key)
                result = Observed(key, source.value, source.data_free, source.volatile)
            else:
                node = self.nodes[name]
                arguments = [visit(dependency) for dependency in node.deps]
                plan = node.kind == "plan"
                # A cross-scope plan must depend exclusively on data-free
                # metadata and code, never on a numerical artifact.
                assert not plan or all(a.data_free for a in arguments)
                key = (name, tuple(a.key for a in arguments))
                if not plan:
                    key = ("scope", scope, key)
                if node.kind in ("live", "barrier"):
                    key = ("execution", execution, key)
                reusable = node.kind in ("value", "plan") and not any(
                    a.volatile for a in arguments
                )
                old = self.saved.get(name)
                if reusable and old and old.key == key:
                    hits.add(name)
                    result = old
                else:
                    executed.add(name)
                    result = Observed(
                        key,
                        node.operation(*(a.value for a in arguments)),
                        plan,
                        not reusable,
                    )
                    if reusable:
                        self.saved[name] = result
                    else:
                        self.saved.pop(name, None)
            now[name] = result
            return result

        outputs = tuple(visit(name).value for name in targets)
        return outputs, hits, executed

    def evict(self, name):
        self.saved.pop(name, None)


def recon_graph():
    # A toy scalar encoding normal operator and two RHSs. These are deliberately
    # not a new SENSE/NUFFT algorithm: each node exposes a real dependency kind.
    return Reference(
        {
            "plan": Node(("spec", "backend"), lambda *parts: parts, "plan"),
            "trajectory_artifact": Node(
                ("trajectory", "plan", "accuracy"), lambda t, _, eps: sum(t) + eps
            ),
            "calibration": Node(("ACS",), lambda values: 1 + sum(values)),
            "basis": Node(("basis_source",), lambda values: sum(values)),
            "normal": Node(
                ("trajectory_artifact", "calibration", "basis"),
                lambda t, c, b: t * c + b,
            ),
            "rhs_A": Node(
                ("volume_A", "calibration", "noise"), lambda d, c, n: sum(d) * c + n
            ),
            "rhs_B": Node(
                ("volume_B", "calibration", "noise"), lambda d, c, n: sum(d) * c + n
            ),
            "solve_A": Node(
                ("rhs_A", "normal", "lambda"), lambda r, n, reg: F(r, n + reg)
            ),
            "solve_B": Node(
                ("rhs_B", "normal", "lambda"), lambda r, n, reg: F(r, n + reg)
            ),
            # Live differentiation target and derivatives are execution-local.
            # Returning the prior graph merely because its primal is equal is
            # never allowed. For this fixture calculate a scalar derivative.
            "gradient": Node(
                ("rhs_A", "normal", "lambda", "calibration", "target"),
                lambda r, n, reg, c, target: (
                    F(-r, (n + reg) ** 2) if target == "lambda" else F(c, n + reg)
                ),
                "live",
            ),
        }
    )


RECON_OUTPUTS = ("solve_A", "solve_B", "gradient")


def cold_recon(inputs):
    v = {name: item.value for name, item in inputs.items()}
    coil = 1 + sum(v["ACS"])
    denominator = (sum(v["trajectory"]) + v["accuracy"]) * coil
    denominator += sum(v["basis_source"]) + v["lambda"]
    # Independent cold calculation: don't call any node operation.
    a = (sum(v["volume_A"]) * coil + v["noise"]) / F(denominator)
    b = (sum(v["volume_B"]) * coil + v["noise"]) / F(denominator)
    grad = -a / denominator if v["target"] == "lambda" else coil / F(denominator)
    return a, b, grad


def recon_inputs(storage):
    return {
        "spec": literal(("grid", (4,), "f32", "cpu"), True),
        "backend": literal(("compiler-1", "fft-1"), True),
        "trajectory": storage["trajectory"].view(0, 3),
        "accuracy": literal(F(1, 100)),
        "ACS": storage["shared"].view(0, 2),
        "volume_A": storage["shared"].view(1, 2),
        "volume_B": storage["volume_B"].view(0, 2),
        "basis_source": storage["basis"].view(0, 2),
        "lambda": literal(F(1, 4)),
        "noise": noise("common", 0, F(1, 7)),
        "target": literal("lambda"),
    }


def setup_recon():
    storage = {
        "shared": Storage([1, 2, 3, 4], address=24),
        "trajectory": Storage([1, 3, 5]),
        "volume_B": Storage([1, 4]),
        "basis": Storage([4, 1]),
    }
    inputs = recon_inputs(storage)
    return recon_graph(), storage, inputs


def checked_recon(graph, inputs, scope="first"):
    outputs, hits, runs = graph.evaluate(RECON_OUTPUTS, inputs, scope)
    assert outputs == cold_recon(inputs)
    return hits, runs


def test_recon_dependency_contract():
    graph, storage, inputs = setup_recon()
    hits, runs = checked_recon(graph, inputs)
    assert not hits and runs == set(graph.nodes)
    hits, runs = checked_recon(graph, inputs)
    assert runs == {"gradient"} and hits == set(graph.nodes) - runs
    inputs["lambda"] = literal(F(1, 8))
    _, runs = checked_recon(graph, inputs)
    assert runs == {"solve_A", "solve_B", "gradient"}
    inputs["target"] = literal("volume_A")
    _, runs = checked_recon(graph, inputs)
    assert runs == {"gradient"}
    storage["volume_B"].write(1, 6)
    inputs["volume_B"] = storage["volume_B"].view(0, 2)
    _, runs = checked_recon(graph, inputs)
    assert runs == {"rhs_B", "solve_B", "gradient"}
    # A single write to an overlapping view changes both calibration and
    # volume_A: calibration is shared; both solves must be invalidated.
    storage["shared"].write(1, 8)
    inputs["ACS"] = storage["shared"].view(0, 2)
    inputs["volume_A"] = storage["shared"].view(1, 2)
    _, runs = checked_recon(graph, inputs)
    assert runs == {
        "calibration",
        "normal",
        "rhs_A",
        "rhs_B",
        "solve_A",
        "solve_B",
        "gradient",
    }
    inputs["noise"] = noise("common", 1, F(2, 7))
    _, runs = checked_recon(graph, inputs)
    assert runs == {"rhs_A", "rhs_B", "solve_A", "solve_B", "gradient"}
    # Distinct stochastic source with an identical realized numeric sample.
    inputs["noise"] = noise("replicate", 1, F(2, 7))
    _, runs = checked_recon(graph, inputs)
    assert runs == {"rhs_A", "rhs_B", "solve_A", "solve_B", "gradient"}
    # Changing trajectory or accuracy cannot touch independent calibration/basis.
    storage["trajectory"].write(2, 11)
    inputs["trajectory"] = storage["trajectory"].view(0, 3)
    _, runs = checked_recon(graph, inputs)
    assert runs == {"trajectory_artifact", "normal", "solve_A", "solve_B", "gradient"}
    inputs["accuracy"] = literal(F(1, 1000))
    _, runs = checked_recon(graph, inputs)
    assert runs == {"trajectory_artifact", "normal", "solve_A", "solve_B", "gradient"}
    # Same metadata, address and data, different allocation generation.
    old = storage["shared"]
    storage["shared"] = Storage(old.values, address=old.address)
    inputs["ACS"] = storage["shared"].view(0, 2)
    inputs["volume_A"] = storage["shared"].view(1, 2)
    _, runs = checked_recon(graph, inputs)
    assert "calibration" in runs and "rhs_B" in runs
    # Same base/version, different offset and stride. dtype/device also part
    # of the descriptor, even though exact arithmetic here is unchanged.
    for view in (
        storage["volume_B"].view(1, 1),
        storage["shared"].view(0, 2, 2),
        storage["shared"].view(0, 2, 2, "f64"),
        storage["shared"].view(0, 2, 2, "f64", "cuda"),
    ):
        inputs["volume_B"] = view
        _, runs = checked_recon(graph, inputs)
        assert runs == {"rhs_B", "solve_B", "gradient"}
    # Compiler/backend version changes structural plan and its consumers.
    inputs["backend"] = literal(("compiler-2", "fft-1"), True)
    _, runs = checked_recon(graph, inputs)
    assert runs == {
        "plan",
        "trajectory_artifact",
        "normal",
        "solve_A",
        "solve_B",
        "gradient",
    }
    # Eviction is not a semantic change. A recomputed equal dependency has its
    # old signature, and can feed a still-resident child safely.
    graph.evict("calibration")
    _, runs = checked_recon(graph, inputs)
    assert runs == {"calibration", "gradient"}
    # Patient/session scope forbids numerical reuse, but data-free plan can hit.
    hits, runs = checked_recon(graph, inputs, scope="second")
    assert hits == {"plan"} and runs == set(graph.nodes) - hits
    assert "gradient" not in graph.saved


def test_unobservable_mutation_and_unknown_callback_are_barriers():
    graph, _, inputs = setup_recon()
    opaque = Storage([1, 3, 5], observable=False)
    inputs["trajectory"] = opaque.view(0, 3)
    checked_recon(graph, inputs)
    # Simulate native/NumPy writes that do not increment the version.
    opaque.values[1] = 9
    inputs["trajectory"] = opaque.view(0, 3)
    _, runs = checked_recon(graph, inputs)
    assert runs == {"trajectory_artifact", "normal", "solve_A", "solve_B", "gradient"}

    calls = []

    def opaque_callback(x):
        calls.append(x)
        return x + len(calls)

    graph = Reference(
        {
            "unknown": Node(("x",), opaque_callback, "barrier"),
            "left": Node(("unknown",), lambda x: 2 * x),
            "right": Node(("unknown",), lambda x: 3 * x),
        }
    )
    for n in range(1, 4):
        outputs, hits, _ = graph.evaluate(("left", "right"), {"x": literal(2)}, "test")
        assert outputs == (2 * (2 + n), 3 * (2 + n)) and not hits
    assert calls == [2, 2, 2]  # once per call site/evaluation, not per consumer
    assert not graph.saved


def test_recon_random_edits_against_independent_cold():
    rng = random.Random(257)
    graph, storage, inputs = setup_recon()
    for iteration in range(100):
        if iteration % 9 == 0:
            graph.evict(rng.choice(tuple(graph.nodes)))
        if rng.randrange(3) == 0:
            item = rng.choice(tuple(storage))
            base = storage[item]
            base.write(rng.randrange(len(base.values)), rng.randrange(1, 20))
            fresh = recon_inputs(storage)
            for k in ("trajectory", "ACS", "volume_A", "volume_B", "basis_source"):
                inputs[k] = fresh[k]
        else:
            inputs["lambda"] = literal(F(rng.randrange(1, 12), 10))
            inputs["noise"] = noise("common", iteration, F(iteration, 31))
            inputs["target"] = literal(rng.choice(("lambda", "volume_A")))
        checked_recon(graph, inputs, scope=iteration % 8 == 0)


def advance(state, event, tissue):
    a, b = event
    return a * state[0] + b * tissue, a * state[1] + b


def fixed_initial(tissue, *events):
    # Toy linear recurrence and tissue derivative. This helper is not intended
    # as a parallel scan method or a production fixed-point implementation.
    coefficient, constant = F(1), F(0)
    for a, b in events:
        coefficient *= a
        constant = a * constant + b
    sensitivity = constant / (1 - coefficient)
    return tissue * sensitivity, sensitivity


def sequence_graph(count, periodic):
    events = tuple(f"event_{i}" for i in range(count))
    if periodic:
        initial = Node(("tissue", *events), fixed_initial)
    else:
        initial = Node(("initial",), lambda x: (x, F(0)))
    nodes = {"state_0": initial}
    for i, event in enumerate(events):
        nodes[f"state_{i+1}"] = Node((f"state_{i}", event, "tissue"), advance)
        nodes[f"sample_{i}"] = Node(
            (f"state_{i+1}", f"readout_{i}"),
            lambda state, read: (read * state[0], read * state[1]),
        )
    return Reference(nodes)


def cold_sequence(inputs, count, periodic):
    v = {k: item.value for k, item in inputs.items()}
    # Independently determine the affine full-cycle map from two trajectories
    # (zero and unit initial state), then solve its boundary condition.
    if periodic:
        zero, unit = F(0), F(1)
        for i in range(count):
            a, b = v[f"event_{i}"]
            zero = a * zero + b
            unit = a * unit + b
        d = zero / (1 - (unit - zero))
        s = v["tissue"] * d
    else:
        s, d = v["initial"], F(0)
    samples = []
    for i in range(count):
        a, b = v[f"event_{i}"]
        s = a * s + b * v["tissue"]
        d = a * d + b
        samples.append((s * v[f"readout_{i}"], d * v[f"readout_{i}"]))
    return tuple(samples)


def test_checkpoint_and_periodic_invalidation():
    n = 6
    inputs = {
        "initial": literal(F(3, 7)),
        "tissue": literal(F(4, 5)),
        **{f"event_{i}": literal((F(i + 1, 9), F(1, i + 2))) for i in range(n)},
        **{f"readout_{i}": literal(F(1)) for i in range(n)},
    }
    targets = tuple(f"sample_{i}" for i in range(n))
    fixed, periodic = sequence_graph(n, False), sequence_graph(n, True)

    def evaluate(graph, is_periodic):
        found, hits, runs = graph.evaluate(targets, inputs, "train")
        assert found == cold_sequence(inputs, n, is_periodic)
        return found, hits, runs

    before_fixed, _, _ = evaluate(fixed, False)
    before_periodic, _, _ = evaluate(periodic, True)
    for k in (n - 1, 2, 0):
        inputs[f"event_{k}"] = literal((F(1, 2), F(7, k + 5)))
        current, hits, runs = evaluate(fixed, False)
        assert {f"state_{i}" for i in range(k + 1)} <= hits
        assert {f"sample_{i}" for i in range(k)} <= hits
        assert runs == (
            {f"state_{i}" for i in range(k + 1, n + 1)}
            | {f"sample_{i}" for i in range(k, n)}
        )
        assert current[:k] == before_fixed[:k]
        current_periodic, hits, runs = evaluate(periodic, True)
        assert not hits and runs == set(periodic.nodes)
        assert current_periodic[0][0] != before_periodic[0][0]
        assert current_periodic[0][1] != before_periodic[0][1]
        if k:
            stale_prefix = before_periodic[:k] + current_periodic[k:]
            assert stale_prefix != current_periodic
        before_fixed, before_periodic = current, current_periodic
    # A readout-only weight is observational in this particular model.
    inputs["readout_1"] = literal(F(3, 2))
    for graph, is_periodic in ((fixed, False), (periodic, True)):
        _, _, runs = evaluate(graph, is_periodic)
        assert runs == {"sample_1"}
    # Any tissue change affects the full recurrence, and periodic initial state.
    inputs["tissue"] = literal(F(5, 6))
    _, hits, _ = evaluate(fixed, False)
    assert hits == {"state_0"}
    _, hits, _ = evaluate(periodic, True)
    assert not hits


if __name__ == "__main__":
    test_recon_dependency_contract()
    test_unobservable_mutation_and_unknown_callback_are_barriers()
    test_recon_random_edits_against_independent_cold()
    test_checkpoint_and_periodic_invalidation()
    print(
        "Dependency contract: branched recon, aliases/noise/barriers, "
        "100 edits, checkpoints/periodic passed"
    )
