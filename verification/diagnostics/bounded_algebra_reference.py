"""Small deterministic, exact-algebra candidate/extraction contract (#261).

Standard library only. This is a finite tree-enumeration oracle and toy
application DAG, not MRLang's MLIR rules, a numerical optimizer or cost model.
All exact comparisons use bounded Gaussian integers and real-linear maps.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, replace
import random
import unittest


@dataclass(frozen=True)
class Atom:
    identity: str
    shape: tuple[int, int]  # (out, in)
    version: int = 0
    complex_linear_proven: bool = False
    pure: bool = True
    cost: int = 1  # toy units; not predicted/modeled seconds


@dataclass(frozen=True)
class Expr:
    kind: str
    shape: tuple[int, int]
    args: tuple[Expr, ...] = ()
    name: str = ""
    number: complex = 0j


def atom(a):
    return Expr("atom", a.shape, name=a.identity)


def scale(z, n):
    return Expr("scale", (n, n), number=complex(z))


def product(a, b):
    if a.shape[1] != b.shape[0]:
        raise ValueError("incompatible inner dimensions")
    return Expr("product", (a.shape[0], b.shape[1]), (a, b))


def plus(a, b):
    if a.shape != b.shape:
        raise ValueError("incompatible sum shapes")
    return Expr("sum", a.shape, (a, b))


def adjoint(a):
    return Expr("adjoint", (a.shape[1], a.shape[0]), (a,))


def locked(a):
    # This locks the algebraic formulation, not unrelated scheduling.
    return Expr("locked", a.shape, (a,))


def size(e):
    return 1 + sum(size(a) for a in e.args)


def check_expr(e, atoms):
    for a in e.args:
        check_expr(a, atoms)
    if e.kind == "atom":
        spec = atoms[e.name]
        if spec.identity != e.name or spec.cost < 0:
            raise ValueError("invalid atom identity/cost")
        want = atom(spec)
    elif e.kind == "scale":
        want = scale(e.number, e.shape[0])
    else:
        want = {
            "sum": plus, "product": product, "adjoint": adjoint, "locked": locked
        }[e.kind](*e.args)
    if e != want or min(e.shape) <= 0:
        raise ValueError("expression/type mismatch")


def pure(e, atoms):
    return (
        atoms[e.name].pure if e.kind == "atom"
        else all(pure(a, atoms) for a in e.args)
    )


def rewritable(e, atoms):
    # Do not move, duplicate, or erase a locked expression.
    return (
        e.kind != "locked" and pure(e, atoms)
        and all(rewritable(a, atoms) for a in e.args)
    )


def complex_linear(e, atoms):
    # Conservative structural fact; absence of evidence is not permission.
    if e.kind == "atom":
        return atoms[e.name].complex_linear_proven
    return all(complex_linear(a, atoms) for a in e.args)


@dataclass(frozen=True)
class Policy:
    mode: str = "exact"  # strict numerical policy disables these algebraic moves
    disabled: tuple[str, ...] = ()
    max_depth: int = 2
    max_states: int = 256
    max_edges: int = 1024
    max_nodes: int = 40
    peak_bytes: int = 1 << 20
    # Binding user algorithm decisions, not rewrite terms.
    algorithm: tuple = ("CG", 8, "tol=1e-7", "fixed-step-derivative", "complex128")
    machine: str = "toy-machine-v1"


@dataclass(frozen=True)
class Step:
    family: str
    path: tuple[int, ...]
    before: Expr
    after: Expr


def local_moves(e, atoms, policy):
    if policy.mode != "exact" or not rewritable(e, atoms):
        return
    candidates = []
    if e.kind == "sum":
        a, b = e.args
        if a.kind == b.kind == "product":
            al, ar = a.args
            bl, br = b.args
            # Structural identity includes operand names, not values/shapes.
            if al == bl:
                candidates.append(("factor", product(al, plus(ar, br))))
            if ar == br:
                candidates.append(("factor", product(plus(al, bl), ar)))
        if a.kind == "sum":
            x, y = a.args
            candidates.append(("sum-associate", plus(x, plus(y, b))))
        if b.kind == "sum":
            y, z = b.args
            candidates.append(("sum-associate", plus(plus(a, y), z)))
        candidates.append(("sum-commute", plus(b, a)))
    elif e.kind == "product":
        a, b = e.args
        if a.kind == "sum":
            u, v = a.args
            candidates.append(("distribute", plus(product(u, b), product(v, b))))
        if b.kind == "sum":
            u, v = b.args
            candidates.append(("distribute", plus(product(a, u), product(a, v))))
        if a.kind == "product":
            u, v = a.args
            candidates.append(("product-associate", product(u, product(v, b))))
        if b.kind == "product":
            u, v = b.args
            candidates.append(("product-associate", product(product(a, u), v)))
        # Every admitted map is real-linear. Moving a complex number
        # through it needs the stronger complex-linearity fact.
        if b.kind == "scale" and (
            b.number.imag == 0 or complex_linear(a, atoms)
        ):
            candidates.append(("move-scalar", product(scale(b.number, a.shape[0]), a)))
    elif e.kind == "adjoint":
        a, = e.args
        if a.kind == "product":
            u, v = a.args
            candidates.append(("adjoint", product(adjoint(v), adjoint(u))))
        elif a.kind == "sum":
            u, v = a.args
            candidates.append(("adjoint", plus(adjoint(u), adjoint(v))))
        elif a.kind == "adjoint":
            candidates.append(("adjoint", a.args[0]))
    for family, after in candidates:
        if family not in policy.disabled and after != e:
            assert after.shape == e.shape
            yield family, after


def neighbors(e, atoms, policy, path=()):
    if e.kind == "locked":
        return
    for family, after in local_moves(e, atoms, policy):
        yield after, Step(family, path, e, after)
    # A barrier can also leave disjoint siblings eligible as separate regions.
    for i, child in enumerate(e.args):
        for after, step in neighbors(child, atoms, policy, (*path, i)):
            children = list(e.args)
            children[i] = after
            yield replace(e, args=tuple(children)), step


def snapshot(e, atoms, policy):
    # Immutable typed facts and dependencies: version equality is a
    # precondition; this reference conservatively refuses even a compatible
    # weight update. A future planner may separately prove safe plan reuse.
    return e, tuple(sorted(atoms.items())), policy


@dataclass(frozen=True)
class Instruction:
    kind: str
    sources: tuple[int, ...]
    length: int
    payload: tuple = ()
    work: int = 0


@dataclass(frozen=True)
class Plan:
    instructions: tuple[Instruction, ...]
    output: int
    work: int
    peak: int


def lower(e, atoms):
    """Fixed-order, immutable application DAG with exact structural CSE.

    Only pure linear regions are accepted. No alias/in-place reuse, fusion,
    static weight preassembly or host/device crossing is modeled. Working
    storage includes input & output vector, 16 bytes per complex element.
    """
    if not pure(e, atoms):
        raise ValueError("opaque/effectful boundary")
    check_expr(e, atoms)
    nodes = [Instruction("input", (), e.shape[1])]
    known = {}

    def add(kind, sources, length, payload=(), work=0):
        op = Instruction(kind, tuple(sources), length, payload, work)
        if op not in known:
            known[op] = len(nodes)
            nodes.append(op)
        return known[op]

    def visit(a, source, back=False):
        if a.kind == "locked":
            return visit(a.args[0], source, back)
        if a.kind == "adjoint":
            return visit(a.args[0], source, not back)
        if a.kind == "product":
            left, right = a.args
            first, second = (left, right) if back else (right, left)
            return visit(second, visit(first, source, back), back)
        extent = a.shape[1 if back else 0]
        if a.kind == "sum":
            u, v = [visit(b, source, back) for b in a.args]
            return add("sum", (u, v), extent, work=extent)
        if a.kind == "scale":
            z = a.number.conjugate() if back else a.number
            return add("scale", (source,), extent, (z,), work=extent)
        spec = atoms[a.name]
        return add("atom", (source,), extent, (spec.identity, back), spec.cost)

    out = visit(e, 0)
    uses = Counter(i for n in nodes for i in n.sources)
    uses[out] += 1  # preserve returned value
    live = peak = 0
    for i, n in enumerate(nodes):
        assert all(j < i for j in n.sources), "topological order required"
        live += 16 * n.length  # allocate output before freeing any source
        peak = max(peak, live)
        for j in n.sources:
            uses[j] -= 1
            if uses[j] == 0:
                live -= 16 * nodes[j].length
        if not uses[i]:
            live -= 16 * n.length
    assert live == 16 * nodes[out].length
    return Plan(tuple(nodes), out, sum(n.work for n in nodes), peak)


@dataclass(frozen=True)
class Result:
    selected: Expr
    certificate: tuple[Step, ...]
    context: tuple
    work: int
    peak: int
    reason: str
    states: int
    edges: int


def search(start, atoms, policy):
    """Enumerate a finite depth universe or conservatively use legal baseline.

    This is not an e-graph. Depth and per-expression node limits define the
    admitted universe; state/edge limits are emergency work caps. A reached
    cap returns baseline, if that fits, otherwise an explicit refusal. Thus
    there is no silent policy/budget relaxation or partial expression commit.
    """
    check_expr(start, atoms)
    if not pure(start, atoms):
        raise ValueError("split at effectful boundary before optimization")
    if policy.mode not in ("exact", "strict") or min(
        policy.max_depth, policy.max_states, policy.max_edges,
        policy.max_nodes, policy.peak_bytes,
    ) < 0:
        raise ValueError("invalid policy")
    baseline = lower(start, atoms)
    context = snapshot(start, atoms, policy)

    def fallback(reason, states, edges):
        if baseline.peak > policy.peak_bytes:
            raise ValueError("baseline exceeds declared budget; " + reason)
        return Result(
            start, (), context, baseline.work, baseline.peak, reason, states, edges
        )

    if policy.mode == "strict":
        return fallback("strict-numeric-policy", 1, 0)
    if not policy.max_states or size(start) > policy.max_nodes:
        return fallback("initial-search-cap", 1, 0)

    seen, work = {start}, deque([(start, ())])
    best = None
    edges = 0
    while work:
        e, trail = work.popleft()
        plan = lower(e, atoms)
        # Baseline on ties, then stable traversal order. Never use hash
        # iteration order in extraction.
        score = (plan.work, plan.peak)
        if plan.peak <= policy.peak_bytes and (best is None or score < best[0]):
            best = score, e, trail
        if len(trail) == policy.max_depth:
            continue
        for after, move in neighbors(e, atoms, policy):
            if edges == policy.max_edges:
                return fallback("edge-cap", len(seen), edges)
            edges += 1
            if after in seen or size(after) > policy.max_nodes:
                continue
            if len(seen) == policy.max_states:
                return fallback("state-cap", len(seen), edges)
            seen.add(after)
            work.append((after, (*trail, move)))
    if best is None:
        raise ValueError("no legal plan in admitted search universe")
    (cost, peak), selected, certificate = best
    return Result(
        selected, certificate, context, cost, peak,
        "baseline" if selected == start else "selected", len(seen), edges,
    )


def replay(start, atoms, policy, result):
    if result.context != snapshot(start, atoms, policy):
        raise ValueError("stale policy, shape, version, target or algorithm")
    check_expr(start, atoms)
    if not pure(start, atoms) or len(result.certificate) > policy.max_depth:
        raise ValueError("ineligible region or certificate length")
    here = start
    for wanted in result.certificate:
        match = next(
            (after for after, step in neighbors(here, atoms, policy) if step == wanted),
            None,
        )
        if match is None or size(match) > policy.max_nodes:
            raise ValueError("failed rewrite/guard replay")
        check_expr(match, atoms)
        here = match
    plan = lower(here, atoms)
    if (
        here != result.selected
        or (plan.work, plan.peak) != (result.work, result.peak)
        or plan.peak > policy.peak_bytes
    ):
        raise ValueError("extraction/budget mismatch")
    return plan


# === Independent exact small matrix denotation ===
# Every map is real-linear on complex vectors: A*x + B*conj(x).
# An adjoint for Re<x,y> is A.H*y + B.T*conj(y).
def atom_apply(matrices, x, back=False):
    a, b = matrices
    if back:
        return tuple(
            sum(a[i][j].conjugate() * z + b[i][j] * z.conjugate()
                for i, z in enumerate(x))
            for j in range(len(a[0]))
        )
    return tuple(
        sum(c * z + d * z.conjugate() for c, d, z in zip(u, v, x, strict=True))
        for u, v in zip(a, b, strict=True)
    )


def direct(e, x, matrices, back=False):
    """Written-out reference traverses syntax, not the extracted DAG."""
    if e.kind == "locked":
        return direct(e.args[0], x, matrices, back)
    if e.kind == "atom":
        return atom_apply(matrices[e.name], x, back)
    if e.kind == "scale":
        c = e.number.conjugate() if back else e.number
        return tuple(c * z for z in x)
    if e.kind == "adjoint":
        return direct(e.args[0], x, matrices, not back)
    if e.kind == "sum":
        a, b = [direct(child, x, matrices, back) for child in e.args]
        return tuple(u + v for u, v in zip(a, b, strict=True))
    a, b = e.args
    first, second = (a, b) if back else (b, a)
    return direct(second, direct(first, x, matrices, back), matrices, back)


def execute(plan, x, matrices):
    values = [tuple(x)]
    for op in plan.instructions[1:]:
        data = [values[i] for i in op.sources]
        if op.kind == "atom":
            name, back = op.payload
            out = atom_apply(matrices[name], data[0], back)
        elif op.kind == "scale":
            z, = op.payload
            out = tuple(z * v for v in data[0])
        else:
            out = tuple(u + v for u, v in zip(*data, strict=True))
        assert len(out) == op.length
        values.append(out)
    return values[plan.output]


def basis(n):
    # Both real and imaginary vectors are required to test real-linearity.
    for i in range(n):
        for q in (1, 1j):
            yield tuple(q if i == j else 0j for j in range(n))


def real_inner(x, y):
    return sum((a.conjugate() * b).real for a, b in zip(x, y, strict=True))


def random_matrices(specs, rng):
    def matr(m, n, zero):
        return tuple(
            tuple(0j if zero else complex(rng.randrange(-2, 3), rng.randrange(-2, 3))
                  for _ in range(n))
            for _ in range(m)
        )
    return {
        a.identity: (matr(*a.shape, False), matr(*a.shape, a.complex_linear_proven))
        for a in specs
    }


def table(*specs):
    return {a.identity: a for a in specs}


class BoundedAlgebra(unittest.TestCase):
    def test_orders_shapes_and_exact_rewrite_correspondence(self):
        rng = random.Random(261173)
        for i in range(80):
            m, k, n = [rng.randrange(1, 4) for _ in range(3)]
            a, b, c = (
                Atom("A", (m, k), complex_linear_proven=(i % 2 == 0), cost=9),
                Atom("B", (k, n), cost=2),
                Atom("C", (k, n), cost=3),
            )
            atoms = table(a, b, c)
            matrices = random_matrices((a, b, c), rng)
            e = plus(product(atom(a), atom(b)), product(atom(a), atom(c)))
            e = adjoint(e) if i % 3 == 0 else e
            p = Policy(max_depth=2)
            result = search(e, atoms, p)
            selected = replay(e, atoms, p, result)
            self.assertEqual(result, search(e, atoms, p))
            # Exercise every reachable candidate in this bounded universe,
            # not only the selected expression or its immediate neighbours.
            candidates, frontier = {e}, [e]
            for _ in range(p.max_depth):
                next_frontier = []
                for src in frontier:
                    for alt, _ in neighbors(src, atoms, p):
                        if alt not in candidates and size(alt) <= p.max_nodes:
                            candidates.add(alt)
                            next_frontier.append(alt)
                frontier = next_frontier
            self.assertLessEqual(len(candidates), p.max_states)
            self.assertEqual(result.states, len(candidates))
            for candidate in candidates:
                plan = lower(candidate, atoms)
                for x in basis(e.shape[1]):
                    expected = direct(e, x, matrices)
                    self.assertEqual(expected, direct(candidate, x, matrices))
                    self.assertEqual(expected, execute(plan, x, matrices))
            for x in basis(e.shape[1]):
                self.assertEqual(direct(e, x, matrices), execute(selected, x, matrices))
                for y in basis(e.shape[0]):
                    self.assertEqual(
                        real_inner(direct(e, x, matrices), y),
                        real_inner(x, direct(e, y, matrices, True)),
                    )
        self.assertRaises(ValueError, product, scale(1, 2), scale(1, 3))
        self.assertRaises(ValueError, plus, scale(1, 2), scale(1, 3))

    def test_noncommuting_and_complex_scalar_guard(self):
        a = Atom("conjugation", (1, 1))
        p = Policy()
        e = product(atom(a), scale(1j, 1))
        atoms = table(a)
        self.assertFalse(any(s.family == "move-scalar" for _, s in neighbors(e, atoms, p)))
        matrices = {"conjugation": (((0j,),), ((1+0j,),))}
        illegal = product(scale(1j, 1), atom(a))
        self.assertEqual(direct(e, (1+0j,), matrices), (-1j,))
        self.assertEqual(direct(illegal, (1+0j,), matrices), (1j,))
        e = product(atom(a), scale(2, 1))
        real_moves = [v for v, s in neighbors(e, atoms, p) if s.family == "move-scalar"]
        self.assertEqual(len(real_moves), 1)
        for x in basis(1):
            self.assertEqual(direct(e, x, matrices), direct(real_moves[0], x, matrices))

        f = Atom("F", (2, 2), complex_linear_proven=True)
        w = Atom("W", (2, 2), complex_linear_proven=True)
        z = ((0j, 0j), (0j, 0j))
        matrices = {"F": (((1, 1), (1, -1)), z), "W": (((1, 0), (0, 2)), z)}
        e = product(atom(f), atom(w))
        bad = product(atom(w), atom(f))
        self.assertNotEqual(direct(e, (0j, 1+0j), matrices), direct(bad, (0j, 1+0j), matrices))
        self.assertNotIn(bad, [v for v, _ in neighbors(e, table(f, w), p)])
        move = product(atom(f), scale(1j, 2))
        complex_moves = [v for v, s in neighbors(move, table(f), p) if s.family == "move-scalar"]
        self.assertEqual(len(complex_moves), 1)
        for x in basis(2):
            self.assertEqual(direct(move, x, matrices), direct(complex_moves[0], x, matrices))

    def test_dag_sharing_memory_budget_and_fallback(self):
        a, b, c = Atom("A", (1, 8), cost=100), Atom("B", (8, 1)), Atom("C", (8, 1))
        atoms = table(a, b, c)
        e = plus(product(atom(a), atom(b)), product(atom(a), atom(c)))
        base = lower(e, atoms)
        chosen = search(e, atoms, Policy())
        self.assertEqual(chosen.selected, product(atom(a), plus(atom(b), atom(c))))
        self.assertLess(chosen.work, base.work)
        self.assertGreater(chosen.peak, base.peak)
        under = replace(Policy(), peak_bytes=base.peak)
        limited = search(e, atoms, under)
        self.assertEqual(limited.selected, e)
        self.assertEqual(limited.work, base.work)
        self.assertLessEqual(limited.peak, under.peak_bytes)
        self.assertEqual(
            (base.work, base.peak, chosen.work, chosen.peak),
            (203, 160, 110, 384),
        )
        self.assertEqual(search(e, atoms, replace(Policy(), max_states=1)).reason, "state-cap")
        self.assertEqual(search(e, atoms, replace(Policy(), max_edges=0)).reason, "edge-cap")
        outside = replace(Policy(), max_nodes=1)
        self.assertEqual(search(e, atoms, outside).reason, "initial-search-cap")
        with self.assertRaises(ValueError):
            search(e, atoms, replace(outside, peak_bytes=0))
        self.assertRaises(ValueError, search, e, atoms, replace(under, peak_bytes=0))
        self.assertRaises(
            ValueError, search, e, atoms, replace(under, max_edges=0, peak_bytes=1)
        )

        # A common right-hand application already shares work in a DAG,
        # even if it is written twice in the expression.
        q = Atom("Q", (8, 1), cost=25)
        r, s = Atom("R", (1, 8)), Atom("S", (1, 8))
        expr = plus(product(atom(r), atom(q)), product(atom(s), atom(q)))
        plan = lower(expr, table(q, r, s))
        self.assertEqual(sum(op.kind == "atom" and op.payload[0] == "Q"
                             for op in plan.instructions), 1)
        self.assertEqual(plan.work, q.cost + r.cost + s.cost + 1)

    def test_bounded_exploration_and_policy_locks(self):
        a, b, c, d, f = [
            Atom(k, (2, 2), cost=50 if k == "A" else 1) for k in ("A", "B", "C", "D", "F")
        ]
        atoms = table(a, b, c, d, f)
        left = product(atom(a), atom(b))
        middle = product(atom(d), atom(f))
        right = product(atom(a), atom(c))
        e = plus(plus(left, middle), right)
        p = Policy(max_depth=4, max_states=3000, max_edges=10000)
        best = search(e, atoms, p)
        self.assertLess(best.work, lower(e, atoms).work)
        self.assertTrue(any(step.family == "factor" for step in best.certificate))
        self.assertGreater(len(best.certificate), 1)
        self.assertEqual(
            (lower(e, atoms).work, best.work, best.peak, best.states, best.edges),
            (108, 58, 128, 16, 46),
        )
        # This is only a comparison to a toy immediate-improvement policy,
        # not to MRLang's existing n-ary ShareEnds rules.
        self.assertTrue(all(lower(x, atoms).work >= lower(e, atoms).work
                            for x, _ in neighbors(e, atoms, p)))

        strict = replace(p, mode="strict")
        self.assertEqual(search(e, atoms, strict).selected, e)
        disabled = replace(p, disabled=("factor",))
        self.assertEqual(search(e, atoms, disabled).work, lower(e, atoms).work)
        # Pin one expression, but still optimize an independent pure sibling.
        pinned = locked(e)
        sibling = plus(left, right)
        root = plus(pinned, sibling)
        got = search(root, atoms, replace(p, max_depth=1))
        self.assertEqual(got.selected.args[0], pinned)
        self.assertTrue(all(step.path and step.path[0] == 1 for step in got.certificate))
        # Opaque effectful execution is not interpreted as a pure linear map.
        effect = Atom("callback", (2, 2), pure=False)
        mixed = plus(atom(effect), sibling)
        self.assertRaises(ValueError, search, mixed, {**atoms, effect.identity: effect}, p)
        self.assertTrue(any(step.path[0] == 1 for _, step in neighbors(
            mixed, {**atoms, effect.identity: effect}, p
        )))
        # Exact algebra does not entail machine identity for sum association.
        self.assertNotEqual((1e16 + -1e16) + 1.0, 1e16 + (-1e16 + 1.0))

    def test_replay_guards_versions_identity_and_tampering(self):
        a, b, c = Atom("A", (2, 2), cost=100), Atom("B", (2, 2)), Atom("C", (2, 2))
        atoms = table(a, b, c)
        expr = plus(product(atom(a), atom(b)), product(atom(a), atom(c)))
        p = Policy()
        got = search(expr, atoms, p)
        self.assertTrue(got.certificate)
        replay(expr, atoms, p, got)
        self.assertRaises(ValueError, replay, expr, {**atoms, "A": replace(a, version=1)}, p, got)
        self.assertRaises(ValueError, replay, expr, atoms, replace(p, machine="other"), got)
        self.assertRaises(ValueError, replay, expr, atoms,
                          replace(p, algorithm=("FISTA", 8)), got)
        self.assertRaises(ValueError, replay, expr, atoms, replace(p, disabled=("factor",)), got)
        forged = replace(got, certificate=(Step("commute-product", (), expr, expr),))
        self.assertRaises(ValueError, replay, expr, atoms, p, forged)
        self.assertRaises(ValueError, replay, expr, atoms, p, replace(got, peak=got.peak-1))

        # Equal array values or shape do not confer shared operand identity.
        other = Atom("other_A", a.shape, cost=a.cost)
        different = plus(product(atom(a), atom(b)), product(atom(other), atom(c)))
        self.assertFalse(any(s.family == "factor" for _, s in neighbors(
            different, {**atoms, other.identity: other}, p
        )))


if __name__ == "__main__":
    unittest.main()
