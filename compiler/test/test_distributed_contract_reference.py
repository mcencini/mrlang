"""Small, independent #258 legality oracle (standard library; no MRLang/CUDA).

This models logical partitions, not the current runtime or measured traffic.
"""

import random
import unittest
from fractions import Fraction


def partition(n, count):
    return [tuple(range(n * s // count, n * (s + 1) // count)) for s in range(count)]


def mv(rows, x):
    return [sum(a * b for a, b in zip(row, x, strict=True)) for row in rows]


def adj(rows, y, n):
    return [
        sum(row[j].conjugate() * v for row, v in zip(rows, y, strict=True))
        for j in range(n)
    ]


def dot(x, y):
    return sum(a.conjugate() * b for a, b in zip(x, y, strict=True)).real


def add(x, y):
    return [a + b for a, b in zip(x, y, strict=True)]


def sub(x, y):
    return [a - b for a, b in zip(x, y, strict=True)]


def scatter_add(target, indices, values):
    for i, v in zip(indices, values, strict=True):
        target[i] += v


def assemble(n, m, blocks):
    dense = [[0 for _ in range(n)] for _ in range(m)]
    for ii, oo, block in blocks:
        for i, row in zip(oo, block, strict=True):
            for j, a in zip(ii, row, strict=True):
                dense[i][j] += a
    return dense


def forward(m, blocks, x):
    y = [0] * m
    for ii, oo, block in blocks:
        scatter_add(y, oo, mv(block, [x[i] for i in ii]))
    return y


def reverse(n, blocks, y):
    x = [0] * n
    for ii, oo, block in blocks:
        scatter_add(x, ii, adj(block, [y[i] for i in oo], len(ii)))
    return x


def local_normal(n, blocks, x):
    # Legal only when output contributions have disjoint support, or their
    # cross terms have otherwise been proved zero; not generally for a sum.
    result = [0] * n
    for ii, _, block in blocks:
        scatter_add(result, ii, adj(block, mv(block, [x[i] for i in ii]), len(ii)))
    return result


def halo_apply(rows, x, parts):
    """Same ownership for input/output; return output and logical remote reads."""
    owners = {i: rank for rank, ii in enumerate(parts) for i in ii}
    assert sorted(owners) == list(range(len(x)))
    transfers = set()
    y = [0] * len(x)
    for dst, ii in enumerate(parts):
        for i in ii:
            for j, a in enumerate(rows[i]):
                if a != 0:
                    src = owners[j]
                    if src != dst:
                        transfers.add((src, dst, j))
                    y[i] += a * x[j]
    return y, transfers


def dagger(rows):
    return [[a.conjugate() for a in col] for col in zip(*rows, strict=False)]


def distributed_dot(x, y, parts):
    # Each logical index has one owner even if the buffer is replicated.
    return sum(dot([x[i] for i in ii], [y[i] for i in ii]) for ii in parts)


def cg(apply, inner, b, limit, tolerance_sq):
    """An explicitly selected unpreconditioned CG algorithm (real SPD)."""
    x = [Fraction(0)] * len(b)
    r = list(b)
    p = r[:]
    rr = inner(r, r)
    history = [rr]
    for _ in range(limit):
        if rr == 0 or (tolerance_sq is not None and rr <= tolerance_sq):
            break
        ap = apply(p)
        alpha = rr / inner(p, ap)
        x = add(x, [alpha * v for v in p])
        r = sub(r, [alpha * v for v in ap])
        next_rr = inner(r, r)
        history.append(next_rr)
        p = add(r, [(next_rr / rr) * v for v in p])
        rr = next_rr
    return x, history


def rooted_payload(parts, chosen, root, n, elem):
    """One explicit rooted broadcast/reduce/gather schedule (endpoint bytes).

    Chosen contains permitted ranks, not automatically discovered devices.
    Empty ranks can skip payload only if the agreed schedule permits it;
    this function says nothing about collective control messages.
    """
    if root not in chosen or any(rank not in chosen for rank, _ in parts):
        raise ValueError("device outside explicit set")
    active = {rank for rank, ii in parts if ii} | {root}
    shared = (len(active) - 1) * n * elem
    gathered = sum(len(ii) for rank, ii in parts if rank != root) * elem
    return {
        "broadcast": shared,
        "reduce": shared,
        "replicate_sum": 2 * shared,
        "gather": gathered,
        "retain_shards": 0,
    }


class DistributedContract(unittest.TestCase):
    def test_generic_four_modes(self):
        rng = random.Random(258)

        def c():
            return complex(rng.randrange(-2, 3), rng.randrange(-2, 3))

        witnessed_cross_terms = {(False, False): False, (True, False): False}
        # 128 cases, including empty local blocks and uneven partitions.
        for n, m in [(1, 3), (3, 1), (5, 7), (7, 5)]:
            for count in (1, 2, 3, 8):
                for _ in range(2):
                    for slice_input in (False, True):
                        for stack_output in (False, True):
                            with self.subTest(
                                n=n,
                                m=m,
                                count=count,
                                sliced=slice_input,
                                stacked=stack_output,
                            ):
                                pi = partition(n, count)
                                po = partition(m, count)
                                self.assertEqual(
                                    [i for ii in pi for i in ii], list(range(n))
                                )
                                self.assertEqual(
                                    [i for oo in po for i in oo], list(range(m))
                                )
                                blocks = []
                                for rank in range(count):
                                    ii = pi[rank] if slice_input else tuple(range(n))
                                    oo = po[rank] if stack_output else tuple(range(m))
                                    blocks.append(
                                        (ii, oo, [[c() for _ in ii] for _ in oo])
                                    )
                                dense = assemble(n, m, blocks)
                                x, y = [c() for _ in range(n)], [c() for _ in range(m)]
                                fx, rev = forward(m, blocks, x), reverse(n, blocks, y)
                                self.assertEqual(fx, mv(dense, x))
                                self.assertEqual(rev, adj(dense, y, n))
                                # Full complex identity, not just its real part.
                                self.assertEqual(
                                    sum(
                                        a.conjugate() * b
                                        for a, b in zip(fx, y, strict=False)
                                    ),
                                    sum(
                                        a.conjugate() * b
                                        for a, b in zip(x, rev, strict=False)
                                    ),
                                )
                                normal = reverse(n, blocks, fx)
                                self.assertEqual(normal, adj(dense, mv(dense, x), n))
                                shortcut = local_normal(n, blocks, x)
                                if stack_output:
                                    self.assertEqual(normal, shortcut)
                                elif normal != shortcut:
                                    witnessed_cross_terms[
                                        (slice_input, stack_output)
                                    ] = True
        self.assertTrue(
            all(witnessed_cross_terms.values()),
            "summed-output normal mutant was not distinguished",
        )

    def test_weighted_coil_normal_and_shared_gradient(self):
        n, m, count = 3, 5, 3
        parts = partition(m, count)
        indices = tuple(range(n))
        a = [[complex(i + j + 1, i - j) for j in range(n)] for i in range(m)]
        da = [[complex(2 * i - j, 1 - i) for j in range(n)] for i in range(m)]
        x = [1 + 1j, 2 - 1j, -1 + 2j]
        y = [complex(i, 2 - i) for i in range(m)]
        theta, step = 0.25, 2**-12

        def at(t):
            return [
                add(row, [t * v for v in drow]) for row, drow in zip(a, da, strict=True)
            ]

        def blocks(matrix):
            return [(indices, oo, [matrix[i] for i in oo]) for oo in parts]

        a_theta = at(theta)
        b, db = blocks(a_theta), blocks(da)
        wd = [[5 if i == j else 0 for j in range(m)] for i in range(m)]
        wd[1][2], wd[2][1] = 1j, -1j
        wd[3][4], wd[4][3] = 1, 1
        wc = [row[:] for row in wd]
        wc[0][1], wc[1][0] = 1 + 1j, 1 - 1j
        wc[2][4], wc[4][2] = 1, 1
        # Both W are Hermitian positive definite by strict diagonal dominance.
        for w in (wd, wc):
            self.assertEqual(w, dagger(w))
            self.assertTrue(
                all(
                    row[i] > sum(abs(aij) for j, aij in enumerate(row) if i != j)
                    for i, row in enumerate(w)
                )
            )
            ax = forward(m, b, x)
            wax, halo = halo_apply(w, ax, parts)
            self.assertEqual(wax, mv(w, mv(a_theta, x)))
            normal = reverse(n, b, wax)
            self.assertEqual(normal, adj(a_theta, mv(w, mv(a_theta, x)), n))
            r = sub(ax, y)
            wr, residual_halo = halo_apply(w, r, parts)
            self.assertEqual(halo, residual_halo)
            grad_x = reverse(n, b, wr)
            self.assertEqual(grad_x, adj(a_theta, mv(w, sub(mv(a_theta, x), y)), n))
            # Shared scalar is summed once across the local output losses.
            local_grad = sum(dot(mv(d, x), [wr[i] for i in oo]) for _, oo, d in db)
            dense_grad = dot(mv(da, x), mv(w, sub(mv(a_theta, x), y)))
            self.assertEqual(local_grad, dense_grad)

            def loss(t, point=x, w=w):
                resid = sub(mv(at(t), point), y)
                return dot(resid, mv(w, resid)) / 2

            self.assertAlmostEqual(
                local_grad,
                (loss(theta + step) - loss(theta - step)) / (2 * step),
                places=6,
            )
            direction = [2 - 1j, -1j, 1 + 2j]
            self.assertAlmostEqual(
                dot(grad_x, direction),
                (
                    loss(theta, add(x, [step * v for v in direction]))
                    - loss(theta, sub(x, [step * v for v in direction]))
                )
                / (2 * step),
                places=6,
            )
            # Once per logical parameter/model, not once per replica.
            lam = 2
            regularized = add(normal, [lam * v for v in x])
            self.assertNotEqual(regularized, add(normal, [count * lam * v for v in x]))
            if w is wd:
                self.assertEqual(halo, set())
                local_weighted_normal = [0] * n
                for ii, oo, block in b:
                    local_w = [[w[i][j] for j in oo] for i in oo]
                    scatter_add(
                        local_weighted_normal,
                        ii,
                        adj(block, mv(local_w, mv(block, x)), len(ii)),
                    )
                self.assertEqual(normal, local_weighted_normal)
            else:
                self.assertEqual(halo, {(0, 1, 0), (1, 0, 1), (1, 2, 2), (2, 1, 4)})
                self.assertNotEqual(
                    normal,
                    adj(a_theta, mv(wd, mv(a_theta, x)), n),
                    "drop cross-shard W mutant",
                )
                self.assertNotEqual(
                    local_grad,
                    dot(mv(da, x), mv(wd, r)),
                    "drop cross-shard gradient mutant",
                )

    def test_domain_halo_and_global_stopping(self):
        for n in (1, 3, 7):
            for count in (1, 2, 3, 8):
                with self.subTest(n=n, count=count):
                    parts = partition(n, count)
                    d = [[0] * n for _ in range(n)]
                    for i in range(n):
                        d[i][i] -= 1
                        d[i][(i + 1) % n] += 1
                    dt = dagger(d)
                    x = [Fraction((i + 1) ** 2) for i in range(n)]
                    y = [Fraction(i - 3) for i in range(n)]
                    dx, halo = halo_apply(d, x, parts)
                    dty, reverse_halo = halo_apply(dt, y, parts)
                    expected = [x[(i + 1) % n] - x[i] for i in range(n)]
                    self.assertEqual(dx, expected)
                    self.assertEqual(dty, [y[(i - 1) % n] - y[i] for i in range(n)])
                    self.assertEqual(dot(dx, y), dot(x, dty))
                    owners = {i: k for k, ii in enumerate(parts) for i in ii}
                    expected_halo = {
                        (owners[(i + 1) % n], owners[i], (i + 1) % n)
                        for i in range(n)
                        if owners[(i + 1) % n] != owners[i]
                    }
                    self.assertEqual(halo, expected_halo)
                    self.assertEqual(
                        reverse_halo, {(dst, src, (j - 1) % n) for src, dst, j in halo}
                    )
                    self.assertEqual(len(halo), len(reverse_halo))
                    self.assertEqual(sum(len(ii) for ii in parts), n)

                    def dense_k(v, d=d, dt=dt):
                        return add(v, mv(dt, mv(d, v)))

                    def distributed_k(v, d=d, dt=dt, parts=parts):
                        dv, _ = halo_apply(d, v, parts)
                        dtdv, _ = halo_apply(dt, dv, parts)
                        return add(v, dtdv)

                    b = dense_k(x)
                    for limit, tol in (
                        (2, None),
                        (n + 2, Fraction(1, 1000000)),
                        (n + 2, Fraction(0)),
                    ):
                        dense_solution = cg(dense_k, dot, b, limit, tol)
                        dist_solution = cg(
                            distributed_k,
                            lambda a, b, parts=parts: distributed_dot(a, b, parts),
                            b,
                            limit,
                            tol,
                        )
                        self.assertEqual(dist_solution, dense_solution)
                        if tol == 0:
                            self.assertEqual(dist_solution[0], x)
                            self.assertEqual(dist_solution[1][-1], 0)
        # Per-shard tolerance is not the selected global tolerance; a replicated
        # residual also must not be counted once per physical copy.
        r = [Fraction(4, 5), Fraction(4, 5)]
        parts = partition(len(r), 2)
        self.assertTrue(
            all(dot([r[i] for i in ii], [r[i] for i in ii]) < 1 for ii in parts)
        )
        self.assertGreater(distributed_dot(r, r, parts), 1)
        self.assertEqual(distributed_dot(r, r, parts), Fraction(32, 25))
        self.assertNotEqual(2 * dot(r, r), distributed_dot(r, r, parts))

    def test_payload_and_explicit_device_set(self):
        # Sparse explicit choices and an empty shard, not ranks 0..N-1.
        parts = [(4, (0, 1)), (7, ()), (9, (2, 3, 4))]
        expected = {
            "broadcast": 32,
            "reduce": 32,
            "replicate_sum": 64,
            "gather": 24,
            "retain_shards": 0,
        }
        self.assertEqual(rooted_payload(parts, {4, 7, 9}, 4, n=4, elem=8), expected)
        self.assertEqual(
            rooted_payload([(4, (0, 1))], {4}, 4, 4, 8), {name: 0 for name in expected}
        )
        # A persistent copy does not incur a new broadcast each invocation.
        self.assertEqual(expected["broadcast"] + 3 * expected["reduce"], 128)
        self.assertNotEqual(3 * (expected["broadcast"] + expected["reduce"]), 128)
        with self.assertRaises(ValueError):
            rooted_payload(parts, {4, 7}, 4, 4, 8)
        with self.assertRaises(ValueError):
            rooted_payload(parts, {7, 9}, 4, 4, 8)
        with self.assertRaises(ValueError):
            rooted_payload(parts, {4, 9}, 4, 4, 8)


if __name__ == "__main__":
    unittest.main()
