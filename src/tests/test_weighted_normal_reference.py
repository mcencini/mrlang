"""Independent exact-arithmetic examples for #289's structural fact rules.

No MRLang/solver implementation is imported. Small matrices of Fractions
model the real algebra; complex examples use exactly representable small
Gaussian-integer values. No rank or positivity is inferred by a tolerance.
"""

import random
from fractions import Fraction as F


def matrix(rows):
    return tuple(tuple(F(v) for v in row) for row in rows)


def adjoint(a):
    return tuple(tuple(v.conjugate() for v in col) for col in zip(*a, strict=True))


def mm(a, b):
    return tuple(tuple(dot(row, col) for col in zip(*b, strict=False)) for row in a)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def mv(a, x):
    return tuple(dot(row, x) for row in a)


def inner(x, y):
    return sum(a.conjugate() * b for a, b in zip(x, y, strict=True))


def quadratic(a, x):
    return inner(x, mv(a, x))


def diag(values):
    return tuple(
        tuple(v if i == j else F(0) for j in range(len(values)))
        for i, v in enumerate(values)
    )


def add(a, b):
    return tuple(
        tuple(x + y for x, y in zip(r, s, strict=True))
        for r, s in zip(a, b, strict=True)
    )


def scale(a, k):
    return tuple(tuple(k * v for v in row) for row in a)


def normal(a, weights):
    return mm(adjoint(a), mm(diag(weights), a))


def rank(a):
    # Gaussian elimination on exact real rationals, independently of Gram
    # construction. No singular-value threshold. Matrices are small and dense
    # *only in this reference*.
    if not a:
        return 0
    work = [list(map(F, row)) for row in a]
    made = 0
    for j in range(len(work[0])):
        at = next((i for i in range(made, len(work)) if work[i][j]), None)
        if at is None:
            continue
        work[made], work[at] = work[at], work[made]
        row = work[made]
        for i in range(made + 1, len(work)):
            factor = work[i][j] / row[j]
            work[i] = [v - factor * w for v, w in zip(work[i], row, strict=True)]
        made += 1
        if made == len(work):
            break
    return made


def assert_energy(a, weights, gram, vectors):
    assert gram == adjoint(gram)
    for x in vectors:
        # Construct energy directly from the encoding rows, not K.
        expected = sum(
            w * abs(dot(row, x)) ** 2 for row, w in zip(a, weights, strict=True)
        )
        found = quadratic(gram, x)
        assert found == expected and found.real >= 0 and found.imag == 0


def test_weighted_normal_psd_not_pd():
    a = matrix(((1, 2, 0), (0, 1, 1)))
    weights = (F(2), F(5))
    k = normal(a, weights)
    assert_energy(a, weights, k, ((1, 1, 0), (2, -1, 1), (0, 2, 3)))
    null = (2, -1, 1)
    assert mv(a, null) == (0, 0)
    assert mv(k, null) == (0, 0, 0) and rank(k) == 2
    # Positive weights do not make a noninjective encoding injective.
    full = matrix(((1, 2), (0, 1)))
    assert rank(full) == rank(normal(full, weights)) == 2
    masked = normal(full, (F(0), F(5)))
    assert rank(masked) == 1 and mv(masked, (1, 0)) == (0, 0)
    # A full-rank temporal basis does not guarantee per-sample Gram rank:
    # some frames may be absent from that k-space sample.
    basis = matrix(((1, 0), (1, 1), (0, 1)))
    assert rank(basis) == 2
    assert rank(normal(basis, (1, 0, 0))) == 1
    assert rank(normal(basis, (1, 0, 1))) == 2
    # W indefinite: it can give a negative normal, or cancel even when both
    # A and W have full rank in their relevant domain.
    a = matrix(((1,), (1,)))
    assert normal(a, (1, -1)) == ((0,),)
    assert normal(a, (1, -2)) == ((-1,),)
    assert normal(a, (2, -1)) == ((1,),)  # indefinite W does not forbid PSD
    # Square shape alone does not ensure Hermitian W.
    nonsymmetric_w = matrix(((1, 2), (0, 1)))
    assert nonsymmetric_w != adjoint(nonsymmetric_w)
    assert mm(adjoint(full), mm(nonsymmetric_w, full)) != adjoint(
        mm(adjoint(full), mm(nonsymmetric_w, full))
    )


def test_complex_weighted_gram_and_real_adjoint():
    a = ((1 + 2j, 2 - 1j), (1j, 3 + 0j), (2 + 0j, 1 - 1j))
    # General Hermitian PSD weight factored as C^H C, not merely diagonal.
    c = ((1 + 1j, 2 + 0j, 1j), (0j, 1 - 1j, 2 + 0j))
    k = mm(adjoint(a), mm(mm(adjoint(c), c), a))
    ca = mm(c, a)
    assert k == adjoint(k) == mm(adjoint(ca), ca)
    for x in ((1 + 2j, 1j), (2 - 1j, 3 + 4j)):
        q = quadratic(k, x)
        z = mv(ca, x)
        assert q == inner(z, z) and q.real >= 0
    # (A^H W A) uses W once; a weight inside A itself occurs as |w|^2.
    w = (1 + 2j, 2 - 1j, 1 + 0j)
    wa = mm(diag(w), a)
    assert mm(adjoint(wa), wa) == normal(a, (5, 5, 1))
    assert mm(adjoint(a), mm(diag(w), a)) != normal(a, (5, 5, 1))

    # RealPart with complex scaling: T(z)=s Re(z) and its real-inner-product
    # adjoint T*(y)=Re(conj(s) y). Compare to realified matrix transpose.
    s = 2 + 3j

    def apply(z):
        return s * z.real

    def back(y):
        return complex((s.conjugate() * y).real, 0)

    real_matrix = matrix(((2, 0), (3, 0)))
    for z in (1 + 2j, 3 - 1j, 1j):
        for y in (2 + 3j, 1 - 4j):
            assert inner((apply(z),), (y,)).real == inner((z,), (back(y),)).real
            assert mv(real_matrix, (z.real, z.imag)) == (
                apply(z).real,
                apply(z).imag,
            )
            assert mv(adjoint(real_matrix), (y.real, y.imag)) == (back(y).real, 0)
    assert apply(1j) != 1j * apply(1)
    assert mm(adjoint(real_matrix), real_matrix) == diag((13, 0))
    assert back(apply(1j)) == 0  # PSD and singular on full realified complex domain
    assert back(apply(1)) == 13  # strictly positive on restricted real domain
    # Complex scalars do not commute with the real projection. The adjoint of
    # i P is P (-i I), not (-i I) P where P(z)=Re(z).
    z, y = 2 + 3j, 1 + 4j
    correct_back = (-1j * y).real
    wrong_back = -1j * y.real
    assert inner((1j * z.real,), (y,)).real == inner((z,), (correct_back,)).real
    assert inner((1j * z.real,), (y,)).real != inner((z,), (wrong_back,)).real


def test_sum_kernel_intersection_and_regularization():
    a = matrix(((1, 0),))
    b = matrix(((0, 1),))
    ka, kb = normal(a, (1,)), normal(b, (3,))
    assert rank(ka) == rank(kb) == 1
    assert add(ka, kb) == diag((1, 3)) and rank(add(ka, kb)) == 2
    assert rank(add(ka, scale(kb, 0))) == 1  # zero coefficient does not constrain
    # Same nontrivial nullspace: periodic difference and high-frequency-only
    # encoding leave constants unconstrained despite positive rho.
    g = matrix(((-1, 1), (1, -1)))
    high = matrix(((1, -1),))
    k = normal(high, (2,))
    rho = F(7)
    regularized = add(k, scale(normal(g, (1, 1)), rho))
    assert mv(regularized, (1, 1)) == (0, 0)
    assert rank(regularized) == 1
    lam = F(1, 17)
    assert rank(add(regularized, diag((lam, lam)))) == 2
    for x in ((1, 1), (1, -3), (2, 0)):
        assert quadratic(add(regularized, diag((lam, lam))), x) >= lam * inner(x, x)
    # Negative coefficients defeat the intersection rule.
    assert add(ka, scale(ka, -1)) == diag((0, 0))
    # Compatibility differs from uniqueness; normal RHS belongs to range,
    # arbitrary RHS need not. Adding a null vector gives another solution.
    rhs = mv(regularized, (1, 0))
    assert mv(regularized, (2, 1)) == rhs
    incompatible_rhs = (1, 1)
    assert inner((1, 1), incompatible_rhs) != 0


def test_nonconstant_diagonal_does_not_commute_with_mixing():
    # 2-point Fourier transform up to the common factor 1/sqrt(2).
    h = matrix(((1, 1), (1, -1)))
    d = diag((F(1), F(3)))
    assert mm(h, d) != mm(d, h)
    # Valid diagonalization has explicit basis change, not a commutation.
    k = scale(mm(adjoint(h), mm(d, h)), F(1, 2))
    assert k == matrix(((2, -1), (-1, 2)))
    assert rank(k) == 2
    assert mm(d, k) != mm(k, d)
    assert mm(d, k) != adjoint(mm(d, k))  # product of SPD matrices needn't self-adjoint
    other = diag((F(5), F(2)))
    assert mm(d, other) == mm(other, d)  # common pointwise basis does commute
    # Sandwich preserves PSD (and rank for nonsingular D), unlike reordering.
    assert mm(adjoint(d), mm(k, d)) == matrix(((2, -3), (-3, 18)))
    singular = diag((F(1), F(0)))
    assert rank(mm(adjoint(singular), mm(k, singular))) == 1


def test_preconditioner_metric_and_variable_counterexample():
    k = matrix(((2, 1), (1, 2)))
    m = diag((F(4), F(1)))  # inverse-type preconditioner M applied to residual
    metric = diag((F(1, 4), F(1)))
    mk = mm(m, k)
    assert mk != adjoint(mk)
    assert mm(adjoint(mk), metric) == mm(metric, mk) == k
    for x in ((1, 2), (0, 1), (3, -1)):
        assert inner(x, mv(metric, mv(mk, x))) == quadratic(k, x) > 0
    # Similarity to the symmetric positive definite congruence with M^1/2.
    root, inv_root = diag((F(2), F(1))), diag((F(1, 2), F(1)))
    assert mm(inv_root, mm(mk, root)) == mm(root, mm(k, root))
    # Singular K remains singular after preconditioning. A singular or
    # indefinite inverse preconditioner may produce zero/negative <r,Mr>.
    assert rank(mm(m, diag((1, 0)))) == 1
    assert quadratic(diag((1, 0)), (0, 1)) == 0
    assert quadratic(diag((1, -1)), (0, 1)) < 0

    # A single algebraic direction update, not a new solver implementation:
    # ordinary fixed-M beta with a *different* positive definite M next
    # iteration no longer makes search directions K-conjugate.
    k = diag((F(2), F(3)))
    r0 = p0 = (F(1), F(1))
    alpha = inner(r0, r0) / quadratic(k, p0)
    r1 = tuple(r - alpha * q for r, q in zip(r0, mv(k, p0), strict=True))

    def curvature(z1):
        beta = inner(r1, z1) / inner(r0, r0)
        p1 = tuple(z + beta * p for z, p in zip(z1, p0, strict=True))
        return inner(p0, mv(k, p1))

    assert curvature(r1) == 0  # fixed M=I
    assert curvature(mv(m, r1)) == F(3, 2)  # changing M breaks hypothesis


def test_random_exact_rank_and_energy_certificates():
    rng = random.Random(289)
    for _ in range(100):
        rows, cols = rng.randrange(1, 6), rng.randrange(1, 6)
        a = matrix(
            tuple(tuple(rng.randrange(-3, 4) for _ in range(cols)) for _ in range(rows))
        )
        b = matrix(
            tuple(tuple(rng.randrange(-3, 4) for _ in range(cols)) for _ in range(3))
        )
        weights = tuple(F(rng.randrange(0, 4)) for _ in range(rows))
        positive = tuple(F(1) + w for w in weights)
        k = normal(a, weights)
        active = tuple(row for row, w in zip(a, weights, strict=True) if w)
        # Exact rank oracle from active rows instead of the squared Gram.
        assert rank(k) == rank(active)
        assert rank(normal(a, positive)) == rank(a)
        assert rank(add(k, normal(b, (1, 1, 1)))) == rank((*active, *b))
        vectors = tuple(
            tuple(F(rng.randrange(-5, 6), 7) for _ in range(cols)) for _ in range(3)
        )
        assert_energy(a, weights, k, vectors)
    # Arbitrarily small positive singular value is not a structural zero.
    eps = F(1, 10**30)
    a = diag((F(1), eps))
    assert rank(a) == rank(normal(a, (1, 1))) == 2
    assert quadratic(normal(a, (1, 1)), (0, 1)) == eps**2 > 0


if __name__ == "__main__":
    test_weighted_normal_psd_not_pd()
    test_complex_weighted_gram_and_real_adjoint()
    test_sum_kernel_intersection_and_regularization()
    test_nonconstant_diagonal_does_not_commute_with_mixing()
    test_preconditioner_metric_and_variable_counterexample()
    test_random_exact_rank_and_energy_certificates()
    print("Weighted normal facts: six checks, 100 randomized exact matrices passed")
