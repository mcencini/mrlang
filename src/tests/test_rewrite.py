"""The compiler's rules for products (mrlang._rewrite): against the loop over the
factors that they replaced, and against the operators applied one by one."""

import itertools
import random

import mrlang as mr
import pytest
import torch
from mrlang import _nufft
from mrlang._algebra import Zero, _plain, _Scale
from mrlang._linop import (
    FFT,
    Coils,
    Diagonal,
    Mix,
    Multiply,
    _Adjoint,
    _coil_energy,
    _Compose,
    _fans_out,
    adjoint_pair,
    as_given,
)
from mrlang._rewrite import FILL, FOURIER, PHASE, convolution

N = (6, 8)


def cplx(*shape):
    return torch.randn(shape, dtype=torch.complex64)


def rel(a, b):
    return float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b))


def kinds(A):
    return [type(f) for f in A._factors()]


def simplified(flat):
    """The rules for any product, as mrlang had them in Python."""

    def inverts(a, b):
        this, other = a._unitary(), b._unitary()
        return bool(this and other and this[3] and this[1] == other[0])

    number: float | complex = 1.0
    kept = []
    for f in [part for whole in flat for part in whole._factors()]:
        if isinstance(f, mr.Identity):
            continue
        if isinstance(f, _Scale):
            value = f.value
            if kept and isinstance(kept[-1], _Scale):
                value = _plain(value * kept.pop().value)
            if isinstance(value, float):
                number *= value
            else:
                kept.append(_Scale(value, f.ishape))
        elif kept and inverts(kept[-1], f):
            kept.pop()
        elif kept and _fans_out(f) and adjoint_pair(kept[-1], f):
            kept[-1] = _coil_energy(f)
        else:
            kept.append(f)
    if kept and isinstance(kept[0], _Scale):
        number = _plain(number * kept.pop(0).value)
    if number != 1:
        kept.insert(0, _Scale(number, flat[0].oshape))
    return kept or [mr.Identity(flat[-1].ishape)]


def encodings():
    maps, basis = cplx(3, *N), torch.randn(2, 5)
    mask, frames = (torch.rand(*N) > 0.5).float(), (torch.rand(5, *N) > 0.5).float()
    phases = cplx(2, *N)
    return {
        "fully sampled": lambda: mr.Sense(maps, N),
        "mask": lambda: mr.Sense(maps, mask=mask),
        "subspace": lambda: mr.Sense(maps, mask=frames, basis=basis),
        "complex basis": lambda: mr.Sense(maps, mask=frames, basis=basis + 0j),
        "two axes": lambda: mr.Sense(
            maps, mask=torch.ones(5, 4, *N), basis=(basis, None)
        ),
        "slices": lambda: mr.Sense(
            cplx(2, 3, *N), mask=mask, sets=True, slice_phase=phases
        ),
        "sets and basis": lambda: mr.Sense(
            cplx(2, 3, *N), mask=frames, basis=basis, sets=True
        ),
        "radial": lambda: mr.Sense(maps, traj=torch.rand(40, 2) * 6 - 3),
        "radial subspace": lambda: mr.Sense(
            maps, traj=torch.rand(5, 40, 2) * 6 - 3, basis=basis
        ),
        "a number in front": lambda: 2.5 * mr.Sense(maps, mask=mask),
        "a complex number": lambda: (1 + 2j) * mr.Sense(maps, mask=mask),
    }


@pytest.mark.parametrize("name", encodings())
def test_a_normal_operator_is_the_encoding_and_its_adjoint(name):
    torch.manual_seed(0)
    A = encodings()[name]()
    x = cplx(*A.ishape)
    want = A.H(A(x))
    for normal in (A.N, A.H @ A):
        # Off the grid the function is as exact as the transform's tolerance.
        assert rel(normal(x), want) < (5e-3 if "radial" in name else 2e-6)
    assert rel(A.N.N(x), A.N(A.N(x))) < 2e-6
    assert mr.Sampling not in kinds(A.N) or "basis" not in name


def apart(factors):
    """What they are but for numbers, and weights side by side as one: the rules make
    those one that the loop left (``WeightsAround``)."""
    some = [
        Diagonal if isinstance(getattr(f, "op", f), Diagonal) else type(f)
        for f in factors
        if type(f) is not _Scale
    ]
    return [
        k for i, k in enumerate(some) if k is not Diagonal or some[i - 1 : i] != [k]
    ]


def test_random_products_are_as_the_loop_made_them():
    rng = random.Random(0)
    F, G = FFT(N, (0, 1)), FFT(N, 1)
    square = [F, F, G, FFT(N, 1), Diagonal(cplx(*N), N), Diagonal(cplx(*N), N)]
    square += [mr.Identity(N), 2 * mr.Identity(N), (1 + 2j) * mr.Identity(N)]
    square += [(1 - 2j) * mr.Identity(N), mr.Roll(N, 2, 1), mr.Roll(N, -2, 1)]
    square += [mr.Roll(N, 6, 1), mr.Roll(N, 4, 1), 0.5 * mr.Identity(N)]
    C = Coils(cplx(3, *N), N)
    for _ in range(400):
        factors = []
        for _ in range(rng.randint(1, 8)):
            f = rng.choice(square)
            some = rng.choice([[f], [f.H], [f.H, f], [f, f.H], [C.H, C]])
            factors.insert(rng.randint(0, len(factors)), some)
        factors = [f for some in factors for f in some]
        new, x = _Compose(factors), cplx(*N)
        # 5 i against 5 and i: which it is depends on what cancels first.
        assert apart(new._factors()) == apart(simplified(factors))
        want = x
        for f in reversed(factors):
            want = f(want)
        assert rel(new(x), want) < 1e-5


def test_a_mask_and_a_basis_become_one_matrix_only_where_they_may():
    maps, basis = cplx(3, *N), torch.randn(2, 5)
    A = mr.Sense(maps, mask=torch.ones(5, *N), basis=basis)
    assert kinds(A.N).count(Mix) == 1 and A.N._factors()[2].packed
    # A mask that differs from coil to coil has no matrix for all of them.
    image = (3, 2, *N)
    B = Mix(basis.T, image, axis=1)
    by_coil = Diagonal(torch.rand(3, 5, *N), B.oshape)
    E, x = by_coil @ B @ FFT(image, (2, 3)), cplx(*image)
    assert not any(isinstance(f, Mix) and f.packed for f in E.N._factors())
    assert rel(E.N(x), E.H(E(x))) < 2e-6


def test_a_number_in_front_does_not_bring_the_frames_back():
    basis = (None, torch.randn(2, 5))
    A = mr.Sense(cplx(3, *N), mask=torch.ones(4, 5, *N), basis=basis)
    twice, x = (2 * A).N, cplx(*A.ishape)
    assert kinds(twice).count(Mix) == 1 and mr.Sampling not in kinds(twice)
    assert rel(twice(x), 4 * A.N(x)) < 2e-6


def test_coils_against_themselves_leave_no_coil_images():
    C, x = Coils(cplx(3, *N), N), cplx(*N)
    assert type(C.H @ C) is Diagonal and isinstance(C.H @ C, Multiply)
    assert rel((C.H @ C)(x), C.H(C(x))) < 2e-6


def test_numbers_gather_in_front_and_complex_ones_stay():
    J = mr.TorchOp(lambda x: x.real + 0j, N, N)
    i, two = 1j * mr.Identity(N), 2 * mr.Identity(N)
    new = _Compose([J, i, J, two, J])
    assert new.factors[0].value == 2.0 and new.factors[2].value == 1j


@pytest.mark.parametrize("centered", [False, True])
@pytest.mark.parametrize("basis", [False, True])
def test_a_convolution_is_one_product_for_every_schedule(centered, basis):
    axes, rank = 3, 4 + basis
    for parity, periodic in itertools.product(range(8), repeat=2):
        if parity & periodic:
            continue
        right = convolution(rank, axes, basis, parity, periodic, centered)
        assert right.pop(0) == (FOURIER, centered)
        filled = not centered or parity | periodic != 7
        assert not filled or right.pop(0) == (FILL, not centered)
        every = 7 if centered and parity else parity
        assert right == [(PHASE, a) for a in range(3) if every >> a & 1]


@pytest.mark.parametrize("schedule", ["sets", "grid", "lines"])
@pytest.mark.parametrize("rank", [1, 2])
def test_every_schedule_of_a_convolution_is_the_same_operator(schedule, rank):
    torch.manual_seed(0)
    shape, more = (8, 10, 12), {}
    traj = (torch.rand(5, 300, 3) - 0.5) * torch.tensor(shape[::-1])
    if rank > 1:
        more = {"basis": torch.randn(rank, 5)}
    E = mr.Sense(cplx(2, *shape), traj=traj, toeplitz=schedule, **more)
    x = cplx(*E.ishape)
    assert rel(E.N(x), E.H(E(x))) < 5e-3


def test_what_stands_around_units_goes_into_each():
    """Coil maps first, then a matrix for every voxel with its real part."""
    torch.manual_seed(0)
    shape, coils = (8, 8, 8), 2
    traj = (torch.rand(400, 3) - 0.5) * 8
    image = (coils, 3, *shape)
    basis = torch.randn(3, 4)
    frames = traj.expand(4, 400, 3)
    F = mr.NUFFT(frames, image, basis=basis, toeplitz="lines")
    F._splits = 1
    C = Coils(cplx(coils, 1, *shape), image[1:])
    J = Mix(torch.randn(3, 2, *shape), (2, *shape), axis=0)
    R = mr.RealPart((2, *shape), 2)
    N = (F @ C @ J @ R).N
    assert kinds(N) == [_nufft._SetWalk]
    inside = [type(f).__name__ for f in N.terms[0][1]._factors()]
    assert inside[0] == inside[-1] == "RealPart" and len(N.terms) == 2
    x = cplx(2, *shape)
    y = R(J.H(C.H(F.H(F(C(J(R(x))))))))
    assert rel(N(x), y) < 5e-3


def rnd(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, dtype=torch.complex64, generator=g)


def _segments(E, over, L=3, real=False, seed=5):
    b, c = rnd(L, *over, seed=seed), rnd(L, *E.ishape, seed=seed + 1)
    return (b.real, c.real) if real else (b, c)


@pytest.mark.parametrize("real", [False, True])
@pytest.mark.parametrize("whole", [False, True])
def test_segments_of_a_wave_run_whatever_their_weights_are(real, whole):
    """Real ones had no kernel for one of the pieces, and did not run."""
    n, readout = (6, 8), 12
    psf = torch.polar(torch.ones(6, readout), rnd(6, readout, seed=3).real)
    E = mr.Wave(rnd(4, *n, seed=1), readout, psf)
    b, c = _segments(E, (6, readout) if whole else (readout,), real=real)
    x = rnd(*n, seed=9)
    want = mr.Segmented(E, b, c, form="chains")
    for form in ("auto", "basis"):
        S = mr.Segmented(E, b, c, form=form)
        assert torch.allclose(S(x), want(x), atol=1e-5)
        assert torch.allclose(S.N(x), want.N(x), atol=1e-4)


def test_segments_share_one_coil_loop_in_a_product_nobody_named():
    """Transforms with the origin in the corner: no case of their own."""
    n = (8, 6)
    F = mr.FFT((4, *n), axes=(1, 2), centred=False)
    E = mr.Sampling(rnd(*n, seed=2).real.gt(0), (4, *n)) @ F @ mr.Coils(rnd(4, *n), n)
    b, c = _segments(E, n)
    one, chains = mr.Segmented(E, b, c), mr.Segmented(E, b, c, form="chains")
    assert one._name().count("Coils") == 1 and chains._name().count("Coils") == 3
    x = rnd(*n, seed=9)
    assert torch.allclose(one(x), chains(x), atol=1e-5)
    assert torch.allclose(one.N(x), chains.N(x), atol=1e-4)


def _with_segments(case):
    """An encoding, and over which axes of its samples the segments vary."""
    torch.manual_seed(4)
    n, frames, rank = (6, 8), 5, 2
    maps, basis = cplx(4, *n), cplx(rank, frames)
    mask = (torch.rand(frames, *n) < 0.6).float()
    traj = (torch.rand(frames, 7, 9, 2) - 0.5) * torch.tensor(n[::-1])
    places = torch.stack([torch.randint(k, (frames, 7, 9)) for k in n], -1)
    exact = {"tolerance": 1e-6, "upsampling": 2.0}
    exact |= {"psf_tolerance": 1e-6, "psf_upsampling": 2.0}
    if case == "mask, basis":
        return mr.Sense(maps, mask=mask, basis=basis), n[-1:]
    if case == "traj, basis":
        return mr.Sense(maps, traj=traj, basis=basis, **exact), (7, 9)
    if case == "traj, weights":
        w = torch.rand(7, 9)
        return mr.Sense(maps, n, traj=traj[0], weights=w, **exact), (7, 9)
    if case == "traj, contrasts":
        each = [mr.Sense(maps, traj=t, basis=basis, **exact) for t in (traj, -2 * traj)]
        return mr.block_diag(each), (7, 9)
    if case == "positions, basis":
        return mr.Sense(maps, positions=places[:, 0], basis=basis), (9,)
    return mr.Sense(maps, positions=places[0, 0]), (9,)


@pytest.mark.parametrize("form", ["auto", "basis"])
@pytest.mark.parametrize("over_basis", [False, True])
@pytest.mark.parametrize(
    "case",
    ["mask, basis", "traj, basis", "traj, weights", "traj, contrasts"]
    + ["positions", "positions, basis"],
)
def test_segments_beside_a_basis_or_contrasts(case, form, over_basis):
    """The coefficients share the weights of the segments, or have their own.  With one
    loop over the coils, or one for each contrast, whatever stands beside."""
    E, along = _with_segments(case)
    L = 3
    b = rnd(L, *along, seed=6)
    c = rnd(L, *(E.ishape if over_basis else E.ishape[-2:]), seed=7)
    S = mr.Segmented(E, b, c, form=form)
    assert S.ishape == E.ishape and S.oshape == E.oshape
    x, y = rnd(*E.ishape, seed=8), rnd(*E.oshape, seed=9)
    want = sum(b[k] * E(c[k] * x) for k in range(L))
    back = sum(c[k].conj() * E.H(b[k].conj() * y) for k in range(L))
    assert rel(S(x), want) < 1e-4 and rel(S.H(y), back) < 1e-4
    twice = sum(c[k].conj() * E.H(b[k].conj() * want) for k in range(L))
    assert rel(S.N(x), twice) < 1e-4
    if form == "basis":
        chains = mr.Segmented(E, b, c, form="chains")
        loops = lambda op: op._name().count("Coils")  # noqa: E731
        assert L * loops(S) == loops(chains)


@pytest.mark.parametrize("own", [False, True])
def test_weights_from_zero_up_go_into_the_transform_off_the_grid(own):
    """``A.H @ W @ A`` is the Toeplitz operator of the weighted samples; with weights
    of either sign, or a phase, it is not."""
    traj = (torch.rand(7, 9, 2) - 0.5) * 8
    fine = {"tolerance": 1e-6, "upsampling": 2.0}
    fine |= {"psf_tolerance": 1e-6, "psf_upsampling": 2.0}
    maps, w = cplx(3, 6, 8), torch.rand(7, 9)
    A = mr.Sense(maps, traj=traj, weights=torch.rand(7, 9) if own else None, **fine)
    x = cplx(6, 8)
    for middle, inside in ((w, True), (w - 0.5, False), (cplx(7, 9), False)):
        D = Diagonal(middle, A.oshape)
        op = A.H @ D @ A
        assert ("NUFFT" not in op._name()) == inside
        assert rel(op(x), A.H(middle * A(x))) < 1e-4


@pytest.mark.parametrize("ends", ["mask", "phase"])
@pytest.mark.parametrize("middle", ["real", "alike", "complex", "normal"])
def test_weights_around_weights_are_one(ends, middle):
    """``A.H @ W @ A``: what the samples are weighted with goes into the pattern."""
    maps, mask = cplx(3, *N), (torch.rand(N[0], 1) < 0.5).float()
    A = mr.Sense(maps, mask=mask) if ends == "mask" else None
    if ends == "phase":
        C = Coils(maps, N)
        F = FFT(C.oshape, axes=(1, 2), centred=False)
        A = Diagonal(cplx(*N), F.oshape) @ F @ C
    w = {"real": torch.rand(N), "alike": torch.rand(N[0], 1)}.get(middle, cplx(*N))
    D = Diagonal(w, A.oshape)
    op = A.H @ D.H @ D @ A if middle == "normal" else A.H @ D @ A
    fused = [f for f in op._factors() if type(f) is Diagonal]
    assert len(op._factors()) == 5 and len(fused) == 1
    assert as_given(fused[0]).is_complex() == (middle == "complex")
    x = cplx(*N)
    y = A(x)
    y = D.H(D(y)) if middle == "normal" else D(y)
    assert rel(op(x), A.H(y)) < 1e-6
    assert rel(op.H(x), A.H(D.H(D(A(x))) if middle == "normal" else D.H(A(x)))) < 1e-6


def test_weights_stay_apart_where_one_changes_or_all_would_be_larger():
    A = mr.Sense(cplx(3, *N), mask=(torch.rand(N[0], 1) < 0.5).float())
    across = Diagonal(torch.rand(1, N[1]), A.oshape)
    assert len((A.H @ across @ A)._factors()) == 5
    # Nine frames of three coefficients: more than two images of it.
    B = Mix(torch.randn(9, 1), (3, 1, *N), axis=1)
    S = Diagonal((torch.rand(9, N[0], 1) < 0.5).float(), B.oshape)
    E = S @ B
    D = Diagonal(torch.rand(1, 1, N[1]), B.oshape)
    x = cplx(*E.ishape)
    small = E.H @ D @ E @ FFT(E.ishape, (2, 3)) @ Coils(cplx(3, 1, *N), (1, *N))
    assert len(small._factors()) == 7
    assert rel((E.H @ D @ E)(x), E.H(D(E(x)))) < 1e-6
    w = torch.rand(N).requires_grad_()
    learned = Diagonal(w, A.oshape)
    assert len((A.H @ learned @ A)._factors()) == 7
    x = cplx(*N)
    (A.H @ learned @ A)(x).abs().sum().backward()
    assert w.grad.norm() > 0


def test_a_phase_on_the_samples_leaves_the_normal_as_it_was():
    A = mr.Sense(cplx(3, *N), mask=(torch.rand(N[0], 1) < 0.5).float())
    turn = Diagonal(torch.exp(1j * torch.rand(1, N[1])), A.oshape)
    E, x = turn @ A, cplx(*N)
    # |phase| is one but for rounding: no transform along the readout comes back.
    D = next(f for f in E.N._factors() if isinstance(f, Diagonal))
    assert len(E.N._factors()) == 5
    assert not D.weights.is_complex() and D._constant == (0, 2)
    assert rel(E.N(x), A.N(x)) < 1e-6
    # A complex weight between two others is real only beside its adjoint.
    D = Diagonal(cplx(*N), A.oshape)
    for product, middle in ((A.H @ D.H @ D @ A, D.H @ D), (A.H @ D @ D @ A, D @ D)):
        assert rel(product(x), A.H(middle(A(x)))) < 1e-6


@pytest.mark.parametrize("complex", [False, True])
def test_weights_go_through_a_rearrangement_and_its_reverse(complex):
    A = mr.Sense(cplx(3, *N), mask=(torch.rand(N[0], 1) < 0.5).float())
    to = mr.Permute((3, 1, *N), (1, 2, 0, 3)) @ mr.Reshape((3, 1, *N), (3, *N))
    w = cplx(1, N[0], 1, N[1]) if complex else torch.rand(1, N[0], 1, N[1])
    E, x = Diagonal(w, to.oshape) @ to @ A, cplx(*N)
    assert kinds(E.N) == [_Adjoint, _Adjoint, Diagonal, FFT, Coils]
    assert rel(E.N(x), E.H(E(x))) < 1e-6
    # Weights that differ along a part of an axis there stay behind it.
    flat = mr.Reshape((3, N[0] * N[1]), (3, *N))
    along = Diagonal(torch.rand(3, 1), flat.oshape)
    E = along @ flat
    assert rel(E.N(A(x)), E.H(E(A(x)))) < 1e-6
    apart = mr.Reshape((3 * N[0], N[1]), (3, *N))
    E = Diagonal(torch.rand(3 * N[0], 1), apart.oshape) @ apart
    assert rel(E.N(A(x)), E.H(E(A(x)))) < 1e-6


@pytest.mark.parametrize("basis", [False, True])
def test_weights_of_sampled_places_are_a_function_on_the_grid(basis):
    where = torch.randint(0, 6, (5, 7, 2) if basis else (7, 2))
    shape = (3, 2, *N) if basis else (3, *N)
    S = mr.Sampled(where, shape, ndim=2, basis=cplx(2, 5) if basis else None)
    y = cplx(*S.oshape)
    x = cplx(*shape)
    signed = Diagonal(torch.randn(*S.oshape[1:]), S.oshape)
    phase = Diagonal(cplx(*S.oshape[1:]), S.oshape)
    by_coil = Diagonal(cplx(3, *(1,) * (y.dim() - 1)), S.oshape)
    for middle, one in (
        (signed, True),
        (phase.H @ phase, True),
        (by_coil.H @ by_coil, 0),
    ):
        product = S.H @ middle @ S
        assert (len(product._factors()) == 1) == bool(one)
        assert rel(product(x), S.H(middle(S(x)))) < 1e-6


def test_one_real_weight_and_a_basis_become_one_matrix():
    B = Mix(cplx(5, 2), (3, 2, *N), axis=1)
    W, x = Diagonal(torch.randn(5, N[0], 1), B.oshape), cplx(3, 2, *N)
    F = FFT(x.shape, (2, 3))
    A = B @ F
    # Only of a normal operator: there the frames never appear.
    E = Diagonal(cplx(5, N[0], 1), B.oshape) @ A
    assert [type(f) for f in E.N._factors() if f._name()[:3] != "FFT"] == [Mix]
    assert rel(E.N(x), E.H(E(x))) < 1e-6
    assert rel((A.H @ W @ A)(x), A.H(W(A(x)))) < 1e-6


def test_only_terms_that_are_alike_lie_side_by_side():
    from mrlang._beside import factors_beside

    n = (4, 6)
    a, b = (mr.Diagonal(rnd(*n, seed=s)) for s in (1, 2))
    F, G = mr.FFT(n, (0, 1)), mr.FFT(n, (0,))
    f, d, g = factors_beside([[F.H, a, F], [F.H, b, F]], 2)
    x = rnd(2, *n, seed=3)
    want = torch.stack([F.H(d(F(v))) for d, v in zip((a, b), x, strict=True)])
    assert torch.allclose((f @ d @ g)(x), want, atol=1e-5)
    assert d.weights.shape == (2, *n)
    assert factors_beside([[F.H, a, F], [G.H, b, G]], 2) is None
    assert factors_beside([[F.H, a, F], [b, F]], 2) is None


def test_equal_products_are_one_term_of_a_sum():
    F = mr.FFT((6, 5), (0, 1))
    D = mr.Diagonal(torch.randn(6, 5, dtype=torch.complex64))
    x = torch.randn(6, 5, dtype=torch.complex64)
    both = F @ D + 2 * (mr.FFT((6, 5), (0, 1)) @ D)  # put together twice
    assert len(both._factors()) == 3
    assert torch.allclose(both(x), 3 * F(D(x)), atol=1e-5)
    assert isinstance(both - 3 * (F @ D), Zero)


def test_a_sum_of_a_number_and_operators_has_one_identity():
    D = mr.Diagonal(torch.randn(6, 5))
    I = mr.Identity((6, 5))  # noqa: E741
    A = 0.5 * I + (D + 1j * I) - D
    x = torch.randn(6, 5, dtype=torch.complex64)
    assert torch.allclose(A(x), (0.5 + 1j) * x)
    assert len(A._factors()) == 1


def test_the_number_of_a_stack_goes_to_its_blocks():
    D, E = (mr.Diagonal(torch.randn(6, 5)) for _ in range(2))
    S = mr.stack([D, 2 * E])
    assert len((2 * S).terms) == 2
    assert isinstance(0 * S, Zero) and (0 * S).oshape == S.oshape
    x = torch.randn(6, 5, dtype=torch.complex64)
    assert torch.allclose((3 * S - S)(x), 2 * S(x), atol=1e-5)
    assert (3 * S - S).iaxis is None and len((3 * S - S).terms) == 2


def test_zero_in_a_product_is_zero():
    Z = Zero((4,), (6, 5))
    made = Z @ mr.FFT((6, 5), (0, 1))
    assert isinstance(made, Zero) and made.oshape == (4,)
