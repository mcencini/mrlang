"""Rigid motion: the shears, encodings with a pose per shot, their derivatives."""

import math

import mrlang as mr
import pytest
import torch
from mrlang import _choices, _composed, _rigid, _stream, _wisdom
from mrlang._coils import KernelMaps
from mrlang._rigid import _split, _turning, shear_passes
from test_algebra import cplx, rel

DEVICES = [
    pytest.param(
        kind,
        marks=pytest.mark.skipif(
            kind == "cuda" and not torch.cuda.is_available(), reason="no card"
        ),
    )
    for kind in ("cpu", "cuda")
]
pytestmark = pytest.mark.parametrize("device", DEVICES)

SHAPE, VOXEL = (12, 21, 36), (3.0, 1.0, 2.0)
COILS, SHOTS = 5, 3


def turning(*w):
    return _turning(torch.tensor(w, dtype=torch.float64))


def poses(count=SHOTS):
    w = torch.tensor([[0, 0, 0], [0.05, 0.02, -0.1], [0, 0.08, 0]]).double()
    d = torch.tensor([[0, 0, 0], [1.2, -0.7, 2.0], [-0.4, 0.3, 0.9]]).double()
    return _turning(w)[:count], d[:count]


def masks(kind="random", shape=SHAPE):
    nz, ny, _ = shape
    if kind == "random":
        owner = torch.randint(
            0, 5, (nz, ny), generator=torch.Generator().manual_seed(3)
        )
    else:  # a lattice whose partition moves on by one a line, lines in turn
        z, y = torch.meshgrid(torch.arange(nz), torch.arange(ny), indexing="ij")
        owner = torch.where((z + y // 3) % 2 + y % 3 == 0, y // 3 % SHOTS, 9)
    return torch.stack([owner == s for s in range(SHOTS)])


def maps(device, shape=SHAPE):
    return cplx(COILS, *shape, seed=1).to(device)


def smooth(shape=SHAPE):
    z, y, x = torch.meshgrid(
        *(torch.linspace(-1, 1, n + 1)[:n] for n in shape), indexing="ij"
    )
    inside = torch.exp(-4 * ((x + 0.1) ** 2 + (y - 0.1) ** 2 + z**2))
    return torch.polar(inside * (1.5 + torch.cos(5 * x + 3 * y)), 1 + x - 0.5 * z)


def smooth_maps(device, shape=SHAPE):
    z, y, x = torch.meshgrid(*(torch.linspace(-1, 1, n) for n in shape), indexing="ij")
    each = []
    for c in range(COILS):
        a = 2 * math.pi * c / COILS
        far = (x - math.cos(a)) ** 2 + (y - math.sin(a)) ** 2 + (z - (-1) ** c) ** 2
        each.append(torch.polar(torch.exp(-far), a + 0.3 * x))
    return torch.stack(each).to(device)


def inner(a, b):
    return float((a.conj() * b).sum().real)


# --- one pose ----------------------------------------------------------------------


def test_the_shears_of_a_rotation_multiply_to_it(device):
    from mrlang._rigid import _matrices, _product

    g = torch.Generator().manual_seed(0)  # a turn of nearly 180 degrees has none
    w = 0.6 * torch.randn(20, 3, dtype=torch.float64, generator=g)
    R = _turning(w)
    assert (_product(_matrices(_split(R))) - R).abs().max() < 1e-12
    with pytest.raises(ValueError, match="half turn"):
        _split(torch.diag(torch.tensor([-1.0, -1.0, 1.0]).double()))
    with pytest.raises(ValueError, match="not a rotation"):
        _split(torch.diag(torch.tensor([1.0, 1.0, -1.0]).double()))


def test_a_transform_shifts_turns_and_comes_back(device):
    x = cplx(2, *SHAPE, seed=2).to(device)
    T = mr.RigidTransform(x.shape, VOXEL, shift=(4.0, -3.0, 6.0))
    assert rel(T(x), torch.roll(x, (2, -3, 2), (1, 2, 3))) < 1e-6
    T = mr.RigidTransform(x.shape, VOXEL, turning(0.1, -0.2, 0.3), (0.4, 1.7, -2.0))
    assert rel(T.H(T(x)), x) < 1e-6 and rel(T(T.H(x)), x) < 1e-6
    size = [float(v.to(torch.complex128).norm()) for v in (T(x), x)]
    assert abs(size[0] / size[1] - 1) < 1e-6
    assert isinstance(T.N, mr.Identity) and isinstance(T @ T.H, mr.Identity)
    # A quarter turn about z takes x to y.
    y = torch.zeros(3, 16, 16, dtype=torch.complex64, device=device)
    y[1, 8, 11] = 1
    T = mr.RigidTransform(y.shape, (1, 1, 1), turning(0, 0, math.pi / 2))
    assert int(T(y).abs().argmax()) == (1 * 16 + 11) * 16 + 8


def test_a_transform_in_the_algebra(device):
    x = cplx(*SHAPE, seed=2).to(device)
    T = mr.RigidTransform(SHAPE, VOXEL, turning(0.1, 0, 0.1))
    D = mr.Diagonal(cplx(*SHAPE, seed=3).to(device))
    A = 2 * D @ T + T.H
    assert rel(A(x), 2 * D(T(x)) + T.H(x)) < 1e-6
    y = cplx(*SHAPE, seed=4).to(device)
    assert abs(inner(y, A(x)) - inner(A.H(y), x)) < 1e-4 * abs(inner(x, x))


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("w", [(0.1, -0.05, 0.2), (0.0, 0.0, 0.0), (0.0, 0.1, 0.0)])
def test_derivatives_by_a_pose(w, adjoint, device):
    x = smooth().to(device)
    d = torch.tensor([0.5, -0.4, 1.0], dtype=torch.float64)
    g = cplx(*SHAPE, seed=5).to(device)
    dw = torch.tensor([0.3, 0.7, -0.4], dtype=torch.float64)
    de = torch.tensor([1.0, 0.5, -2.0], dtype=torch.float64)
    dx = (1j * smooth().flip(0)).to(device)
    w = torch.tensor(w, dtype=torch.float64)

    def posed(x, w, d):
        T = mr.RigidTransform(SHAPE, VOXEL, _turning(w), d)
        return (T.H if adjoint else T)(x)

    leaves = [t.clone().requires_grad_() for t in (x, w, d)]
    back = torch.autograd.grad(posed(*leaves), leaves, g)
    from mrlang._rigid import _jvp

    along = _jvp(posed, (x, w, d), (dx, dw, de))
    told = inner(back[0], dx) + float(back[1] @ dw + back[2] @ de)
    assert abs(told - inner(g, along)) < 1e-5 * float(g.norm() * along.norm())
    h = 3e-3
    ahead, behind = (posed(x + s * dx, w + s * dw, d + s * de) for s in (h, -h))
    assert rel(along, (ahead - behind) / (2 * h)) < 2e-3


@pytest.mark.parametrize("way", ["forward", "adjoint", "normal"])
@pytest.mark.parametrize("what", ["pose", "masks", "basis", "traj"])
def test_second_derivatives_by_the_poses(what, way, device):
    """Against the same steps in torch, which records all of them.  A gradient whose
    graph lacks a part shows nowhere else: torch.autograd.grad goes past it."""
    from mrlang._rigid import _moved

    S, (turns, d), given = smooth_maps(device), poses(), {"masks": masks()}
    rows, lead = None, ()
    if what == "traj":
        g = torch.Generator().manual_seed(3)
        k = 0.9 * (torch.rand(SHOTS, 90, 3, generator=g) - 0.5)
        given = {"traj": k * torch.tensor(SHAPE[::-1])}
        each = [mr.Sense(S, traj=k.to(device)) for k in given["traj"]]
    else:
        lines = masks()[..., None].float().to(device)
        each = [mr.Sense(S, mask=m) for m in lines]
    if what == "basis":
        given["basis"] = cplx(2, SHOTS, seed=9)
        rows, lead = given["basis"].T.to(device), (2,)
    E = mr.ShotSense(S, voxel_size=VOXEL, **given)

    def seen(x, w, d):
        turn = turns @ _turning(w)
        A = E.posed(turn, d)
        if what == "pose":
            A = mr.RigidTransform(SHAPE, VOXEL, turn[0], d[0])
        return {"forward": A, "adjoint": A.H, "normal": A.H @ A}[way](x)

    def written(x, w, d):
        passes = shear_passes(turns @ _turning(w), d, SHAPE, VOXEL)
        if what == "pose":
            return x if way == "normal" else _moved(x, passes[0], way == "adjoint")
        parts = []
        for s, L in enumerate(each):
            y = x[:, s] if what == "traj" else x
            if way != "adjoint":
                image = x if rows is None else torch.tensordot(rows[s], x, 1)
                y = L(_moved(image, passes[s], False))
            if way != "forward":
                y = _moved(L.H(y), passes[s], True)
                y = y if rows is None else rows[s].conj().view(-1, 1, 1, 1) * y
            parts.append(y)
        if what == "traj" and way == "forward":
            return torch.stack(parts, 1)
        return sum(parts)

    x = cplx(*lead, *SHAPE, seed=2).to(device)
    if way == "adjoint" and what != "pose":
        x = E.posed()(x)
    along = x.flip(-1), torch.randn(d.shape).double(), torch.randn(d.shape).double()
    got = []
    for call in (seen, written):
        leaves = [t.clone().requires_grad_() for t in (x, torch.zeros_like(d), d)]
        y = call(*leaves)
        # Linear in y: what is asked back does not depend on the leaves then.
        g = cplx(*y.shape, seed=5).to(device)
        first = torch.autograd.grad(y, leaves, g, create_graph=True, allow_unused=True)
        value = sum(
            (f.conj() * a).real.sum().double()
            for f, a in zip(first, along, strict=True)
            if f is not None
        )
        if not value.requires_grad:  # T^H T
            assert (what, way) == ("pose", "normal")
            return
        second = torch.autograd.grad(value, leaves)
        got.append([f.detach() for f in (*first, *second)])
    for one, other in zip(*got, strict=True):
        assert rel(one, other) < (3e-3 if what == "traj" else 2e-5)


# --- a pose per shot -----------------------------------------------------------------


def by_hand(x, S, M, turns, shifts):
    """Every shot posed, seen by the coils and transformed whole."""
    out = torch.zeros(S.shape, dtype=x.dtype, device=x.device)
    F = mr.FFT(S.shape, axes=(1, 2, 3))
    for s in range(len(M)):
        T = mr.RigidTransform(SHAPE, VOXEL, turns[s], shifts[s])
        seen = x if x.dim() == 3 else x[s]
        out += M[s].to(x.device)[..., None] * F(S * T(seen))
    return out


@pytest.mark.parametrize("kind", ["random", "lattice"])
def test_shots_are_the_posed_images_their_coils_see(kind, device):
    S, M, x = maps(device), masks(kind), cplx(*SHAPE, seed=2).to(device)
    A = mr.ShotSense(S, M, VOXEL).posed(*poses())
    y = A(x)
    assert rel(y, by_hand(x, S, M, *poses())) < 1e-6
    v = cplx(*A.oshape, seed=3).to(device)
    assert abs(inner(v, y) - inner(A.H(v), x)) < 1e-5 * float(v.norm() * y.norm())
    assert rel(A.N(x), A.H(y)) < 1e-6
    assert "one volume at a time" in A.N.plan(device)
    # In a solver, and at rest the encoding without poses.
    b = A.H(y)
    out = mr.cg(A.N, b, lam=1e-3, iters=5)
    own = mr.cg(mr.TorchOp(lambda v: A.H(A(v)), SHAPE, SHAPE), b, lam=1e-3, iters=5)
    assert rel(out, own) < 1e-4
    rest = mr.ShotSense(S, M, VOXEL).posed()
    still = mr.Sense(S, mask=M.any(0)[..., None].float().to(device))
    assert rel(rest(x), still(x)) < 1e-6 and rel(rest.N(x), still.N(x)) < 1e-6


@pytest.mark.parametrize("coil_frame", ["scanner", "object"])
def test_against_bartorch(coil_frame, device):
    bt = pytest.importorskip("bartorch")
    S, M, x = maps("cpu"), masks(), cplx(*SHAPE, seed=2)
    more = {"coil_frame": coil_frame}
    if coil_frame == "scanner":
        more["moving_phase"] = S[0]
    theirs = getattr(bt.linop, "ShotSense", None)
    if theirs is None:  # to 0.0.55 or later: coils that stay
        if coil_frame == "object":
            pytest.skip("this bartorch has no ShotSense for coils that move")
        from bartorch.tools._motion import ShotSense as theirs

        more.pop("coil_frame")
    B = theirs(S, M, VOXEL, **more).posed(*poses(), phase=S[1])
    if "moving_phase" in more:
        more["moving_phase"] = S[0].to(device)
    A = mr.ShotSense(S.to(device), M, VOXEL, **more).posed(*poses(), phase=S[1])
    y = cplx(COILS, *SHAPE, seed=4)
    loose = 1e-6 if coil_frame == "scanner" else 5e-3
    assert rel(A(x.to(device)).cpu(), B(x)) < loose
    assert rel(A.H(y.to(device)).cpu(), B.H(y)) < loose
    assert rel(A.N(x.to(device)).cpu(), B.normal(x)) < loose


def test_positions_weights_and_a_basis(device):
    S, M = maps(device), masks()
    longest = max(int(m.sum()) for m in M)
    where = torch.full((SHOTS, longest, 2), -1)
    for s, m in enumerate(M):
        where[s, : int(m.sum())] = m.nonzero()
    w = cplx(SHOTS, longest, seed=7)
    basis = cplx(2, SHOTS, seed=8)
    E = mr.ShotSense(S, None, VOXEL, positions=where, weights=w, basis=basis)
    A = E.posed(*poses())
    x = cplx(2, *SHAPE, seed=2).to(device)
    y = A(x)
    assert y.shape == (COILS, SHOTS, longest, SHAPE[-1])
    seen = torch.einsum("ks,k...->s...", basis.to(device), x)
    whole = by_hand(seen, S, M, *poses())
    expected = torch.zeros_like(y)
    for s, m in enumerate(M):
        n = int(m.sum())
        of = m.nonzero().to(device)
        each = w[s, :n, None].to(device)
        expected[:, s, :n] = whole[:, of[:, 0], of[:, 1]] * each
    assert rel(y, expected) < 1e-6
    assert rel(A.N(x), A.H(y)) < 1e-6
    v = cplx(*A.oshape, seed=3).to(device)
    assert abs(inner(v, y) - inner(A.H(v), x)) < 1e-5 * float(v.norm() * y.norm())


def test_simultaneous_slices(device):
    """Slices 0 and 6, 1 and 7, ... read together, half a field of view apart in
    the phases of every other line."""
    S, (nz, ny, _) = maps(device), SHAPE
    phases = torch.zeros(nz, nz, dtype=torch.complex64)
    for g in range(nz // 2):
        for step in (0, 1):
            phases[g, 2 * g + step] = 1
            phases[g + nz // 2, 2 * g + step] = (-1) ** step
    where = torch.tensor(
        [[(2 * g + y % 2, y) for g in range(nz // 2) for y in range(s, ny, SHOTS)]
         for s in range(SHOTS)]
    )  # fmt: skip
    A = mr.ShotSense(S, None, VOXEL, positions=where, slice_phase=phases)
    A = A.posed(*poses())
    x = cplx(*SHAPE, seed=2).to(device)
    y = A(x)
    turns, shifts = poses()
    F = mr.FFT(S.shape, axes=(2, 3))
    for s in range(SHOTS):
        T = mr.RigidTransform(SHAPE, VOXEL, turns[s], shifts[s])
        planes = F(S * T(x))
        some = torch.einsum("zp,czyx->cpyx", phases.to(device), planes)
        p, line = where[s].unbind(-1)
        assert rel(y[:, s], some[:, p, line]) < 1e-6
    assert rel(A.N(x), A.H(y)) < 1e-6


@pytest.mark.parametrize("way", ["forward", "adjoint", "normal"])
@pytest.mark.parametrize("coil_frame", ["scanner", "object"])
def test_derivatives_by_the_poses_of_shots(coil_frame, way, device):
    E = mr.ShotSense(smooth_maps(device), masks(), VOXEL, coil_frame=coil_frame)
    turns, d = poses()
    x = smooth().to(device)

    def turned(A):
        return {"forward": A, "adjoint": A.H, "normal": A.N}[way]

    if way == "adjoint":
        x = E.posed()(x)
    dw = 0.1 * torch.randn(SHOTS, 3, dtype=torch.float64)
    de = torch.randn(SHOTS, 3, dtype=torch.float64)
    dx = 0.1 * cplx(*x.shape, seed=6).to(device)

    def seen(x, w, d):
        return turned(E.posed(turns @ _turning(w), d))(x)

    at = x, torch.zeros(SHOTS, 3, dtype=torch.float64), d
    leaves = [t.clone().requires_grad_() for t in at]
    out = seen(*leaves)
    g = cplx(*out.shape, seed=5).to(device)
    back = torch.autograd.grad(out, leaves, g)
    h = 3e-3
    ahead, behind = (seen(x + s * dx, s * dw, d + s * de) for s in (h, -h))
    numeric = (ahead - behind) / (2 * h)
    told = inner(back[0], dx) + float((back[1] * dw + back[2] * de).sum())
    loose = 1e-3 if coil_frame == "scanner" else 1e-2
    assert abs(told - inner(g, numeric)) < loose * float(g.norm() * numeric.norm())
    if coil_frame == "object":
        return
    # Many sets of shears make one rotation, and the derivative keeps to the
    # nearest: held against the change of the shears it says, to rounding.
    from mrlang._rigid import _jvp

    def passes(w, d):
        return shear_passes(turns @ _turning(w), d, SHAPE, VOXEL)

    rates = _jvp(passes, at[1:], (dw, de))
    shears = passes(*at[1:])

    def sheared(s):
        A = E._from_lines() @ E._still._posed(shears + s * rates, None)
        return turned(A)(x + s * dx)

    numeric = (sheared(h) - sheared(-h)) / (2 * h)
    assert rel(_jvp(seen, at, (dx, dw, de)), numeric) < 1e-3


def test_image_and_poses_fitted_together(device):
    S = smooth_maps(device)
    E = mr.ShotSense(S, masks(), VOXEL)
    turns, shifts = poses()
    truth = smooth().to(device)
    y = E.posed(turns, shifts)(truth)
    F = E.joint()
    x0 = F.join(mr.cg(E.posed().N, E.posed().H(y), lam=1e-4, iters=10))
    J = F.linearize(x0)
    a, b = cplx(*F.ishape, seed=1).to(device), cplx(*F.oshape, seed=2).to(device)
    a[F.size :] = a[F.size :].real.to(a.dtype)
    seen = J(a)
    loose = 1e-5 * float(seen.norm() * b.norm())
    assert abs(inner(b, seen) - inner(J.H(b), a)) < loose
    assert rel(J.N(a), J.H(seen)) < 1e-5
    held = E.joint(hold=True)
    assert rel(held.linearize(x0).N(a), J.N(a)) < 1e-5
    x = mr.gauss_newton(F, y, x0, iters=12, cg_iters=30)
    assert F._columns.before == 30 and held._columns.image is None
    assert rel(mr.gauss_newton(held, y, x0, iters=12, cg_iters=30), x) < 1e-3
    # By an image, the units follow the scale of the data.
    scaled = [E.joint(like=c * x0[: F.size]).unit for c in (1, 1000)]
    for one, other in zip(*scaled, strict=True):
        assert one == pytest.approx(1000 * other, rel=1e-3)
    image, found, moves = F.split(x)
    assert (found - turns).abs().max() < 2e-3
    assert (moves - shifts).abs().max() < 2e-2
    before = rel(F.split(x0)[0], truth)
    assert rel(image, truth) < 0.1 * before


@pytest.mark.parametrize("w", [(0, 0, 0.1), (0.1, 0, 0), (0, 0, 0)])
def test_a_turn_about_one_axis_has_fewer_passes(w, device):
    """Passes that move nothing are left out, and two along one axis are one."""
    grid, move = (6, 8, 12), torch.tensor([[0.5, 0.0, 0.0]], dtype=torch.float64)
    numbers = shear_passes(turning(*w)[None], move, grid, VOXEL)[0]
    x, out = cplx(*grid, seed=1).to(device), cplx(*grid, seed=2).to(device)
    if not _rigid._by_passes(numbers, grid, _rigid.FORWARD, [out], load=[x]):
        pytest.skip("a library without these passes (tools/build_lines.py)")
    want = x.clone()
    _rigid._stepped(numbers, _rigid.FORWARD, [want])
    assert rel(out, want) < 2e-6


@pytest.mark.parametrize("dressed", ["", "basis", "phase", "both"])
@pytest.mark.parametrize("what", range(4))
def test_the_compilers_passes(what, dressed, device):
    """The kernels that the compiler writes, against the same step by step."""
    shape = SHAPE if device == "cpu" else (12, 24, 36)
    turns, shifts = poses()
    numbers = shear_passes(turns[1], shifts[1], shape, VOXEL).to(device)
    basis = cplx(3, seed=4).to(device) if dressed in ("basis", "both") else None
    phase = cplx(*shape, seed=5).to(device) if dressed in ("phase", "both") else None
    two = what in (_rigid.TANGENT, _rigid.GRADIENT)
    many = shape if basis is None else (3, *shape)
    ends = [cplx(*many, seed=6 + j).to(device) for j in range(1 + two)]
    more = [{}] if not dressed else []
    if what in (_rigid.FORWARD, _rigid.TANGENT):
        more.append({"load": ends})
        more += [{"load": [ends[0], None]}] if two else []
    else:
        more.append({"add": [None, ends[1]] if two else ends})
    for given in more:
        if given:
            given |= {"basis": basis, "phase": phase}
        answers = []
        for run in (_rigid._stepped, _rigid._turned, _rigid._by_passes):
            work = [cplx(*shape, seed=1 + j).to(device) for j in range(1 + two)]
            kept = {
                k: [_copied(v) for v in at] if k in ("load", "add") else at
                for k, at in given.items()
            }
            by = torch.full((5, 3), 1e-3, dtype=torch.float64, device=device)
            at = (numbers, what) if run is _rigid._stepped else (numbers, shape, what)
            done = run(*at, work, **kept, **({"by": by} if two else {}))
            if done is False:
                pytest.skip("a library without these kernels (tools/build_lines.py)")
            seen = [v for v in kept.get("add", ()) if v is not None] or work
            answers.append([*seen, *([by] if what == _rigid.GRADIENT else [])])
        for other in answers[1:]:
            for written, stepped in zip(other, answers[0], strict=True):
                assert rel(written, stepped) < 2e-6


def _copied(v):
    return None if v is None else v.clone()


@pytest.mark.parametrize("more", ["masks", "basis", "weights", "phase", "kernels"])
@pytest.mark.parametrize("kind", ["lattice", "random"])
def test_the_compilers_normal_of_a_shot(kind, more, device, monkeypatch):
    """What runs for a shot at rest is the kernel the compiler makes."""
    from mrlang import _cost

    monkeypatch.setattr(_cost, "columned", lambda *a: True)  # small as it is
    monkeypatch.setattr(_cost, "made_inside", lambda *a: True)
    g = torch.Generator().manual_seed(5)
    # A card's kernels transform no line of odd length.
    shape = SHAPE if device == "cpu" else (12, 24, 36)
    lines, given = masks(kind, shape), {}
    if more == "weights":
        at = [m.nonzero() for m in lines]
        n = min(len(p) for p in at)
        given["positions"] = torch.stack([p[:n] for p in at])
        given["weights"] = torch.rand(SHOTS, n, generator=g)
    else:
        given["masks"] = lines
    if more == "basis":
        given["basis"] = torch.linalg.qr(cplx(SHOTS, 2, seed=8))[0].T
    elif more == "phase":
        given["moving_phase"] = torch.polar(torch.ones(shape), torch.rand(shape))
    coils = maps(device, shape)
    if more == "kernels":
        coils = cplx(COILS, 4, 5, 6, seed=1).to(device)
        given.update(kernels=True, image_shape=shape)
    given = {k: v.to(device) if torch.is_tensor(v) else v for k, v in given.items()}
    E = mr.ShotSense(coils, voxel_size=VOXEL, **given)
    A = E.posed(*poses())
    x = cplx(*A.ishape, seed=6).to(device)
    got = A.N(x)
    if not any(t["normal"] for t in E._still.shots):
        pytest.skip("a library without these forms (tools/build_lines.py)")
    assert rel(got, A.H(A(x))) < 1e-5
    monkeypatch.setattr(_rigid._ShotLines, "_by_compiler", lambda *_: None)
    assert rel(got, A.N(x)) < 1e-5


@pytest.mark.parametrize("more", ["", "kernels", "slices"])
def test_lines_without_a_kernel_for_them(more, device, monkeypatch):
    """By the general passes, and step by step, a coil at a time, the answers are the
    same."""
    coils, given = maps(device), {"masks": masks("random")}
    if more == "kernels":
        coils = cplx(COILS, 4, 5, 6, seed=1).to(device)
        given |= {"kernels": True, "image_shape": SHAPE}
    elif more == "slices":
        where = torch.tensor([[(g, s + 3 * g) for g in range(4)] for s in range(SHOTS)])
        given = {"positions": where, "slice_phase": cplx(SHAPE[0], 4, seed=3)}
        given["weights"] = cplx(SHOTS, 4, seed=4)
    A = mr.ShotSense(coils, voxel_size=VOXEL, **given).posed(*poses())
    x, y = (cplx(*s, seed=6).to(device) for s in (A.ishape, A.oshape))
    monkeypatch.setattr(_rigid._ShotLines, "_by_compiler", lambda *_: None)
    chosen = A(x), A.H(y), A.N(x)
    # A trial may have selected passes that succeed before _passed. Exercise
    # the fallback explicitly, even when the shot remembers such a choice.
    monkeypatch.setattr(_rigid._ShotLines, "_taken", lambda *_: None)
    by_kernels = A(x), A.H(y), A.N(x)
    for a, b in zip(by_kernels, chosen, strict=True):
        assert rel(a, b) < 1e-6
    monkeypatch.setattr(_rigid, "_written", lambda *_: False)
    taken, passed = [], _rigid._ShotLines._passed
    monkeypatch.setattr(
        _rigid._ShotLines,
        "_passed",
        lambda *given: taken.append(passed(*given)) or taken[-1],
    )
    for a, b in zip(by_kernels, (A(x), A.H(y), A.N(x)), strict=True):
        assert rel(a, b) < 1e-6
    assert taken and all(t == (more != "kernels") for t in taken)
    monkeypatch.setattr(_rigid._ShotLines, "_passed", lambda *_: False)
    for a, b in zip(by_kernels, (A(x), A.H(y), A.N(x)), strict=True):
        assert rel(a, b) < 1e-6


@pytest.mark.parametrize("more", ["", "slices"])
def test_shots_alike_go_one_way(more, device, monkeypatch):
    """What a trial finds for the first shot holds for those like it, and the images are
    those of the kernels."""
    coils, given = maps(device), {"masks": masks("random")}
    if more:
        where = torch.tensor([[(g, s + 3 * g) for g in range(4)] for s in range(SHOTS)])
        given = {"positions": where, "slice_phase": cplx(SHAPE[0], 4, seed=3)}
    monkeypatch.setattr(_rigid._ShotLines, "_by_compiler", lambda *_: None)

    def images():
        E = mr.ShotSense(coils, voxel_size=VOXEL, **given)
        A = E.posed(*poses())
        x, y = (cplx(*s, seed=6).to(device) for s in (A.ishape, A.oshape))
        return E._still.shots, (A(x), A.H(y), A.N(x))

    _, by_kernels = images()
    asked, chosen = [], _composed.chosen

    def found(op, device, dtype):
        if "_spends" not in op.__dict__:  # no shot
            return chosen(op, device, dtype)
        asked.append(op)
        name, way = list(_composed.ways(op._given, device, lacking=False).items())[-1]
        op._kept["choice", device] = {"selected": "given: " + name}
        op._kept["choice", device]["most"] = 1 << 40
        return way

    monkeypatch.setattr(_composed, "chosen", found)
    shots, by_passes = images()
    for a, b in zip(by_kernels, by_passes, strict=True):
        assert rel(a, b) < 1e-6
    kinds = {t["row"].numel().bit_length() for t in shots}
    assert len(asked) == 3 * len(kinds)
    assert all(t["taken"][k] for t in shots for k in t["taken"])
    assert all(len(t["taken"]) == 3 for t in shots)


@pytest.mark.parametrize("kernels", [False, True], ids=["maps", "kernels"])
@pytest.mark.parametrize("more", [False, True], ids=["volume", "slab"])
def test_a_trial_of_a_shot_has_all_it_reads_on_the_device(
    more, kernels, device, monkeypatch
):
    """A shot keeps its lines on the host for its own kernel.  A trial runs that kernel
    as any other product, whose weights have to lie where the image does."""
    given = {"masks": masks("random")}
    if more:
        where = torch.tensor([[(g, s + 3 * g) for g in range(4)] for s in range(SHOTS)])
        given = {"positions": where, "slice_phase": cplx(SHAPE[0], 4, seed=3)}
    coils = cplx(COILS, 6, 6, 6, seed=1) if kernels else maps("cpu")
    if kernels:
        given.update(kernels=True, image_shape=SHAPE)
    still = mr.ShotSense(coils, voxel_size=VOXEL, **given)._still
    # A device without values stands in for a card.
    maps_there = coils.to("meta")
    still.maps = KernelMaps(maps_there, SHAPE) if kernels else maps_there

    made = []

    def product(C, scale, *given):
        held = [v for v in vars(C).values() if isinstance(v, torch.Tensor)]
        held += [*getattr(C, "by", ()), *given, scale]
        made.append({w.device.type for w in held if w is not None})
        return mr.FFT(SHAPE, (0, 1))

    monkeypatch.setattr(_rigid, "_line_product", product)
    monkeypatch.setattr(_rigid, "_line_passes", product)
    for way in range(3):
        op = still._on_trial(0, way)
        assert op._given is not None and not op._spends  # several coils
    assert len(made) == 6 and all(kinds == {"meta"} for kinds in made)
    kept = still.shots[0]["uncentred"]
    assert all(w is None or w.device.type == "cpu" for w in kept)


@pytest.mark.parametrize("order", [(0, 1), (1, 0)], ids=["fewer first", "more first"])
@pytest.mark.parametrize("room", [2, 3, 1000])
def test_a_later_shot_is_held_to_its_own_memory(order, room, device, monkeypatch):
    """The way of the first shot is a hint: the second takes it only where a choice of
    its own might, and is asked itself where it may not."""
    where = torch.zeros(2, *SHAPE[:2], dtype=torch.bool)
    for s, count in enumerate((4, 7)):  # as many up to a factor of two
        where[s, range(count), [3 * z % 7 + 7 * s for z in range(count)]] = True
    coils, end = maps(device), 8 * math.prod(SHAPE)
    monkeypatch.setattr(_rigid._ShotLines, "_by_compiler", lambda *_: None)
    monkeypatch.setattr(_stream, "available", lambda device: 1 << 40)
    monkeypatch.setattr(_choices, "remembered", lambda *_: None)
    monkeypatch.setattr(_choices, "tries", lambda: True)
    monkeypatch.setattr(
        _choices,
        "pick",
        lambda what, case, costs, *a, **k: next(n for n in costs if n != "kernels"),
    )
    asked, trial = [], _rigid._ShotLines._on_trial
    monkeypatch.setattr(
        _rigid._ShotLines, "_on_trial", lambda *of: asked.append(of) or trial(*of)
    )
    still = mr.ShotSense(coils, where, VOXEL)._still
    first, second = order
    assert still._taken(first, _rigid.NORMAL) is not None and len(asked) == 1
    monkeypatch.setattr(_stream, "available", lambda device: room * end)
    way = still._taken(second, _rigid.NORMAL)
    if way is not None:
        assert 8 * way.work <= room * end // 4
    assert (way is not None) == (len(asked) == 1) == (room == 1000)


def test_a_shot_is_timed_as_its_scan_runs_it(device, monkeypatch):
    """From and to the arrays of the call: the lines of a shot are rows of every coil's,
    where passes write in another way than into an array of their own.  On an A40 a
    trial into such an array took passes 6 % slower than by hand in the whole call."""
    monkeypatch.setattr(_rigid._ShotLines, "_by_compiler", lambda *_: None)
    A = mr.ShotSense(maps(device), masks("random"), VOXEL).posed(*poses())
    x = smooth().to(device)
    want = A(x), A.H(A(x)), A.N(x)
    monkeypatch.setattr(_choices, "remembered", lambda *_: None)
    monkeypatch.setattr(_choices, "tries", lambda: True)
    went, trials = [], []
    through, others = _rigid._ShotLines._went, _choices.pick

    def spy(self, A, passes, x, out):
        went.append((passes, x.data_ptr(), out.data_ptr(), out.stride()))
        return through(self, A, passes, x, out)

    def pick(what, case, costs, runs, *rest, behind=False, **how):
        if case[-1:] != ("as called",):  # which of a card's kernels, not a shot's way
            return others(what, case, costs, runs, *rest, behind=behind, **how)
        assert behind
        went.clear()
        for run in runs().values():
            assert run()
            assert run()  # over again: the call makes it anew behind the trial
        trials.append(list(went))
        return next(reversed(costs))

    monkeypatch.setattr(_rigid._ShotLines, "_went", spy)
    monkeypatch.setattr(_choices, "pick", pick)
    A = mr.ShotSense(maps(device), masks("random"), VOXEL).posed(*poses())
    y = A(x)
    called = went[-1]
    assert (y - want[0]).norm() < 1e-5 * want[0].norm()
    assert trials and {of[3] for of in trials[0]} == {called[3]}  # not packed
    assert called[3][0] > want[0].shape[-1]  # rows of all shots between two coils
    for got, whole in ((A.H(y), want[1]), (A.N(x), want[2])):
        assert (got - whole).norm() < 1e-5 * whole.norm()
    assert len(trials) >= 3


def test_a_trial_leaves_out_what_cannot_run_a_shot(device, monkeypatch, tmp_path):
    """A card's kernel takes no odd number of lines: the first call of a scan with 21 of
    them stopped with an error, as the trial ran the kernel all the same.  And passes
    that would have to copy the lines do not run, so the kernel is not timed for them.
    """
    monkeypatch.setenv("MRLANG_WISDOM", str(tmp_path / "w.json"))
    monkeypatch.setattr(_wisdom, "_ON", None)
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    monkeypatch.setattr(_rigid._ShotLines, "_by_compiler", lambda *_: None)
    x, pick, trials = smooth().to(device), _choices.pick, []

    def spy(what, case, costs, runs, *rest, **how):
        def those():
            if (ways := runs()) is not None and case[-1:] == ("as called",):
                trials.append(set(ways))
            return ways

        return pick(what, case, costs, those, *rest, **how)

    def images():
        A = mr.ShotSense(maps(device), masks("random"), VOXEL).posed(*poses())
        y = A(x)
        return y, A.H(y), A.N(x)

    monkeypatch.setattr(_choices, "pick", spy)
    want = images()
    assert trials
    for ways in trials:  # on a processor passes write into one array alone
        assert ("kernels" in ways) == (device == "cpu")
    assert device == "cuda" or {"kernels"} in trials
    trials.clear()
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    (tmp_path / "w.json").unlink()
    monkeypatch.setattr(_rigid, "_written", lambda *_: False)
    monkeypatch.setattr(_composed, "_own_of", lambda *_: pytest.fail("does not run"))
    for _ in range(2):  # and by what the first remembered
        for got, whole in zip(images(), want, strict=True):
            assert (got - whole).norm() < 1e-5 * whole.norm()
    assert trials and not any("kernels" in ways for ways in trials)


def test_only_the_kernel_of_one_coil_writes_a_shot_where_it_was_read(device):
    """With several coils the sum lies beside the image for kernels and passes alike, so
    no way is charged for it."""
    for coils in (1, COILS):
        still = mr.ShotSense(maps(device)[:coils], masks("random"), VOXEL)._still
        alone = [still._on_trial(0, way)._spends for way in range(3)]
        assert alone == [False, False, coils == 1]


def test_priors_go_with_poses(device):
    S = smooth_maps(device)
    A = mr.ShotSense(S, masks("lattice"), VOXEL).posed(*poses())
    x = smooth().to(device)
    b = A.H(A(x))
    prior = mr.priors.TotalVariation((0, 1, 2), 1e-4)
    out = mr.admm(A.N, b, [prior], iters=5)
    N = mr.TorchOp(lambda v: A.H(A(v)), SHAPE, SHAPE)
    assert rel(out, mr.admm(N, b, [prior], iters=5)) < 1e-4


@pytest.mark.parametrize(
    "solve",
    [
        lambda N, b: mr.Unrolled(mr.ISTBlock(mr.priors.L1(1e-3), step=0.5), 3)(N, b),
        lambda N, b: mr.cg(N, b, lam=0.1, iters=40),
        lambda N, b: mr.fista(N, b, mr.priors.L1(1e-3), step=0.5, iters=10),
    ],
    ids=["unrolled", "cg", "fista"],
)
def test_solves_learn_the_poses(solve, device):
    """Image and gradients of a solve, by the normal operator that holds no
    lines, against lines there and back in PyTorch's graph."""
    E = mr.ShotSense(smooth_maps(device), masks(), VOXEL)
    turns, shifts = poses()
    b = E.posed(turns, shifts).H(E.posed(turns, shifts)(smooth().to(device)))
    got = []
    for lines in (False, True):
        at = [t.clone().requires_grad_() for t in (turns, shifts)]
        A = E.posed(*at)
        N = (lambda v, A=A: A.H(A(v))) if lines else A.N
        x = solve(N, b)
        got.append((x.detach(), *torch.autograd.grad(x.abs().square().sum(), at)))
    assert float(got[0][1].norm()) > 0 < float(got[0][2].norm())
    for one, other in zip(*got, strict=True):
        assert rel(one, other) < 1e-4


def by_sums(E, x, turns, shifts):
    """The normal operator of shots with any positions, summed over all voxels.
    There and back by a NUFFT is no judge: on an A40 its gradient by the poses is up to
    7e-3 off."""
    S = torch.stack([E._map(c) for c in range(COILS)])
    n = [torch.arange(m, device=x.device).double() - m // 2 for m in SHAPE]
    basis = torch.ones(1, SHOTS) if E._basis is None else E._basis
    still, extent = E.coil_frame == "object", E._extent().to(x.device)
    k, owner = E._positions()
    y = torch.zeros_like(x)
    for s in range(SHOTS):
        at = k[owner == s].reshape(-1, 3)
        T = mr.RigidTransform(SHAPE, VOXEL, turns[s], shifts[s])
        if still:  # the coils go along: the samples turn, their phase cancels
            at, turned = at @ turns[s].to(at), x.reshape(-1, *SHAPE)
        else:
            turned = torch.stack([T(v) for v in x.reshape(-1, *SHAPE)])
        at = at * extent
        b = basis[:, s].to(turned)
        e = [
            torch.exp(-2j * torch.pi * at[:, 2 - a, None] * n[a] / SHAPE[a])
            for a in range(3)
        ]
        image = (S * torch.einsum("r,rzyx->zyx", b, turned)).to(torch.complex128)
        there = torch.einsum("czyx,sx->czys", image, e[2])
        there = torch.einsum("czys,sy->czs", there, e[1])
        there = torch.einsum("czs,sz->cs", there, e[0])
        back = torch.einsum("cs,sz->czs", there, e[0].conj())
        back = torch.einsum("czs,sy->czys", back, e[1].conj())
        back = torch.einsum("czys,sx->czyx", back, e[2].conj())
        back = (S.conj() * back).sum(0).to(turned) / math.prod(SHAPE)
        parts = [v.conj() * back for v in b]
        y = y + torch.stack(parts if still else [T.H(v) for v in parts]).reshape(
            x.shape
        )
    return y


@pytest.mark.parametrize("coil_frame", ["scanner", "object"])
@pytest.mark.parametrize("more", ["lines", "traj", "basis", "kernels"])
def test_the_normal_operator_has_the_derivative_of_its_parts(more, coil_frame, device):
    """Of shots with any positions, a basis over them and maps kept as kernels."""
    g = torch.Generator().manual_seed(4)
    traj = torch.rand(SHOTS, 40, 3, generator=g) - 0.5
    given = {"traj": traj * torch.tensor(SHAPE[::-1])}
    if more == "basis":
        given["basis"] = torch.linalg.qr(cplx(SHOTS, 2, seed=8))[0].T
    elif more == "kernels":
        given["kernels"] = 4
    elif more == "lines":
        given = {"masks": masks()}
    E = mr.ShotSense(
        smooth_maps(device), voxel_size=VOXEL, coil_frame=coil_frame, **given
    )
    x, g = cplx(*E.ishape, seed=6).to(device), cplx(*E.ishape, seed=7).to(device)
    got = []
    for whole in (True, False):
        turns, shifts = (t.clone().requires_grad_() for t in poses())
        at, A = x.clone().requires_grad_(), E.posed(turns, shifts)
        if whole:
            y = A.N(at)
        elif more != "lines" or coil_frame == "object":
            y = by_sums(E, at, turns, shifts)
        else:
            y = A.H(A(at))
        given = torch.autograd.grad(y, (at, turns, shifts), g, materialize_grads=True)
        got.append((y.detach(), *given))
    for one, other in zip(got[0][:3], got[1][:3], strict=True):
        assert rel(one, other) < 3e-3  # the accuracy of a NUFFT
    if coil_frame == "scanner":
        assert rel(got[0][3], got[1][3]) < 3e-3
    else:  # a shift is a phase of the samples then, which the normal has not
        assert float(got[0][3].norm()) < 1e-3 * float(got[0][2].norm())


@pytest.mark.parametrize("more", ["lines", "traj", "basis", "kernels"])
def test_the_joint_fit_with_coils_that_move(more, device):
    """Its derivative, written out, against what PyTorch records."""
    from mrlang._rigid import _jvp

    g = torch.Generator().manual_seed(4)
    traj = (torch.rand(SHOTS, 40, 3, generator=g) - 0.5) * torch.tensor(SHAPE[::-1])
    given = {"traj": traj, "weights": torch.rand(SHOTS, 40, generator=g)}
    if more == "basis":
        given["basis"] = torch.linalg.qr(cplx(SHOTS, 2, seed=8))[0].T
    elif more == "kernels":
        given["kernels"] = 4
    elif more == "lines":
        given = {"masks": masks()}
    maps = smooth_maps(device)
    E = mr.ShotSense(maps, voxel_size=VOXEL, coil_frame="object", **given)
    F = E.joint(*poses(), hold=False)
    image, dimage = (cplx(*E.ishape, seed=n).to(device) for n in (6, 7))
    at, change = (
        0.05 * torch.randn(SHOTS - 1, 6, generator=g, dtype=torch.float64)
        for _ in range(2)
    )
    J = F.linearize(F.join(image, at))
    step = F.join(dimage, change)

    def seen(image, steps):
        return E.posed(*F._poses(steps))(image)

    assert rel(J(step), _jvp(seen, (image, at), (dimage, change))) < 1e-5
    y = cplx(*J.oshape, seed=9).to(device)
    leaves = [t.clone().requires_grad_() for t in (image, at)]
    back = torch.autograd.grad(seen(*leaves), leaves, y)
    made, turned = J.H(y).split([F.size, at.numel()])
    assert rel(made.reshape(back[0].shape), back[0]) < 1e-5
    assert rel(turned.real.cpu().double(), back[1].reshape(-1)) < 1e-5
    both = J.H(J(step))
    assert rel(J.N(step), both) < 1e-5
    held = E.joint(*poses(), hold=True)
    assert rel(held.linearize(F.join(image, at)).N(step), both) < 3e-3


@pytest.mark.parametrize("halves", [("cpu", "cuda"), ()])
def test_coils_that_move_learn_without_the_samples_of_all_coils(
    device, halves, monkeypatch
):
    """The gradient by the poses through the normal operator keeps the image alone,
    also in an unrolled network, and is that of sums over all voxels."""
    g = torch.Generator().manual_seed(4)
    monkeypatch.setattr(mr._rigid._TurnedNormal, "HALVES", halves)
    many = 2000  # samples of a shot
    traj = (torch.rand(SHOTS, many, 3, generator=g) - 0.5) * torch.tensor(SHAPE[::-1])
    maps = smooth_maps(device)
    E = mr.ShotSense(maps, traj=traj, voxel_size=VOXEL, coil_frame="object")
    x = cplx(*SHAPE, seed=6).to(device)
    leaves = [t.clone().requires_grad_() for t in poses()]
    A, sizes = E.posed(*leaves), []
    want = (x.conj() * by_sums(E, x, *leaves)).real.sum()
    want = torch.autograd.grad(want, leaves[:1])

    def keep(t):
        sizes.append(t.numel())
        return t

    with torch.autograd.graph.saved_tensors_hooks(keep, lambda t: t):
        value = (x.conj() * A.N(x)).real.sum()
    assert max(sizes) < maps.shape[0] * SHOTS * many
    got = torch.autograd.grad(value, leaves)
    assert rel(got[0], want[0]) < 2e-3
    # A shift turns the phase of the samples, which their size does not see.
    assert got[1].abs().max() < 1e-5 * got[0].abs().max()


@pytest.mark.parametrize("toeplitz", [True, False, None])
def test_a_function_for_every_shot_or_none(toeplitz, device):
    """What is chosen changes time and memory, not the answer."""
    g = torch.Generator().manual_seed(4)
    traj = (torch.rand(SHOTS, 40, 3, generator=g) - 0.5) * torch.tensor(SHAPE[::-1])
    E = mr.ShotSense(
        smooth_maps(device), traj=traj, voxel_size=VOXEL, toeplitz=toeplitz
    )
    A, x = E.posed(*poses()), cplx(*SHAPE, seed=6).to(device)
    assert rel(A.N(x), A.H(A(x))) < 3e-3


@pytest.mark.parametrize("nx", [32, 36])
def test_shots_of_many_rows(nx, device):
    """More than a card makes in a pass over the maps, with tiles of x that are full
    and with one that is not."""
    g = torch.Generator().manual_seed(4)
    owner = torch.randint(0, 4, (4, 90), generator=g)
    M = torch.stack([owner == s for s in range(SHOTS)])
    maps, x = cplx(COILS, 4, 90, nx, seed=1), cplx(4, 90, nx, seed=2)

    def answers(to):
        A = mr.ShotSense(maps.to(to), M, VOXEL).posed(*poses())
        y = A(x.to(to))
        return y.cpu(), A.H(y).cpu(), A.N(x.to(to)).cpu()

    here, there = answers(device), answers("cpu")
    assert rel(here[2], here[1]) < 1e-6
    for a, b in zip(here, there, strict=True):
        assert rel(a, b) < 1e-6


def test_shots_of_frames_read_their_own(device):
    """A frame is a coefficient whose shots alone see it: as many encodings."""
    turns, shifts = poses()
    turns, shifts = turns[[0, 1, 2, 1]], shifts[[0, 1, 2, 0]]
    M = torch.cat([masks()[:2], masks()[:2]])
    lines = [m.nonzero() for m in M]
    most = max(map(len, lines))
    at = torch.full((4, most, 2), -1)
    for row, given in zip(at, lines, strict=True):
        row[: len(given)] = given
    frames = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=torch.complex64)
    maps, x = smooth_maps(device), cplx(2, *SHAPE, seed=6).to(device)
    A = mr.ShotSense(maps, None, VOXEL, positions=at, basis=frames).posed(turns, shifts)
    y, z = A(x), A.N(x)
    for f in range(2):
        s = slice(2 * f, 2 * f + 2)
        one = mr.ShotSense(maps, None, VOXEL, positions=at[s]).posed(
            turns[s], shifts[s]
        )
        assert rel(y[:, s], one(x[f])) < 1e-6
        assert rel(z[f], one.N(x[f])) < 1e-6


def test_what_does_not_fit_is_refused(device):
    S, M = maps(device), masks()
    with pytest.raises(ValueError, match="more than one shot"):
        mr.ShotSense(S, torch.stack([M[0], M[0]]), VOXEL)
    with pytest.raises(ValueError, match="masks are"):
        mr.ShotSense(S, M[:, :-1], VOXEL)
    with pytest.raises(ValueError, match="scanner or object"):
        mr.ShotSense(S, M, VOXEL, coil_frame="head")
    with pytest.raises(ValueError, match="outside"):
        mr.ShotSense(S, None, VOXEL, positions=torch.full((1, 1, 2), 99))


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("coil_frame", ["scanner", "object"])
def test_maps_kept_as_kernels(coil_frame, scaled, device):
    """Against the maps they stand for; odd and even sizes, and one wider than
    the grid."""
    M, more = masks(), {"coil_frame": coil_frame}
    kernels = cplx(COILS, 13, 8, 7, seed=1).to(device)
    scale = torch.rand(SHAPE, device=device) if scaled else None
    of = mr.CoilKernels(kernels, SHAPE, 2.0 if scaled else 1.0, scale)
    x = cplx(*SHAPE, seed=2).to(device)

    def answers(E):
        d = poses()[1].requires_grad_()
        A = E.posed(poses()[0], d)
        y = A(x)
        g = cplx(*y.shape, seed=3).to(device)
        return y, A.H(g), A.N(x), torch.autograd.grad(y, d, g)[0]

    full = answers(mr.ShotSense(of.weights, M, VOXEL, **more))
    small = [mr.ShotSense(of, M, VOXEL, **more)]
    if not scaled:
        more = {"kernels": True, "image_shape": SHAPE, **more}
        small.append(mr.ShotSense(kernels, M, VOXEL, **more))
    for E in small:
        for a, b in zip(answers(E), full, strict=True):
            assert rel(a, b) < 2e-6


# --- shots that are not Cartesian --------------------------------------------------


@pytest.mark.parametrize("extra", ["", "weights", "basis", "phase"])
@pytest.mark.parametrize("coil_frame", ["scanner", "object"])
def test_a_trajectory_per_shot(device, coil_frame, extra):
    """On the grid's own lines it is the Cartesian encoding, within the NUFFT's
    tolerance; every shot has as many."""
    S, x = smooth_maps(device), smooth().to(device)
    nz, ny, nx = SHAPE
    lines = [m.nonzero() for m in masks()]
    n = min(len(p) for p in lines)
    rows = torch.stack([p[:n] for p in lines])
    k = torch.stack(
        [
            (torch.arange(nx) - nx // 2).expand(SHOTS, n, nx),
            (rows[..., 1:] - ny // 2).expand(-1, -1, nx),
            (rows[..., :1] - nz // 2).expand(-1, -1, nx),
        ],
        -1,
    )
    # Lines take neither with coils that move: a trajectory does.
    more, by_lines, w = {}, {}, None
    if extra == "weights":
        w = torch.rand(SHOTS, n) + 0.5
        more["weights"], by_lines["weights"] = w[..., None].to(device), w
    if extra == "phase":
        if coil_frame == "object":
            pytest.skip("such a phase moves with the coils")
        more["moving_phase"] = by_lines["moving_phase"] = torch.polar(
            torch.ones(SHAPE), smooth().abs()
        ).to(device)
    turns, shifts = poses()
    A = mr.ShotSense(
        S, positions=rows, voxel_size=VOXEL, coil_frame=coil_frame, **by_lines
    )
    A = A.posed(turns, shifts)
    if extra == "basis":
        basis = cplx(2, SHOTS, seed=5).to(device)
        E = mr.ShotSense(
            S, traj=k.float(), voxel_size=VOXEL, coil_frame=coil_frame, basis=basis
        )
        B = E.posed(turns, shifts)
        x = torch.stack([x, 1j * x.flip(-1)])
        frames = torch.einsum("ks,kzyx->szyx", basis, x)
        seen = torch.stack([A(f)[:, s] for s, f in enumerate(frames)], 1)
    else:
        E = mr.ShotSense(
            S, traj=k.float(), voxel_size=VOXEL, coil_frame=coil_frame, **more
        )
        B = E.posed(turns, shifts)
        seen = A(x)
        assert rel(B.N(x), A.N(x)) < 2e-3
    assert B.oshape == seen.shape and rel(B(x), seen) < 2e-3
    y = cplx(*B.oshape, seed=7).to(device)
    assert abs(inner(y, B(x)) - inner(B.H(y), x)) < 2e-3 * float(y.norm() * seen.norm())


@pytest.mark.parametrize("coil_frame", ["scanner", "object"])
def test_poses_of_non_cartesian_shots(device, coil_frame):
    """Three turned radial shots: image and poses fitted together."""
    S, truth = smooth_maps(device), smooth().to(device)
    g = torch.Generator().manual_seed(4)
    to = torch.randn(SHOTS, 260, 3, generator=g)
    to = to / to.norm(dim=-1, keepdim=True)
    reach = torch.linspace(-0.5, 0.5, 49)[:-1, None]
    traj = to[:, :, None] * reach * torch.tensor(SHAPE[::-1])
    E = mr.ShotSense(S, traj=traj, voxel_size=VOXEL, coil_frame=coil_frame)
    turns, shifts = poses()
    y = E.posed(turns, shifts)(truth)
    F = E.joint()
    x0 = F.join(mr.cg(E.posed().N, E.posed().H(y), lam=1e-3, iters=10))
    x = mr.gauss_newton(F, y, x0, iters=8, cg_iters=20)
    _, found, moves = F.split(x)
    assert (found - turns).abs().max() < 1e-2
    assert (moves - shifts).abs().max() < 5e-2


@pytest.mark.parametrize("kind", ["rigid", "masks", "positions"])
def test_pose_tables_ignore_default_device(device, kind):
    shape = (4, 5, 6)
    x = cplx(*shape, seed=5).to(device)
    coil = maps(device, shape)
    turns, shifts = poses()
    where = masks(shape=shape)
    positions = [[[s, 0], [s, 1]] for s in range(SHOTS)]

    def run():
        if kind == "rigid":
            op = mr.RigidTransform(shape, VOXEL, turns[1], shifts[1].tolist())
        else:
            args = dict(masks=where) if kind == "masks" else dict(positions=positions)
            op = mr.ShotSense(coil, voxel_size=VOXEL, **args).posed(turns, shifts)
        return op(x), op.N(x)

    expected = run()
    with torch.device("meta"):
        actual = run()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("default", [torch.float16, torch.float64])
def test_pose_column_storage_matches_complex_image(device, default):
    cols = _rigid._Columns(True)
    rows = cplx(3, 7, seed=12).to(device)

    def column(i, into):
        into.copy_(rows[i])
        return torch.eye(3, dtype=torch.float64, device="cpu")[i]

    before = torch.get_default_dtype()
    try:
        torch.set_default_dtype(default)
        cols.make(3, 7, device, column)
    finally:
        torch.set_default_dtype(before)
    assert cols.poses.dtype == cols.image.dtype == torch.float32
    torch.testing.assert_close(cols.image, torch.view_as_real(rows).flatten(1))
