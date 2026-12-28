"""Random small encodings against the same sum written out in double precision.

Sizes are odd, equal to each other or one, and what an encoding may have (frames,
bases, sets of maps, kernels, segments, a phase, a wave, little memory, a kernel or a
schedule asked for by name) comes in any combination.  The test draws a fixed few; a
long run, and one case again::

    python test_random_encodings.py 0 20000
    python test_random_encodings.py 1234

and the gradients by all its arrays, likewise::

    python test_random_encodings.py gradients 0 2000
"""

import collections
import contextlib
import ctypes
import math
import os
import pathlib
import random
import sys
import traceback

import mrlang as mr
import pytest
import torch
from mrlang import _encodings, _layout, priors

#: Off the grid the default tolerance leaves up to so much on grids of a few points.
DEFAULT, FINE, EXACT = 4e-2, 2e-3, 1e-4
ITERS = 30


# --- written out ----------------------------------------------------------------------


def fft(x, axes, inverse=False):
    f = torch.fft.ifftn if inverse else torch.fft.fftn
    x = f(torch.fft.ifftshift(x, axes), dim=axes, norm="ortho")
    return torch.fft.fftshift(x, axes)


def padded(x, shape):
    pad = []
    for n, m in zip(reversed(shape), reversed(x.shape), strict=False):
        pad += [n // 2 - m // 2, n - m - (n // 2 - m // 2)]
    return torch.nn.functional.pad(x, pad)


def exponentials(traj, spatial):
    of = {"dtype": torch.float64, "device": traj.device}
    r = [torch.arange(n, **of) - n // 2 for n in spatial]
    r = torch.stack(torch.meshgrid(*r, indexing="ij"), -1).reshape(-1, len(spatial))
    k = traj.double().flip(-1) / torch.tensor(spatial, **of)
    return torch.exp(-2j * math.pi * (k @ r.T)) / math.sqrt(math.prod(spatial))


class Written:
    """The encoding of a case, term by term.  ``a``: its arrays in double precision,
    ``at``: what it is."""

    def __init__(self, at, a):
        self.at, self.a, self.spatial = at, a, at["spatial"]
        self.d = len(self.spatial)
        self.maps = a["maps"]
        if at["kernels"]:
            axes = tuple(range(-self.d, 0))
            self.maps = fft(padded(self.maps, self.spatial), axes, True)
        if at["kind"] == "traj":
            k, some = a["traj"], len(at["samples"])
            k = k.flatten(-1 - some, -2) if some > 1 else k
            self.E = exponentials(k, self.spatial)  # (frames, samples, voxels)

    def frames(self, x):
        """Coefficients to frames, axis by axis; ``x`` is (axes, *spatial)."""
        for i, B in enumerate(self.a["basis"]):
            if B is not None:
                x = torch.tensordot(B.T + 0j, x.movedim(i, 0), 1).movedim(0, i)
        return x

    def seen(self, k):
        """Of the spectra of every frame, what was sampled."""
        at, a = self.at, self.a
        if at["kind"] == "positions":
            where, lead = a["positions"], k.shape[: -self.d]
            p = where.shape[-1]
            k = k.reshape(-1, *k.shape[-self.d :])
            each = where.expand(*lead, *where.shape[-2:]).reshape(-1, *where.shape[-2:])
            k = torch.stack([v[tuple(w.T)] for v, w in zip(k, each, strict=True)])
            k = k.reshape(*lead, *k.shape[1:])
            if "weights" in a:
                k = k * a["weights"].reshape(*a["weights"].shape, *(1,) * (self.d - p))
            return k
        return a["mask"] * k

    def one(self, x, maps):  # (axes, *spatial) to (coils, axes, *samples)
        x = self.frames(x)
        lead = (len(maps), *(1,) * (x.dim() - self.d))
        x = maps.reshape(*lead, *self.spatial) * x
        axes = tuple(range(-self.d, 0))
        if self.at["kind"] == "traj":
            y = torch.einsum("...sr,...r->...s", self.E, x.flatten(-self.d))
            y = y.reshape(*y.shape[:-1], *self.at["samples"])
            return y * self.a["weights"] if "weights" in self.a else y
        if self.at["kind"] == "wave":
            x = padded(x, (*self.spatial[:-1], self.at["readout"]))
            return self.a["mask"] * fft(self.a["psf"] * fft(x, -1), axes[:-1])
        return self.seen(fft(x, axes))

    def __call__(self, x):
        a = self.a
        if "phase" in a:
            x = a["phase"] * x.real
        if "b" in a:
            pairs = zip(a["b"], a["c"], strict=True)
            return sum(b * self.sum_of_sets(c * x) for b, c in pairs)
        return self.sum_of_sets(x)

    def sum_of_sets(self, x):
        if not self.at["sets"]:
            return self.one(x, self.maps)
        phases = self.a.get("slice_phase", [1.0] * len(self.maps))
        three = zip(x.movedim(self.at["behind"], 0), self.maps, phases, strict=True)
        return sum(p * self.one(v, m) for v, m, p in three)

    def adjoint(self, y, shape):
        x = torch.zeros(shape, dtype=y.dtype, device=y.device, requires_grad=True)
        out = self(x)
        return torch.autograd.grad(out, x, y.reshape(out.shape))[0]


def descents(N, b, lam):
    """The solution of ``(N + lam) x = b``.  Solutions are compared, not steps: with
    little memory mrlang solves for some places at a time, each in steps of its own."""
    x, r = torch.zeros_like(b), b
    p, rr = r, torch.vdot(r.ravel(), r.ravel()).real
    size = rr
    for _ in range(100):
        if rr <= 1e-18 * size:
            break
        q = N(p) + lam * p
        step = rr / torch.vdot(p.ravel(), q.ravel()).real
        x, r = x + step * p, r - step * q
        new = torch.vdot(r.ravel(), r.ravel()).real
        p, rr = r + new / rr * p, new
    return x


# --- a case ---------------------------------------------------------------------------


def moving(shifts, n):
    """Phases ``(sets, *n)`` that move set ``s`` by ``shifts[axis][s]`` of an axis."""
    turns = 0
    for d, (by, v) in enumerate(zip(shifts, n, strict=True)):
        k = (torch.arange(v, dtype=torch.float64) - v // 2) * by[:, None]
        turns = turns + k.reshape(len(by), *(1,) * d, v, *(1,) * (len(n) - 1 - d))
    return torch.polar(torch.ones_like(turns), -2 * torch.pi * turns)


def draw(seed, frames=()):
    """What a case is (``at``) and its arrays.  ``frames``: one of these numbers of
    entries along the first extra axis, whose basis has up to 24 coefficients."""
    r, g = random.Random(seed), torch.Generator().manual_seed(seed)
    cplx = lambda *s: torch.randn(*s, dtype=torch.complex128, generator=g)  # noqa: E731
    unit = lambda *s: torch.polar(  # noqa: E731
        torch.ones(s, dtype=torch.float64),
        6 * torch.rand(*s, dtype=torch.float64, generator=g),
    )
    a, at = {}, {}
    at["kind"] = kind = r.choice(["mask", "mask", "traj", "traj", "positions", "wave"])
    d = r.choice([2, 2, 3])
    sizes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16]
    n = [r.choice(sizes if r.random() < 0.3 else sizes[3:]) for _ in range(d)]
    if r.random() < 0.3:
        n = [n[0]] * d
    if d == 3:
        n = [min(v, 10) for v in n]
    at["spatial"] = n = tuple(n)
    few = lambda: r.choice([1, 1, 2, 3, 4, 5, n[0], n[-1]])  # noqa: E731
    coils = few()

    axes = r.choice([0, 0, 1, 1, 1, 2]) if kind != "wave" else r.choice([0, 1])
    items = [min(few(), 6) for _ in range(axes)]
    if frames and axes:
        items[0] = random.Random(seed).choice(frames)
    basis = []
    for t in items:
        if r.random() < 0.65 or kind == "wave":
            rank = r.randint(1, min(t, 24))
            B = cplx(t, t) if r.random() < 0.5 else cplx(t, t).real
            basis.append(torch.linalg.qr(B)[0].T[:rank].contiguous().resolve_conj())
        else:
            basis.append(None)
    a["basis"] = basis
    at["single"] = len(basis) == 1 and basis[0] is not None
    at["single"] = at["single"] and (kind == "wave" or r.random() < 0.7)

    lone = not basis or at["single"]
    lone = lone and kind in ("mask", "traj")
    sets = few() if lone and r.random() < 0.3 else 0
    more = random.Random(-seed - 1)  # added later: the other cases stay what they were
    if not lone and kind != "wave" and more.random() < 0.25:
        sets = more.choice([1, 2, 3])
    at["sets"] = sets
    at["kernels"] = not sets and r.random() < 0.25
    size = tuple(r.randint(1, v) for v in n) if at["kernels"] else n
    a["maps"] = cplx(*((sets,) if sets else ()), coils, *size)
    lead = tuple(
        len(B) if B is not None else t for B, t in zip(basis, items, strict=False)
    )  # noqa: B905
    kept = [i for i, B in enumerate(basis) if B is None]
    at["behind"] = behind = max(kept, default=-1) + 1  # the sets, in the image
    at["image"] = (*lead[:behind], *((sets,) if sets else ()), *lead[behind:], *n)
    same = r.random() < 0.3
    at["same"] = same

    def patterns(make):
        each = [make() for _ in range(math.prod(items))]
        each = [each[0]] * len(each) if same else each
        return torch.stack(each).reshape(*items, *each[0].shape) if items else make()

    if kind in ("mask", "wave"):
        long = n
        if kind == "wave":
            at["readout"] = n[-1] + r.choice([0, 1, 2, 5, n[-1]])
            long = (*n[:-1], at["readout"])
            a["psf"] = unit(*long)
        shape = [v if r.random() < 0.6 else 1 for v in long]
        if kind == "wave":
            shape[-1] = 1
        keep = r.choice([0.3, 0.7, 1.0, 1.0])
        every = [r.choice([1, 2, 3, 4]) for _ in shape] if keep == 1 else [1] * d

        def pattern():
            p = (torch.rand(shape, generator=g) < keep).double()
            for i, (v, step) in enumerate(zip(shape, every, strict=True)):
                along = [v if j == i else 1 for j in range(d)]
                on = torch.arange(v) % step == r.randrange(step)  # each its own shift
                p = p * (on if v > 1 else torch.ones(1)).reshape(along)
            return p

        a["mask"] = patterns(pattern)
        samples = long
    elif kind == "positions":
        p = r.randint(1, d)
        many = math.prod(n[:p])
        shots = r.randint(1, many)

        lattice = r.random() < 0.4
        step = r.randint(1, 4)
        shots = len(range(0, many // step)) or 1 if lattice else shots

        def places():
            if lattice:  # every so many places, from one of its own
                flat = (torch.arange(shots) * step + r.randrange(step)) % many
                return torch.stack(torch.unravel_index(flat, n[:p]), -1)
            flat = torch.randperm(many, generator=g)[:shots]
            return torch.stack(torch.unravel_index(flat, n[:p]), -1)

        a["positions"] = patterns(places)
        at["flat"] = p == d and seed % 2 == 1  # one number a sample
        if r.random() < 0.5:
            a["weights"] = patterns(
                lambda: 0.5 + torch.rand(shots, generator=g).double()
            )
        samples = (shots, *n[p:])
    else:
        read = r.choice([1, 2, 5, 8, 9, 16, 20])
        samples = r.choice([(read,), (read, read), (few(), read), (n[0], read)])
        width = torch.tensor([v / 2 - 0.01 for v in reversed(n)])

        def tracks():
            k = (2 * torch.rand(*samples, d, generator=g) - 1) * width
            return k.round() if r.random() < 0.1 else k

        a["traj"] = patterns(tracks)
        if r.random() < 0.5:
            a["weights"] = patterns(
                lambda: 0.5 + torch.rand(samples, generator=g).double()
            )
        at["fine"] = r.random() < 0.5
        at["toeplitz"] = r.choice([True, True, False, "sets", "lines", "grid"])
    at["samples"] = tuple(samples)
    if sets and not axes and r.random() < 0.6:
        a["slice_phase"] = unit(sets, *samples)
    elif sets and axes and more.random() < 0.6:
        each = [more.choice([1, t]) for t in items]
        a["slice_phase"] = unit(sets, *each, *samples)
    if "slice_phase" in a and kind == "mask" and more.random() < 0.4:
        shifts = [torch.arange(sets) * more.randrange(v) / v for v in n]
        a["slice_phase"] = moving(shifts, n).reshape(sets, *(1,) * axes, *n)
    if not sets and r.random() < 0.15 and kind != "wave":
        a["phase"] = unit(*n)
    if "phase" not in a and r.random() < 0.2:
        count = few()
        some = samples[r.randint(0, len(samples) - 1) :]
        a["b"], a["c"] = cplx(count, *some), cplx(count, *n)
        at["form"] = r.choice(["auto", "basis", "chains"])
    at["half"] = not at["kernels"] and r.random() < 0.05
    at["budget"] = r.choice([None, None, 0.5, 1.0, 2.0, 4.0])
    at["lines"] = r.choice(["", "", "0", "1"])
    at["places"] = r.choice(["", "", "0", "1", "2"])
    at["threads"] = r.choice([1, 2, 4])
    # What the cost formulas would choose, chosen here.
    at["short"] = r.choice(["", "", "0", "1"])
    at["scattered"] = r.choice([None, None, True, False])
    at["together"] = r.choice([None, None, True, False])
    return at, a


def _single(v):
    if v is None or not (v.is_complex() or v.is_floating_point()):
        return v
    return v.to(torch.complex64 if v.is_complex() else torch.float32)


def in_single(a):
    """The arrays of a case as mrlang takes them."""
    one = {k: _single(v) for k, v in a.items() if k != "basis"}
    return one | {"basis": tuple(map(_single, a["basis"]))}


def made(at, a):
    """mrlang's operator of a case. Arrays that are in single precision already stay
    the same tensors, so that one of them can be learned."""
    one = in_single(a)
    basis = one["basis"]
    how = {}
    if basis:
        how["basis"] = basis[0] if at["single"] else basis
    if at["half"]:
        how["storage"] = torch.bfloat16
    if at["kernels"]:
        how |= {"kernels": True, "image_shape": at["image"]}
    if at["kind"] == "wave":
        A = mr.Wave(one["maps"], at["readout"], one["psf"], mask=one["mask"], **how)
    else:
        for k in ("mask", "traj", "weights", "slice_phase", "phase"):
            if k in one:
                how[k] = one[k]
        if at["sets"]:
            how["sets"] = True
        if at["kind"] == "positions":
            where = one["positions"]
            if at.get("flat"):  # none of them is left out
                spatial = one["maps"].shape[-where.shape[-1] :]
                if at["kernels"]:
                    spatial = at["image"][-where.shape[-1] :]
                where = sum(
                    where[..., i] * math.prod(spatial[i + 1 :])
                    for i in range(len(spatial))
                )
            how["places" if at.get("flat") else "positions"] = where
        if at["kind"] == "traj":
            how["toeplitz"] = at["toeplitz"]
            if at["fine"]:
                how |= {"tolerance": 1e-5, "upsampling": 2.0}
                how |= {"psf_tolerance": 1e-5, "psf_upsampling": 2.0}
        A = mr.Sense(one["maps"], **how)
    if "b" in one:
        A = mr.Segmented(A, one["b"], one["c"], form=at["form"])
    return A


@contextlib.contextmanager
def chosen(at, entries: int):
    """The memory, the threads and the ways that a case asks for."""
    threads = torch.get_num_threads()
    names = {
        "MRLANG_LINES": "lines",
        "MRLANG_PLACES": "places",
        "MRLANG_SHORT": "short",
    }
    env = {k: at[name] for k, name in names.items()}
    old = {k: os.environ.get(k) for k in env}
    memory = contextlib.nullcontext()
    if at["budget"] is not None:
        memory = mr.memory(budget=int(8 * at["budget"] * entries))
    ways = _layout.SCATTERED, _encodings._ITEMS_TOGETHER
    try:
        _layout.SCATTERED, _encodings._ITEMS_TOGETHER = at["scattered"], at["together"]
        os.environ.update({k: v for k, v in env.items() if v})
        torch.set_num_threads(at["threads"])
        with memory:
            yield
    finally:
        _layout.SCATTERED, _encodings._ITEMS_TOGETHER = ways
        torch.set_num_threads(threads)
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.update({k: v})


def allowed(at):
    close = EXACT
    if at["kind"] == "traj":
        close = FINE if at["fine"] else DEFAULT
    return max(close, 2e-2) if at["half"] else close


def enlarged(normal, v, lam):
    """How much a solve enlarges what the operator is off by."""
    for _ in range(8):
        v = normal(v / v.norm().clamp_min(1e-30))
    return max(1.0, float(v.norm()) / lam)


def differences(seed, draw=draw):
    """How far each of the four is off, and what is allowed."""
    at, a = draw(seed)
    g = torch.Generator().manual_seed(seed + 1)
    x = torch.randn(at["image"], dtype=torch.complex128, generator=g)
    x = x.to(a["maps"].device)
    exact = Written(at, a)
    y = exact(x)
    e = torch.randn(y.shape, dtype=torch.complex128, generator=g).to(y.device)
    normal = lambda v: exact.adjoint(exact(v), v.shape)  # noqa: E731
    back, twice = exact.adjoint(e, x.shape), normal(x)
    lam = float(twice.norm() / x.norm()) + 1e-3
    close = allowed(at)
    with chosen(at, max(x.numel(), y.numel())):
        A = made(at, a)
        single = [t.to(torch.complex64) for t in (x, e, back)]
        got = {
            "forward": A(single[0]),
            "adjoint": A.H(single[1].reshape(A.oshape)),
            "normal": A.N(single[0]),
            "solve": mr.cg(A.N, single[2], lam=lam, iters=ITERS),
        }
    want = {
        "forward": y,
        "adjoint": back,
        "normal": twice,
        "solve": descents(normal, back, lam),
    }
    # The size a result has where nothing cancels, so that zeros are compared too.
    typical = {"forward": y, "adjoint": back, "normal": twice, "solve": want["solve"]}
    off = {}
    for k, v in got.items():
        gap = (v.reshape(want[k].shape).to(torch.complex128) - want[k]).norm()
        off[k] = float(gap / typical[k].norm().clamp_min(1e-6))
    if close != EXACT:
        off["solve"] /= enlarged(normal, back, lam)
    return off, close


def leaves(a):
    """The arrays of a case that may be learned, by name, and the case with them."""
    found = {}

    def leaf(name, v):
        if v is None or not (v.is_complex() or v.is_floating_point()):
            return v
        found[name] = v.clone().requires_grad_()
        return found[name]

    new = {k: leaf(k, v) for k, v in a.items() if k != "basis"}
    new["basis"] = [leaf(f"basis {i}", B) for i, B in enumerate(a["basis"])]
    return found, new


def gradients(seed, draw=draw):
    """How far the gradients of the four are off, by every array of the case and by
    what they are applied to, what is allowed, and what has none and says so."""
    at, a = draw(seed)
    g = torch.Generator().manual_seed(seed + 1)
    of, home = {"dtype": torch.complex128}, a["maps"].device
    cplx = lambda *s: torch.randn(*s, **of, generator=g).to(home)  # noqa: E731
    x = cplx(*at["image"])
    y = Written(at, a)(x)
    e, w = cplx(*y.shape), cplx(*at["image"])
    want_of, there = leaves(a)
    exact = Written(at, there)

    def by_all(out, w, given):
        """Of ``Re <w, out>``, by the arrays and by ``given``."""
        them = [*want_of.values(), given]
        loss = (w.conj() * out).real.sum()
        return torch.autograd.grad(loss, them, allow_unused=True, retain_graph=True)

    def adjoint(y, x):  # recorded: Re <y, A x> by x, for arrays that are learned
        x = x.detach().requires_grad_()
        return torch.autograd.grad((y.conj() * exact(x)).real.sum(), x, create_graph=1)

    zero = torch.zeros_like(x)
    normal = lambda v: exact.adjoint(exact(v), v.shape).detach()  # noqa: E731
    lam = float(normal(x).norm() / x.norm()) + 1e-3
    x.requires_grad_()
    e.requires_grad_()
    want = {"forward": by_all(exact(x), e.detach(), x)}
    want["adjoint"] = by_all(adjoint(e, zero)[0], w, e)
    want["normal"] = by_all((adjoint(exact(x), zero)[0]), w, x)
    solution, back = descents(normal, x.detach(), lam), descents(normal, w, lam)
    # d(N + lam)^-1 b = (N + lam)^-1 (db - dN x)
    held = -adjoint(exact(solution), zero)[0]
    want["solve"] = (*by_all(held, back, x)[:-1], back)

    close, more = allowed(at), 1.0
    if close != EXACT:
        more = enlarged(normal, w, lam)

    got_of, one = leaves(in_single(a))
    single = {k: t.detach().to(torch.complex64) for k, t in (("x", x), ("e", e))}
    w1 = w.to(torch.complex64)
    off, says = {}, {}
    names = [*want_of, "given"]
    with chosen(at, max(x.numel(), y.numel())):
        for what, exactly in want.items():
            for name, right in zip(names, exactly, strict=True):
                # One array learned at a time: each is reported by itself.
                for k, v in got_of.items():
                    v.requires_grad_(k == name)
                given = single["e" if what == "adjoint" else "x"].clone()
                given.requires_grad_(name == "given")
                leaf = given if name == "given" else got_of[name]
                try:
                    A = made(at, one)
                    if what == "forward":
                        out, by = A(given), single["e"]
                    elif what == "adjoint":
                        out, by = A.H(given.reshape(A.oshape)), w1
                    elif what == "normal":
                        out, by = A.N(given), w1
                    else:
                        out, by = mr.cg(A.N, given, lam=lam, iters=ITERS), w1
                    loss = (by.reshape(out.shape).conj() * out).real.sum()
                    got = torch.autograd.grad(loss, leaf, allow_unused=True)[0]
                except (
                    NotImplementedError,
                    ValueError,
                    TypeError,
                    RuntimeError,
                ) as err:
                    says[what, name] = f"{type(err).__name__}: {err}"
                    continue
                right = torch.zeros_like(leaf) if right is None else right
                got = torch.zeros_like(leaf) if got is None else got
                gap = (got.to(right.dtype) - right).norm()
                # Terms that cancel: no closer than a part of their own size.
                size = (by.norm() * out.norm() / leaf.norm().clamp_min(1e-6)).detach()
                size = max(float(right.norm()), 0.1 * float(size), 1e-6)
                off[what, name] = float(gap) / size
                if what == "solve":
                    off[what, name] /= more
    return off, close, says


def drawn_long(seed):
    """Scans with many frames, as fingerprinting and shuffling have them."""
    return draw(seed, frames=(20, 40, 70))


def said(seed, draw=draw):
    at, a = draw(seed)
    shapes = {
        k: (
            [None if B is None else tuple(B.shape) for B in v]
            if k == "basis"
            else tuple(v.shape)
        )
        for k, v in a.items()
    }
    return f"case {seed}: {at} {shapes}"


# Frames of a line, kernels, slabs of coils; segments merged in front of slabs of coils.
@pytest.mark.parametrize("seed", [210491, 1400050])
def test_encodings_that_were_wrong_once(seed):
    off, close = differences(seed)
    assert max(off.values()) < close, (off, said(seed))


def test_broadcast_weights_are_in_the_catalog(monkeypatch, tmp_path):
    """The singleton layouts that two random wave encodings exposed: compile
    those exact entries, without JIT or expanding their weights, then solve."""
    from mrlang import _compile, _linop, _runtime

    root = pathlib.Path(__file__).parents[2]
    if not (root / "build/compiler/mrlang-opt").is_file():
        pytest.skip("needs the compiler (build/compiler/mrlang-opt)")
    if not sys.platform.startswith("linux"):
        pytest.skip("test builds a small Linux catalogue beside the shipped one")
    monkeypatch.syspath_prepend(str(root / "tools"))
    import build_kernels

    forms = build_kernels.both_parities(build_kernels.catalog())
    catalog = {_compile.symbol(text, even): (text, even) for text, even in forms}
    seeds = (410290, 450175)
    needed = {}
    for seed in seeds:
        at, a = draw(seed)
        with chosen(at, math.prod(at["image"])):
            A = made(at, a)
            for op in (A, A.H, A.N):
                for f in op._factors():
                    own = f.op if isinstance(f, _linop._Adjoint) else f
                    if isinstance(own, mr.Diagonal) and own._ones:
                        text, _ = _linop.form(f)
                        name = _compile.symbol(text, f._even())
                        assert name in catalog, (seed, f, text)
                        needed[name] = catalog[name]
    assert needed
    level = _runtime.cpu_level()
    path = tmp_path / "broadcast_cpu.so"
    _compile.build_library(list(needed.values()), "cpu", path, levels=(level,))
    shipped = _runtime._libraries("cpu", False)
    lib = ctypes.CDLL(str(_compile.leveled(path, level)))
    monkeypatch.setitem(_runtime._CATALOGS, ("cpu", False), [lib, *shipped])
    monkeypatch.setenv("MRLANG_JIT", "0")
    for seed in seeds:
        off, close = differences(seed)
        assert max(off.values()) < close, (off, said(seed))


@pytest.mark.parametrize("some", range(8))
def test_random_encodings_are_the_written_out_sum(some):
    for seed in range(40 * some, 40 * (some + 1)):
        try:
            off, close = differences(seed)
        except NotImplementedError:
            continue  # says that it does not exist
        assert max(off.values()) < close, (off, said(seed))


@pytest.mark.parametrize("some", range(4))
def test_encodings_of_many_frames_are_the_written_out_sum(some):
    for seed in range(5 * some, 5 * (some + 1)):
        try:
            off, close = differences(seed, drawn_long)
        except NotImplementedError:
            continue
        assert max(off.values()) < close, (off, said(seed, drawn_long))


@pytest.mark.parametrize("some", range(8))
def test_gradients_of_random_encodings_are_the_written_out_sums(some):
    """By every array an encoding is made of, or an error that says there is none."""
    for seed in range(1000 + 10 * some, 1010 + 10 * some):
        off, close, says = gradients(seed)
        assert max(off.values()) < close, (off, said(seed))
        for (_, name), why in says.items():
            assert why.startswith("NotImplementedError"), (name, why, said(seed))


# --- with priors ----------------------------------------------------------------------


def _priors(seed, image, d):
    """One or two priors for an image over ``d`` axes, the same ones in every call."""
    r = random.Random(-seed - 1)
    space, lead = tuple(range(-d, 0)), tuple(range(-len(image), -d))

    def one():
        weight, joint = r.choice([0.01, 0.1]), r.choice([(), lead])
        some = r.choice([space, space[-2:], space[:1], space[-1:]])
        kind = r.choice(["l1", "l2", "wavelet", "tv", "tv", "tgv", "llr", "positive"])
        if kind == "wavelet" and min(image[a] for a in some) >= 4:
            return priors.Wavelet(some, weight, joint)
        if kind == "tv":
            return priors.TotalVariation(some, weight, joint)
        if kind == "tgv":
            return priors.TotalGeneralizedVariation(space, weight)
        if kind == "llr" and lead:  # its scale counts the blocks of a whole stack
            block = r.choice([2, 3, 4])
            return priors.LocallyLowRank(space, weight, lead, block=block, scaled=False)
        if kind == "positive":
            return priors.NonNegative()
        return priors.L2(weight) if kind == "l2" else priors.L1(weight, joint)

    return [one() for _ in range(r.choice([1, 1, 2]))]


def with_priors(seed):
    """How far a solve with priors is from the same steps with the written-out
    product, which nothing takes apart, and what is allowed; None: not drawn."""
    at, a = draw(seed)
    if at["kind"] == "traj" or at["half"]:
        return None
    exact, image, g = Written(at, a), at["image"], torch.Generator().manual_seed(seed)

    def normal(x):
        with torch.enable_grad():
            y = exact.adjoint(exact(x.detach().to(torch.complex128)), x.shape)
        return y.detach().to(torch.complex64)

    b = normal(torch.randn(image, dtype=torch.complex64, generator=g))
    b = b / float(b.abs().max().clamp_min(1e-3))
    v = b
    for _ in range(12):
        v = normal(v / v.norm().clamp_min(1e-20))
    top = 1.1 * float(v.norm()) + 1e-3
    r = random.Random(seed)
    stack, iters = r.random() < 0.15, r.choice([5, 12])
    # Data that the encoding can give: else nothing holds a singular solve.
    b = torch.stack([b, normal(b.flip(-1)) / top]) if stack else b
    make = lambda: _priors(seed, image, len(at["spatial"]))  # noqa: E731
    splits = len(make()) > 1 or type(make()[0]).__name__.startswith("Total")

    def solve(N, b):
        if splits:
            how = {"rho": 0.5 * top, "cg_iters": 40, "cg_tol": 1e-6}
            return mr.admm(N, b, make(), iters=iters, **how)
        return mr.fista(N, b, make()[0], step=1 / top, iters=iters)

    want = torch.stack([solve(normal, one) for one in b]) if stack else solve(normal, b)
    with chosen(at, b.numel()):
        got = solve(made(at, a).N, b)
    # A linear solve taken apart takes its steps for each part.
    close = 1e-1 if splits else 3e-4
    off = float((got - want).norm() / want.norm().clamp_min(1e-4))
    return {"with priors": off}, close


@pytest.mark.parametrize("some", range(4))
def test_priors_with_random_encodings_are_the_written_out_steps(some):
    for seed in range(30 * some, 30 * (some + 1)):
        found = with_priors(seed)
        assert found is None or found[0]["with priors"] < found[1], (found, said(seed))


def _frames(patterns, shape, coils=3):
    g = torch.Generator().manual_seed(7)
    of = {"dtype": torch.complex64, "generator": g}
    A = mr.Sense(
        torch.randn(coils, *shape, **of), (len(patterns), *shape), mask=patterns
    )
    return A.N, torch.randn(len(patterns), *shape, **of)


def _off(N, b, lam=1.0):
    want = descents(N, b, lam)
    return float((mr.cg(N, b, lam=lam, iters=ITERS) - want).norm() / want.norm())


@pytest.mark.parametrize("scattered", [False, True])
@pytest.mark.parametrize("volumes", [None, 2, 8, 40])
@pytest.mark.parametrize("lines", ["", "0"])
@pytest.mark.parametrize("shape", [(8, 8, 8), (6, 8, 10), (10, 6, 8)])
def test_maps_read_as_they_lie_are_each_slabs_own(
    scattered, volumes, lines, shape, monkeypatch
):
    """Coil maps not copied into a new order of the axes, for a few coils at a time
    and for kernels that read them in order."""
    monkeypatch.setattr(_layout, "ORDERED", True)  # with many threads it does not pay
    monkeypatch.setattr(_layout, "SCATTERED", scattered)
    if lines:
        monkeypatch.setenv("MRLANG_LINES", lines)
    g = torch.Generator().manual_seed(3)
    mask = (torch.rand(*shape[:2], 1, generator=g) < 0.6).float()
    of = {"dtype": torch.complex64, "generator": g}
    N, b = mr.Sense(torch.randn(3, *shape, **of), mask=mask).N, torch.randn(
        *shape, **of
    )
    memory = contextlib.nullcontext()
    if volumes:
        memory = mr.memory(budget=8 * volumes * b.numel())
    want = descents(N, b, 1.0)
    laid = _layout.plan(N, [], b, None, ITERS)[0]
    with memory:
        got = laid.back(mr.cg(laid.normal, laid.there(b), lam=1.0, iters=ITERS))
    assert float((got - want).norm() / want.norm()) < 1e-5


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("which", ["regular", "axes"])
@pytest.mark.parametrize("volumes", [None, 0.5, 2])
def test_a_few_places_of_every_frame_go_by_its_own_pattern(
    volumes, which, threads, monkeypatch
):
    """Frames undersampled regularly, each shifted against the last; and frames whose
    patterns are alike along other axes."""
    monkeypatch.setenv("MRLANG_PLACES", "2")
    n = 9
    if which == "regular":
        lines = (torch.arange(n) % 3 == torch.arange(3)[:, None]).float()
        patterns = lines[:, None, :, None].expand(3, n, n, 1)
    else:
        own = (torch.arange(n) % 4 != 1).float()
        patterns = torch.stack(
            [
                torch.ones(n, n, n),
                own.view(n, 1, 1).expand(n, n, n),
                own.expand(n, n, n),
            ]
        )
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        budget = None if volumes is None else int(8 * volumes * n**3)
        memory = (
            contextlib.nullcontext() if budget is None else mr.memory(budget=budget)
        )
        with memory:
            assert _off(*_frames(patterns, (n, n, n), coils=5)) < 1e-5
    finally:
        torch.set_num_threads(before)


def main_of_gradients(first, last=None):
    wrong, none = collections.defaultdict(list), collections.defaultdict(list)
    for seed in range(first, last or first + 1):
        try:
            off, close, says = gradients(seed)
        except NotImplementedError:
            continue
        for k, v in off.items():
            if not v < close:
                wrong[k].append((seed, f"{v:.0e}"))
        for (_, name), why in says.items():
            none[name.split()[0], why[:120]].append(seed)
    for k, v in wrong.items():
        print(len(v), "wrong", *k, v[:8])
    for k, v in none.items():
        print(len(v), "says", *k, v[:4])


def main():
    learned = "gradients" in sys.argv
    given = [int(v) for v in sys.argv[1:] if v != "gradients"]
    if learned:
        return main_of_gradients(*given)
    if len(given) == 1:
        print(said(given[0]))
        print(differences(given[0]))
        return
    errors, wrong = collections.defaultdict(list), []
    for seed in range(*given):
        try:
            off, close = differences(seed)
            some = with_priors(seed)
            if some is not None and not some[0]["with priors"] < some[1]:
                off |= some[0]
        except Exception as e:  # noqa: BLE001
            at = traceback.extract_tb(e.__traceback__)[-1]
            where = f"{os.path.basename(at.filename)}:{at.lineno}"
            if isinstance(e, KeyboardInterrupt):
                raise
            what = f"{type(e).__name__} {where} {str(e)[:110]}"
            if what not in errors:
                print(what, seed, flush=True)
            errors[what].append(seed)
            continue
        if "with priors" in off or not max(off.values()) < close:
            wrong.append(seed)
            print({k: f"{v:.1e}" for k, v in off.items()}, said(seed), flush=True)
    print(f"{len(wrong)} wrong: {wrong}")
    for what, seeds in sorted(errors.items(), key=lambda e: -len(e[1])):
        print(len(seeds), what, seeds[:6])


if __name__ == "__main__":
    main()
