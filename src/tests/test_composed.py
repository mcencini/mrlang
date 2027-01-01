"""Products put together from passes (compose.h, runtime/cuda/lines/any.cu)
against every factor written out in double precision."""

import collections
import ctypes
import functools
import itertools
import json
import math
import pathlib
import random
import shutil
import subprocess
import sys

import card_on_host
import mrlang as mr
import numpy as np
import pytest
import torch
from mrlang import (
    _apply,
    _choices,
    _composed,
    _lattice,
    _loops,
    _native,
    _nufft,
    _rigid,
    _runtime,
)
from mrlang._algebra import Identity, _Block, _part, _Scale
from mrlang._algebra import _plain as _as_plain
from mrlang._lattice import Fold
from mrlang._linop import (
    FFT,
    Blend,
    Multiply,
    Pad,
    Ramp,
    RealPart,
    _Adjoint,
    _Compose,
    keep_places,
    keep_runs,
    run_places,
)
from mrlang._sampled import Sampled
from mrlang._shape import Permute, Reshape, Roll


def _plain(f):
    adjoint = False
    while isinstance(f, _Adjoint):
        f, adjoint = f.op, not adjoint
    if isinstance(f, FFT) and f._forward is not None:
        f, adjoint = f._forward, not adjoint
    return f, adjoint


def applied(f, x):
    """One factor, or its adjoint, as its definition says it."""
    f, adjoint = _plain(f)
    if isinstance(f, _Block):
        f = f._reversed() if adjoint else f
        out = torch.zeros(f.oshape, dtype=torch.complex128)
        for (a, term), i, o in zip(f.terms, f._iparts, f._oparts, strict=True):
            y = _part(x, f.iaxis, f.inew, i)
            for one in reversed(term._factors()):
                y = applied(one, y)
            _part(out, f.oaxis, f.onew, o).add_(y, alpha=a)
        return out
    if isinstance(f, mr.NUFFT):
        return _off_grid(f, x, adjoint != f.adjoint)
    if isinstance(f, Blend):
        f, adjoint = (f.H, not adjoint) if f.adjoint else (f, adjoint)
        return _by_places(f, x, adjoint)
    if isinstance(f, Multiply):
        w = f.weights.double() if f.pairs else f.weights
        w = torch.view_as_complex(w) if f.pairs else w.to(torch.complex128)
        w = w if getattr(f, "times", None) is None else w * f.times
        if not adjoint:
            return w * x
        lead = tuple(range(len(f.oshape) - len(f.ishape)))
        y = w.conj() * x
        return y.sum(lead) if lead else y
    if isinstance(f, mr.Mix):
        w = _spread_out(f) if f.packed else f.weights.to(torch.complex128)
        if f.packed:
            n = f.ishape[f.axis]
            full = [[None] * n for _ in range(n)]
            for j in range(n):
                for i in range(j + 1):
                    full[i][j] = w[i + j * (j + 1) // 2]
                    full[j][i] = full[i][j].conj() if i != j else full[i][j]
            w = torch.stack([torch.stack(row) for row in full])
        w = w.transpose(0, 1).conj() if adjoint else w
        behind = x.dim() - f.axis - 1
        w = w.reshape(*w.shape[:2], *[1] * (behind + 2 - w.dim()), *w.shape[2:])
        x = x.movedim(f.axis, 0)
        w = w.reshape(*w.shape[:2], *[1] * f.axis, *w.shape[2:])
        return (w * x.unsqueeze(0)).sum(1).movedim(0, f.axis)
    if isinstance(f, FFT):
        if f.centered:
            x = torch.fft.ifftshift(x, f.axes)
        # NumPy's: PyTorch's of small images in double now and then ends the process.
        go = np.fft.ifftn if adjoint else np.fft.fftn
        y = torch.from_numpy(go(x.resolve_conj().numpy(), axes=f.axes, norm="ortho"))
        return torch.fft.fftshift(y, f.axes) if f.centered else y
    if isinstance(f, Pad):
        at = [
            0 if f.corner else big // 2 - small // 2
            for small, big in zip(f.ishape, f.oshape, strict=True)
        ]
        where = tuple(slice(a, a + n) for a, n in zip(at, f.ishape, strict=True))
        if adjoint:
            return x[where]
        y = torch.zeros(f.oshape, dtype=x.dtype)
        y[where] = x
        return y
    if isinstance(f, RealPart):
        y = x.clone()
        s = 1 if f.scale is None else f.scale.to(torch.complex128)
        if adjoint and f.scale is not None:
            y[: f.count] *= s.conj()
        y[: f.count] = y[: f.count].real.to(torch.complex128)
        if not adjoint and f.scale is not None:
            y[: f.count] *= s
        return y
    if isinstance(f, Reshape | Identity):
        return x.reshape(f.ishape if adjoint else f.oshape)
    if isinstance(f, Permute):
        order = f.order
        if adjoint:
            order = sorted(range(len(order)), key=order.__getitem__)
        return x.permute(order)
    if isinstance(f, Roll):
        return x.roll(-f.shift if adjoint else f.shift, f.axis)
    if isinstance(f, Sampled):
        return _sampled(f, x, adjoint != f.adjoint)
    if isinstance(f, Fold):
        return _folded(f, x, adjoint)
    if isinstance(f, Ramp):
        w = _phases(f)
        return x * (w.conj() if adjoint else w)
    if isinstance(f, _Scale):
        value = complex(f.value)
        return x * (value.conjugate() if adjoint else value)
    raise AssertionError(type(f))


def _phases(f):
    """What a ``Ramp`` multiplies with, written out."""
    axis = f.axis - len(f.ishape) + 3
    at = [torch.arange(n, dtype=torch.float64) - n // 2 for n in f.ishape[-3:]]
    at[axis] = torch.fft.fftfreq(len(at[axis]), dtype=torch.float64)
    z, y, x = torch.meshgrid(*at, indexing="ij")
    hi, lo = (c for d, c in enumerate((z, y, x)) if d != axis)
    k = f.numbers.reshape(*f.numbers.shape[:-1], 1, 1, 1, 3)
    line = k[..., 0] * lo + k[..., 1] * hi + k[..., 2]
    turn = -2 * math.pi * line * (z, y, x)[axis]
    return torch.polar(torch.ones_like(turn), turn)


def _by_places(f, x, adjoint):
    """A matrix a place, written out: the sum of the shared ones."""
    h = f.weights
    if h is None:  # Lagrange's polynomials through the four nearest
        count = len(f.matrices)
        at = ((f.field.double() - f.first) / f.step).clamp(0, count - 1)
        begin = (at.floor().long() - 1).clamp(0, count - 4)
        h = torch.zeros(count, *at.shape, dtype=torch.float64)
        for i in range(4):
            w = torch.ones_like(at)
            for j in {0, 1, 2, 3} - {i}:
                w *= (at - begin - j) / (i - j)
            h.scatter_(0, (begin + i)[None], w[None])
    D = torch.einsum("n...,nkj->jk...", h.to(torch.complex128), f.matrices.cdouble())
    if adjoint:
        D = D.transpose(0, 1).conj()
    x = x.movedim(f.axis, 0)
    y = torch.stack([sum(d * v for d, v in zip(r, x, strict=True)) for r in D])
    return y.movedim(0, f.axis)


def _folded(f, x, adjoint):
    """A fold, a place after the other."""
    y = torch.zeros(f.ishape if adjoint else f.oshape, dtype=torch.complex128)
    front = (slice(None),) * f.axis
    for at in itertools.product(*map(range, f.phases.shape)):
        onto, phase = tuple(f.onto[at].tolist()), complex(f.phases[at])
        if onto[0] < 0:
            continue
        if adjoint:
            y[(*front, *at)] = x[(*front, *onto)] * phase.conjugate()
        else:
            y[(*front, *onto)] += x[(*front, *at)] * phase
    return y


def _sampled(f, x, adjoint):
    """A table of places, an entry after the other."""
    place = f._table[0].tolist()
    basis = torch.ones(1, f._entries[0]) if f.basis is None else f.basis
    basis = basis.to(torch.complex128)
    w = torch.ones(f._entries) if f.weights is None else f.weights
    w = w.to(torch.complex128).flatten()
    images, behind = math.prod(f.batch), math.prod(f.rest)
    grid = images, len(basis), math.prod(f.spatial[: f.d]), behind
    samples = images, len(place), behind
    a, b = (samples, grid) if adjoint else (grid, samples)
    x, y = x.reshape(a), torch.zeros(b, dtype=torch.complex128)
    for e, at in enumerate(place):
        if at < 0:
            continue
        rows = w[e] * basis[:, e * f._entries[0] // len(place)]
        if adjoint:
            y[:, :, at] += rows.conj()[None, :, None] * x[:, e, None]
        else:
            y[:, e] = (rows[None, :, None] * x[:, :, at]).sum(1)
    shape = (*f.batch, *([] if f.basis is None else [len(basis)]), *f.spatial)
    return y.reshape(shape if adjoint else (*f.batch, *f._entries, *f.rest))


def _off_grid(f, x, adjoint):
    """Samples off the grid: the sum over all places for each of them."""
    x, turns = x.to(torch.complex128), torch.ones(f._points.count, 1)
    for k, n in zip(
        f.traj.reshape(f._points.count, -1).T, f.spatial[::-1], strict=True
    ):
        away = (torch.arange(n) - n // 2) / n
        along = torch.exp(-2j * math.pi * k.double()[:, None] * away)
        # The first of the trajectory's axes is the last one of the image.
        turns = (along[:, :, None] * turns[:, None]).flatten(1)
    w = torch.full((f._points.count,), f._scale or 1.0, dtype=torch.complex128)
    if f.weights is not None:
        w = w * f.weights.reshape(-1)
    b = torch.ones(1, 1) if f.basis is None else f.basis.reshape(len(f.basis), -1)
    b = b.to(torch.complex128).repeat_interleave(len(w) // b.shape[1], 1) * w
    if adjoint:
        x = x.reshape(math.prod(f.batch), 1, -1) * b.conj()
        return (x @ turns.conj()).reshape(f.oshape if f.adjoint else f.ishape)
    x = x.reshape(math.prod(f.batch), len(b), -1) @ turns.T
    return (x * b).sum(1).reshape(f.ishape if f.adjoint else f.oshape)


def _some_samples(lead, grid, weights, r, g):
    """Samples off a grid, or what is left of it when they are spread again."""
    back = r.random() < 0.4
    d = r.randint(1, 3) if back else len(grid)
    spatial = [r.randint(3, 13) for _ in range(d)] if back else grid
    samples = grid if back else [r.randint(1, 6) for _ in range(r.randint(1, 4))]
    size = torch.tensor(spatial[::-1], dtype=torch.float32)
    traj = (torch.rand(*samples, d, generator=g) - 0.5) * size
    basis, batch = None, lead
    if lead and r.random() < 0.4:
        rank, batch = lead[-1], lead[:-1]
        if back:  # one image more than there is
            rank, batch = r.randint(1, 3), lead
        along = samples[: r.randint(1, len(samples))]
        basis = weights(rank, *along).expand(rank, *along).contiguous()
    w = weights(*samples).expand(samples) if r.random() < 0.5 else None
    rank = [] if basis is None else [len(basis)]
    given = {"weights": w, "basis": basis, "tolerance": 1e-6, "upsampling": 2.0}
    f = mr.NUFFT(traj, (*batch, *rank, *spatial), **given)
    if back:
        return f.H, [*batch, *rank], list(spatial)
    return f, list(batch), list(samples)


def _others(f, g):
    """A factor like ``f`` with weights of its own."""
    f, adjoint = _plain(f)
    if isinstance(f, Multiply) and not f.pairs:
        w = torch.randn(f.weights.shape, dtype=f.weights.dtype, generator=g)
        new = Multiply(w, f.ishape)
    elif isinstance(f, mr.Mix) and not f.packed:
        w = torch.randn(f.weights.shape, dtype=f.weights.dtype, generator=g)
        new = mr.Mix(w, f.ishape, axis=f.axis)
    else:
        new = f
    return new.H if adjoint else new


def _kept(w, shape, axis, r, g):
    """A packed matrix, or only the places of it that a table names: any of them, or a
    run of every line, which may go on from the line's beginning."""
    behind, n = w.shape[1:], shape[-1]
    how = r.choice(["whole", "places", "runs"])
    if how == "places" and behind:
        w, places = keep_places(w, torch.rand(*behind, generator=g) < 0.6)
        return mr.Mix(w, shape, axis, packed=True, places=places)
    if how == "runs" and len(behind) > 1:
        first = torch.randint(0, n, behind[:-1], generator=g)
        places = run_places(first, torch.randint(0, n + 1, behind[:-1], generator=g))
        w = keep_runs(w, places)
        return mr.Mix(w, shape, axis, packed=True, places=places, runs=True)
    return mr.Mix(w, shape, axis, packed=True)


def _blended(n, shape, axis, behind, r, g):
    """Matrices that places share, and weights of a place or its field."""
    count, m = r.choice([4, 5, 9]), r.choice([1, 2, 3])
    turned = r.random() < 0.5
    size = (n, m) if turned else (m, n)
    given = (*shape[:axis], m if turned else n, *shape[axis + 1 :])
    N = torch.randn(count, *size, dtype=torch.complex64, generator=g)
    if r.random() < 0.5:  # and some past both ends
        field = (count + 1) * torch.rand(behind, generator=g) - 1
        f = Blend(N, given, axis, field=field - 7, first=-7, step=1.0)
    else:
        kind = r.choice([torch.complex64, torch.float32])
        h = torch.randn(count, *behind, dtype=kind, generator=g)
        f = Blend(N, given, axis, weights=h)
    return f.H if turned else f


def _spread_out(f):
    """The entries of a packed matrix at every place."""
    w = f.weights.to(torch.complex128)
    if f.places is None:
        return w
    if not f.runs:
        there = f.places.long()
    else:
        n, both = f.ishape[-1], f.places[..., 1:].long()
        e = (torch.arange(n) - (both & 0xFFFF)) % n
        there = torch.where(e < both >> 16, f.places[..., :1] + e, -1)
    w = torch.cat([w, torch.zeros(w.shape[0], 1)], 1)
    return w[:, torch.where(there < 0, w.shape[1] - 1, there)]


def _with_terms(factors: list, r, g) -> list:
    """Some factors one after the other as terms: a sum of such products, or a stack of
    them and what takes its parts back to one image."""
    at = r.randrange(len(factors))
    some = factors[at : at + r.randint(1, 5)]
    count = r.randint(2, 3)
    one, turned = r.random() < 0.5, r.random() < 0.3

    def number():  # none that cancel each other
        return 1.0 if one else complex(r.uniform(0.5, 2), turned * r.random())

    def beside(factors, *axes):
        terms = []
        for _ in range(count):
            own = [_others(f, g) for f in factors]
            terms.append((_as_plain(number()), _Compose(own[::-1], simple=True)))
        return _Block(terms, *axes)

    new = [beside(some, None, None)]
    if r.random() < 0.6:
        axis, own = 0, r.random() < 0.5
        if min(len(_plain(some[-1])[0].ishape), len(some[-1].oshape)) > 3:
            axis = r.randint(0, len(some[-1].oshape) - 4)
        elif len(some[-1].oshape) <= 3:
            own = True  # there may be no axis but those of the image
        back = [f.H for f in reversed(some)]
        new = [
            beside(some, None, axis, False, own),
            beside(back, axis, None, own, False),
            *some,
        ]
    return [*factors[:at], *new, *factors[at + len(some) :]]


def _picked(lead, grid, lengths, weights, r, g):
    """Samples at random places, or the adjoint, and the images and grid left."""
    back, basis = r.random() < 0.4, None
    if r.random() < 0.4 and (len(grid) > 1 if back else lead):
        rank = r.randint(1, 3) if back else lead[-1]
        batch = lead if back else lead[:-1]
    else:
        rank, batch = 0, lead
    count = 2 if rank else 1  # the axes of the table
    if back:
        entries, rest = grid[:count], grid[count:]
        spatial = [r.choice(lengths) for _ in range(r.randint(1, 3 - len(rest)))]
    else:
        some = r.randint(1, len(grid))
        spatial, rest = grid[:some], grid[some:]
        if count + len(rest) > 3:
            count = some = 2
            spatial, rest = grid[:2], grid[2:]
        entries = [r.choice(lengths) for _ in range(count)]
    place = torch.stack(
        [torch.randint(0, n, entries, generator=g) for n in spatial], -1
    )
    if r.random() < 0.3:
        place[torch.rand(entries, generator=g) < 0.3] = -1
    if rank:
        basis = weights(rank, entries[0]).expand(rank, entries[0]).contiguous()
    w = weights(*entries).expand(entries).contiguous() if r.random() < 0.5 else None
    middle = [rank] if rank else []
    shape = (*batch, *middle, *spatial, *rest)
    f = Sampled(place, shape, len(spatial) + len(rest), w, basis)
    if back:
        return f.H, [*batch, *middle], [*spatial, *rest]
    return f, list(batch), [*entries, *rest]


def _some_fold(lead, grid, lengths, r, g):
    """Places of one axis or two neighbours that fall on each other in any order. Each
    gets as many or, of one a place, some are missing. Or its adjoint."""
    k = r.randint(1, min(2, len(grid)))
    at = r.randrange(len(grid) - k + 1)
    given = grid[at : at + k]
    turned = r.random() < 0.5
    if turned:
        short = given
        long = [n * r.choice([1, 2, 3]) if n <= max(lengths) else n for n in short]
    else:
        long = given
        short = [n // r.choice([m for m in (1, 2, 3, 5) if n % m == 0]) for n in long]
    places, falls = math.prod(long), math.prod(short)
    onto = torch.randperm(places, generator=g) % falls
    if places == falls and r.random() < 0.5:
        onto[torch.rand(places, generator=g) < 0.3] = -1
        if (onto < 0).all():
            onto[0] = 0
    if k == 2:
        rows = torch.where(onto < 0, onto, onto.div(short[1], rounding_mode="floor"))
        onto = torch.stack([rows, torch.where(onto < 0, onto, onto % short[1])], -1)
    phases = torch.randn(*long, dtype=torch.complex64, generator=g)
    whole = (*lead, *grid[:at], *long, *grid[at + k :])
    f = Fold(onto.reshape(*long, k), phases, tuple(short), whole, len(lead) + at)
    to = [*grid[:at], *(long if turned else short), *grid[at + k :]]
    return (f.H if turned else f), to


def drawn(seed: int, longest: int, odd: bool = False, off: bool = False):
    """A product of random factors, in the order of application.  ``odd``: on grids of
    odd lengths too.  ``off``: with samples off the grid."""
    r, g = random.Random(seed), torch.Generator().manual_seed(seed)
    d = r.choice([1, 2, 2, 3, 3])
    lengths = [v for v in (2, 4, 6, 8, 10, 12, 16, 20, 24) if v <= longest]
    if odd:
        lengths = [v for v in (3, 5, 7, 9, 15, 21) if v <= longest] + lengths[1:]
    grid = [r.choice(lengths) for _ in range(d)]
    lead = [r.choice([1, 2, 3, 4]) for _ in range(r.choice([0, 1, 1, 2]))]
    out = []

    def weights(*shape):
        shape = [n if r.random() < 0.7 else 1 for n in shape]
        if r.random() < 0.3:
            return torch.randn(*shape, generator=g)
        return torch.randn(*shape, dtype=torch.complex64, generator=g)

    def storage():
        return torch.bfloat16 if r.random() < 0.2 else None

    while len(out) < r.randint(2, 12) or not any(
        type(_plain(f)[0]) is FFT for f in out
    ):
        shape = (*lead, *grid)
        kind = r.choice(
            "weigh weigh spread sum mix mix fft fft fft pad crop real view order "
            "scale roll merged gather gather fold fold".split() + 4 * off * ["off grid"]
        )
        images = math.prod(lead)
        if kind == "weigh":
            f = mr.Diagonal(
                weights(*shape[r.randrange(len(shape)) :]), shape, storage()
            )
        elif kind == "spread" and images <= 6:
            n = r.choice([2, 3, 4])
            w = torch.randn(
                n, *weights(*shape).shape, dtype=torch.complex64, generator=g
            )
            f, lead = Multiply(w, shape, storage()), [n, *lead]
        elif kind == "sum" and lead and lead[0] > 1:
            w = torch.randn(
                lead[0], *weights(*shape[1:]).shape, dtype=torch.complex64, generator=g
            )
            f, lead = Multiply(w, shape[1:], storage()).H, lead[1:]
        elif kind == "mix" and lead:
            axis = r.randrange(len(lead))
            n, behind = lead[axis], shape[axis + 1 :]
            behind = behind[r.randint(0, len(behind)) :]
            if r.random() < 0.2:
                f = _blended(n, shape, axis, behind, r, g)
                lead = list(f.oshape[: len(lead)])
            elif r.random() < 0.25:
                w = torch.randn(
                    n * (n + 1) // 2, *behind, dtype=torch.complex64, generator=g
                )
                for j in range(n):
                    w[j + j * (j + 1) // 2] = w[j + j * (j + 1) // 2].real.clone()
                f = _kept(w, shape, axis, r, g)
            else:
                m = (
                    r.choice([1, 2, 3, 5, 20, 70])
                    if images // n < 4
                    else r.choice([1, 2])
                )
                turned = r.random() < 0.5
                size, given = (
                    ((n, m), (*shape[:axis], m, *shape[axis + 1 :]))
                    if turned
                    else ((m, n), shape)
                )
                w = torch.randn(*size, *behind, generator=g)
                if r.random() < 0.7:
                    w = torch.complex(w, torch.randn_like(w))
                f = mr.Mix(w, given, axis)
                f = f.H if turned else f
                lead = [*lead[:axis], m, *lead[axis + 1 :]]
        elif kind == "fft":
            axes = sorted(r.sample(range(d), r.randint(1, d)))
            axes = [a + len(lead) for a in axes]
            f = FFT(shape, axes, inverse=r.random() < 0.5, centred=r.random() < 0.6)
        elif kind == "pad":
            to = [n + r.choice([0, 0, 2, 4]) for n in grid]
            f = Pad(shape, (*lead, *to), corner=r.random() < 0.4)
            grid = to
        elif kind == "crop":
            to = [max(min(n, 2), n - r.choice([0, 0, 2, 4])) for n in grid]
            f = Pad((*lead, *to), shape, corner=r.random() < 0.4).H
            grid = to
        elif kind == "real":
            some = r.random() < 0.3 and len(lead) > 0
            count = r.randint(0, shape[0]) if some else shape[0]
            own = random.Random(100 * seed + len(out))  # what else is drawn stays
            scaled = own.random() < 0.5 and len(shape) > 1
            behind = shape[own.randrange(1, len(shape)) :] if scaled else ()
            of = torch.Generator().manual_seed(own.randrange(1000))
            w = torch.randn(tuple(behind), dtype=torch.complex64, generator=of)
            f = RealPart(shape, count, w if scaled else None)
        elif kind == "view" and len(lead) > 1:
            lead = [math.prod(lead)]
            f = Reshape((*lead, *grid), shape)
        elif kind == "order" and len(lead) > 1:
            order = list(range(len(lead)))
            r.shuffle(order)
            f = Permute(shape, [*order, *range(len(lead), len(shape))])
            lead = [lead[o] for o in order]
        elif kind == "roll":
            f = Roll(shape, r.randint(-3, 3), r.randrange(len(shape)))
        elif kind == "merged" and len(shape) > 2:  # weights over two axes in one
            at = r.randrange(1, len(shape) - 1)
            flat = (*shape[:at], shape[at] * shape[at + 1], *shape[at + 2 :])
            if not lead or r.random() < 0.5:
                f = mr.Diagonal(weights(*flat[r.randrange(len(flat)) :]), flat)
            else:
                to = r.randint(1, 3)
                kept = flat[r.randrange(1, len(flat)) :]
                w = torch.randn(to, flat[0], *kept, dtype=torch.complex64, generator=g)
                f = mr.Mix(w, flat, axis=0)
            out += [Reshape(flat, shape), f]
            lead = [f.oshape[0], *lead[1:]] if lead else lead
            shape = f.oshape
            f = Reshape((*lead, *grid), shape)
        elif kind == "gather":
            f, lead, grid = _picked(lead, grid, lengths, weights, r, g)
            d = len(grid)
        elif kind == "off grid" and math.prod(grid) <= 4000 and len(grid) <= 3:
            f, lead, grid = _some_samples(lead, grid, weights, r, g)
            d = len(grid)
            if d > 3:
                out.append(f)
                flat = [grid[0], math.prod(grid[1:])]
                f, grid, d = Reshape((*lead, *flat), f.oshape), flat, 2
                shape = f.ishape
        elif kind == "fold":
            f, grid = _some_fold(lead, grid, lengths, r, g)
        elif kind == "scale":
            f = _Scale(r.choice([2.0, 1.5 - 0.5j]), shape)
        else:
            continue
        if f.ishape != shape:
            raise AssertionError((kind, f.ishape, shape))
        out.append(f)
    if r.random() < 0.4:
        out = _with_terms(out, r, g)
    if r.random() < 0.4:  # a normal operator
        out += [f.H for f in reversed(out)]
    return out


@pytest.fixture(scope="module", params=["processor", "card"])
def library(request, tmp_path_factory):
    """The passes, how many products to try and the longest axis: a card's threads run
    one by one here."""
    out = tmp_path_factory.mktemp("composed")
    if request.param == "card":
        unit = card_on_host.RUNTIME / "cuda" / "lines" / "any.cu"
        # Three trips through volumes that a thread for a thread takes in seconds.
        least = ("MRLANG_CUBE_LEAST=1",)
        return card_on_host.lines(out, unit, define=least, guarded=True), 40, 10
    return card_on_host.for_processor(out, "any"), 400, 24


def _card_is(lib, processors: int) -> None:
    """The emulated card has so many from now on: a library asks once and remembers."""
    lib.card_is(processors)
    lib.mrlang_lines_blocks_forget()


def _checked(
    seed, lib, monkeypatch, longest=24, factors=None, place=None, way=None, off=1.0
):
    """None, or why the product has no passes.  ``place``: where its input lies.
    ``way``: one of its ways (``_composed.ways``) in place of that by the rules."""
    factors = factors or drawn(seed, longest)
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    op = _Compose(list(reversed(factors)), simple=True)
    made = _composed.composed(op, torch.device("cpu"), way)
    if isinstance(made, str):
        return made
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(op.ishape, dtype=torch.complex64, generator=g)
    x = place(x) if place else x
    want, single = x.to(torch.complex128), x
    for f in reversed(op._factors()):
        want = applied(f, want)
        single = applied(f, single).to(torch.complex64)
    got = made._apply_native(x)
    # What cancels in exact numbers leaves the rounding of what went in.
    rounding = float((single - want).abs().max())
    least = max(1e6 * rounding, 0.1 * float(x.abs().max()))
    most = max(float(want.abs().max()), least)
    assert (got - want).abs().max() / most < 2e-5 * off, (seed, op)
    before = torch.randn(op.oshape, dtype=torch.complex64, generator=g) * most
    got = made._apply_native(x, before.clone(), add=True)
    assert (got - before - want).abs().max() / most < 3e-5 * off, (seed, op)
    return None


def _some_places(seed, longest):
    """Coil images, a transform along some axes, and samples at some places of the first
    axis or two, a few of them several times: there, back, or there and back."""
    r, g = random.Random(seed), torch.Generator().manual_seed(seed)
    cplx = functools.partial(torch.randn, dtype=torch.complex64, generator=g)
    lengths = [n for n in (2, 3, 4, 6, 8, 12) if n <= longest]
    grid, k = [r.choice(lengths) for _ in "zyx"], r.randint(1, 2)
    shape, size = (r.choice([1, 2, 5]), *grid), math.prod(grid[:k])
    many = r.randint(max(1, size // 8), size)
    place = torch.randperm(size, generator=g)[:many]
    if r.random() < 0.4:
        place = torch.randint(size, (many,), generator=g)
    place = torch.where(torch.rand(many, generator=g) < 0.1, -1, place)  # padding
    w = cplx(*place.shape) if r.random() < 0.5 else None
    axes = r.choice([(1,), (2,), (1, 2), (1, 2, 3)])
    there = [
        mr.Coils(cplx(*shape), tuple(grid)),
        FFT(shape, axes, centered=r.random() < 0.5),
        _rows(place, shape, k, w),
    ]
    back = [f.H for f in reversed(there)]
    way = r.random()
    return there if way < 0.4 else back if way < 0.8 else there + back


def _shot_of_a_slab(seed, longest):
    """The lines of a shot, of partitions that a matrix makes from the slices: these add
    up in each coil's samples, and come from them."""
    r, g = random.Random(seed), torch.Generator().manual_seed(seed)
    cplx = functools.partial(torch.randn, dtype=torch.complex64, generator=g)
    coils, slices = r.choice([1, 2, 3, 5]), r.choice([1, 2, 3, 5, 8])
    rows = r.randint(1, 5)
    lengths = [n for n in (2, 4, 6, 8, 12) if n <= longest]
    y, x = r.choice(lengths), r.choice(lengths)
    at = torch.randperm(rows * y, generator=g)[: r.randint(1, max(1, rows * y // 2))]
    C = mr.Coils(cplx(coils, slices, y, x), (slices, y, x))
    A = _rigid._line_passes(C, None, at.int(), cplx(len(at)), cplx(rows, slices))
    way = r.random()
    op = A if way < 0.4 else A.H if way < 0.6 else A.H @ A
    return list(reversed(op._factors()))


def _rows(place, shape, k, w):
    """Samples of whole planes (``k`` 1) or lines (2) of a grid."""
    at = [place] if k == 1 else [place.div(shape[2], rounding_mode="floor"), place]
    if k == 2:
        at[1] = torch.where(place < 0, -1, place % shape[2])
    return Sampled(torch.stack(at, -1), shape, 3, w)


def _coils_that_fold(seed, longest):
    """Coil images whose places fall on each other, with a transform and weights between
    that and the way back, or one way alone."""
    r, g = random.Random(seed), torch.Generator().manual_seed(seed)
    k, m = r.randint(1, 2), r.choice([1, 2, 3, 4, 5, 7, 8, 9, 12])
    at = r.randint(0, 3 - k)
    few = [n for n in (1, 2, 3, 4, 6, 8) if n <= longest]
    short = [r.choice(few) for _ in range(k)]
    first = r.choice([n for n in range(1, m + 1) if m % n == 0]) if k == 2 else 1
    long = [short[0] * first] * (k == 2) + [short[-1] * (m // first)]
    rest = [r.choice([1, 2, 5, longest]) for _ in range(3 - k)]
    grid, folded = [*rest[:at], *long, *rest[at:]], [*rest[:at], *short, *rest[at:]]
    onto = torch.randperm(math.prod(long), generator=g) % math.prod(short)
    if k == 2:
        onto = torch.stack([onto // short[1], onto % short[1]], -1)
    phases = torch.randn(*long, dtype=torch.complex64, generator=g)
    coils = r.choice([1, 2, 5, 9])
    maps = torch.randn(coils, *grid, dtype=torch.complex64, generator=g)
    whole = (coils, *grid)
    fold = Fold(onto.reshape(*long, k), phases, tuple(short), whole, 1 + at)
    there = [mr.Coils(maps, tuple(grid)), fold]
    axes = tuple(d for d in (1, 2, 3) if folded[d - 1] in (2, 3, 4, 6, 8))
    if axes and r.random() < 0.6:
        turned = r.sample(axes, r.randint(1, len(axes)))
        there.append(FFT((coils, *folded), tuple(sorted(turned))))
    back = [f.H for f in reversed(there)]
    if r.random() < 0.5:
        w = torch.randn(*folded, dtype=torch.complex64, generator=g)
        there.append(Multiply(w, (coils, *folded)))
    way = r.random()
    return there if way < 0.2 else back if way < 0.4 else there + back


@pytest.mark.parametrize("some", range(4))
def test_coils_that_fold_go_together_at_every_place(some, library, monkeypatch):
    lib, most, longest = library
    refused = []
    for seed in range(some * most // 4, (some + 1) * most // 4):
        factors = _coils_that_fold(seed, longest)
        refused.append(_checked(seed, lib, monkeypatch, longest, factors))
    assert set(refused) <= {None, "a length that the transform does not take"}
    assert refused.count(None) > len(refused) // 2


@pytest.mark.parametrize("some", range(4))
def test_every_way_through_a_product_gives_its_image(some, library, monkeypatch):
    """Not only the one by the rules: each order of passes, and each way that threads
    or blocks go through them.  Its name makes it again, and other names nothing."""
    lib, most, longest = library
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    host, seen = torch.device("cpu"), collections.Counter()
    for seed in range(40_000 + some, 40_000 + most // 4, 4):
        folds = seed % 8 < 4
        factors = _coils_that_fold(seed, longest) if folds else drawn(seed, longest)
        op = _Compose(list(reversed(factors)), simple=True)
        listed = _composed.ways(op, host)
        made = {n: way for n, way in listed.items() if not isinstance(way, str)}
        assert set(_composed.ways(op, host, lacking=False)) == set(made)
        if isinstance(ruled := _composed.composed(op, host), str):
            assert not made
            continue
        first = made[next(iter(listed))]
        told = ("parts", "passes", "work", "launches", "moved")
        assert all(getattr(first, t) == getattr(ruled, t) for t in told)
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(op.ishape, dtype=torch.complex64, generator=g)
        want, single = x.to(torch.complex128), x
        for f in reversed(op._factors()):
            want = applied(f, want)
            single = applied(f, single).to(torch.complex64)
        rounding = 1e6 * float((single - want).abs().max())
        size = max(rounding, float(want.abs().max()), 0.1 * float(x.abs().max()))
        for name, way in made.items():
            seen[name.split(" / ")[1]] += 1
            got = way._apply_native(x)
            assert (got - want).abs().max() / size < 2e-5, (seed, name, op)
            again = _composed.composed(op, host, name)
            assert torch.equal(again._apply_native(x), got), (seed, name)
        for name, why in listed.items():
            if name not in made:
                assert why and isinstance(_composed.composed(op, host, name), str)
        assert isinstance(_composed.composed(op, host, "3d [] / passes"), str)
    assert len(seen) > (0 if most == 40 else 3), seen


@pytest.mark.parametrize("alike", [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)])
def test_a_pattern_written_out_in_full_is_alike_all_the_same(
    alike, library, monkeypatch
):
    """Transforms along an axis on which the pattern does not depend undo each other,
    whether it was given so or as an array of all samples."""
    monkeypatch.setattr(
        _composed, "_library", lambda device: _composed._entries(library[0])
    )
    grid, host = (6, 4, 8), torch.device("cpu")
    g = torch.Generator().manual_seed(5)
    few = [1 if d in alike else n for d, n in enumerate(grid)]
    mask = torch.rand(*few, generator=g) > 0.5
    maps = torch.randn(2, *grid, dtype=torch.complex64, generator=g)
    x = torch.randn(*grid, dtype=torch.complex64, generator=g)
    made = []
    for given in (mask, mask.expand(grid).contiguous()):
        N = mr.Sense(maps, mask=given.float()).N
        made.append(_composed.composed(_Compose(N._factors(), simple=True), host))
    assert made[0].passes == made[1].passes and made[0].moved == made[1].moved
    got, want = made[1]._apply_native(x), made[0]._apply_native(x)
    assert (got - want).norm() <= 1e-6 * want.norm()
    mask = mask.expand(grid).clone()  # one sample is not alike
    mask[0, 0, 0] = ~mask[0, 0, 0]
    N = _Compose(mr.Sense(maps, mask=mask.float()).N._factors(), simple=True)
    y = x.to(torch.complex128)
    for f in reversed(N._factors()):
        y = applied(f, y)
    assert (_composed.composed(N, host)._apply_native(x) - y).norm() < 1e-5 * y.norm()


def test_images_that_take_turns_group_the_rows_of_each_plane():
    """Several images of a part add to one: a thread that takes the planes one by one
    never waits for rows of a group that it only comes to in the next plane."""
    grid, host = (6, 10, 16), torch.device("cpu")
    if _composed._library(host) is None:
        pytest.skip("no kernels")
    g = torch.Generator().manual_seed(2)
    mask = (torch.rand(1, 10, 1, generator=g) > 0.4).float()
    maps, b, c, x = (
        torch.randn(*shape, dtype=torch.complex64, generator=g)
        for shape in ((3, *grid), (4, 16), (4, *grid), grid)
    )
    S = mr.Segmented(mr.Sense(maps, mask=mask), b, c)
    want = S.H(S(x))
    seen = 0
    for name, op in _composed.ways(S.N, host).items():
        if isinstance(op, str) or not name.endswith("coils"):
            continue
        seen += 1
        assert (op._apply_native(x) - want).norm() < 1e-5 * want.norm(), name
    assert seen


def test_listed_lines_are_compared_with_the_ways_of_the_product():
    """Lines given by their places have a kernel of their own; the ways through the
    product as it was given are candidates beside it."""
    grid, host = (48, 48, 48), torch.device("cpu")
    if _composed._library(host) is None:
        pytest.skip("no kernels")
    g = torch.Generator().manual_seed(5)
    at = (torch.rand(48, 48, generator=g) < 0.05).nonzero()
    maps = torch.randn(8, *grid, dtype=torch.complex64, generator=g)
    for back in (False, True):
        A = mr.Sense(maps, positions=at)
        A = A.H if back else A
        short = _lattice.stand_in(A, host)
        if not short.__dict__.get("_in_lines"):
            pytest.skip("no kernel for the lines alone")
        x = torch.randn(*A.ishape, dtype=torch.complex64, generator=g)
        want = _composed.kernels_of(short, host)(x)
        every = _composed.told(A, host)["candidates"]
        names = [c["name"] for c in every if c["state"] == "eligible"]
        assert _composed.PARTS in names and len(names) > 1
        for name in names:
            _composed.force(A, host, name)
            assert (A(x) - want).norm() < 1e-5 * want.norm(), name


def test_the_trial_may_take_any_way(monkeypatch):
    """An operator gives its image whichever way it is told to go, by the choice or by
    hand, and says what it had to choose from."""
    from mrlang import _choices

    grid, host = (12, 10, 16), torch.device("cpu")
    if _composed._library(host) is None:
        pytest.skip("no kernels")
    g = torch.Generator().manual_seed(1)
    maps = torch.randn(3, *grid, dtype=torch.complex64, generator=g)
    mask = (torch.rand(12, 10, 1, generator=g) > 0.4).float()
    phase = torch.randn(*grid, dtype=torch.complex64, generator=g)
    x = torch.randn(*grid, dtype=torch.complex64, generator=g)
    monkeypatch.setenv("MRLANG_PLACES", "0")

    def normal():
        S = mr.Sense(maps, mask=mask.expand(grid).contiguous())
        return (S @ mr.Diagonal(phase, grid)).N

    want, names = normal()(x), []
    offered, pick = [], _choices.pick

    def take(what, case, costs, *how, told=None, **more):
        if what != "passes":
            return pick(what, case, costs, *how, told=told, **more)
        offered.append((len(case[0][0]), list(costs)))  # the factors, and the ways
        told["decision"] = "trial"
        return names[-1] if names and names[-1] in costs else next(iter(costs))

    monkeypatch.setattr(_choices, "pick", take)
    monkeypatch.setattr(_choices, "remembered", lambda *case: None)
    monkeypatch.setattr(_choices, "tries", lambda: True)
    op = normal()
    op(x)
    every = max(offered)[1]
    assert _composed.PARTS in every and len(every) > 4
    for name in every:
        names.append(name)
        op = normal()
        assert (op(x) - want).norm() < 1e-5 * want.norm(), name
        choice = next(c for k, c in op._kept.items() if k[0] == "choice")
        assert choice["selected"] == name
        _composed.force(by_hand := normal(), host, name)
        assert (by_hand(x) - want).norm() < 1e-5 * want.norm(), name
        assert (by_hand(x) - want).norm() < 1e-5 * want.norm(), name
    monkeypatch.setattr(_choices, "pick", pick)
    told = _composed.told(normal(), host)
    states = {c["name"]: c["state"] for c in told["candidates"]}
    assert set(every) <= set(states) and "not_representable" in states.values()
    assert states[told["selected"]] == "eligible"
    assert told["decision"] in ("formula", "wisdom", "trial")
    json.dumps(told)
    with pytest.raises(ValueError, match="no way of that name"):
        _composed.force(normal(), host, "3d [] / sideways")


def test_coils_that_fold_there_and_back_take_no_work_space(library, monkeypatch):
    """One pass a coil and nothing stored between them, whatever stands in front."""
    lib, *_ = library
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    onto, shape = (torch.arange(8) % 4)[:, None], (5, 3, 8, 10)
    fold = Fold(onto, torch.ones(8, dtype=torch.complex64), (4,), shape, 2)
    maps = mr.Coils(torch.randn(shape, dtype=torch.complex64), shape[1:])
    op = _Compose([maps.H, fold.H, fold, maps], simple=True)
    made = _composed.composed(op, torch.device("cpu"))
    assert (made.passes, made.work) == (5, 0)


@pytest.mark.parametrize("way", ["there", "back", "back, few places", "both"])
def test_a_transform_takes_the_fold_beside_it(way, library, monkeypatch):
    """Three passes a coil for a volume one way, one for a single axis and back.  On the
    way back many places for a sample are left to a pass that writes the sum of all
    coils once.  A processor keeps the folds, there and back a plane at a time."""
    lib, *_ = library
    card = lib._name.endswith("lines_on_host.so")
    coils, planes, short, long = 2, 6, (4, 2), (8, 6)
    if way == "back, few places":
        short = (4, 6)
    places = [torch.arange(n) % k for n, k in zip(long, short, strict=True)]
    onto = torch.stack(torch.meshgrid(*places, indexing="ij"), -1)
    phases = torch.randn(*long, dtype=torch.complex64)
    maps = mr.Coils(
        torch.randn(coils, planes, *long, dtype=torch.complex64), (planes, *long)
    )
    fold = Fold(onto, phases, short, (coils, planes, *long), 2)
    folded = (coils, planes, *short)
    if way == "both":
        weights = Multiply(torch.randn(4, 1, dtype=torch.complex64), folded)
        turned = FFT(folded, (2,))
        factors = [maps, fold, turned, weights, turned.H, fold.H, maps.H]
        passes = (1, 3 * planes)
    else:
        factors, passes = [maps, fold, FFT(folded, (1, 2, 3)), fold.H], (3, 5)
        if way != "there":
            factors = [f.H for f in reversed(factors)]
            passes = (4 if way == "back" else 3, 5)
    op = _Compose(list(reversed(factors)), simple=True)
    assert _checked(0, lib, monkeypatch, factors=factors) is None
    made = _composed.composed(op, torch.device("cpu"))
    assert made.passes == coils * passes[0 if card else 1]


@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("seed", range(3))
def test_the_last_transform_writes_the_zeros_too(seed, axis, d, library, monkeypatch):
    """Samples that no place goes to are written with those that have one, as a way of
    its own, and left alone where the answer is added.  Where a place has no sample
    there is nobody to write some of them, so no such way."""
    lib, *_ = library
    if not lib._name.endswith("lines_on_host.so"):
        pytest.skip("a processor keeps the samples apart")
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    monkeypatch.setattr(_composed, "ZEROS_LISTED", 4)  # images this small
    monkeypatch.setattr(_composed, "BESIDE", {"cpu"})
    host, g = torch.device("cpu"), torch.Generator().manual_seed(seed)
    grid = [(4, 6, 5), (6, 8, 3), (8, 2, 7)][seed]
    grid = grid[axis:]
    many = math.prod(grid[:d])
    places = torch.full((3 * many + seed,), -1)
    places[torch.randperm(len(places), generator=g)[:many]] = torch.arange(many)
    places[(places < 0).nonzero()[: seed * many // 4, 0]] = 0  # some twice
    maps = mr.Coils(torch.randn(3, *grid, dtype=torch.complex64, generator=g), grid)
    for all_reached in (True, False):
        if not all_reached:
            places[places == 0] = -1
        at = [places] if d == 1 else [places // grid[1], places % grid[1]]
        at = torch.stack(at, -1).masked_fill(places[:, None] < 0, -1)
        S = Sampled(at, (3, *grid), len(grid))
        op = _Compose([S, FFT((3, *grid), (1,)), maps], simple=True)
        ways = _composed.ways(op, host, lacking=False)
        some = {n: way for n, way in ways.items() if ">0" in n}
        assert bool(some) == all_reached
        x = torch.randn(grid, dtype=torch.complex64, generator=g)
        want = S(FFT((3, *grid), (1,))(maps(x)))
        assert (want == 0).any()
        for way in some.values():
            out = torch.full_like(want, torch.nan)
            way._apply_native(x, out)
            assert (out - want).abs().max() < 1e-5 * want.abs().max()
            out = torch.ones_like(want)
            way._apply_native(x, out, add=True)
            assert (out - 1 - want).abs().max() < 1e-5 * (1 + want.abs().max())


@pytest.mark.parametrize("coils", [1, 3])
@pytest.mark.parametrize(
    "last",
    [
        *("lines", "planes", "round", "volume", "turned"),
        *(f"short {n}" for n in ("lines", "round", "volume")),
    ],
)
def test_the_last_store_has_a_solvers_sums(last, coils, library, monkeypatch):
    """``q = N p + lam p + rho G^H G p`` and the parts of ``<p, q>`` in one go on a
    card, and nothing of it where the answer is added to an array.  Lines of 4 hold
    fewer entries than their block has threads, each with a sum."""
    lib, *_ = library
    if not lib._name.endswith("lines_on_host.so"):
        pytest.skip("a processor's solvers have loops of their own")
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    g = torch.Generator().manual_seed(coils)
    cplx = lambda *n: torch.randn(n, dtype=torch.complex64, generator=g)  # noqa: E731
    short, last = "short" in last, last.split()[-1]
    whole = (12, 128, 6) if short else (12, 128, 18)
    grid = whole if last == "volume" else (4, 4, 10) if short else (6, 8, 10)
    axes = {"round": (2,), "volume": (1, 2, 3), "turned": (1, 2)}.get(last, (1, 3))
    maps = mr.Coils(cplx(coils, *grid), grid)
    F, W = FFT((coils, *grid), axes), Multiply(cplx(*grid), (coils, *grid))
    op = _Compose([maps.H, F.H, W, F, maps], simple=True)
    way = None
    if last == "turned":  # a plane's sums go with the way back to where it belongs
        ways = _composed.ways(op, torch.device("cpu"), lacking=False)
        way = next(n for n in ways if n.endswith("turned 8"))
    made = _composed.composed(op, torch.device("cpu"), way)
    assert made.passes == coils * (1 if last == "round" else 3)
    _card_is(lib, 4 if last == "planes" else 2)  # half full, or too few blocks for it
    p, lam, rho, times = cplx(*grid), 0.3, 0.7, (1.0, 0.5, 2.0)
    want = made._apply_native(p) + lam * p
    for d, t in enumerate(times):
        want += rho * t * (2 * p - p.roll(1, d) - p.roll(-1, d))
    near = _native.Grid(3, grid, (grid[1] * grid[2], grid[2], 1), times)
    parts = torch.zeros(7, dtype=torch.float64)
    ends = _native.Ends(p=p.data_ptr(), parts=parts.data_ptr(), lam=lam)
    ends.size, ends.count, ends.rho = p.numel(), len(parts), rho
    ends.grid = ctypes.addressof(near)
    lib.mrlang_lines_ends(ctypes.byref(ends))
    q = made._apply_native(p)
    assert ends.done == 1 and ends.knows == 1
    assert (q - want).abs().max() < 1e-5 * want.abs().max()
    sums = torch.vdot(p.flatten(), want.flatten()).real
    assert float(parts.sum()) == pytest.approx(float(sums), rel=1e-5)
    ends.done = 0
    lib.mrlang_lines_ends(ctypes.byref(ends))
    made._apply_native(p, q, add=True)
    assert ends.done == 0


def _composed_step(device, coils, monkeypatch):
    """Take a proximal step in the last launch, after reducing the coils.
    Use the same fixed inputs and an independent NumPy transform on either card."""
    lib = _composed._library(device)
    assert lib is not None
    grid, g = (6, 8, 10), torch.Generator().manual_seed(coils)

    def cplx(*n):
        return torch.randn(n, dtype=torch.complex64, generator=g)

    shape = (coils, *grid)
    m, w = cplx(*shape), cplx(*grid).abs()
    x, b = cplx(*grid), cplx(*grid)
    storage = torch.bfloat16 if coils > 1 else None

    def product(where, axes):
        maps = mr.Coils(m.to(where), grid, storage=storage)
        F, W = FFT(shape, axes), Multiply(w.to(where), shape)
        return _Compose([maps.H, F.H, W, F, maps], simple=True)

    def expected(axes):
        y = x.cdouble()
        for f in reversed(product("cpu", axes)._factors()):
            y = applied(f, y)
        return y

    def run(made, take, want, *, add=False, short=False, **prior):
        z, rhs = x.to(device).clone(), b.to(device)
        out = torch.full_like(z, 7)
        ends = _native.Ends(
            p=z.data_ptr(),
            entries=z.numel() - int(short),
            b=rhs.data_ptr(),
            of_p=0.9,
            of_answer=-0.3,
            of_b=0.3,
            **prior,
        )
        lib.mrlang_lines_ends(ctypes.byref(ends))
        try:
            made._apply_native(z, out, add=add)
        finally:
            lib.mrlang_lines_forget()
        assert bool(ends.done) == take
        if not take:
            assert torch.equal(z.cpu(), x)
        got = z if take else out
        torch.testing.assert_close(got.cpu().cdouble(), want, rtol=2e-5, atol=2e-5)

    monkeypatch.setenv("MRLANG_STEP_INSIDE", "1")
    axes = (1, 3)
    ways = _composed.ways(product(device, axes), device, lacking=False)
    made = next(w for n, w in ways.items() if n.endswith("launches 1"))
    y = expected(axes)
    v = 0.9 * x.cdouble() - 0.3 * y + 0.3 * b.cdouble()
    a, d = v.real, v.imag
    run(made, True, v)
    run(made, True, v * (1 - 0.8 / v.abs().clamp(min=0.8)), then=1, by=0.8)
    run(made, True, v * 0.25, then=2, by=0.25)
    run(made, True, torch.complex(a.clamp(min=0), d.clamp(min=0)), then=3)
    run(made, True, torch.complex(a.clamp(min=0.1), 0 * d), then=4, by=0.1)
    run(
        made,
        True,
        torch.complex(a.clamp(-0.5, 0.7), d.clamp(-0.5, 0.7)),
        then=5,
        by=-0.5,
        high=0.7,
    )
    if coils > 1:
        together = next(w for n, w in ways.items() if n.endswith(f"launches {coils}"))
        run(together, True, v * 0.25, then=2, by=0.25)
    run(made, False, y + 7, add=True)
    run(made, False, y, short=True)
    # This one-launch product may still be reading the input.
    single = _composed.composed(product(device, (2,)), device)
    assert single.passes == coils
    run(single, False, expected((2,)))
    for value in ("0", "10", "yes", ""):
        monkeypatch.setenv("MRLANG_STEP_INSIDE", value)
        run(made, False, y)
    monkeypatch.delenv("MRLANG_STEP_INSIDE")
    run(made, False, y)

    # The physical solver goes through the native Lines ABI. Compare the
    # whole accelerated iteration with a separate product and proximal pass.
    if device.type == "cuda":
        assert made.in_loop is not None

        def solve():
            params = mr.priors.L1(1.0), x.to(device), [(0.01, 0.001)] * 6
            return _loops.fista(
                made, b.to(device), *params, 0.0, 2, (1.0, 1.0, 4.0), None
            )[0]

        separate = solve()
        monkeypatch.setenv("MRLANG_STEP_INSIDE", "1")
        torch.testing.assert_close(solve(), separate, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("coils", [1, 3])
def test_composed_step_on_host(library, monkeypatch, coils):
    lib, *_ = library
    if not lib._name.endswith("lines_on_host.so"):
        pytest.skip("a processor's solvers have loops of their own")
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    _card_is(lib, 2)
    _composed_step(torch.device("cpu"), coils, monkeypatch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
@pytest.mark.parametrize("coils", [1, 3])
def test_composed_step_on_card(monkeypatch, coils):
    _composed_step(torch.device("cuda", 0), coils, monkeypatch)


def test_a_solvers_loop_starts_the_passes_itself(library, monkeypatch):
    """On a card: no call of Python in an iteration, with the same iterates."""
    lib, *_ = library
    if not lib._name.endswith("lines_on_host.so"):
        pytest.skip("on a processor they are a line kernel")
    if _runtime.solver_library("cpu") is None:
        pytest.skip("the solvers are not built")
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    monkeypatch.setattr(_runtime, "line_libraries", lambda: (lib,))
    g = torch.Generator().manual_seed(5)
    cplx = lambda *n: torch.randn(n, dtype=torch.complex64, generator=g)  # noqa: E731
    grid = (6, 8, 10)
    maps, F = mr.Coils(cplx(2, *grid), grid), FFT((2, *grid), (1, 3))
    W = Multiply(torch.rand(grid, generator=g), (2, *grid))
    op = _Compose([maps.H, F.H, W, F, maps], simple=True)
    made = _composed.composed(op, torch.device("cpu"))
    seen, ran = [], []

    class Seen(_native.Program):
        def struct(self):
            seen.append([s.kind for s in self.steps])
            assert self.native
            return super().struct()

    b = cplx(*grid)
    settings = dict(lam=0.4, iters=6, tol=0.0)
    want = mr.cg(lambda x: made._apply_native(x), b, **settings)
    monkeypatch.setattr(_native, "Program", Seen)
    monkeypatch.setattr(
        _composed.Composed, "_apply_native", lambda self, *_: ran.append(self)
    )
    before = _runtime.LINE_CALLS["fused"]
    got = mr.cg(made, b, **settings)
    assert seen == [[_native.LINES]] and not ran
    assert _runtime.LINE_CALLS["fused"] - before == 6
    assert (got - want).norm() <= 1e-6 * want.norm()


def test_a_last_pass_that_folds_leaves_the_sums_to_the_solver(library, monkeypatch):
    """Its kernel has none, and says so."""
    lib, *_ = library
    if not lib._name.endswith("lines_on_host.so"):
        pytest.skip("a processor's solvers have loops of their own")
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    g, shape = torch.Generator().manual_seed(3), (2, 12, 9)
    onto = torch.randperm(12, generator=g)[:, None]
    p, w = torch.randn(2, *shape, dtype=torch.complex64, generator=g)
    phases = torch.randn(12, dtype=torch.complex64, generator=g)
    F = [Fold(onto, phases, (12,), shape, 1), FFT(shape, (1,)), Multiply(w, shape)]
    op = _Compose(list(reversed(F)), simple=True)
    made = _composed.composed(op, torch.device("cpu"))
    assert made.passes == 1
    want, parts = made._apply_native(p), torch.zeros(7, dtype=torch.float64)
    ends = _native.Ends(p=p.data_ptr(), parts=parts.data_ptr(), lam=0.3)
    ends.size, ends.count = p.numel(), len(parts)
    lib.mrlang_lines_ends(ctypes.byref(ends))
    assert torch.equal(made._apply_native(p), want)
    assert ends.done == 0 and not parts.any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
@pytest.mark.parametrize("n", [64, 192])
def test_conjugate_gradients_leave_their_sums_to_the_passes(n, monkeypatch):
    g, grid = torch.Generator("cuda").manual_seed(n), (n, n, n)
    cplx = lambda *n: torch.randn(  # noqa: E731
        n, dtype=torch.complex64, generator=g, device="cuda"
    )
    maps, shape = mr.Coils(cplx(4, *grid), grid), (4, *grid)
    F = FFT(shape, (1, 2, 3))
    W = Multiply(torch.rand(grid, generator=g, device="cuda"), shape)
    op = _Compose([maps.H, F.H, W, F, maps], simple=True)
    normal, b = _composed.composed(op, torch.device("cuda", 0)), cplx(*grid)
    assert isinstance(normal, _composed.Composed)
    programs, struct = [], _native.Program.struct

    def seen(self):
        programs.append(self)
        return struct(self)

    def without(self):
        self.ends = None
        return struct(self)

    monkeypatch.setattr(_native.Program, "struct", seen)
    got = _loops.cg(normal, b, 0.1, None, 6, 0.0, 1)
    (program,) = programs
    assert program.native and program.ends.done  # of the last product
    monkeypatch.setattr(_native.Program, "struct", without)
    want = _loops.cg(normal, b, 0.1, None, 6, 0.0, 1)
    assert (got - want).norm() < 1e-5 * want.norm()


#: Why a product may have no passes.
REFUSED = (
    "a matrix across too many images",
    "images that do not lie at equal distances",
    "sums and copies of images in turns",
    "a length that the transform does not take",
    "an empty array",
    "the spatial axes are taken apart",
    "a part of an image that goes round",
    "a part of the samples",
    "terms that are not alike",
    "a matrix along a spatial axis",
    "a part of an image that becomes real",
    "Sampled is no factor of passes",  # of more than eight axes
    "Sampled.H is no factor of passes",
)


def _images_behind(seed, longest):
    """Transforms along one or two axes with one to three axes of images behind them,
    along which some weights are alike and some are not."""
    r, g = random.Random(seed), torch.Generator().manual_seed(seed)
    cplx = functools.partial(torch.randn, dtype=torch.complex64, generator=g)
    lengths = [n for n in (2, 3, 4, 6, 8, 12) if n <= longest]
    grid = [r.choice(lengths) for _ in range(r.choice([1, 2]))]
    behind = [r.choice([1, 2, 3, 5]) for _ in range(r.choice([1, 2, 2, 3]))]
    images, out = r.randint(1, 4), []

    def spread():
        """The last axes: all of their own, all alike, or alike along the last few."""
        n = r.randint(0, len(behind))
        return behind[:n] + [1] * (len(behind) - n)

    if r.random() < 0.4:
        out.append(mr.RealPart((images, *grid, *behind), r.randint(0, images)))
    if r.random() < 0.6:
        many = r.randint(1, 4)
        w = cplx(many, images, *grid, *spread()).expand(many, images, *grid, *behind)
        out.append(mr.Mix(w, (images, *grid, *behind), axis=0))
        images = many
    shape = (images, *grid, *behind)
    out.append(mr.Diagonal(cplx(r.choice([1, images]), *grid, *spread()), shape))
    axes = tuple(range(1, 1 + len(grid)))
    if r.random() < 0.4:
        wide = (images, *(n + 2 * r.randint(0, 2) for n in grid), *behind)
        out.append(Pad(shape, wide))
        shape = wide
    out.append(FFT(shape, axes=axes, centred=r.random() < 0.5))
    kept = torch.rand(*shape[1 : 1 + len(grid)], *spread(), generator=g) < 0.7
    out.append(mr.Diagonal(kept.float(), shape))
    if (way := r.randrange(3)) == 1:
        return [f.H for f in reversed(out)]
    return out if way == 0 else [*out, *(f.H for f in reversed(out))]


@pytest.mark.parametrize("some", range(4))
def test_images_behind_what_is_transformed(some, library, monkeypatch):
    """The axes behind are one to the passes, where no factor tells them apart."""
    lib, most, longest = library
    refused = [
        _checked(seed, lib, monkeypatch, factors=_images_behind(seed, longest))
        for seed in range(some, most, 4)
    ]
    refused = [why for why in refused if why is not None]
    # Of two axes in the middle and three behind some have no two to join.
    assert set(refused) <= {"transforms along more than three axes"}, refused
    assert len(refused) < 0.3 * most / 4 + 3, refused


@pytest.mark.parametrize("some", range(4))
def test_random_products_are_their_factors_written_out(some, library, monkeypatch):
    lib, most, longest = library
    seeds = range(some, most, 4)
    refused = [_checked(seed, lib, monkeypatch, longest) for seed in seeds]
    refused = [why for why in refused if why is not None]
    assert set(refused) <= set(REFUSED), refused
    assert len(refused) < 0.3 * most / 4 + 3, refused


@pytest.mark.parametrize("seed, longest", [(17, 24), (101201, 24), (200188, 60)])
def test_passes_that_a_thread_takes_together(seed, longest, library, monkeypatch):
    """Arrays that share memory, one after the other, and rows with others between."""
    if library[1] == 40:
        pytest.skip("a card takes a pass after the other")
    assert _checked(seed, library[0], monkeypatch, longest) is None


def test_concurrent_first_use_of_joined_passes(library, monkeypatch, one_thread):
    """Callers share the plan and weights, with their own inputs and destinations.
    Check the first and next use for both fused and separate matrix passes."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    lib, many, _ = library
    if many == 40:
        pytest.skip("the processor joins transforms")
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    grid = (8, 12, 16)
    g = torch.Generator().manual_seed(641)
    rand = functools.partial(torch.randn, dtype=torch.complex64, generator=g)
    maps = rand(6, 1, *grid)
    shape = (3, *grid)
    C = mr.Coils(maps, shape)
    F = FFT(C.oshape, (2, 3, 4), centered=False)
    m = rand(3, 3, *grid)
    m = (m + m.transpose(0, 1).conj()) / 2
    w = torch.stack([m[i, j] for j in range(3) for i in range(j + 1)])
    H = mr.Mix(w, C.oshape, 1, packed=True)
    op = _Compose([C.H, F.H, H, F, C], simple=True)
    ways = _composed.ways(op, torch.device("cpu"), lacking=False)
    assert any(" inner " in name for name in ways)
    assert any(" matrix=" in name for name in ways)
    workers = 4
    args = []
    for _ in range(workers):
        x, start = rand(shape), rand(shape)
        want = x.cdouble()
        for factor in reversed(op._factors()):
            want = applied(factor, want)
        args.append((x, start, want))

    ready = Barrier(workers, timeout=30)

    def call(plan, x, start, want, add):
        src, dst = x.clone(), start.clone()
        ready.wait()
        got = plan._apply_native(src, dst, add=add)
        assert torch.equal(src, x)
        error = got - want - (start if add else 0)
        assert error.abs().max() < 3e-5 * want.abs().max()

    with ThreadPoolExecutor(workers, initializer=torch.init_num_threads) as pool:
        for plan in ways.values():
            for turn in range(2):
                calls = [
                    pool.submit(call, plan, *arg, (i + turn) % 2 == 0)
                    for i, arg in enumerate(args)
                ]
                for job in calls:
                    job.result()


def _as_on_a_card(told):
    """What reads and spreads samples as a card's kernels do (samples.h), from a
    processor's, which only write: with weights, and adding to what is there."""
    place, whole = ctypes.c_void_p, ctypes.c_int64
    Gather = ctypes.CFUNCTYPE(
        *(ctypes.c_int, place, place, place, whole, place, place, ctypes.c_int, place)
    )
    Spread = ctypes.CFUNCTYPE(
        *(ctypes.c_int, place, place, place, whole, place, place, place)
    )
    reads, spreads = Gather(told.gather), Spread(told.spread)
    size = math.prod(told.size)

    def there(at, n):
        given = (ctypes.c_float * (2 * n)).from_address(at)
        return torch.view_as_complex(torch.frombuffer(given, dtype=torch.float32).view(n, 2))  # fmt: skip # noqa: E501

    def weights(w, row, each):
        out = torch.ones(told.count, dtype=torch.complex64)
        if w:
            out *= there(w, told.count)
        if row:
            out *= there(row, -(-told.count // each)).repeat_interleave(each)[: told.count]  # fmt: skip # noqa: E501
        return out

    def gather(_, w, row, each, grid, samples, add, stream):
        found = torch.empty(told.count, dtype=torch.complex64)
        bad = reads(told.self, None, None, 1, grid, found.data_ptr(), 0, None)
        to = there(samples, told.count)
        to.copy_(found * weights(w, row, each) + (to if add else 0))
        return bad

    def spread(_, w, row, each, samples, grid, stream):
        given = there(samples, told.count) * weights(w, row, each).conj()
        found = torch.empty(size, dtype=torch.complex64)
        bad = spreads(told.self, None, None, 1, given.data_ptr(), found.data_ptr(), None)  # fmt: skip # noqa: E501
        there(grid, size).add_(found)
        return bad

    told.kept = Gather(gather), Spread(spread)
    told.gather, told.spread = (ctypes.cast(f, place).value for f in told.kept)


@pytest.fixture
def off_grid(library, monkeypatch):
    """The samples of products off the grid, read and spread as the library asks."""
    if library[2] != 10:
        return
    made = _nufft._Centred.__init__

    def init(self, points):
        made(self, points)
        _as_on_a_card(self.told)

    monkeypatch.setattr(_nufft._Centred, "__init__", init)


@pytest.mark.parametrize("some", range(4))
def test_random_products_with_samples_off_the_grid(
    some, library, off_grid, monkeypatch
):
    lib, _, longest = library
    why, names, many = [], set(), 60 if longest > 10 else 15
    for seed in range(7000 + many * some, 7000 + many * (some + 1)):
        factors = drawn(seed, min(longest, 12), off=True)
        if not any(type(_plain(f)[0]) is mr.NUFFT for f in factors):
            continue
        why.append(_checked(seed, lib, monkeypatch, factors=factors, off=5.0))
        if why[-1] is None:
            op = _Compose(list(reversed(factors)), simple=True)
            for way in _composed.ways(op, torch.device("cpu"), lacking=False):
                names.add(way.rpartition(" / ")[2].split(" ")[0])
                given = {"factors": factors, "way": way, "off": 5.0}
                assert _checked(seed, lib, monkeypatch, **given) is None
    # The others have grids of one axis and of more, which are several kernels.
    assert why.count(None) >= len(why) // 3, why
    assert longest == 10 or len(names) > 1, names


@pytest.mark.parametrize("some", range(4))
def test_random_products_of_odd_lengths(some, library, monkeypatch):
    lib, most, longest = library
    given = [drawn(20_000 + s, longest, odd=True) for s in range(some, most, 4)]
    refused = [_checked(len(f), lib, monkeypatch, factors=f) for f in given]
    assert sum(why is not None for why in refused) < 0.4 * most / 4 + 3, refused


@pytest.mark.parametrize("n", [3, 11, 21, 27, 45, 75, 105, 31, 341])
@pytest.mark.parametrize("axis", [1, 2, 3])
def test_a_transform_of_odd_length(axis, n, library, monkeypatch):
    """One way, there and back, over the array and between two others."""
    lib, *_ = library
    grid = [4, 6, 8]
    grid[axis - 1] = n
    shape, g = (2, *grid), torch.Generator().manual_seed(n)
    for centred in (False, True):
        F = FFT(shape, (axis,), centred=centred)
        W = Multiply(torch.randn(*grid, dtype=torch.complex64, generator=g), shape)
        for factors in ([F], [F.H], [F, W, F.H], [W, F, W]):
            assert _checked(n, lib, monkeypatch, factors=factors) is None


@pytest.mark.parametrize("some", range(4))
def test_a_basis_between_transforms_of_planes(some, library, monkeypatch):
    """The planes of all coefficients at once on a processor, with a matrix at each
    frequency: packed, shared by some, or a basis there and back."""
    lib, many, _ = library
    for seed in range(100 * some, 100 * some + many // 10):
        r, g = random.Random(seed), torch.Generator().manual_seed(seed)
        cplx = functools.partial(torch.randn, dtype=torch.complex64, generator=g)
        rank, coils = r.randint(1, 6), r.choice([1, 2, 3])
        image = (r.choice([1, 3, 8]), *(r.choice([4, 6, 8, 12]) for _ in "yx"))
        lead = (coils, rank, *image)
        A = [mr.Coils(cplx(coils, 1, *image), (rank, *image))]
        A.append(FFT(lead, r.choice([(3, 4), (2, 3, 4)]), centered=r.random() < 0.5))
        back = [f.H for f in reversed(A)]
        if r.random() < 0.6:
            at = r.choice([image, image[1:]])
            w = cplx(rank * (rank + 1) // 2, *at)
            w = r.choice([w, w.real.contiguous(), w.real.to(torch.bfloat16)])
            factors = [*A, mr.Mix(w, lead, 1, packed=True), *back]
        else:
            w = cplx(r.randint(1, 7), rank)
            M = mr.Mix(r.choice([w, w.real.contiguous()]), lead, 1)
            factors = [*A, M, mr.Diagonal(cplx(*image), M.oshape), M.H, *back]
        assert _checked(seed, lib, monkeypatch, factors=factors) is None


@pytest.mark.parametrize("some", range(4))
def test_a_signal_model_inside_an_encoding(some, library, monkeypatch):
    """A matrix for every voxel from tissue parameters, of which the first ones alone
    are real and have the amplitude: alone or before coils and transforms, there, back
    and both, in several of the ways there are."""
    lib, many, _ = library
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    for seed in range(100 * some, 100 * some + many // 10):
        r, g = random.Random(seed), torch.Generator().manual_seed(seed)
        cplx = functools.partial(torch.randn, dtype=torch.complex64, generator=g)
        n = [r.choice([2, 3, 4, 5, 6, 8]) for _ in range(r.choice([2, 3]))]
        unknowns, echoes, coils = r.randint(1, 5), r.randint(1, 5), r.randint(1, 4)
        w = cplx(echoes, unknowns, *n)
        w = r.choice([w, w.real.contiguous(), w.real.to(torch.bfloat16)])
        amplitude = r.choice([None, cplx(*n), cplx(n[-1])])
        R = RealPart((unknowns, *n), r.randint(0, unknowns), amplitude)
        J = [R, mr.Mix(w, (unknowns, *n), 0)]
        full, axes = (coils, echoes, *n), tuple(range(2, 2 + len(n)))
        E = [mr.Coils(cplx(coils, 1, *n), (echoes, *n))]
        E.append(FFT(full, axes, centered=r.random() < 0.5))
        if r.random() < 0.6:
            E.append(mr.Diagonal(torch.rand(*n, generator=g), full))
        there = r.choice([J, [*J, *E], [*J, *E]])
        back = [f.H for f in reversed(there)]
        factors = r.choice([there, back, [*there, *back]])
        op = _Compose(list(reversed(factors)), simple=True)
        ways = _composed.ways(op, torch.device("cpu"))
        assert ways, seed
        for way in [None, *r.sample(sorted(ways), min(3, len(ways)))]:
            why = _checked(seed, lib, monkeypatch, factors=factors, way=way)
            assert way is not None or why is None, (seed, why)


@pytest.mark.parametrize("some", range(4))
def test_transforms_with_nothing_between_them(some, library, monkeypatch):
    """Volumes and planes by one call of a processor's library: there, back and both
    ways, with weights or a real part between them, alike along some axes, for coils
    that add to one image or have one of their own, with zeros around the image."""
    lib, many, _ = library
    for seed in range(100 * some, 100 * some + many // 10):
        r, g = random.Random(seed), torch.Generator().manual_seed(seed)
        cplx = functools.partial(torch.randn, dtype=torch.complex64, generator=g)
        coils, n = (
            r.randint(1, 9),
            [r.choice([1, 2, 4, 6, 8, 9, 12, 16]) for _ in "zyx"],
        )
        grid = [m + r.choice([0, 0, 0, 2, m]) if m > 1 else m for m in n]
        lead, full = (coils, *n), (coils, *grid)
        axes = r.choice([(1, 2, 3), (1, 2, 3), (1, 2), (2, 3), (1, 3)])
        A = [mr.Coils(cplx(*lead), tuple(n))] if r.random() < 0.8 else []
        A += [Pad(lead, full)] if lead != full else []
        A.append(FFT(full, axes, centered=r.random() < 0.5))
        alike = [1 if r.random() < 0.4 else m for m in grid]
        weight = mr.Diagonal(r.choice([cplx, torch.rand])(*alike), full)
        between = r.choice([[weight], [RealPart(full, 1)], [weight, RealPart(full, 1)]])
        way = r.choice(["there", "back", "both", "both"])
        if way != "both":
            between = [weight] if r.random() < 0.7 else []
        there, back = [*A, *between], [*between, *(f.H for f in reversed(A))]
        factors = {"there": there, "back": back}.get(way, [*A, *back])
        if len(factors) > 1:
            _checked(seed, lib, monkeypatch, factors=factors)


@pytest.mark.parametrize("grid", [(48, 128, 128), (12, 256, 192), (20, 90, 300)])
def test_large_volumes_alike_along_rows(grid, library, monkeypatch):
    """Too large for a core's cache at once: some places of the rows at a time, each of
    them a plane of its own that is turned to lie in one piece."""
    if library[1] < 100:
        pytest.skip("a card's threads one by one take minutes")
    g = torch.Generator().manual_seed(sum(grid))
    cplx = functools.partial(torch.randn, dtype=torch.complex64, generator=g)
    lead = (3, *grid)
    A = [mr.Coils(cplx(*lead), grid), FFT(lead, (1, 2))]
    weight = mr.Diagonal(torch.rand(*grid[:2], 1, generator=g), lead)
    factors = [*A, weight, *(f.H for f in reversed(A))]
    assert _checked(1, library[0], monkeypatch, factors=factors) is None


@pytest.mark.parametrize("way", ["there", "back", "normal", "partial"])
@pytest.mark.parametrize("by", [(1, 4), (2, 2), (3, 2), (4, 1)])
def test_coils_of_a_regular_pattern(by, way, library, monkeypatch):
    """Coils that fold: each is taken whole by a thread and adds in its order, and with
    weights on part of the lines all coils go through one place of an axis together."""
    if library[1] < 100:
        pytest.skip("a card's threads one by one take minutes")
    g = torch.Generator().manual_seed(4 * by[0] + by[1])
    cplx = functools.partial(torch.randn, dtype=torch.complex64, generator=g)
    short = (24 // by[0], 48 // by[1])
    grid, lead = (24, 48, 40), (5, 24, 48, 40)
    there = [torch.arange(n) % m for n, m in zip(grid, short, strict=False)]
    onto = torch.stack(torch.meshgrid(*there, indexing="ij"), -1)
    fold = Fold(onto, cplx(*grid[:2]), short, lead, 1)
    folded = (5, *short, 40)
    A = [mr.Coils(cplx(*lead), grid), fold, FFT(folded, (1, 2))]
    lines = (torch.arange(short[0]) < 3 * short[0] // 4).float().reshape(-1, 1, 1)
    weight = [mr.Diagonal(lines, folded)] if way == "partial" else []
    back = [f.H for f in reversed(A)]
    factors = {"there": A, "back": back}.get(way, [*A, *weight, *back])
    assert _checked(1, library[0], monkeypatch, factors=factors) is None


@pytest.mark.parametrize("rank, frames", [(5, 70), (20, 33), (64, 100), (70, 90)])
@pytest.mark.parametrize(
    "what", ["there", "back", "normal", "packed", "summed", "both"]
)
def test_matrices_across_many_images(what, rank, frames, library, monkeypatch):
    """More coefficients than a thread of a card holds in its registers, and as many
    frames as a basis has."""
    n, g = (3, 2, 6), torch.Generator().manual_seed(rank)
    cplx = lambda *s: torch.randn(s, dtype=torch.complex64, generator=g)  # noqa: E731
    coils, onto = (2, rank, *n), (2, frames, *n)
    F = [mr.Coils(cplx(2, 1, *n), (rank, *n)), FFT(coils, (3, 4))]
    if what == "packed":
        w = cplx(rank * (rank + 1) // 2, *n)
        for i in range(rank):
            w[i + i * (i + 1) // 2].imag = 0
        factors = [*F, mr.Mix(w, coils, 1, packed=True), *(f.H for f in reversed(F))]
    else:
        if what in (
            "summed",
            "both",
        ):  # one image that all coefficients have, each its own way
            F = [mr.Multiply(cplx(2, rank, *n), n)]
        factors = [*F, mr.Mix(cplx(frames, rank), coils, 1)]
        factors.append(mr.Diagonal(cplx(frames, *n[:2], 1), onto))
        if what in ("back", "summed"):
            factors = [f.H for f in reversed(factors)]
        elif what in ("normal", "both"):
            factors += [f.H for f in reversed(factors)]
    many = rank > 64 and what == "packed"  # it holds them
    refused = "a matrix across too many images" if many else None
    assert _checked(rank, library[0], monkeypatch, factors=factors) == refused


@pytest.mark.parametrize("rank", range(2, 10))
@pytest.mark.parametrize("n", [(4, 10, 14), (3, 6, 9)])
def test_a_hermitian_matrix_at_every_frequency(n, rank, library, monkeypatch):
    """A few images in one trip, more a row at a time; rows no register divides."""
    g = torch.Generator().manual_seed(rank)
    cplx = functools.partial(torch.randn, dtype=torch.complex64, generator=g)
    lead = (3, rank, *n)
    A = [mr.Coils(cplx(3, 1, *n), (rank, *n)), FFT(lead, (3, 4))]
    M = mr.Mix(cplx(rank * (rank + 1) // 2, *n), lead, 1, packed=True)
    factors = [*A, M, *(f.H for f in reversed(A))]
    assert _checked(rank, library[0], monkeypatch, factors=factors) is None


@pytest.mark.parametrize(
    "shape, order",
    [((1, 5, 1, 6, 8), (1, 2, 0, 3, 4)), ((4, 1, 1, 6, 8), (1, 2, 0, 3, 4))]
    + [((3, 5, 1, 6, 8), (1, 2, 0, 3, 4)), ((3, 1, 5, 6, 8), (2, 1, 0, 3, 4))],
)
def test_axes_of_one_entry_may_cross_the_grid(shape, order, library, monkeypatch):
    """They are all alike, wherever an order puts them."""
    move = Permute(shape, order)
    lead = (math.prod(shape[:3]), 1, 6, 8)
    factors = [move, Reshape(lead, move.oshape), FFT(lead, (2, 3))]
    assert _checked(1, library[0], monkeypatch, factors=factors) is None
    factors = [FFT(lead, (2, 3)), Reshape(shape, lead), move]
    assert _checked(2, library[0], monkeypatch, factors=factors) is None


@pytest.mark.parametrize("rank", [2, 3, 4, 5])
def test_packed_rows_across_register_boundaries(rank, library, monkeypatch):
    """Eight complex places fit an AVX-512 register. Cross that boundary on
    unaligned runs, then compare the same product with zeros in the gaps."""
    lib, many, _ = library
    if many == 40:
        pytest.skip("processor register widths")
    g = torch.Generator().manual_seed(rank)
    shape = (rank, 8, 24)
    w = torch.randn(
        rank * (rank + 1) // 2, *shape[1:], dtype=torch.complex64, generator=g
    )
    for i in range(rank):
        w[i + i * (i + 1) // 2].imag.zero_()
    first = torch.tensor([1, 0, 3, 1, 5, 2, 1, 19])
    lengths = torch.tensor([0, 7, 8, 9, 15, 16, 17, 13])
    places = run_places(first, lengths)
    kept = mr.Mix(keep_runs(w, places), shape, packed=True, places=places, runs=True)
    mask = (torch.arange(shape[-1]) - first[:, None]) % shape[-1] < lengths[:, None]
    full = mr.Mix(w * mask, shape, packed=True)
    fft = FFT(shape, (1,))
    for matrix in (kept, full):
        assert _checked(rank, lib, monkeypatch, factors=[fft, matrix, fft.H]) is None


def test_a_matrix_long_on_both_sides_is_not_in_place(library, monkeypatch):
    """Its rows go a part at a time, each from all images."""
    g, lead = torch.Generator().manual_seed(1), (70, 6, 8)
    w = torch.randn(70, 70, dtype=torch.complex64, generator=g)
    factors = [FFT(lead, (1,)), mr.Mix(w, lead), FFT(lead, (1,)).H]
    assert _checked(1, library[0], monkeypatch, factors=factors) is None


@pytest.mark.parametrize("way", ["A", "A.H", "A.H A", "A.H A, 3 images"])
def test_coils_go_through_a_launch_together(way, library, monkeypatch):
    """A card is given each pass of all coils at once, also where they add up."""
    n, g = (8, 10, 8), torch.Generator().manual_seed(3)
    cplx = lambda *s: torch.randn(s, dtype=torch.complex64, generator=g)  # noqa: E731
    images, coils = (3, *n) if "3" in way else (1, *n), 5
    lead = (coils, *images)
    A = [
        mr.Diagonal(cplx(*n), images),
        mr.Coils(cplx(coils, 1, *n), images),
        FFT(lead, (2, 3, 4)),
        mr.Diagonal(cplx(*n), lead),
    ]
    back = [f.H for f in reversed(A)]
    factors = {"A": A, "A.H": back}.get(way, A + back)
    assert _checked(3, library[0], monkeypatch, factors=factors) is None
    op = _Compose(list(reversed(factors)), simple=True)
    made = _composed.composed(op, torch.device("cpu"))
    card = library[1] == 40
    assert made.parts == coils * images[0]
    assert made.passes >= made.parts * (3 if way in ("A", "A.H") else 5)
    # Images lie behind each other coil by coil: the coils of an image do not follow
    # one another in the plan, and a launch has the images of a coil.
    groups = (1 if images[0] == 1 else coils) if card else made.parts
    assert made.launches == made.passes // made.parts * groups
    assert made.moved > 8 * 2 * made.passes * 640 // 2


def _sheared(seed, longest):
    """Transforms with a phase that follows from the place between them and back, along
    any axes one after the other, between weights, for one image or several."""
    r, g = random.Random(seed), torch.Generator().manual_seed(seed)
    sizes = [n for n in (1, 2, 4, 5, 8, 9, 10, 12, 16, 24) if n <= longest]
    grid = [r.choice(sizes) for _ in range(3)]
    images = r.choice([(), (), (1,), (3,), (2, 2)])
    shape = (*images, *grid)
    w = lambda *n: torch.randn(*n, dtype=torch.complex64, generator=g)  # noqa: E731
    there = [mr.Diagonal(w(*grid), shape)] if r.random() < 0.3 else []
    for _ in range(r.randint(1, 5)):
        axis = len(shape) - 1 - r.randrange(3)
        own = images[-1:] if images and r.random() < 0.6 else ()
        numbers = torch.randn(*own, 3, dtype=torch.float64, generator=g)
        F = FFT(shape, (axis,), centered=r.random() < 0.3 and shape[axis] % 2 == 0)
        ramp = Ramp(shape, numbers * torch.tensor([0.1, 0.1, 2.0]), axis)
        there += [F, ramp.H if r.random() < 0.3 else ramp, F.H]
    if r.random() < 0.3:
        there.append(mr.Diagonal(w(*grid), shape).H)
    return [f.H for f in reversed(there)] if r.random() < 0.3 else there


@pytest.mark.parametrize("some", range(4))
def test_phases_that_follow_from_the_place(some, library, monkeypatch):
    lib, most, longest = library
    for seed in range(some * most // 4, (some + 1) * most // 4):
        factors = _sheared(seed, longest)
        refused = _checked(seed, lib, monkeypatch, factors=factors)
        assert refused in (None, "a length that the transform does not take"), seed


@pytest.mark.parametrize("coils", [0, 1, 3])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_phases_where_a_thread_has_some_places(axis, coils, library, monkeypatch):
    """Of the axis that they belong to as well: it begins at another frequency then."""
    lead = (coils,) if coils else ()
    shape = (*lead, 6, 8, 12) if library[1] > 40 else (*lead, 4, 6, 8)
    F = FFT(shape, tuple(len(lead) + d for d in range(3)), centered=False)
    numbers = torch.tensor([0.03, 0.04, 1.3], dtype=torch.float64)
    ramp = Ramp(shape, numbers, len(lead) + axis)
    # What a card's kernels cannot do they say.
    beside = "phases that follow from the place, beside other weights"
    may = (None,) if library[1] > 40 else (None, beside)
    for factors in ([F, ramp], [ramp, F.H], [F, ramp, F.H]):
        assert _checked(1, library[0], monkeypatch, factors=factors) in may


@pytest.mark.parametrize("back", [False, True])
def test_weights_that_are_told_with_every_run(back, library, monkeypatch):
    """The same passes with other numbers and arrays, in no more memory than an image
    where they may write over what they read."""
    lib, grid, K = library[0], (4, 6, 9), 3
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    g = torch.Generator().manual_seed(3)
    w = lambda *n: torch.randn(*n, dtype=torch.complex64, generator=g)  # noqa: E731

    def factors(row, phase, numbers):
        out = [mr.Mix(row, (K, *grid)), Reshape(grid, (1, *grid))]
        out.append(Multiply(phase, grid))
        for axis, k in zip((2, 1, 0), numbers, strict=True):
            F = FFT(grid, (axis,), centered=False)
            out += [F, Ramp(grid, k, axis), F.H]
        return _Compose([f.H for f in out] if back else out[::-1], simple=True)

    given = [
        torch.empty(n, dtype=torch.complex64, device="meta") for n in ((1, K), grid)
    ]
    told = factors(*given, torch.zeros(3, 3, dtype=torch.float64))
    made = _composed.composed(told, torch.device("cpu"))
    for _ in range(3):
        row, phase = w(1, K), w(*grid)
        numbers = torch.randn(3, 3, dtype=torch.float64, generator=g)
        op = factors(row, phase, numbers)
        x, before = w(*op.ishape), w(*op.oshape)
        want = x.to(torch.complex128)
        for f in reversed(op._factors()):
            want = applied(f, want)
        order = (phase, row) if back else (row, phase)
        # As the passes meet them, not as they stand in the product.
        moves = -numbers.flip(0) if back else numbers
        for spends in (False, True):
            made.given(moves, order, spends)
            got = made._apply_native(x.clone(), before.clone(), add=True)
            assert (got - before - want).abs().max() < 2e-5 * want.abs().max()
        got = made._apply_native(x)
        assert (got - want).abs().max() < 2e-5 * want.abs().max()


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("sums, each", [(1, 3), (1, 4), (2, 2), (2, 3), (3, 2), (4, 1)])
def test_weights_told_anew_may_lie_anywhere(sums, each, mixed, library, monkeypatch):
    """Their numbers are evenly apart, the arrays need not be: no way through a product
    may take the steps from one to the next for known."""
    lib, _, _ = library
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    g, host = torch.Generator().manual_seed(sums * 8 + each), torch.device("cpu")
    w = lambda *n: torch.randn(*n, dtype=torch.complex64, generator=g)  # noqa: E731
    many, n, m = sums * each, 6, 8
    maps, matrix, x = w(2 * many + 1, n, m), w(2, sums), w(many, n, m)

    def through(weights):
        terms = [Multiply(v) @ FFT(v.shape, (1,), centred=False) for v in weights]
        rows = [mr.hstack(terms[k : k + each]) for k in range(0, many, each)]
        op = mr.block_diag(rows) if sums > 1 else rows[0]
        return mr.Mix(matrix, op.oshape, 0) @ op if mixed else op

    op = through([torch.empty_like(v, device="meta") for v in maps[:many].split(1)])
    ways = _composed.ways(op, host, lacking=False)
    assert ways or mixed, _composed.composed(op, host)
    lines = torch.fft.fft(x.to(torch.complex128), dim=1, norm="ortho")
    for name in ways:
        made = _composed.composed(op, host, name)
        for order in (torch.arange(many), torch.randperm(2 * many + 1, generator=g)):
            weights = [maps[k : k + 1] for k in order[:many].tolist()]
            want = (torch.cat(weights) * lines).reshape(sums, each, n, m).sum(1)
            if mixed:
                want = torch.einsum("ab,byx->ayx", matrix.to(want.dtype), want)
            made.given(torch.empty(0, 3, dtype=torch.float64), weights)
            got = made._apply_native(x)
            assert (got - want).abs().max() < 2e-5 * want.abs().max(), (name, order)


def test_native_ramp_dependencies():
    """A stationary row can have a nonzero tangent, and the reverse
    gathers into the original slots even when a row was an identity."""
    from mrlang._call import extension

    select = extension().active_ramps
    shape, axes = (3, 1, 8), (0, 1, 2, 0, 2, 0)
    # No restriction on the sequence of axes. Along x, the two
    # coefficients multiply y and z. Along z they multiply x and y.
    rows = (0, 0, 0, 7, 0, 5, 0.25, 0, 0, 0, 0.125, 0, 0.5, 0, 0, 0, 0, -2)
    rates = (0, 0.25, 0) + (0,) * 15
    assert select(shape, axes, rows, (), False, 0.5) == (4, 5)
    assert select(shape, axes, rows, rates, False, 0.5) == (0, 4, 5)
    assert select(shape, axes, rows, (), True, 0.5) == (0, 2, 3, 4, 5)
    assert select((1, 1, 1), axes, rows, rates, True, 0.5) == ()
    # Boundaries count as still. Even one representable step above
    # that threshold must keep the original position in the sequence.
    above = math.nextafter(0.125, math.inf)
    changed = (*rows[:10], above, *rows[11:])
    assert select(shape, axes, changed, (), False, 0.5) == (3, 4, 5)
    for indices, values, tangents in [
        (axes, rows[1:], ()),
        (axes, rows, rates[:-1]),
        ((3, *axes[1:]), rows, ()),
        ((-1, *axes[1:]), rows, ()),
    ]:
        with pytest.raises(RuntimeError, match="affine ramp"):
            select(shape, indices, values, tangents, False, 0.5)


@pytest.mark.parametrize("seed", range(16))
@pytest.mark.parametrize("what", range(4))
def test_a_volume_or_two_through_shears(what, seed, library, monkeypatch):
    """Moved, moved back, changed with the numbers and differentiated by them, against
    the same step by step: read, written and kept in any places, one of two missing."""
    lib, _, longest = library
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    _rigid._planned.cache_clear()
    r, g = random.Random(seed), torch.Generator().manual_seed(seed)
    w = lambda *n: torch.randn(*n, dtype=torch.complex64, generator=g)  # noqa: E731
    lengths = [1, 3, 4, 8, 12, 16] + [36, 100] * (longest > 12)
    grid = tuple(r.choice(lengths) for _ in range(3))
    grid = grid if max(grid) > 1 else (4, 1, 6)
    kept = torch.rand(5, 1, generator=g) < 0.8  # a pass that moves nothing is none
    kept[r.randrange(5)] = True
    numbers, by = 0.1 * torch.randn(2, 5, 3, dtype=torch.float64, generator=g)
    numbers, by = numbers * kept, by * kept if r.random() < 0.7 else by
    two, back = (
        what in (_rigid.TANGENT, _rigid.GRADIENT),
        what
        in (
            _rigid.ADJOINT,
            _rigid.GRADIENT,
        ),
    )
    K, phase = r.choice([None, 1, 3]), w(*grid) if r.random() < 0.5 else None
    basis = None if K is None else w(K)
    many = grid if K is None else (K, *grid)
    volumes = [w(*grid) for _ in range(1 + two)]
    images = [w(*many) for _ in range(1 + two)]
    for lacks in (False, True) if two else (False,):
        if lacks:
            images[1 if what == _rigid.TANGENT else 0] = None
        for ends in (False, True):
            seen = []
            for run in (_rigid._stepped, _rigid._by_passes):
                work = [v.clone() for v in volumes]
                more = {"by": by.clone()} if two else {}
                if ends:
                    kept = [None if v is None else v.clone() for v in images]
                    more |= {"add" if back else "load": kept}
                    more |= {"basis": basis, "phase": phase}
                sizes = () if run is _rigid._stepped else (grid,)
                assert run(numbers, *sizes, what, work, **more) is not False
                seen.append([v for v in (kept if ends and back else work)])
                seen[-1] += [more["by"]] if what == _rigid.GRADIENT else []
            for want, got in zip(*seen, strict=True):
                assert (want is None) == (got is None)
                if want is not None:
                    assert (got - want).abs().max() < 1e-5 * want.abs().max()


@pytest.fixture
def one_thread():
    """Some ways through a volume are only taken by a thread that has it to itself."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize("there, back", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("between", ["weights", "matrix"])
def test_a_short_axis_centred_one_way_alone(
    there, back, between, library, monkeypatch, one_thread
):
    """The signs of its samples do not cancel then."""
    whole = (5, 2, 4, 48)
    g = torch.Generator().manual_seed(3)
    if between == "matrix":
        W = mr.Mix(torch.randn(5, 5, dtype=torch.complex64, generator=g), whole, 0)
    else:
        weights = torch.randn(whole, dtype=torch.complex64, generator=g)
        W = mr.Diagonal(weights, whole)
    row, short = FFT(whole, (3,)), [FFT(whole, (2,), centered=c) for c in (there, back)]
    factors = [short[0], row, W, row.H, short[1].H]
    assert _checked(3, library[0], monkeypatch, factors=factors) is None


@pytest.mark.parametrize("threads", [1, 3, 4])
@pytest.mark.parametrize("terms, coils", [(2, False), (3, False), (2, True), (3, True)])
def test_a_transform_behind_a_sum_of_transforms(
    terms, coils, threads, library, monkeypatch, one_thread
):
    """The first term goes on to the next axis once the others are added to it."""
    torch.set_num_threads(threads)
    g = torch.Generator().manual_seed(terms)
    noise = lambda *s: torch.randn(s, dtype=torch.complex64, generator=g)  # noqa: E731
    shape = (5, 2, 12, 4)
    F = FFT(shape, (2, 3), centered=False)
    total = F @ Multiply(noise(*shape), shape)
    for _ in range(terms - 1):
        total = total + F @ Multiply(noise(*shape), shape)
    factors = [total, FFT(shape, (2,), centered=False)]
    if coils:  # all add to one image, in turn where threads share them
        factors.append(mr.Coils(noise(*shape), shape[1:]).H)
    assert _checked(terms, library[0], monkeypatch, factors=factors) is None


@pytest.mark.parametrize("seed", [65805829, 65806892])
def test_sums_that_go_on_as_they_were_found(seed, library, monkeypatch, one_thread):
    assert _checked(seed, library[0], monkeypatch) is None


@pytest.mark.parametrize("before", [False, True])
def test_a_matrix_of_channels_beside_the_coils(before, library, monkeypatch):
    """Every coil has its channels: a transform stores or reads one image alone."""
    g = torch.Generator().manual_seed(4)
    noise = lambda *s: torch.randn(s, dtype=torch.complex64, generator=g)  # noqa: E731
    F, W = FFT((1, 12), (1,)), mr.Diagonal(noise(1, 12), (1, 12))
    S = Multiply(noise(4, 1, 12), (1, 12))
    M = mr.Mix(noise(1, 2), (4, 2, 12), 1)  # two channels into one
    factors = [F, W, F.H, S, M.H]
    if before:
        factors = [f.H for f in reversed(factors)]
    assert _checked(4, library[0], monkeypatch, factors=factors) is None


@pytest.mark.parametrize("crop", ["in", "out", "both", "neither"])
@pytest.mark.parametrize("n, N", [(62, 64), (40, 64), (61, 96)])
@pytest.mark.parametrize("many", [(1, 14), (3, 14), (2, 5, 14)])
def test_a_narrow_image_turned_in_place(many, n, N, crop, library, monkeypatch):
    """The rows there and back, over the memory that they are read from."""
    wide, axes = (*many, N), tuple(range(1, len(many) + 1))
    g = torch.Generator().manual_seed(n)
    F, pad = FFT(wide, axes), Pad((*many, n), wide)
    W = mr.Diagonal(torch.randn(wide, dtype=torch.complex64, generator=g), wide)
    factors = [pad] * (crop in ("in", "both")) + [F, W, F.H]
    factors += [pad.H] * (crop in ("out", "both"))
    assert _checked(n, library[0], monkeypatch, factors=factors) is None


@pytest.mark.parametrize("n", [16, 48, 128])
@pytest.mark.parametrize(
    "stored",
    "complex conj real bf16 pairs two real,real bf16,bf16 real,real,real".split(),
)
def test_weights_between_a_transform_and_its_adjoint(stored, n, library, monkeypatch):
    """However they are stored."""
    lead, g = (2, 4, 10, n), torch.Generator().manual_seed(n)
    w = lambda *t: torch.randn(4, 10, n, *t, generator=g)  # noqa: E731
    F = FFT(lead, (1, 2, 3), centered=n % 3 == 0)
    if stored[:4] in ("real", "bf16"):
        W = mr.Diagonal(w(), lead, torch.bfloat16 if stored[0] == "b" else None)
    elif stored == "pairs":
        W = Multiply(torch.view_as_complex(w(2)), lead, storage=torch.bfloat16)
    else:
        W = mr.Diagonal(torch.view_as_complex(w(2)), lead)
    middle = {"conj": [W.H], "two": [W, mr.Diagonal(w(), lead)]}.get(
        stored, [W] * len(stored.split(","))
    )
    factors = [F, *middle, F.H]
    assert _checked(n, library[0], monkeypatch, factors=factors) is None


@pytest.mark.parametrize("matrix", [False, True])
def test_the_coils_of_a_plane_add_up_on_one_thread(matrix, library, monkeypatch):
    """Many planes of a few coils, all of which write to the image of their plane."""
    g = torch.Generator().manual_seed(int(matrix))
    lead, plane = (3, 40), (12, 16)
    cplx = lambda *s: torch.randn(s, dtype=torch.complex64, generator=g)  # noqa: E731
    A = [mr.Coils(cplx(3, 40, *plane), (40, *plane)), FFT((*lead, *plane), (2, 3))]
    A += [mr.Diagonal(torch.rand(*plane, generator=g), (*lead, *plane))]
    if matrix:  # the coils mixed: a part has all of them
        A.append(mr.Mix(cplx(3, 3), (*lead, *plane), axis=0))
    factors = A + [f.H for f in reversed(A)]
    assert _checked(1, library[0], monkeypatch, factors=factors) is None


def _alike_along(seed: int, longest: int) -> list:
    """A product with weights and matrices that are alike along some axes, between
    transforms along some and their adjoints."""
    r, g = random.Random(seed), torch.Generator().manual_seed(seed)
    grid = tuple(
        r.choice([n for n in (2, 4, 6, 8, 12, 16) if n <= longest]) for _ in "zyx"
    )
    lead = (r.randint(1, 3), r.randint(1, 3), *grid)
    cplx = lambda *s: torch.randn(s, dtype=torch.complex64, generator=g)  # noqa: E731
    some = lambda: tuple(n if r.random() < 0.5 else 1 for n in grid)  # noqa: E731
    F = FFT(lead, r.sample((2, 3, 4), r.randint(1, 3)), centered=r.random() < 0.5)
    between = []
    for _ in range(r.randint(0, 3)):
        kind = r.randrange(5)
        if kind == 0:
            w = torch.rand(*some(), generator=g)
            between.append(mr.Diagonal(w, lead, r.choice([None, torch.bfloat16])))
        elif kind == 1:
            between.append(mr.Diagonal(cplx(lead[0], 1, *some()), lead))
        elif kind == 2:
            m = cplx(lead[1], lead[1], *some()).expand(lead[1], lead[1], *grid)
            between.append(mr.Mix(m, lead, axis=1))
        elif kind == 3:
            axis = r.randrange(5)
            between.append(mr.Roll(lead, r.randrange(lead[axis]), axis))
        else:
            other = r.sample((2, 3, 4), r.randint(1, 2))
            between.append(FFT(lead, other, centered=r.random() < 0.5))
    if r.random() < 0.5:
        between += [f.H for f in reversed(between)]
    around = [mr.Diagonal(cplx(*lead), lead)] if r.random() < 0.7 else []
    pair = [F, *between, F.H] if r.random() < 0.8 else [F.H, *between, F]
    return [*around, *pair, *[f.H for f in around]]


@pytest.mark.parametrize("some", range(4))
def test_transforms_with_nothing_between_that_differs(some, library, monkeypatch):
    """They cancel along the axes where all that is between them is alike."""
    lib, many, _ = library
    done = 0
    for seed in range(100 * some, 100 * some + (6 if many == 40 else 60)):
        factors = _alike_along(seed, 16)
        done += _checked(seed, lib, monkeypatch, factors=factors) is None
    assert done


@pytest.mark.parametrize("readout", range(3))
def test_a_pattern_alike_along_the_readout(readout, library, monkeypatch):
    """Its transform is left out, whether or not a kernel had the weights written."""
    g = torch.Generator().manual_seed(readout)
    grid = (16, 128, 20)
    maps = torch.randn(2, *grid, dtype=torch.complex64, generator=g)
    some = [1 if d == readout else n for d, n in enumerate(grid)]
    mask = mr.Diagonal((torch.rand(some, generator=g) > 0.5).float(), (2, *grid))
    A = [mr.Coils(maps, grid), FFT((2, *grid), (1, 2, 3), centered=True), mask]
    factors = A + [f.H for f in reversed(A)]
    for _ in "ab":
        assert _checked(5, library[0], monkeypatch, factors=factors) is None
        op = _Compose(list(reversed(factors)), simple=True)
        made = _composed.composed(op, torch.device("cpu"))
        assert made.passes == 2 * 3
        assert mask.weights.stride(readout)  # written out now


def _blocks(planes: int, longest: int, columns: int) -> int:
    """How many go at once (planes.h): sixteen columns each where the outer axis has a
    power of two, else eight."""
    width = 8 if longest & (longest - 1) else 16
    return planes * -(-columns // width)


def _planes(seed: int, longest: int) -> tuple:
    """Coils of planes there and back: items, whichever axis the planes lie along,
    zero-filled or not, and what weights all coils share or have for themselves."""
    r, g = random.Random(seed), torch.Generator().manual_seed(seed)
    cplx = lambda *s: torch.randn(s, dtype=torch.complex64, generator=g)  # noqa: E731
    axis, coils, items = r.choice([2, 3]), r.randint(1, 3), r.choice([1, 1, 2, 3])
    image = [r.choice([n for n in (4, 6, 8, 12) if n <= longest]) for _ in "zy"]
    image = (items, *image, r.choice([12, 16, 20, 24]))
    wide = [1, *image]
    if r.random() < 0.4:
        wide[axis] += r.choice([2, 4])
        wide[4] = r.choice([32, wide[4]])
    lead, full = (coils, *image), (coils, *wide[1:])
    storage = lambda: r.choice([None, torch.bfloat16])  # noqa: E731
    some = lambda s: tuple(1 if r.random() < 0.3 else n for n in s)  # noqa: E731
    A = []
    if r.random() < 0.4:
        A.append(mr.Diagonal(cplx(*some(image)), image, storage()))
    alike = r.random() < 0.5  # items with the same maps: those along z go in one launch
    own = (1, *image[1:]) if alike else image
    at_once = 1 if alike and axis == 3 else items
    A.append(mr.Coils(cplx(coils, *own), image, storage()))
    if r.random() < 0.3:
        A.append(mr.Diagonal(torch.rand(*some(lead), generator=g), lead))
    if lead != full:
        A.append(Pad(lead, full))
    A.append(FFT(full, (axis, 4), centered=r.random() < 0.5))
    middle = [
        mr.Diagonal(cplx(*full[2:]), full, storage())
    ]  # the first is alike nowhere
    if r.random() < 0.5:
        middle.append(mr.Diagonal(cplx(*some(full[:2]), *full[2:]), full))
    B = list(A)
    if r.random() < 0.2:  # other maps on the way back
        maps = mr.Coils(cplx(coils, *image), image)
        B = [maps if isinstance(f, mr.Coils) else f for f in A]
    return [*A, *middle, *[f.H for f in reversed(B)]], _blocks(
        at_once * image[4 - axis], full[axis], image[3]
    )


def test_planes_take_four_weights_at_each_end(library, monkeypatch):
    """Split a full list between the image and the coils in every proportion
    with at least one coil-dependent weight. Force the planes under test."""
    lib, many, _ = library
    if many != 40:
        pytest.skip("a processor has strips")
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    _card_is(lib, 64)
    image = (2, 4, 8, 12)
    lead = (3, *image)
    g = torch.Generator().manual_seed(327)
    rand = functools.partial(torch.randn, dtype=torch.complex64, generator=g)
    for shared in range(4):
        start = [mr.Diagonal(rand(image), image) for _ in range(shared)]
        start.append(mr.Coils(rand(lead), image))
        start.extend(mr.Diagonal(rand(lead), lead) for _ in range(3 - shared))
        for axes in [(2, 3), (3, 4)]:
            there = [*start, FFT(lead, axes, centered=True)]
            mask = mr.Diagonal(rand(lead[2:]), lead)
            factors = [*there, mask, *[x.H for x in reversed(there)]]
            op = _Compose(list(reversed(factors)), simple=True)
            ways = _composed.ways(op, torch.device("cpu"))
            # The other order of the two is refused where its planes are too large.
            (name,) = (
                w
                for w, how in ways.items()
                if w.startswith("3d ")
                and w.endswith(" / planes 4")
                and not isinstance(how, str)
            )
            for held in "01":
                monkeypatch.setenv("MRLANG_PLANES_HELD", held)
                why = _checked(shared, lib, monkeypatch, factors=factors, way=name)
                assert why is None, (shared, axes, held, why)
    _card_is(lib, 2)


def test_planes_are_refused_with_their_reason(library, monkeypatch):
    lib, many, _ = library
    if many != 40:
        pytest.skip("a processor has strips")
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))

    def refused(factors):
        op = _Compose(list(reversed(factors)), simple=True)
        listed = _composed.ways(op, torch.device("cpu")).items()
        return {n.split(" / ")[-1]: w for n, w in listed if isinstance(w, str)}

    _card_is(lib, 1)
    assert "than the card holds" in refused(_planes(0, 8)[0])["planes 4"]
    _card_is(lib, 1000)
    # Four planes beside each other go as one: a block has a multiple of four columns.
    assert "share evenly" in refused(_along_the_readout(0)[0])["planes 6"]


@pytest.mark.parametrize("rows, middle", [(1, 3), (2, 2), (1, 4), (2, 3), (3, 1)])
def test_planes_have_one_list_of_weights_between_transforms(
    rows, middle, library, monkeypatch
):
    """The three passes have a list each, one launch over planes has one for all: with
    more than it holds that way is not there, where a launch was refused before."""
    lib, many, _ = library
    if many != 40:
        pytest.skip("a processor has strips")
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    g, shape = torch.Generator().manual_seed(7), (4, 12, 10)
    cplx = lambda *n: torch.randn(n, dtype=torch.complex64, generator=g)  # noqa: E731
    F0, F1 = FFT(shape, (1,)), FFT(shape, (2,))
    A = [F0, *[mr.Diagonal(cplx(12, 1), shape) for _ in range(rows)], F1]
    A += [mr.Diagonal(cplx(12, 10), shape) for _ in range(middle)] + [F1.H, F0.H]
    op, host = _Compose(list(reversed(A)), simple=True), torch.device("cpu")
    _card_is(lib, 100)
    found = {n: w for n, w in _composed.ways(op, host).items() if "/ planes" in n}
    names = [n for n, w in found.items() if not isinstance(w, str)]
    if rows + middle > 4:
        why = "more weights between the transforms than one launch over planes lists"
        assert not names and why in found.values()
    else:
        assert names
    for way in (*names, None):
        assert _checked(7, lib, monkeypatch, factors=A, way=way) is None
    _card_is(lib, 2)
    _card_is(lib, 2)


def test_planes_and_launches_of_every_size_by_name(library, monkeypatch):
    """Blocks with any number of a plane's columns, and any number of parts a launch,
    whether or not the rules of planes.h would take them; and each says what it does."""
    lib, many, _ = library
    if many != 40:
        pytest.skip("a processor has strips")
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    card, ran = _choices.Machine(4e11, 2e12, 6e6, 1e12, 1e12, 1e12, 5e-6), set()
    for seed in range(4):
        factors, blocks = _planes(seed, 8)
        op = _Compose(list(reversed(factors)), simple=True)
        for units in (max(1, blocks // 2), 4 * blocks):  # too few, and far too many
            _card_is(lib, units)
            for name, way in _composed.ways(op, torch.device("cpu")).items():
                if units < blocks and "planes" not in name:
                    continue
                why = _checked(seed, lib, monkeypatch, factors=factors, way=name)
                assert (why is None) == (not isinstance(way, str)), (seed, name, why)
                if why is None:
                    ran.add(name.split(" / ")[-1])
                    assert len(way.counted()) == way.launches
                    assert way.seconds(card) > 0
    _card_is(lib, 2)
    assert ran > {*(f"planes {n}" for n in (4, 6, 8, 16)), "launches 1", "launches 2"}


def test_like_images_of_a_part_in_one_launch_by_name(library, monkeypatch):
    """The images of a basis or the partitions of a slab, each with passes of its own
    that do the same: fewer launches, the same images; a pass that needs what another
    one writes stays behind it."""
    lib, many, _ = library
    if many != 40:
        pytest.skip("a processor has no launches")
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    ran = 0
    for seed in range(48):
        factors = drawn(seed, 12)
        op = _Compose(list(reversed(factors)), simple=True)
        ways = _composed.ways(op, torch.device("cpu"))
        for name, way in ways.items():
            plan, _, how = name.rpartition(" / ")
            if how == "images" and not isinstance(way, str):
                assert way.launches < way.passes, (seed, name)
                assert len(way.counted()) >= way.launches
                why = _checked(seed, lib, monkeypatch, factors=factors, way=name)
                assert why is None, (seed, name)
                ran += 1
    assert ran > 10


def test_what_adds_up_waits_in_a_block_beside_the_others(library, monkeypatch):
    """The slices that add up in the samples of a coil go one after the other, all coils
    side by side; and on the way back the coils that add up in a slice, all slices."""
    lib, many, _ = library
    if many != 40:
        pytest.skip("a processor has no launches")
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    monkeypatch.setattr(_composed, "BESIDE", {"cpu"})
    monkeypatch.setattr(_composed, "BEHIND", 1)
    once = both = 0
    for seed in range(60):
        factors = _shot_of_a_slab(seed, 12)
        op = _Compose(list(reversed(factors)), simple=True)
        ways = _composed.ways(op, torch.device("cpu"))
        for name, way in ways.items():
            if isinstance(way, str) or not (">" in name or "<" in name):
                continue
            why = _checked(seed, lib, monkeypatch, factors=factors, way=name)
            assert why is None, (seed, name)
            slices, coils = factors[0].oshape[1], factors[0].oshape[0]
            if min(slices, coils) > 1:
                once += "*[line1>(1|1)]" in name and way.launches <= 2 < way.passes
                both += " / images " in name and way.launches <= 3 < way.passes
    assert min(once, both) > 3, (once, both)


def test_a_transform_takes_samples_at_some_places_only(library, monkeypatch):
    """Where not every place of the grid has a sample, a transform may still write to
    the samples itself and add them up as it loads; the other places are zero."""
    lib, many, _ = library
    if many != 40:
        pytest.skip("a processor keeps tables apart")
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    monkeypatch.setattr(_composed, "BESIDE", {"cpu"})
    monkeypatch.setattr(_composed, "BEHIND", 1)
    writes = loads = lists = 0
    for seed in range(60):
        factors = _some_places(seed, 12)
        op = _Compose(list(reversed(factors)), simple=True)
        ways = _composed.ways(op, torch.device("cpu"))
        for name, way in ways.items():
            if isinstance(way, str) or not (">" in name or "<" in name):
                continue
            why = _checked(seed, lib, monkeypatch, factors=factors, way=name)
            assert why is None, (seed, name)
            writes += ">" in name
            loads += "<" in name
        # The list has a number for every place of the sampled axes, not of the readout.
        for f in factors:
            f = getattr(f, "op", f)
            for begins in f.__dict__.get("_begins", {}).values():
                assert begins.numel() == math.prod(f.spatial[: f.d]) + 1, seed
                lists += 1
    assert min(writes, loads, lists) > 20


@pytest.mark.parametrize("k", [1, 2])
def test_a_place_of_the_grid_finds_its_samples(k, library, monkeypatch):
    """A store by the grid's places counts instead of reading a list where every place
    has one sample, in whatever order: not where one has two, or none, though there are
    as many samples as places, or never two at one."""
    lib, _, _ = library
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    g = torch.Generator().manual_seed(k)
    cplx = functools.partial(torch.randn, dtype=torch.complex64, generator=g)
    for shape in ((2, 6, 4, 5), (1, 4, 12, 3)):
        size = math.prod(shape[1 : 1 + k])
        mixed = torch.randperm(size, generator=g)
        twice = torch.cat([mixed, mixed[:1]])
        instead = torch.cat([mixed[:-1], mixed[:1]])
        padded = torch.where(torch.arange(size) == 1, -1, mixed)
        kinds = {
            "in order": torch.arange(size),
            "mixed": mixed,
            "one twice": twice,
            "one twice, one never": instead,
            "one never": mixed[:-1],
            "padded": padded,
            "padded beside all": torch.cat([mixed, torch.tensor([-1])]),
        }
        for kind, place in kinds.items():
            for axes in ((1,), (1, 2)):
                factors = [
                    mr.Coils(cplx(*shape), shape[1:]),
                    FFT(shape, axes, centered=k == 1),
                    _rows(place, shape, k, None),
                ]
                op = _Compose(list(reversed(factors)), simple=True)
                ways = _composed.ways(op, torch.device("cpu"))
                ran = 0
                for name, way in ways.items():
                    if isinstance(way, str):
                        continue
                    why = _checked(3, lib, monkeypatch, factors=factors, way=name)
                    assert why is None, (kind, name)
                    ran += 1
                assert ran, (kind, axes)


@pytest.mark.parametrize("some", range(4))
def test_all_coils_of_a_plane_go_in_one_launch(some, library, monkeypatch):
    """What lies between the passes of a plane stays in a card's cache.  A readout
    zero-filled off its middle has two passes and does not go this way."""
    lib, many, _ = library
    if many != 40:
        pytest.skip("a processor has strips")
    together = 0
    for seed in range(100 * some, 100 * some + 8):
        factors, blocks = _planes(seed, 12)
        _card_is(lib, (blocks + 1) // 2)
        before = lib.card_ran_together()
        for held in "01":  # the image is read for each coil, or once
            monkeypatch.setenv("MRLANG_PLANES_HELD", held)
            assert _checked(seed, lib, monkeypatch, factors=factors) is None
        together += lib.card_ran_together() > before
    _card_is(lib, 2)
    assert together > 2


def _along_the_readout(seed: int) -> tuple:
    """Coils there and back along the first two axes, at every place of a readout that
    no transform goes along: four planes at a time, beside each other in memory."""
    r, g = random.Random(seed), torch.Generator().manual_seed(seed)
    cplx = lambda *s: torch.randn(s, dtype=torch.complex64, generator=g)  # noqa: E731
    coils, items = r.randint(1, 3), r.choice([1, 1, 2])
    image = (
        items,
        r.choice([4, 6, 8, 12]),
        r.choice([4, 6, 8, 12]),
        4 * r.randint(1, 4),
    )
    lead, wide = (
        (coils, *image),
        (coils, items, image[1] + r.choice([0, 0, 4]), *image[2:]),
    )
    storage = lambda: r.choice([None, torch.bfloat16])  # noqa: E731
    some = lambda s: tuple(1 if r.random() < 0.3 else n for n in s)  # noqa: E731
    A = [mr.Diagonal(cplx(*some(image)), image, storage())] if r.random() < 0.4 else []
    own = (1, *image[1:]) if r.random() < 0.5 else image
    A.append(mr.Coils(cplx(coils, *own), image, storage()))
    if r.random() < 0.3:
        A.append(mr.Diagonal(torch.rand(*some(lead), generator=g), lead))
    if lead != wide:
        A.append(Pad(lead, wide))
    A.append(FFT(wide, (2, 3), centered=r.random() < 0.5))
    mask = cplx(*wide[2:4], r.choice([1, wide[4]]))  # alike along no transform
    middle = mr.Diagonal(mask, wide, storage())
    width = 8 if wide[2] & (wide[2] - 1) else 16
    blocks = items * image[3] // 4 * -(-4 * image[2] // width)
    return [*A, middle, *[f.H for f in reversed(A)]], blocks


def test_planes_along_the_readout_go_in_one_launch(library, monkeypatch, tmp_path):
    """Four beside each other as one, where that is asked for (MRLANG_PLANES)."""
    lib, many, _ = library
    if many != 40:
        pytest.skip("a processor has strips")
    factors, blocks = _along_the_readout(0)
    _card_is(lib, (blocks + 1) // 2)
    before = lib.card_ran_together()
    assert _checked(0, lib, monkeypatch, factors=factors) is None
    assert lib.card_ran_together() == before  # not by itself
    _card_is(lib, 2)
    monkeypatch.setenv("MRLANG_PLANES", "1")  # a library asks once
    lib = ctypes.CDLL(str(shutil.copy(lib._name, tmp_path / "asked.so")))
    together = 0
    for seed in range(24):
        factors, blocks = _along_the_readout(seed)
        _card_is(lib, (blocks + 1) // 2)
        before = lib.card_ran_together()
        assert _checked(seed, lib, monkeypatch, factors=factors) is None, seed
        together += lib.card_ran_together() > before
    assert together > 12


@pytest.mark.parametrize("some", range(2))
def test_planes_along_the_readout_are_brought_together(some, library, monkeypatch):
    """Some planes at a time with their weights, one behind the other, and the answer
    back to where it belongs, added to what is there or not."""
    lib, many, _ = library
    if many != 40:
        pytest.skip("a processor has strips")
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    card = _choices.Machine(4e11, 2e12, 6e6, 1e12, 1e12, 1e12, 5e-6)
    ran = collections.Counter()
    for seed in range(some, 12, 2):
        factors, _ = _along_the_readout(seed)
        op = _Compose(list(reversed(factors)), simple=True)
        _card_is(lib, 6 if seed % 3 == 0 else 2)  # all planes in one slab, or several
        for name, way in _composed.ways(op, torch.device("cpu"), lacking=False).items():
            if " / turned" in name:
                why = _checked(seed, lib, monkeypatch, factors=factors, way=name)
                assert why is None, (seed, name, why)
                assert way.seconds(card) > 0
                ran[name.split(" / ")[-1]] += 1
    _card_is(lib, 2)
    assert len(ran) == 4, ran
    together = _Compose(list(reversed(_planes(0, 8)[0])), simple=True)
    listed = _composed.ways(together, torch.device("cpu"))
    assert all(isinstance(w, str) for n, w in listed.items() if "turned" in n)


def _groups_along(seed: int) -> list:
    """Coils of a few coefficients, a matrix across these at every frequency, and back,
    with no transform along the readout: the matrix is alike there or not."""
    r, g = random.Random(seed), torch.Generator().manual_seed(seed)
    cplx = lambda *s: torch.randn(s, dtype=torch.complex64, generator=g)  # noqa: E731
    coils, rank = r.randint(1, 2), r.choice([2, 3, 4, 5, 8, 9])
    image = (rank, *(r.choice([2, 4, 6, 8]) for _ in "zy"), r.choice([1, 3, 4, 6, 9]))
    lead = (coils, *image)
    centred = r.random() < 0.5
    A = [mr.Coils(cplx(coils, 1, *image[1:]), image)]
    A += [FFT(lead, (d,), centered=centred) for d in r.choice([(2, 3), (3, 2)])]
    if r.random() < 0.3:
        A.append(mr.Diagonal(cplx(*lead[1:]), lead))
    alike = (*image[1:3], r.choice([1, image[3]]))
    if r.random() < 0.6:
        w = cplx(rank * (rank + 1) // 2, *alike)
        for i in range(rank):
            w[i + i * (i + 1) // 2].imag = 0
        kinds = [w, w.real.contiguous(), w.real.to(torch.bfloat16)]
        w = r.choice(kinds).expand(-1, *image[1:])
        middle = [mr.Mix(w, lead, 1, packed=True)]
    else:
        M = mr.Mix(r.choice([cplx, torch.rand])(r.randint(1, 7), rank), lead, 1)
        middle = [M, mr.Diagonal(torch.rand(*alike), M.oshape), M.H]
    return [*A, *middle, *[f.H for f in reversed(A)]]


@pytest.mark.parametrize("some", range(2))
def test_a_group_goes_there_and_back_along_any_axis(some, library, monkeypatch):
    """The matrix between the transforms along an outer axis is in their pass: three
    trips through the memory in place of five, as a way of its own."""
    lib, many, _ = library
    if many != 40:
        pytest.skip("a processor has strips")
    monkeypatch.setattr(_composed, "_library", lambda device: _composed._entries(lib))
    ran = collections.Counter()
    for seed in range(some, 24, 2):
        factors = _groups_along(seed)
        op = _Compose(list(reversed(factors)), simple=True)
        ways = _composed.ways(op, torch.device("cpu"), lacking=False)
        assert "inner0" not in (first := next(iter(ways))) and "inner1" not in first
        for name in ways:
            for inner in ("inner0", "inner1"):
                if inner in name and name.endswith(("launches 1", "images")):
                    why = _checked(seed, lib, monkeypatch, factors=factors, way=name)
                    assert why is None, (seed, name)
                    ran[inner] += 1
    assert min(ran["inner0"], ran["inner1"]) > 3, ran


def _rounds(seed: int) -> list:
    """Coils with weights between a transform along one axis and its adjoint, with or
    without a fold around them: a regular pattern, part of its lines left out."""
    r, g = random.Random(seed), torch.Generator().manual_seed(seed)
    cplx = lambda *s: torch.randn(s, dtype=torch.complex64, generator=g)  # noqa: E731
    coils, long = r.randint(2, 4), (r.choice([4, 8, 12]), r.choice([6, 8, 16, 20]))
    image = (r.choice([3, 6, 8]), *long)
    storage = lambda: r.choice([None, torch.bfloat16])  # noqa: E731
    A = [mr.Diagonal(cplx(*image), image, storage())] if r.random() < 0.3 else []
    A.append(mr.Coils(cplx(coils, *image), image, storage()))
    lead = (coils, *image)
    if r.random() < 0.6:
        short = tuple(max(2, n // r.choice([1, 2])) for n in long)
        places = [torch.arange(n) % k for n, k in zip(long, short, strict=True)]
        onto = torch.stack(torch.meshgrid(*places, indexing="ij"), -1)
        A.append(Fold(onto, cplx(*long), short, lead, 2))
        lead = (coils, image[0], *short)
    A.append(FFT(lead, (r.choice([1, 2]),), centered=r.random() < 0.5))
    return [*A, Multiply(cplx(*lead[1:]), lead), *[f.H for f in reversed(A)]]


@pytest.mark.parametrize("some", range(4))
def test_a_block_sums_its_coils_before_it_writes(some, library, monkeypatch):
    lib, _, _ = library
    ran = [
        _checked(seed, lib, monkeypatch, factors=_rounds(seed))
        for seed in range(100 * some, 100 * some + 12)
    ]
    assert ran.count(None) > 6


@pytest.mark.parametrize("what", ["coils read their own", "weights along the rows"])
def test_planes_that_do_not_go_in_one_launch(what, library, monkeypatch):
    """Coils of an image read one image, and what lies between the transforms of a plane
    is put on where its rows are frequencies."""
    lib, many, _ = library
    if many != 40:
        pytest.skip("a processor has strips")
    g, grid, coils = torch.Generator().manual_seed(7), (6, 12, 10), 2
    cplx = lambda *n: torch.randn(n, dtype=torch.complex64, generator=g)  # noqa: E731
    lead = (coils, *grid)
    maps, w = mr.Coils(cplx(*lead), grid), Multiply(cplx(*grid), lead)
    if what == "coils read their own":
        F = FFT(lead, (2, 3))
        factors = [F, w, F.H, maps.H]
    else:
        F0, F2 = FFT(lead, (2,)), FFT(lead, (3,))
        B = mr.Diagonal(cplx(12, 10), lead)
        factors = [maps, F0, B, F2, w, F2.H, F0.H, maps.H]
    _card_is(lib, 4)
    assert _checked(1, lib, monkeypatch, factors=factors) is None
    _card_is(lib, 2)


@pytest.mark.parametrize(
    "grid, centred, coils",
    [
        ((16, 128, 20), False, 1),
        ((20, 192, 16), True, 2),
        ((16, 160, 36), True, 1),
        ((16, 240, 16), False, 2),
        ((18, 256, 18), True, 1),
        ((16, 120, 16), True, 1),
    ],
)
def test_a_volume_there_and_back_in_three_trips(
    grid, centred, coils, library, monkeypatch
):
    """On a card the second axis goes with the two others where its length has the
    factors, and in no more memory."""
    g = torch.Generator().manual_seed(grid[1])
    cplx = lambda *s: torch.randn(s, dtype=torch.complex64, generator=g)  # noqa: E731
    lead = (coils, 1, *grid)
    A = [
        mr.Diagonal(cplx(*grid), (1, *grid)),
        mr.Coils(cplx(coils, 1, *grid), (1, *grid)),
        FFT(lead, (2, 3, 4), centered=centred),
        mr.Diagonal(torch.rand(*grid, generator=g), lead),
    ]
    factors = A + [f.H for f in reversed(A)]
    assert _checked(3, library[0], monkeypatch, factors=factors) is None
    op = _Compose(list(reversed(factors)), simple=True)
    made = _composed.composed(op, torch.device("cpu"))
    card = library[1] == 40
    assert made.passes == coils * (3 if card and grid[1] != 120 else 5)
    assert made.work <= coils * math.prod(grid)


@pytest.mark.parametrize("real", [None, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("many", range(1, 10))
@pytest.mark.parametrize(
    "what", ["packed", "square", "pair", "pair, one row", "pair, not its adjoint"]
)
def test_a_matrix_between_a_transform_and_its_adjoint(
    what, many, real, library, monkeypatch
):
    """The loops for each number of images, each kind of matrix and way to store it."""
    lead, g = (2, many, 4, 32), torch.Generator().manual_seed(many)

    def matrix(*shape):
        m = torch.randn(*shape, 4, 32, 2, generator=g)
        return torch.view_as_complex(m) if real is None else m[..., 0].to(real)

    w = torch.view_as_complex(torch.randn(4, 32, 2, generator=g))
    F, W = FFT(lead, (2, 3)), mr.Diagonal(w, lead)
    if what == "packed":
        m = matrix(many * (many + 1) // 2)
        for j in range(many):
            m[j + j * (j + 1) // 2] = m[j + j * (j + 1) // 2].real.clone()
        middle = [W, mr.Mix(m, lead, axis=1, packed=True)]
    elif what == "square":
        middle = [mr.Mix(matrix(many, many), lead, axis=1), W]
    else:
        B = mr.Mix(matrix(1 if "one" in what else 3, many), lead, axis=1)
        inner = mr.Diagonal(torch.rand(4, 32, generator=g), B.oshape)
        back = mr.Mix(matrix(many, 3), B.oshape, axis=1) if "not" in what else B.H
        middle = [B, inner, back]
    assert _checked(many, library[0], monkeypatch, factors=[F, *middle, F.H]) is None


@pytest.mark.parametrize("way", ["A", "A.H"])
@pytest.mark.parametrize("spatial", [(5,), (3, 4), (2, 3, 5)])
def test_a_matrix_by_itself_is_a_pass(way, spatial, library, monkeypatch):
    """Whatever lies before and behind its axis: the axes behind are the image."""
    g = torch.Generator().manual_seed(len(spatial))
    w = torch.randn(7, 6, dtype=torch.complex64, generator=g)
    M = mr.Mix(w, (3, 6, *spatial), axis=1)
    factors = [M if way == "A" else M.H]
    assert _checked(1, library[0], monkeypatch, factors=factors) is None


@pytest.mark.parametrize("axis", [2, 3, 4])
@pytest.mark.parametrize("K", [1, 2, 5])
@pytest.mark.parametrize("stored", ["complex", "real"])
@pytest.mark.parametrize("way", ["there", "back", "both", "there and back"])
def test_a_basis_at_one_shot_goes_with_the_transform(
    way, stored, K, axis, library, monkeypatch
):
    """Images are read as their sum, or their sum is added to each, by the pass of the
    transform next to that."""
    lib, _, longest = library
    lead, grid = (2, 3), (4, 12 if longest > 12 else 6, 8)
    g = torch.Generator().manual_seed(K + axis)
    w = lambda *n: torch.randn(*n, dtype=torch.complex64, generator=g)  # noqa: E731
    basis = w(1, K) if stored == "complex" else w(1, K).real
    M = mr.Mix(basis, (lead[0], K, lead[1], *grid), axis=1)
    one = (lead[0], 1, lead[1], *grid)
    D, F = mr.Diagonal(w(*grid), one), FFT(one, (axis + 1,))
    turns, E = mr.Diagonal(w(grid[axis - 2], *[1] * (4 - axis)), one), w(*grid)
    factors = {
        "there": [M, D, F],
        "back": [F.H, D, M.H],
        "both": [M, D, F, turns, F.H, D.H, M.H],
        "there and back": [M, F, mr.Diagonal(E, one), F.H, M.H],
    }[way]
    assert _checked(3, lib, monkeypatch, factors=factors) is None
    if longest > 12:  # a card has such kernels where phases follow from the place
        op = _Compose(list(reversed(factors)), simple=True)
        made = _composed.composed(op, torch.device("cpu"))
        assert made.passes == made.parts


@pytest.mark.parametrize("K, J, count", [(1, 3, 4), (5, 17, 9), (20, 33, 5)])
@pytest.mark.parametrize("stored", ["field", "complex", "real"])
@pytest.mark.parametrize("way", ["A", "A.H", "A.H W A"])
def test_a_matrix_is_made_where_it_is_applied(
    way, stored, K, J, count, library, monkeypatch
):
    """From a few that all places share and one number of the place, or some."""
    g, places = torch.Generator().manual_seed(K), (3, 7, 43)
    N = torch.randn(count, J, K, dtype=torch.complex64, generator=g)
    if stored == "field":
        field = 0.5 * (count + 1) * torch.rand(places[1:], generator=g) - 0.5
        given = {"field": field - 2, "first": -2.0, "step": 0.5}
    else:
        kind = torch.complex64 if stored == "complex" else torch.float32
        given = {"weights": torch.randn(count, *places[1:], dtype=kind, generator=g)}
    A = Blend(N, (2, K, *places), axis=1, **given)
    W = mr.Diagonal(torch.rand(places, generator=g), A.oshape)
    factors = {"A": [A], "A.H": [A.H], "A.H W A": [A, W, A.H]}[way]
    assert _checked(K, library[0], monkeypatch, factors=factors) is None


def test_a_matrix_a_place_needs_no_kernel_of_its_own(library, monkeypatch):
    """By itself and in front of an encoding, and no images between."""
    monkeypatch.setattr(_composed, "_library", lambda _: _composed._entries(library[0]))
    g = torch.Generator().manual_seed(3)
    N = torch.randn(6, 5, 2, dtype=torch.complex64, generator=g)
    A = Blend(N, (2, 8, 12), field=torch.rand(8, 12, generator=g), step=0.2)
    x = torch.randn(2, 8, 12, dtype=torch.complex64, generator=g)
    want = applied(A, x.to(torch.complex128))
    assert (A(x) - want).abs().max() < 1e-5
    y = torch.randn(5, 8, 12, dtype=torch.complex64, generator=g)
    a, b = torch.vdot(y.flatten(), A(x).flatten()), A.H(y).flatten()
    assert abs(a - torch.vdot(b, x.flatten())) < 1e-4 * abs(a) + 1e-4
    whole = _composed.composed(FFT(A.oshape, (1, 2)) @ A, x.device)
    assert whole.passes == 1 + 2 * 5  # the matrix once, two for an image


def test_what_a_kernel_never_holds_is_not_counted():
    """The kernels of the parts are weighed with what lies between them: the images on
    both sides of the voxels' matrices, not those of all coils inside one kernel."""
    cpu, n, coils, many = torch.device("cpu"), (8, 12, 10), 3, 4
    g = torch.Generator().manual_seed(5)
    cplx = lambda *s: torch.randn(s, dtype=torch.complex64, generator=g)  # noqa: E731
    lead = (coils, many, *n)
    A = [
        Blend(cplx(5, many, 2), (2, *n), field=torch.rand(n, generator=g)),
        mr.Coils(cplx(coils, 1, *n), (many, *n)),
        FFT(lead, (2, 3, 4)),
    ]
    W = mr.Diagonal(torch.rand(n, generator=g), lead)
    op = _Compose([*[f.H for f in A], W, *reversed(A)], simple=True)
    op.__dict__["_no_passes"] = True
    held = _composed._between(_apply._plan(op, cpu), cpu)
    assert held == 2 * 8 * many * math.prod(n)


def test_a_matrix_without_a_kernel_is_a_pass(library, monkeypatch):
    """What a card would refuse for want of a kernel."""
    monkeypatch.setattr(_composed, "_library", lambda _: _composed._entries(library[0]))
    monkeypatch.setattr(_apply, "_runs", lambda *_: ())
    monkeypatch.setattr(_apply, "_step", lambda *_: None)
    w = torch.randn(5, 6, dtype=torch.complex64)
    M = mr.Mix(w, (3, 6, 4, 9), axis=1)
    x = torch.randn(3, 6, 4, 9, dtype=torch.complex64)
    want = torch.einsum("jk,nkyx->njyx", w, x)
    assert (M(x) - want).abs().max() < 1e-5
    assert [type(s.op).__name__ for s in _apply._plan(M, x.device).steps] == [
        "Composed"
    ]


def test_the_maps_of_all_coils_are_not_made_where_few_were_asked_for(library):
    g = torch.Generator().manual_seed(2)
    k = torch.randn(6, 3, 3, dtype=torch.complex64, generator=g)
    K = mr.CoilKernels(k, (8, 12))
    with mr.memory(slab=2):  # made where they are used, a few places at a time
        (record,) = _composed._records(K, torch.device("cpu"), [])
    assert record[2] & _composed.EXPANDED
    assert K._bank.made is None
    assert _composed._records(K, torch.device("cpu"), []) is not None


STAGES = """
#include "common/compose.h"
#include <cstdio>
using namespace mrlang::compose;
static Pass pass(Pass::Kind kind, int axis) {
  Pass p;
  p.kind = kind, p.axis = axis;
  p.in = p.out = {64, 32, 48};
  p.load.array = p.store.array = 0;
  return p;
}
static void show(const Part &part, int64_t least) {
  const auto along = [&](int, int64_t n) { return n >= least; };
  for (const Stage &s : stages(part, along))
    std::printf("%d-%d:%d ", int(s.begin), int(s.end),
                s.end - s.begin > 1 ? s.axis : -1);
  std::puts("");
}
int main() {
  Part part;
  part.arrays.push_back({{64, 32, 48}, 1, 0});
  const Pass first = pass(Pass::LINE, 0), second = pass(Pass::LINE, 1);
  part.passes = {first, second, pass(Pass::INNER, 2), second, first};
  show(part, 1);                       // a volume there and back
  show(part, 65);                      // no axis is long enough
  part.passes[2] = pass(Pass::MATRIX, 0);
  part.passes[2].matrices.resize(1);
  part.passes[2].matrices[0].line = 1;
  show(part, 1);                       // a pass that no axis goes through by itself
  part.passes = {first, second, second, first};
  show(part, 1);                       // the last axis takes all of them at once
  part.arrays.push_back({{64, 32, 48}, 1, 1000});
  part.passes[1].store.array = part.passes[2].load.array = 1;
  show(part, 1);                       // two arrays that share memory
}
"""


@pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++")
def test_passes_that_share_an_axis_are_one_trip(tmp_path):
    """A thread takes some places of an axis through all passes that leave it alone."""
    (tmp_path / "stages.cpp").write_text(STAGES)
    out = tmp_path / "stages"
    how = ["-O1", "-std=c++17", f"-I{card_on_host.RUNTIME}"]
    subprocess.run(
        [card_on_host.COMPILER, *how, tmp_path / "stages.cpp", "-o", out], check=True
    )
    ran = subprocess.run([out], check=True, capture_output=True, text=True).stdout
    assert [line.split() for line in ran.splitlines()] == [
        ["0-1:-1", "1-4:0", "4-5:-1"],
        ["0-1:-1", "1-2:-1", "2-3:-1", "3-4:-1", "4-5:-1"],
        ["0-2:2", "2-3:-1", "3-5:2"],
        ["0-4:2"],
        ["0-1:-1", "1-2:-1", "2-3:-1", "3-4:-1"],
    ]


def test_a_header_of_line_kernels_can_be_in_several_units():
    """A unit is compiled in parts, each of which has the headers: a kernel that is no
    template would be there several times when they are linked."""
    files = pathlib.Path(__file__).parents[2].glob("runtime/cuda/lines/*.*h")
    kernels = [
        (path.name, line)
        for path in files
        for before, line in itertools.pairwise(path.read_text().splitlines())
        if "__global__" in line.split("//")[0].split("(")[0] and "#" not in line
        if not before.startswith("template") and "template" not in line
    ]
    assert not kernels


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))


@pytest.mark.parametrize("both", [False, True])
def test_a_product_of_transforms_of_length_1_alone(both, library, monkeypatch):
    """Nothing of it is left to plan with, and it is still a product."""
    F = FFT((3, 6, 9, 1), (3,))
    G = FFT((5, 1, 1, 14, 64), (2,))
    for factors in ([F, F.H], [G, G.H]) if both else ([F], [G], [F.H]):
        assert _checked(1, library[0], monkeypatch, factors=factors) is None


@pytest.mark.parametrize("place", ["alone", "between", "nothing_else"])
@pytest.mark.parametrize("centered", [True, False])
def test_a_transform_of_length_1_is_nothing(place, centered, library, monkeypatch):
    """A single slice given with three axes, which no length of a transform excludes."""
    lib = library[0]
    g = torch.Generator().manual_seed(1)
    cplx = functools.partial(torch.randn, dtype=torch.complex64, generator=g)
    image = (1, 8, 12)
    lead = (3, *image)
    C, axes = mr.Coils(cplx(*lead), image), (1, 2, 3)
    if place == "alone":
        factors = [C, FFT(lead, axes, centered=centered)]
    elif place == "between":
        F = FFT(lead, axes, centered=centered)
        factors = [C, F, mr.Diagonal(cplx(*image), lead), F.H, C.H]
    else:
        factors = [C, FFT(lead, (1,), centered=centered), mr.Diagonal(cplx(*lead))]
    assert _checked(1, lib, monkeypatch, factors=factors) is None


@pytest.mark.parametrize("adjoint", [False, True])
def test_a_volume_beside_the_maps_is_a_weight(adjoint, library, monkeypatch):
    """A solver keeps a known phase beside the maps, not in every one of them."""
    from mrlang._layout import _Placed

    g = torch.Generator().manual_seed(3)
    cplx = functools.partial(torch.randn, dtype=torch.complex64, generator=g)
    n = (4, 6, 8)
    C = _Placed(cplx(3, *n), n, False, times=cplx(*n))
    F = FFT((3, *n), (1, 2, 3))
    factors = [F.H, C.H] if adjoint else [C, F]
    assert _checked(3, library[0], monkeypatch, factors=factors) is None


def test_passes_are_a_line_kernel_to_a_processor():
    """The short way of a second call, a sum it adds to, and a solve without Python."""
    from mrlang import _apply, _runtime
    from mrlang._native import Pool, Program

    if _composed._library(torch.device("cpu")) is None:
        pytest.skip("no line kernels for this processor")
    g = torch.Generator().manual_seed(6)
    cplx = functools.partial(torch.randn, dtype=torch.complex64, generator=g)
    n = (6, 8, 10)
    F = FFT((3, *n), (1, 2, 3))
    C, D = mr.Coils(cplx(3, *n), n), mr.Diagonal(cplx(*n), (3, *n))
    op, x = C.H @ F.H @ D @ F @ D @ F.H @ D.H @ F @ C, cplx(*n)
    want = x
    for f in reversed(op._factors()):
        want = f(want)
    before = _runtime.LINE_CALLS["fused"]
    first = op(x)
    assert isinstance(_composed.chosen(op, x.device, x.dtype), _composed.Composed)
    launch, *_ = op._kept["ready"]
    assert torch.equal(op(x), first) and torch.equal(launch.attempt(x), first)
    assert _runtime.LINE_CALLS["fused"] >= before + 3
    assert (first - want).norm() < 1e-5 * want.norm()
    out = torch.ones_like(x)
    assert _apply._run(op, x, out, add=True) is out
    assert (out - 1 - want).norm() < 1e-5 * want.norm()
    program = Program(op, Pool([x, torch.empty_like(x)]))
    assert program.native and len(program.steps) == 1


@pytest.mark.parametrize("frames, coefficients", [(20, 5), (12, 1), (6, 3)])
def test_coils_add_in_turn_behind_a_basis_too(frames, coefficients):
    """Samples of many frames to images of coefficients: the matrix is a pass of its
    own, the planes of all coefficients go one way whole, no thread has its own sum."""
    host, n = torch.device("cpu"), (24, 32)
    g = torch.Generator().manual_seed(frames)
    basis = torch.randn(coefficients, frames, dtype=torch.complex64, generator=g)
    maps = torch.randn(6, *n, dtype=torch.complex64, generator=g)
    mask = (torch.rand(frames, *n, generator=g) < 0.4).float()
    back = mr.Sense(maps, mask=mask, basis=basis).H
    y = torch.randn(back.ishape, dtype=torch.complex64, generator=g)
    images = torch.fft.ifft2(
        torch.fft.ifftshift(y * mask, (-2, -1)), norm="ortho", dim=(-2, -1)
    )
    images = (torch.fft.fftshift(images, (-2, -1)) * maps.conj()[:, None]).sum(0)
    want = torch.einsum("cf,f...->c...", basis.conj(), images)
    ways = _composed.ways(back, host, lacking=False)
    held = {
        name.rpartition(" / ")[2]: way.work
        for name, way in ways.items()
        if not isinstance(way, str)
    }
    assert held["coils"] < held["parts"]
    for name, way in ways.items():
        if not isinstance(way, str):
            got = way._apply_native(y, None)
            assert (got - want).norm() < 1e-5 * want.norm(), name


def test_a_derivative_written_over_is_read_anew():
    """Where a solver begins the maps are alike everywhere, and so are the matrices of
    the derivative; the next ones, in the same arrays, are not."""
    M = mr.LookLocker(torch.linspace(0.1, 3, 5), (24, 20))
    start = torch.tensor([0.2, 1.0, 1.4])[:, None, None].expand(3, 24, 20)
    g = torch.Generator().manual_seed(1)
    v, u = (
        torch.randn(*n, dtype=torch.complex64, generator=g)
        for n in (M.ishape, M.oshape)
    )

    def each(J):
        return J(v), J.H(u), (J.H @ J)(v)

    _, J = M._solver_linearization(start + 0j, None)
    each(J)
    x = start * (1 + 0.3 * torch.randn(3, 24, 20, generator=g)) + 0j
    _, again = M._solver_linearization(x, J)
    assert again is J
    for got, want in zip(each(J), each(M.linearize(x)), strict=True):
        assert (got - want).norm() < 1e-2 * want.norm()  # bfloat16


def test_a_trial_of_the_kernels_starts_no_other(monkeypatch):
    """A card runs a copy of a product for its time.  What stands in for a volume off
    the grid is made anew for each operator: the copy had one that nobody had chosen
    for, its trial made the next copy, and so on without end."""
    from mrlang import _gridded
    from mrlang._linop import _product

    shape = (6, 8, 10)
    g = torch.Generator().manual_seed(1)
    traj = (torch.rand(40, 3, generator=g) - 0.5) * torch.tensor(shape[::-1])
    maps = torch.randn(2, *shape, dtype=torch.complex64, generator=g)
    op = mr.NUFFT(traj, (2, *shape)) @ mr.Coils(maps, shape)
    x = torch.randn(shape, dtype=torch.complex64, generator=g)
    want, trials = op(x), []

    def whole(op, device):
        if not any(type(f) is mr.NUFFT for f in op._factors()):
            return None
        return _product(op._factors())

    def taken(op, found, device):  # as ``_taken`` on a card
        trials.append(op)
        assert len(trials) < 5, "a trial within a trial"
        _composed._called(op, device, None)(x)

    monkeypatch.setattr(_gridded, "whole", whole)
    monkeypatch.setattr(_composed, "_taken", taken)
    op = mr.NUFFT(traj, (2, *shape)) @ mr.Coils(maps, shape)
    assert _rel_of(op(x), want) < 1e-5 and len(trials) == 1
    monkeypatch.undo()


def _rel_of(got, want) -> float:
    return float((got - want).norm() / want.norm())


def test_a_way_forced_on_a_card_without_its_number_is_the_one_that_runs(monkeypatch):
    """An array says cuda:0.  Under ``cuda`` the choice was kept where no call looks,
    and a comparison of ways timed the same one in each of its rows."""
    from mrlang import _lattice

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(_lattice, "stand_in", lambda op, device: op)
    monkeypatch.setattr(_composed, "_apart_from", lambda op, device: (op, 0))
    op = FFT((4, 6), (-1,)) @ Multiply(torch.ones(4, 6), (4, 6))
    _composed.force(op, torch.device("cuda"), _composed.PARTS)
    assert ("composed", torch.device("cuda:0")) in op._kept
    assert ("composed", torch.device("cuda")) not in op._kept


def test_split_bindings_reject_short_tables_and_release_on_failure():
    from types import SimpleNamespace

    plan = object.__new__(_composed.Composed)
    calls = []

    def counts(at, sizes):
        sizes[:] = (2, 2)
        return True

    def images(at, start, end, keep, count, sums):
        calls.append(start is not None)
        return len(calls) != 1

    lib = SimpleNamespace(
        mrlang_lines_any_apart=counts,
        mrlang_lines_any_images=images,
        mrlang_lines_any_drop=lambda *_: None,
    )
    plan._lib = lib
    plan._passes = _composed._Passes(lib, 1)
    x = torch.zeros(2, 7, dtype=torch.complex64)
    with pytest.raises(ValueError, match="short image"):
        plan.between([x], [x, x], ())
    with pytest.raises(ValueError, match="three coefficients"):
        plan.given(torch.zeros(3, 2))
    assert not calls
    assert not plan.runs_apart(x, x.clone())
    assert calls == [True, False]

    def fail(*args):
        raise RuntimeError("submission failed")

    plan._submit = fail
    with pytest.raises(RuntimeError, match="submission failed"):
        plan.runs_apart(x, x.clone())
    assert calls == [True, False, True, False]


def test_split_bindings_exclude_a_simultaneous_plain_submission():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace

    plan = object.__new__(_composed.Composed)
    bound, started, observed = Event(), Event(), []

    def counts(at, sizes):
        sizes[:] = (1, 1)
        return True

    def images(at, start, *args):
        if start is None:
            bound.clear()
        else:
            bound.set()
            assert started.wait(5)
        return True

    lib = SimpleNamespace(
        mrlang_lines_any_apart=counts,
        mrlang_lines_any_images=images,
        mrlang_lines_any_drop=lambda *_: None,
    )
    plan._lib = lib
    plan._passes = _composed._Passes(lib, 1)
    plan._submit = lambda x, out, add: observed.append((x.numel(), bound.is_set()))

    def plain():
        assert bound.wait(5)
        started.set()
        plan._apply_native(torch.zeros(13))

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(plain)
        assert plan.runs_apart(torch.zeros(7), torch.zeros(7))
        future.result()
    assert observed == [(7, True), (13, False)]
