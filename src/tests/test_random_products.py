"""Random products for the general passes (``_composed.py``) at the sizes where they
change their way: matrices over 64 images on both sides, several weights beside a
transform, lengths that a tile does not divide, volumes that take three trips, folds.
``test_composed.py`` has the small ones, and what every factor means.

A few run here.  After a change of the planner or of the kernels take fresh ones::

    MRLANG_PRODUCTS=20000:21000 pytest src/tests/test_random_products.py

``MRLANG_FAMILIES=long,volume`` takes some of the kinds only.  The card's kernels run on
the processor, a block's threads in turns: races and times are not seen."""

import ctypes
import functools
import math
import mmap
import os
import random
import sys
import weakref

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang._lattice import Fold
from mrlang._linop import FFT, Blend, Multiply, Pad, RealPart
from mrlang._shape import Roll
from test_composed import REFUSED, _checked, _kept, drawn

FIRST, LAST = map(int, os.environ.get("MRLANG_PRODUCTS", "0:16").split(":"))
LONG = (65, 66, 70, 72, 96, 100, 127, 128, 129, 150, 192, 200)
PAGE = mmap.PAGESIZE


def _elsewhere(w, r):
    """Equal numbers with other strides, nan between them, conjugate or not."""
    order = r.sample(range(w.dim()), w.dim())
    step = [r.choice([1, 1, 2]) for _ in order]
    big = [n + r.choice([0, 0, 1, 3]) for n in w.shape]
    size = [b * s for b, s in zip(big, step, strict=True)]
    room = torch.full([size[i] for i in order], float("nan"), dtype=w.dtype)
    room = room.permute([order.index(i) for i in range(w.dim())])
    at = [r.randint(0, b - n) for b, n in zip(big, w.shape, strict=True)]
    v = room[
        tuple(
            slice(a * s, (a + n) * s, s)
            for a, s, n in zip(at, step, w.shape, strict=True)
        )
    ]
    if w.is_complex() and r.random() < 0.4:
        return v.copy_(w.conj()).conj()
    return v.copy_(w)


def _at_an_edge(w, front: bool):
    """A copy that ends, or begins, at a page that nobody may touch: a read past it
    stops the program."""
    if os.name != "posix":
        return w.clone()
    libc = ctypes.CDLL(None)
    libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.mmap.restype = ctypes.c_void_p
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    kinds = [ctypes.c_int] * 3
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, *kinds, ctypes.c_long]
    bytes_ = w.numel() * w.element_size()
    held = -(-bytes_ // PAGE) * PAGE
    how = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
    begin = libc.mmap(None, held + 2 * PAGE, 3, how, -1, 0)
    assert begin not in (None, ctypes.c_void_p(-1).value)
    for page in (begin, begin + PAGE + held):
        assert libc.mprotect(page, PAGE, 0) == 0
    at = begin + PAGE + (0 if front else held - bytes_)
    memory = (ctypes.c_char * bytes_).from_address(at)
    weakref.finalize(memory, libc.munmap, begin, held + 2 * PAGE)
    return torch.frombuffer(memory, dtype=w.dtype).reshape(w.shape).copy_(w)


class Draw:
    """Factors from one seed."""

    def __init__(self, seed: int) -> None:
        self.r = random.Random(seed)
        self.g = torch.Generator().manual_seed(seed)
        self.made, self.square = [], None

    def cplx(self, *shape):
        return torch.randn(shape, dtype=torch.complex64, generator=self.g)

    def some(self, *numbers) -> tuple:
        """One of ``numbers`` for every one, or none of it."""
        return tuple(self.r.choice(n) for n in numbers)

    def weight(self, shape):
        """A new one, or one that the product has already, as a mask of samples that an
        operator and its adjoint both bring."""
        again = [f for f in self.made if f.ishape == tuple(shape)]
        if again and self.r.random() < 0.3:
            return self.r.choice(again)
        if self.r.random() < (0.05 if self.square is None else 0.4):
            return self.near(shape)
        self.made.append(self.new_weight(shape))
        return self.made[-1]

    def near(self, shape):
        """Real weights that begin at one number and go on in other steps."""
        r, m = self.r, max(shape)
        if self.square is None or len(self.square) < m:
            kind = r.choice([torch.float32, torch.bfloat16])
            self.square = torch.randn(m, m, generator=self.g).to(kind)
        i, j = r.randrange(len(shape)), r.randrange(len(shape))
        size = [n if k in (i, j) else 1 for k, n in enumerate(shape)]
        if i < j:
            w = self.square[: shape[i], : shape[j]]
        else:
            size = [n if k == i else 1 for k, n in enumerate(shape)]
            w = (self.square[0] if i == j else self.square[:, 0])[: shape[i]]
        return mr.Diagonal(w.reshape(size), shape)

    def new_weight(self, shape):
        """Alike along some axes, in every way to store it."""
        r = self.r
        size = [n if r.random() < 0.65 else 1 for n in shape]
        while len(size) > 1 and size[0] == 1 and r.random() < 0.5:
            size = size[1:]
        kind = r.choice(["complex", "complex", "real", "bfloat16", "pairs", "pairs"])
        w = self.cplx(*size)
        if kind == "pairs":
            f = Multiply(w, shape, storage=torch.bfloat16)
        else:
            w = w if kind == "complex" else w.real.clone()
            w = w.to(torch.bfloat16) if kind == "bfloat16" else w
            how = r.random()
            if how < 0.4 and kind != "bfloat16":
                w = _elsewhere(w, r)
            elif how < 0.8:
                w = _at_an_edge(w, r.random() < 0.4)
            f = mr.Diagonal(w, shape)
        conj = kind in ("complex", "pairs") and r.random() < 0.4
        return f.H if conj else f

    def weights(self, shape, *often) -> list:
        """0, 1, 2 ... of them, as often as ``often`` says."""
        n = self.r.choices(range(len(often)), often)[0]
        return [self.weight(shape) for _ in range(n)]

    def matrix(self, rows: int, shape, axis: int):
        """One for all places, or one for each."""
        r, behind = self.r, shape[axis + 1 :]
        own = [n if r.random() < 0.6 else 1 for n in behind]
        own = own if r.random() < 0.35 else []

        def entries(*size):
            w = self.cplx(*size, *own)
            how = r.random()
            if how < 0.25:
                w = w.real.to(torch.bfloat16) if how < 0.1 else w.real.clone()
            elif how < 0.6 and not own:
                w = _elsewhere(w, r)
            return w.expand(*size, *behind) if own else w

        if r.random() < 0.25:
            made = (*shape[:axis], rows, *behind)
            return mr.Mix(entries(shape[axis], rows), made, axis).H
        return mr.Mix(entries(rows, shape[axis]), shape, axis)

    def packed(self, shape, axis: int):
        n, behind = shape[axis], shape[axis + 1 :]
        w = self.cplx(n * (n + 1) // 2, *self.r.choice([(), behind]))
        for j in range(n):
            k = j + j * (j + 1) // 2
            w[k] = w[k].real.clone()
        return mr.Mix(w, shape, axis, packed=True)

    def blend(self, rows: int, shape, axis: int):
        """A matrix a place, from a few that all share."""
        r, columns, behind = self.r, shape[axis], shape[axis + 1 :]
        behind = behind[r.choice([0, 0, r.randint(0, len(behind))]) :]
        turned = r.random() < 0.5
        size = (columns, rows) if turned else (rows, columns)
        given = (*shape[:axis], size[1], *shape[axis + 1 :])
        if r.random() < 0.55:
            count = r.choice([4, 4, 5, 6, 9, 17, 40])
            first = r.choice([0.0, -7.0, 2.5])
            step = r.choice([1.0, 0.5, 0.2, 3.0, -1.0, -0.25])
            # Some lie past both ends.
            t = (count + 1) * torch.rand(behind, generator=self.g) - 1
            t = first + step * t
            t = _elsewhere(t, r) if behind and r.random() < 0.3 else t
            how = {"field": t, "first": first, "step": step}
        else:
            count = r.choice([1, 2, 3, 4, 5, 9, 17])
            kind = r.choice([torch.complex64, torch.float32])
            w = torch.randn(count, *behind, dtype=kind, generator=self.g)
            how = {"weights": _elsewhere(w, r) if r.random() < 0.4 else w}
        f = Blend(self.cplx(count, *size), given, axis, **how)
        return f.H if turned else f

    def transform(self, shape, axes, centered: bool):
        axes = [a for a in axes if shape[a] > 3 and shape[a] % 2 == 0]
        return [FFT(shape, tuple(sorted(axes)), centered=centered)] if axes else []


def _turned(factors) -> list:
    return [f.H for f in reversed(factors)]


def long(d: Draw) -> list:
    """Matrices long on both sides, alone and between other passes."""
    r = d.r
    lead = d.some(*[(1, 2, 3)] * r.choice([0, 0, 1, 1, 2]))
    behind = d.some(*[(1, 2, 3)] * r.choice([0, 0, 1]))
    k = r.choice([1, 2, 2, 3])
    space = d.some(*[(1, 2, 3, 4, 5, 6, 8, 9, 12)] * k)
    while math.prod((*lead, *behind, *space)) > 300:
        space = tuple(max(1, n // 2) for n in space)
    axis, out = len(lead), []
    shape = (*lead, r.choice(LONG), *behind, *space)

    def between():
        what = r.random()
        if what < 0.45:
            axes = [a for a in range(len(shape) - k, len(shape)) if r.random() < 0.7]
            f = d.transform(shape, axes, r.random() < 0.5)
            out.extend(f if r.random() < 0.6 else _turned(f))
        elif what < 0.75:
            out.extend(d.weights(shape, 0, 4, 2, 1, 1, 1, 1))

    between()
    for _ in range(r.choice([1, 1, 1, 2, 2, 3])):
        rows = r.choice(LONG) if r.random() < 0.85 else r.choice([1, 3, 16, 64])
        rows = shape[axis] if r.random() < 0.35 else rows
        make = d.blend if r.random() < 0.3 else d.matrix
        out.append(make(rows, shape, axis))
        shape = out[-1].oshape
        between()
    if r.random() < 0.2 and len(out) < 5:
        out += _turned(out)
    return out


def crowd(d: Draw) -> list:
    """A matrix, or one and one back, between a transform and its adjoint, with up to
    four weights before, between and behind them."""
    r = d.r
    k = r.choice([1, 2, 3, 3])
    length = r.choice([4, 8, 12, 16, 20, 24, 30, 32, 48, 60, 64, 96, 100, 128, 256])
    lead = r.choice([(), (2,), (1,), (3,)])
    n = r.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16])
    space = (*d.some(*[(1, 2, 4, 5)] * (k - 1)), length)
    shape, axis = (*lead, n, *r.choice([(), (), (2,)]), *space), len(lead)
    last = len(shape) - 1
    axes = [a for a in range(last + 1 - k, last) if r.random() < 0.6]
    F = d.transform(shape, [*axes, last], r.random() < 0.5)
    often = 1, 1, 1, 1, 3, 1
    middle, what = d.weights(shape, *often), r.random()
    if what < 0.3:
        middle.append(d.matrix(n, shape, axis))
    elif what < 0.45:
        middle.append(d.packed(shape, axis))
    else:
        make = d.blend if what > 0.85 else d.matrix
        B = make(r.choice([1, 2, 3, 5, 8, 17, 40, 70]), shape, axis)
        back = B.H if r.random() < 0.5 else make(n, B.oshape, axis)
        middle += [B, *d.weights(B.oshape, *often), back]
    before, after = (r.random() < 0.5 for _ in range(2))
    out = d.weights(shape, *often) if before else []
    out += [*F, *middle, *d.weights(shape, *often), *_turned(F)]
    return out + (d.weights(shape, *often) if after else [])


def volume(d: Draw) -> list:
    """Second axes with the two factors for three trips through a volume."""
    r = d.r
    small, large = (4, 6, 8, 10, 12, 14, 16), (32, 48, 64, 90, 128)
    a, c = d.some(*r.choice([(small, small), (large, (4, 6)), ((4, 6), large)]))
    b = r.choice([128, 128, 160, 192, 192, 240, 256, 320])
    lead = r.choice([(), (1,), (1,), (2,), (3,), (2, 2), (5,)])
    while lead and math.prod(lead) * a * b * c > 120_000:
        lead = lead[1:]
    shape, centered, A = (*lead, a, b, c), r.random() < 0.5, []
    A += d.weights(shape, 4, 3, 1, 1, 0, 1)
    if r.random() < 0.35:
        coils = r.choice([2, 3])
        own = [n if r.random() < 0.5 else 1 for n in lead]
        A.append(mr.Coils(d.cplx(coils, *own, a, b, c), shape))
        shape = (coils, *shape)
    axes = [len(shape) - 3 + i for i in range(3)]
    axes = axes if r.random() < 0.85 else sorted(r.sample(axes, 2))
    if r.random() < 0.8:
        F = d.transform(shape, axes, centered)
    else:
        F = [d.transform(shape, [i], centered)[0] for i in r.sample(axes, len(axes))]
        if r.random() < 0.3:
            F.insert(1, d.weight(shape))
    A += F
    middle, what = d.weights(shape, 1, 3, 1, 1, 1, 1), r.random()
    if r.random() < 0.12 and len(shape) > 3:
        middle.insert(0, d.matrix(shape[0], shape, 0))
    if what < 0.7:
        return [*A, *middle, *_turned(A)]
    if what < 0.8:  # another one back, centred or not
        return [*A, *middle, *_turned(d.transform(shape, axes, r.random() < 0.5))]
    if what < 0.9:
        return A + middle
    again = [d.weight(shape), *F, d.weight(shape), *_turned(F)]
    return [*A, *middle, *_turned(F), *again]


def few(d: Draw) -> list:
    """No weight to five beside every pass, and lengths of which the tiles leave a rest,
    padded ones too."""
    r = d.r
    k = r.choice([1, 2, 2, 3, 3])
    space = list(d.some(*[(1, 2, 3, 4, 5, 6, 7, 9, 10, 13, 14, 17, 18, 22, 33)] * k))
    at = r.randrange(k)
    space[at] = r.choice(
        [160, 168, 180, 184, 192, 192, 200, 208, 224, 240, 250, 252, 256, 256, 260]
        + [264, 270, 280, 288, 320, 384]
    )
    while math.prod(space) > 12_000:
        i = r.choice([i for i in range(k) if i != at])
        space[i] = max(1, space[i] // 2)
    shape = (*r.choice([(), (), (1,), (2,), (3,)]), *space)
    first, centered = len(shape) - k, r.random() < 0.5
    axes = [first + i for i in range(k) if i == at or r.random() < 0.6]
    axes = [a for a in axes if shape[a] > 3 and shape[a] % 2 == 0]
    A = []
    if r.random() < 0.35:
        image = list(shape)
        for a in axes:
            n = image[a]
            image[a] = max(1, n - r.choice([0, 1, 2, n // 4, n // 2]))
        A += d.weights(image, 2, 3)
        A.append(Pad(tuple(image), shape, corner=r.random() < 0.4))
    A += d.weights(shape, 3, 6, 2, 1, 1)
    apart = [[a] for a in r.sample(axes, len(axes))] if r.random() < 0.3 else [axes]
    for some in apart:
        A += d.transform(shape, some, centered)
    middle, what = d.weights(shape, 2, 8, 3, 1, 1, 1), r.random()
    if what < 0.65:
        out = [*A, *middle, *_turned(A)]
    elif what < 0.8:
        out = A + middle
    else:
        back = _turned(d.transform(shape, axes, centered))
        out = [*A, *middle, *back, *d.weights(shape, 3, 6, 2, 1)]
    return _turned(out) if r.random() < 0.25 else out


def folded(d: Draw) -> list:
    """Places that fall on each other, in long rows or beside long axes, with weights
    that the coils share or have of their own, and passes that leave axes alone."""
    r, g = d.r, d.g
    k, long_ = r.randint(1, 2), (40, 64, 96, 130, 256, 257, 300, 520, 600)
    room = 3 - k
    front = r.randint(0, room)
    rest = [r.choice([1, 2, 3, 5, 7, 8, 9, 16]) for _ in range(room)]
    short = [r.choice([1, 2, 3, 4, 5, 6, 8, 12, 16]) for _ in range(k)]
    if room and r.random() < 0.6:
        rest[r.randrange(room)] = r.choice(long_)
    elif r.random() < 0.6:
        short[-1] = r.choice([32, 64, 96, 128])
    more = [r.choice([1, 1, 2, 3, 4, 5]) for _ in range(k)]
    grown = [n * m for n, m in zip(short, more, strict=True)]
    coils = r.choice([1, 1, 2, 3, 5, 8, 11])
    lead = (coils, *r.choice([(), (), (1,), (2,)]))
    grid = (*rest[:front], *grown, *rest[front:])
    small = (*rest[:front], *short, *rest[front:])
    if math.prod((*lead, *grid)) > 200_000:
        return []
    places, falls = math.prod(grown), math.prod(short)
    how = r.random()
    onto = torch.arange(places)
    if how < 0.4:  # any order
        onto = torch.randperm(places, generator=g) % falls
    elif k == 1:  # regular, shifted
        onto = (onto + r.randrange(places)) % falls
    else:
        a, b = onto // grown[1], onto % grown[1] + r.randrange(grown[1])
        onto = (a + r.randrange(grown[0])) % short[0] * short[1] + b % short[1]
    if places == falls and r.random() < 0.6:
        onto[torch.rand(places, generator=g) < r.choice([0.2, 0.8])] = -1
        onto[0] = onto.max() if (onto >= 0).any() else 0
        if len(set(onto[onto >= 0].tolist())) < int((onto >= 0).sum()):
            onto[0] = -1
        if (onto < 0).all():
            return []
    onto = onto[:, None]
    if k == 2:
        rows = torch.where(onto < 0, onto, onto.div(short[1], rounding_mode="floor"))
        onto = torch.cat([rows, torch.where(onto < 0, onto, onto % short[1])], -1)
    shape, axis = (*lead, *grid), len(lead) + front
    fold = Fold(onto.reshape(*grown, k), d.cplx(*grown), tuple(short), shape, axis)
    image, F = (*lead[1:], *grid), (*lead, *small)
    centered = r.random() < 0.5
    inner = [i for i in range(len(lead), len(shape)) if r.random() < 0.5]
    inner = inner if r.random() < 0.5 else []

    def maps(space, image):
        w = d.cplx(coils, *space)
        if r.random() < 0.3:
            return mr.Coils(w, image, storage=torch.bfloat16)
        return mr.Coils(w if r.random() < 0.6 else _elsewhere(w, r), image)

    def there():
        A = [*d.weights(image, 3, 3, 1), maps(grid, image)]
        if r.random() < 0.2:
            A.append(RealPart(shape, r.randint(0, coils)))
        A += d.weights(shape, 4, 3, 1)
        axes = [i for i in range(len(lead), len(shape)) if r.random() < 0.4]
        if r.random() < 0.3:
            A += d.transform(shape, axes, centered)
        return [*A, fold, *d.transform(F, inner, centered)]

    A, middle, what = there(), d.weights(F, 3, 4, 2, 1), r.random()
    if r.random() < 0.1:
        middle.append(d.matrix(coils, F, 0))
    if what < 0.35:
        out = A + middle
        if r.random() < 0.5:  # all coils into one image of the short grid
            out.append(maps(small, (*lead[1:], *small)).H)
        return _turned(out) if r.random() < 0.5 else out
    # The way back with the same weights, or with others.
    return [*A, *middle, *_turned(A if what < 0.75 else there())]


def around(d: Draw) -> list:
    """Any small product between a transform and its adjoint. Whether they cancel along
    an axis depends on what differs there, moves, folds, is cut or becomes real."""
    r = d.r
    make = r.choice([_small, _small, _gram, crowd, folded, few])
    inner = make(d)
    for _ in range(r.choice([1, 1, 2])):
        if not inner:
            return []
        a, b = inner[0].ishape, inner[-1].oshape
        k = min(len(a), len(b), 3)
        axes = [i for i in range(1, k + 1) if a[-i] == b[-i] and a[-i] > 3]
        axes = [i for i in axes if a[-i] % 2 == 0 and r.random() < 0.7]
        centered = r.random() < 0.5
        F = d.transform(a, [len(a) - i for i in axes], centered)
        other = centered if r.random() < 0.9 else not centered
        G = _turned(d.transform(b, [len(b) - i for i in axes], other))
        if r.random() < 0.3:
            F, G = _turned(d.transform(a, [len(a) - i for i in axes], centered)), G
            G = d.transform(b, [len(b) - i for i in axes], other)
        inner = [*F, *inner, *G]
        if r.random() < 0.3:
            inner = [d.weight(inner[0].ishape), *inner, d.weight(inner[-1].oshape)]
    return inner


def _small(d: Draw) -> list:
    return drawn(d.r.randrange(1 << 40), 16)


def _gram(d: Draw) -> list:
    """Packed matrices, kept only where they are not zero, as those of a basis."""
    r = d.r
    lead = (*r.choice([(), (2,), (3,)]), r.randint(1, 5))
    space = d.some((1, 2, 4, 6, 9), (1, 2, 4, 6, 9), (4, 8, 10, 16, 24, 48))
    shape, axis = (*lead, *space), len(lead) - 1
    n, behind = shape[axis], shape[axis + 1 :]
    w = d.cplx(n * (n + 1) // 2, *behind)
    for j in range(n):
        w[j + j * (j + 1) // 2].imag.zero_()
    G = _kept(w, shape, axis, r, d.g)
    return [*d.weights(shape, 5, 1), G, *d.weights(shape, 5, 1)]


def planes(d: Draw) -> list:
    """Many small planes of a few coils, some of which add up into one image."""
    r = d.r
    plane = d.some((4, 6, 8, 12, 16, 20), (4, 6, 8, 10, 16, 24, 30))
    many, coils = r.choice([7, 12, 24, 40, 64]), r.choice([1, 2, 3, 4, 6])
    groups = r.choice([1, 1, 2, 3])
    image = (*((groups,) if groups > 1 else ()), many, *plane)
    shape = (coils, *image)
    A = [*d.weights(image, 3, 2), mr.Coils(d.cplx(*shape), image)]
    A += d.weights(shape, 4, 1)
    F = d.transform(shape, [len(shape) - 2, len(shape) - 1], r.random() < 0.5)
    F = F if r.random() < 0.8 else d.transform(shape, [len(shape) - 1], True)
    A += F
    middle = d.weights(shape, 1, 3, 2, 1)
    if r.random() < 0.3:
        axis = r.randrange(len(shape) - 2)
        middle.append(d.matrix(shape[axis], shape, axis))
    if r.random() < 0.15:
        axis = r.randrange(len(shape))
        middle.append(Roll(shape, r.randrange(shape[axis]), axis))
    if groups > 1 and r.random() < 0.4:  # groups into one image too
        w = d.cplx(groups, many, *plane)
        back = _turned(F) + [mr.Coils(d.cplx(*shape), image).H]
        return [*A, *middle, *back, mr.Coils(w, image[1:]).H]
    return [*A, *middle, *_turned(A)]


KINDS = {f.__name__: f for f in (long, crowd, volume, few, folded, around, planes)}
FAMILIES = os.environ.get("MRLANG_FAMILIES", ",".join(KINDS)).split(",")


@pytest.fixture(scope="module", params=["processor", "card"])
def library(request, tmp_path_factory):
    out = tmp_path_factory.mktemp("products")
    if request.param == "processor":
        return card_on_host.for_processor(out, "any")
    if sys.platform != "linux":
        pytest.skip("a block's threads take turns on Linux only")
    unit = card_on_host.RUNTIME / "cuda" / "lines" / "any.cu"
    how = {"define": ("MRLANG_CUBE_LEAST=1",), "guarded": True}
    return card_on_host.lines(out, unit, **how)


@pytest.mark.parametrize("kind", FAMILIES)
def test_large_random_products(kind, library, monkeypatch):
    ran = 0
    for seed in range(FIRST, LAST):
        factors = KINDS[kind](Draw(seed))
        if not factors or max(math.prod(f.oshape) for f in factors) > 400_000:
            continue
        place = functools.partial(_at_an_edge, front=seed % 3 == 0)
        how = {"factors": factors, "place": place}
        refused = _checked(seed, library, monkeypatch, **how)
        assert refused is None or refused in REFUSED, (seed, refused)
        ran += refused is None
    assert ran > 0.5 * (LAST - FIRST), ran


@pytest.mark.parametrize("seed", [65602676, 65603929])
def test_sums_of_transforms_that_go_on(seed, library, monkeypatch):
    """On one thread the first term went on without the others."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        assert _checked(seed, library, monkeypatch, factors=around(Draw(seed))) is None
    finally:
        torch.set_num_threads(before)
