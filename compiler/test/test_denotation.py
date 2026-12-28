"""Every rule for products against what the operators mean (denotation.py).

Random products are rewritten by the real compiler, and what comes out is to be
the same function of the image, for the weights and the operators nobody knows,
as what went in.  In double precision a wrong rule differs by about one, a right
one by rounding.  ``MRLANG_SEEDS=first:last`` takes other products than the fixed
ones.
"""

import collections
import functools
import os
import pathlib
import subprocess

import numpy as np
import pytest
from denotation import Kernels, Lattice, Meaning, Samples, Slices, parse

OPT = pathlib.Path(__file__).parents[2] / "build" / "compiler" / "mrlang-opt"
PRODUCT, NORMAL = (f"--mri-simplify-products{n}" for n in ("", "=normal=true"))
PLANES, ITEMS = (f"--mri-simplify-products={n}=true" for n in ("planes", "items"))
WAYS = [
    (PRODUCT,),
    (NORMAL,),
    (PRODUCT, PLANES),
    (NORMAL, PLANES),
    (PRODUCT, ITEMS),
    (NORMAL, ITEMS),
]


class Writer:
    """A function that applies one random operator, as text and with its values."""

    def __init__(self, seed: int):
        self.seed, self.rng = seed, np.random.default_rng(seed)
        self.lines, self.given, self.values = [], [], []
        self.unknown, self.by_unit, self.count = {}, set(), 0
        self.types = {}  # of the operators, by name
        self.known = self.rng.random() < 0.4  # sizes in the types
        self.ranks = False  # or only how many there are

    def chance(self, p: float) -> bool:
        return self.rng.random() < p

    def pick(self, *of):
        return of[self.rng.integers(len(of))]

    def tensor(self, shape, element="complex<f32>", known=False) -> str:
        """A size of one is known to be one; the others may be."""
        known = known or self.known
        if self.ranks:
            dims = ["?"] * len(shape)
        else:
            dims = [str(n) if known or n == 1 else "?" for n in shape]
        return f"tensor<{''.join(d + 'x' for d in dims)}{element}>"

    def linop(self, into, onto=None, known=False) -> str:
        onto = into if onto is None else onto
        return f"!mri.linop<{self.tensor(into)} -> {self.tensor(onto, known=known)}>"

    def emit(self, text: str, kind: str | None = None) -> str:
        """``kind``: its type, where that is not what comes last."""
        self.count += 1
        name = f"%v{self.count}"
        self.lines.append(f"  {name} = {text}")
        self.types[name] = kind or text[text.rindex("!mri.linop") :]
        return name

    def argument(self, value, kind: str) -> str:
        self.values.append(value)
        self.given.append((f"%g{len(self.given)}", kind))
        return self.given[-1][0]

    def noise(self, shape, real=False):
        x = self.rng.normal(size=shape)
        return x if real else x + 1j * self.rng.normal(size=shape)

    # Each is (name, sizes in, sizes out).

    def weights(self, into, onto=None, w=None, kind=None, attrs=()):
        """``w``: the shape of the weights, aligned on the right."""
        onto = tuple(into if onto is None else onto)
        if w is None:
            w = [n if self.chance(0.6) else 1 for n in onto]
            if len(into) < len(onto):  # maps have values for every coil
                w[: len(onto) - len(into)] = onto[: len(onto) - len(into)]
                if self.chance(0.1):  # or one for all coils
                    w[0] = 1
            while len(w) > 1 and w[0] == 1 and self.chance(0.5):
                w = w[1:]
        kind = kind or self.pick("real", "complex", "pairs")
        # What says how often the input is repeated is in the type then.
        short = len(onto) > len(into) and tuple(w[: -len(into)]) != onto[: -len(into)]
        lead = len(onto) - len(w)
        varies = sum(1 << lead + d for d, n in enumerate(w) if n > 1)
        attrs = [a.format(varies=varies) for a in attrs]
        if kind == "pairs":
            value, attrs = self.noise((*w, 2), True), ["pairs", *attrs]
            weights = self.tensor((*w, 2), "bf16").replace("x?xbf16", "x2xbf16")
            weights = weights.replace("<?xbf16", "<2xbf16")
        else:
            value = self.noise(w, kind == "real")
            weights = self.tensor(w, "f32" if kind == "real" else "complex<f32>")
        said = f" {{{', '.join(attrs)}}}" if attrs else ""
        text = (
            f"mri.multiply {self.argument(value, weights)}{said} : {weights} as "
            f"{self.linop(into, onto, known=short)}"
        )
        return self.emit(text), tuple(into), onto

    def fft(self, shape, axes=None):
        if axes is None:
            axes = sorted(
                self.rng.permutation(len(shape))[: self.rng.integers(1, 1 + len(shape))]
            )
        said = f"axes = array<i64: {', '.join(map(str, axes))}>"
        said += ", centered" * self.chance(0.5) + ", inverse" * self.chance(0.1)
        return self.emit(f"mri.fft {{{said}}} : {self.linop(shape)}"), shape, shape

    def regular(self, lattice, shape):
        said = [name for name, holds in lattice.flags.items() if holds]
        first = (
            lattice.lines if lattice.other < 0 else min(lattice.lines, lattice.other)
        )
        kind = self.tensor((2,) * (len(shape) - first), "f32")
        given = f" {{{', '.join(said)}}}" if said else ""
        text = f"mri.regular {self.argument(lattice, kind)} along {lattice.other}, "
        text += f"{lattice.lines}{given} : {kind} as "
        return self.emit(text + self.linop(shape)), shape, shape

    def bands(self, slices, shape, axis):
        moved, even = slices.moves is not None, False
        if moved:
            even = bool((slices.size == slices.size[0]).all())
        said = ", ".join(["moved"] * moved + ["even"] * even)
        kind = self.tensor((2,) * (len(shape) - axis))
        text = f"mri.bands {self.argument(slices, kind)} along {axis}"
        text += f"{f' {{{said}}}' if said else ''} : {kind} as "
        onto = (*shape[:axis], 1, *shape[axis + 1 :])
        return self.emit(text + self.linop(shape, onto)), shape, onto

    def matrix(self, shape, axis=None, out=None, rank=None, few=False):
        axis = self.rng.integers(len(shape)) if axis is None else axis
        out = shape[axis] if out is None else out
        rest = shape[len(shape) - (rank or 0) :] if rank else ()
        real = self.chance(0.4)
        w = (out, shape[axis], *rest)
        kind = self.tensor(w, "f32" if real else "complex<f32>")
        onto = (*shape[:axis], out, *shape[axis + 1 :])
        name = self.argument(self.noise(w, real), kind)
        said = f"axis = {axis} : i64{', few' * few}"
        text = f"mri.mix {name} {{{said}}} : {kind} as "
        return self.emit(text + self.linop(shape, onto)), shape, onto

    def packed(self, shape, axis, rest):
        n = shape[axis]
        real = self.chance(0.5)
        value = self.noise((n * (n + 1) // 2, *rest), real)
        for i in range(n):  # a Hermitian matrix has a real diagonal
            value[i + i * (i + 1) // 2] = value[i + i * (i + 1) // 2].real
        kind = self.tensor(value.shape, "f32" if real else "complex<f32>")
        text = f"mri.mix {self.argument(value, kind)} {{axis = {axis} : i64, "
        text += f"packed = true}} : {kind} as {self.linop(shape)}"
        return self.emit(text), shape, shape

    def opaque(self, shape, how=None, axis=None, out=None, attrs=()):
        axis = int(self.rng.integers(len(shape))) if axis is None else axis
        out = shape[axis] if out is None else out
        name = len(self.unknown)
        if how is None:
            how = self.pick("", "unitary", "hermitian", "half turn", "normal")
        said = {
            "unitary": ["isometry", "coisometry"],
            "half turn": ["isometry", "coisometry", "hermitian"],
            "hermitian": ["hermitian"],
            "normal": ["normal", "conormal"],
        }.get(how, [])
        if out != shape[axis]:
            said = ["isometry" if out > shape[axis] else "coisometry"]
        said = [*said, *attrs]
        if self.chance(0.6):
            said.append(f"along = array<i64: {axis}>")
        self.unknown[name] = axis, shape[axis], out
        onto = (*shape[:axis], out, *shape[axis + 1 :])
        attrs = f" {{{', '.join(said)}}}" if said else ""
        text = f"mri.opaque {name}{attrs} as {self.linop(shape, onto)}"
        return self.emit(text), shape, onto

    def scale(self, shape, real=None):
        real = self.chance(0.5) if real is None else real
        z = self.pick(0.5, -2.0, 1.0), 0.0 if real else self.pick(1.0, -0.5)
        text = f"mri.scale {z[0]:e}, {z[1]:e} as {self.linop(shape)}"
        return self.emit(text), shape, shape

    def real(self, shape):
        count = int(self.rng.integers(1, shape[0] + 1))
        scale = ""
        if self.chance(0.3):
            kind = self.tensor(shape[1:])
            scale = f" scale {self.argument(self.noise(shape[1:]), kind)} : {kind}"
        text = f"mri.real_part {self.argument(count, 'index')}{scale} as "
        return self.emit(text + self.linop(shape)), shape, shape

    def adjoint(self, f):
        name, into, onto = f
        kind = self.types[name]
        turned = " -> ".join(kind.removeprefix("!mri.linop<")[:-1].split(" -> ")[::-1])
        turned = f"!mri.linop<{turned}>"
        return self.emit(f"mri.adjoint {name} : {kind}", turned), onto, into

    def product(self, *factors):
        """In the order of the product: the last is applied first."""
        kinds = [self.types[f[0]] for f in factors]
        into, onto = (
            k.removeprefix("!mri.linop<")[:-1].split(" -> ")
            for k in (kinds[-1], kinds[0])
        )
        name = self.emit(
            f"mri.compose {', '.join(f[0] for f in factors)} : {', '.join(kinds)}",
            f"!mri.linop<{into[0]} -> {onto[1]}>",
        )
        return name, factors[-1][1], factors[0][2]

    def around(self, right, middle=()):
        """``E^H W E``, as a product of products or as one of all factors."""
        if self.chance(0.5):
            e = self.product(*right)
            return self.product(self.adjoint(e), *middle, e)
        return self.product(*[self.adjoint(f) for f in right[::-1]], *middle, *right)

    def sum(self, terms, apart=False):
        re = ", ".join(f"{self.pick(1.0, -0.5, 2.0, 0.0):e}" for _ in terms)
        im = ", ".join(f"{self.pick(0.0, 0.0, 0.0, 1.5):e}" for _ in terms)
        kinds = ", ".join(self.types[t[0]] for t in terms)
        into, onto = terms[0][1:]
        if apart:
            into, onto = ((len(terms) * s[0], *s[1:]) for s in (into, onto))
        name = self.emit(
            f"mri.sum {', '.join(t[0] for t in terms)} times [{re}] "
            f"[{im}]{' {apart}' if apart else ''} : {kinds} as "
            f"{self.linop(into, onto)}"
        )
        return name, into, onto

    def function(self, f, reads=None) -> str:
        """``reads``: the sizes of what it is applied to, where these are not those
        of its type (terms side by side)."""
        name, into, onto = f
        x = self.argument(self.noise(reads or into), self.tensor(into))
        out = self.types[name].removeprefix("!mri.linop<")[:-1].split(" -> ")[1]
        self.lines.append(f"  %y = mri.apply {name}, {x} : {self.types[name]}, ")
        self.lines[-1] += f"{self.tensor(into)}\n  return %y : {out}"
        given = ", ".join(f"{n}: {k}" for n, k in self.given)
        body = "\n".join(self.lines)
        return f"func.func @s{self.seed}({given}) -> {out} {{\n{body}\n}}\n"


# ----------------------------------------------------------- random operators


def shape(w: Writer, rank=None):
    return tuple(int(n) for n in w.rng.integers(1, 5, size=rank or w.pick(2, 2, 3)))


def chain(w: Writer, into, steps: int):
    """Factors that can stand beside each other, in the order of the product."""
    out, now = [], tuple(into)
    for _ in range(steps):
        kind = w.pick("fft", "weights", "weights", "opaque", "matrix", "scale", "maps")
        if kind == "maps" and len(now) < 4:
            f = w.weights(now, (w.pick(2, 3), *now))
        elif kind == "fft":
            f = w.fft(now)
        elif kind == "opaque":
            f = w.opaque(now)
        elif kind == "matrix":
            f = w.matrix(now, out=w.pick(None, 2, 3))
        elif kind == "scale":
            f = w.scale(now)
        else:
            attrs = ["varies = {varies} : i64"] if w.chance(0.5) else []
            attrs += ["roomy"] if attrs and w.chance(0.5) else []
            f = w.weights(now, attrs=attrs)
        out.insert(0, f)
        now = f[2]
    return out, now


def anything(w: Writer):
    """A product of anything, or one around its adjoint and weights."""
    right, now = chain(w, shape(w), int(w.rng.integers(1, 5)))
    if w.chance(0.2):
        return w.product(*right)
    middle, last = chain(w, now, int(w.rng.integers(0, 2)))
    if last != now:
        middle = []
    if w.chance(0.2):
        right.append(w.real(right[-1][1]))
    if w.chance(0.1):
        zero = w.emit(f"mri.zero as {w.linop(now)}")
        middle.append((zero, now, now))
    return w.around(right, middle)


def cartesian(w: Writer):
    """Maps, a basis, zero-filling, a transform and weights along some axes."""
    image = shape(w, 3)
    lead = (w.pick(2, 3),) * w.chance(0.4)
    coils = (w.pick(1, 2, 3), *lead, *image)
    maps = [n if d == 0 or d > len(lead) else 1 for d, n in enumerate(coils)]
    maps = [n if w.chance(0.8) or d == 0 else 1 for d, n in enumerate(maps)]
    right, now = [w.weights((*lead, *image), coils, maps)], coils
    if w.chance(0.3):
        axis = len(coils) - 1 - int(w.rng.integers(3))
        right.insert(0, w.opaque(now, "", axis, now[axis] + 2))
        now = right[0][2]
    many = w.pick(2, 3, 3)
    right.insert(0, w.fft(now, range(len(now) - many, len(now))))
    if lead and w.chance(0.7):
        rest = [n if w.chance(0.5) else 1 for n in now[2:]]
        middle = [w.packed(now, 1, rest)]
    else:
        alike = [n if w.chance(0.5) else 1 for n in now]
        for _ in range(w.pick(0, 1, 4)):  # those in front may be left out
            alike = alike[1:] if alike[0] == 1 and len(alike) > 1 else alike
        middle = [w.weights(now, w=alike)]
    if not lead and w.chance(0.3):
        return w.around([middle[0], *right])
    return w.around(right, middle)


def frames(w: Writer):
    """A basis along the frames, and a pattern over frames and samples."""
    rest, lead = shape(w, w.pick(1, 2)), shape(w, 1) * w.chance(0.4)
    count, coefficients = w.pick(3, 4), w.pick(2, 3)
    into = (*lead, coefficients, *rest)
    along = w.pick(None, None, *range(1, len(rest) + 1))
    basis = w.matrix(into, len(lead), count, along, few=w.chance(0.7))
    onto = basis[2]
    pattern = [n if w.chance(0.7) else 1 for n in onto[w.pick(0, len(lead)) :]]
    if w.chance(0.4):
        kind = w.pick("real", "real", "complex", "pairs")
        once = w.weights(onto, w=pattern, kind=kind, attrs=["varies = {varies} : i64"])
        return w.around([basis], [once])
    right = [w.weights(onto, w=pattern), basis]
    if w.chance(0.4):
        right.append(w.weights(into[1:], into) if len(into) > 2 else w.fft(into))
    return w.around(right)


def behind(w: Writer):
    """Weights around weights, and behind an operator that can take them."""
    space = shape(w)
    attrs = ["varies = {varies} : i64"] + ["roomy"] * w.chance(0.5)
    turn = w.opaque(space, "unitary")
    carried = [f"carried = {len(w.unknown) - 1} : i64"] * w.chance(0.7)
    middle = [w.weights(space, attrs=attrs + carried)]
    for _ in range(w.pick(0, 1, 2)):
        outer = w.weights(space, attrs=attrs)
        if w.chance(0.8):
            middle = [w.adjoint(outer), *middle, outer]
        else:
            middle = [outer, *middle, w.adjoint(outer)]
    right = [turn] + ([w.fft(space)] if w.chance(0.3) else [])
    return w.around(right, middle)


def sums(w: Writer, depth=2):
    """Terms from a few operators, so that some have the same ends."""
    space = shape(w)
    ends = [w.fft(space), w.opaque(space), w.weights(space), w.scale(space)]
    form = w.pick(0, 3)
    marked = [f"weights = {form} : i64"]
    inside = [w.weights(space, kind="real", attrs=marked) for _ in range(2)]
    inside.append(w.opaque(space, "", attrs=marked))

    first, last = w.pick(*ends), w.pick(*ends)
    shared = w.chance(0.4)

    def term(depth):
        if shared:
            return w.product(first, w.pick(*inside), last)
        if depth and w.chance(0.3):
            return w.sum([term(depth - 1) for _ in range(w.pick(1, 2, 3))])
        right = [w.pick(*ends) for _ in range(w.pick(1, 1, 2))]
        middle = [w.pick(*inside) for _ in range(w.pick(0, 1, 1, 2))]
        if w.chance(0.5):
            return w.around(right, middle)
        return w.product(w.pick(*ends), *middle, *right)

    if w.chance(0.2):
        some = [term(0) for _ in range(w.pick(1, 2))]
        return w.sum([w.sum(some, apart=True)])
    out = w.sum([term(depth) for _ in range(w.pick(2, 3, 4))])
    return w.product(w.pick(*ends), out) if w.chance(0.2) else out


def units(w: Writer):
    """Maps, matrices or a real part around a sum over units."""
    space = shape(w, 3)
    sets = w.chance(0.3)
    image = (w.pick(2, 3), *space[1:]) if sets or w.chance(0.5) else space[1:]
    if len(image) == 3:
        right = [w.matrix(image, 0, space[0], w.pick(1, 2, 2))]
        if w.chance(0.5):
            right.append(w.real(image))
    else:
        right = [w.weights(image, space)]
    w.unknown[name := len(w.unknown)] = int(w.rng.integers(3)), None, None
    axis = w.unknown[name][0]
    w.unknown[name] = axis, space[axis], space[axis]
    w.by_unit.add(name)
    body = w.emit(f"mri.opaque {name} as {w.linop(space)}")
    said = "".join(
        f", {a}" for a in ("maps", "matrix", "filled", "apart") if w.chance(0.7)
    )
    parity = w.pick("1", "1, 2")
    middle = w.emit(
        f"mri.units {body} {{parity = array<i64: {parity}>{said}}} : {w.linop(space)}"
        f" as {w.linop(space)}"
    )
    return w.around(right, [(middle, space, space)])


def beside(w: Writer):
    """Terms that are the same product but for some weights, side by side."""
    many = w.pick(2, 3)
    repeat, adds = w.chance(0.5), w.chance(0.5)
    kinds = [w.pick("fft", "opaque", "same", "own") for _ in range(w.pick(1, 2, 3))]
    if w.chance(0.5):  # nothing before a transform of samples but weights
        kinds = [k for k in kinds if k in ("same", "own")]
        turn = _off_grid(w)[:3]
        space = now = turn[1]
        kinds = ["own"] * w.chance(0.2) + ["matrix"] * w.chance(0.4) + ["nufft", *kinds]
    else:
        space = now = shape(w)
        kinds += ["matrix"] * w.chance(0.4)
    kinds = ["own"] * adds + kinds + ["own"] * repeat
    if w.chance(0.3):
        kinds.insert(0, "same")
    columns = []
    for kind in kinds[::-1]:
        if kind == "own":
            like = [n if w.chance(0.6) else 1 for n in now]
            form, turned = w.pick("real", "complex", "pairs"), w.chance(0.3)
            of = [w.weights(now, w=like, kind=form) for _ in range(many)]
            columns.insert(0, [w.adjoint(f) for f in of] if turned else of)
            continue
        if kind == "nufft":
            f = turn
        elif kind == "matrix":
            f = w.matrix(now, out=w.pick(None, 2, 3))
        else:
            f = {"fft": w.fft, "opaque": w.opaque, "same": w.weights}[kind](now)
        columns.insert(0, [f] * many)
        now = f[2]
    terms = [w.product(*(c[t] for c in columns)) for t in range(many)]
    said = ", ".join(["repeat"] * repeat + ["sum"] * adds)
    name = w.emit(
        f"mri.batch {', '.join(t[0] for t in terms)}{f' {{{said}}}' if said else ''} : "
        f"{', '.join(w.types[t[0]] for t in terms)} as {w.linop(space, now)}"
    )
    return (name, space, now), None if repeat else (many, *space)


def _grid(w: Writer, first: int, sizes, last: int):
    """Sizes with ``sizes`` from the axis ``first`` on, and ``last`` behind them."""
    shape = [int(n) for n in w.rng.integers(1, 4, size=first + last)]
    return (*shape[:first], *sizes, *shape[first:])


def _transform(w: Writer, shape, needs):
    """Centred, over ``needs`` and perhaps other axes; now and then another one."""
    also = [a for a in range(len(shape)) if a in needs or w.chance(0.4)]
    if w.chance(0.1):
        return w.fft(shape, also)
    said = f"axes = array<i64: {', '.join(map(str, also))}>, centered"
    return w.emit(f"mri.fft {{{said}}} : {w.linop(shape)}"), shape, shape


def _one_way_or_both(w: Writer, weights, transform):
    """``F^H W F``, ``W F`` or ``F^H W``, and something around it."""
    into = transform[1]
    outer = [w.weights(into)] if w.chance(0.4) else []
    if w.chance(0.6):
        return w.around([transform, *outer], [weights])
    if w.chance(0.5):
        return w.product(weights, transform, *outer)
    return w.product(*map(w.adjoint, outer), w.adjoint(transform), weights)


def lattices(w: Writer):
    """Samples on a lattice beside a transform: one axis or two, in either order,
    the lines shifted against each other by whole places, by parts of one or not."""
    w.ranks = w.chance(0.95)  # as from the frontend
    m1, m2, p = (int(n) for n in w.rng.integers(1, 5, size=3))
    spacing = w.pick(1, 2, 3, 4)
    single = w.chance(0.2)
    if single:
        m1 = spacing = 1
    values = w.rng.integers(1, 4, size=(m1, m2)) / 2
    if w.chance(0.3):
        values = values * w.rng.choice([-1, 1], (m1, m2))
    if w.chance(0.2):  # a sample of the lattice may be missing
        values = values * w.rng.choice([0, 1], (m1, m2))
    values = values[:1] if w.chance(0.5) else values
    values = values[:, :1] if w.chance(0.4) else values
    lead, behind = int(w.rng.integers(3)), int(w.rng.integers(2))
    turned = not single and w.chance(0.5)
    other, lines = (lead + 1, lead) if turned else (lead, lead + 1)
    if single:
        other, lines = -1, lead
    grid = m1 * spacing, m2 * p
    lattice = Lattice(
        grid,
        spacing,
        int(w.rng.integers(spacing)),
        int(w.rng.integers(spacing)) if w.chance(0.7) else 0,
        p,
        int(w.rng.integers(p)),
        np.broadcast_to(values, (m1, m2)),
        other,
        lines,
        behind,
    )
    sizes = grid[1:] if single else grid[::-1] if turned else grid
    shape = _grid(w, lead, sizes, behind)
    needs = {lines} if single else {lines, other}
    if w.chance(0.1):
        needs = {lines}
    return _one_way_or_both(w, w.regular(lattice, shape), _transform(w, shape, needs))


def ramps(w: Writer):
    """A step along the readout between the lines that were sampled, on a lattice or
    anyhow, and their adjoint; now and then along another axis than it should be."""
    lead, n = int(w.rng.integers(3)), int(w.rng.integers(2, 6))
    if w.chance(0.5):
        w.ranks = w.chance(0.95)  # else no fold is made
        p, m = (int(k) for k in w.rng.integers(1, 5, size=2))
        values = w.rng.integers(1, 4, size=(1, m)) / 2
        values = values[:, :1].repeat(m, 1) if w.chance(0.4) else values
        start = int(w.rng.integers(p))
        lattice = Lattice((1, m * p), 1, 0, 0, p, start, values, -1, lead, 1)
        shape = _grid(w, lead, (m * p, n), 0)
        weights = [w.regular(lattice, shape)]
    else:
        shape = _grid(w, lead, (*w.rng.integers(1, 5, size=2), n), 0)
        alike = [d if w.chance(0.8) else 1 for d in shape[lead:-1]]
        alike = (*alike, n if w.chance(0.1) else 1)
        weights = [w.weights(shape, w=alike, kind="real") for _ in range(2)]
        weights[0] = w.adjoint(weights[0]) if w.chance(0.5) else weights[0]
    axis = len(shape) - 1 if w.chance(0.9) else lead
    name = 1000 + w.seed
    w.unknown[name] = w.noise((shape[axis],) * 2)
    R = w.emit(f"mri.readout {name} along {axis} as {w.linop(shape)}"), shape, shape
    F = _transform(w, shape, {len(shape) - 1, *range(lead, len(shape) - 1)})
    middle = [*weights[:1], R, *weights[1:]]
    outer = [w.weights(shape)] if w.chance(0.4) else []
    return w.product(*map(w.adjoint, outer), w.adjoint(F), *middle, F, *outer)


def slices(w: Writer):
    """Slices excited together, whose phases move them by whole places or do not."""
    w.ranks = w.chance(0.95)
    count, m, p = (int(n) for n in w.rng.integers((2, 1, 1), 5))
    first, behind = int(w.rng.integers(p)), int(w.rng.integers(2))
    if w.chance(0.4):
        given = [w.noise((count, m))]
    else:
        moves, size = w.rng.integers(-3, 4, size=count), w.rng.uniform(0.5, 2, m)
        size = size[:1].repeat(m) if w.chance(0.5) else size
        starts = np.exp(2j * np.pi * w.rng.random(count))
        turned = np.exp(2j * np.pi * np.outer(moves, np.arange(m)) / m)
        given = [starts[:, None] * size * turned, moves, starts, size]
    axis = int(w.rng.integers(2))
    shape = _grid(w, axis, (count, m * p), behind)
    M = w.bands(Slices(m * p, p, first, given[0], behind, *given[1:]), shape, axis)
    also = [a for a in range(axis + 2, len(shape)) if w.chance(0.5)]
    F = _transform(w, shape, {axis + 1, *also})
    outer = [w.weights(shape)] if w.chance(0.4) else []
    if w.chance(0.6):
        return w.around([M, F, *outer])
    A = w.product(M, F, *outer)
    return A if w.chance(0.5) else w.adjoint(A)


def _off_grid(w: Writer):
    """A transform of samples off the grid, by any of its schedules."""
    w.ranks = True
    d = w.pick(1, 2, 2, 3)
    image = tuple(int(n) for n in w.rng.integers(1, 5 if d < 3 else 4, size=d))
    way = [w.pick("filled", "parity", "parity", "periodic") for _ in image]
    grid = [
        n if k != "filled" else 2 * n - 1 + int(w.rng.integers(3))
        for n, k in zip(image, way, strict=True)
    ]
    parity, periodic = (
        tuple(a for a, k in enumerate(way) if k == name)
        for name in ("parity", "periodic")
    )
    count = w.pick(2, 3) if w.chance(0.5) else None
    frames, samples = w.pick(1, 3, 4) if count else 1, int(w.rng.integers(2, 6))
    at = w.rng.uniform(-0.5, 0.5, (frames, samples, d)) * image
    for a in periodic:  # every sample is on the grid
        at[..., a] = np.round(at[..., a])
    basis = None if count is None else w.noise((frames, count), w.chance(0.5))
    weights = w.rng.uniform(0, 2, (frames, samples))
    centered = w.chance(0.5)
    given = Samples(at, weights, image, grid, parity, periodic, centered, basis)

    lead = () if w.chance(0.3) else (w.pick(1, 2, 3),)
    into = (*lead, *([count] if count else []), *image)
    onto = (*lead, *([frames] if count else []), samples)
    first = len(into) - d
    of = f"tensor<{'?x' * (d + 1)}f32>"
    # Without a grid nothing was planned, and it stays as it is.
    planned = w.chance(0.95)
    sizes = (*into, *into[:first], *grid) if planned else ()
    said = []
    for name, some in ("axes", range(d)), ("parity", parity), ("periodic", periodic):
        listed = ", ".join(str(first + a) for a in some)
        said.append(f"{name} = array<i64{': ' * bool(some)}{listed}>")
    said += ["basis"] * (count is not None) + ["centered"] * centered
    names = [w.argument(int(n), "index") for n in sizes]
    text = f"mri.nufft {w.argument(given, of)} sizes ({', '.join(names)}) "
    text += f"{{{', '.join(said)}}} : {of} as {w.linop(into, onto)}"
    return w.emit(text), into, onto, len(lead), d


def trajectories(w: Writer):
    """The normal operator of samples off the grid."""
    *turn, lead, d = _off_grid(w)
    into = turn[1]
    right = [tuple(turn)]
    if lead and w.chance(0.7):
        alike = (*into[:1], *(1,) * (len(into) - d - 1), *into[len(into) - d :])
        right.append(w.weights(into[1:], into, alike))
    elif w.chance(0.4):
        right.append(w.weights(into))
    if w.chance(0.1):
        return w.product(*right)
    return w.around(right)


def segments(w: Writer):
    """Terms with weights of their own on the samples, added up: after a transform to
    samples off the grid, or after the matrix of a basis that follows a transform."""
    w.ranks = True
    many, repeat = w.pick(2, 3), w.chance(0.5)
    if w.chance(0.5):
        shared = [_off_grid(w)[:3]]
    else:
        rest, lead = shape(w, w.pick(1, 2)), shape(w, 1) * w.chance(0.5)
        into = *lead, w.pick(2, 3), *rest
        if w.chance(0.15):
            shared = [w.packed(into, len(lead), ())]
        else:
            along = w.pick(None, *range(1, len(rest) + 1))
            shared = [w.matrix(into, len(lead), w.pick(1, 3, 4), along)]
        shared += [w.fft(into)] * w.chance(0.7)
    into, onto = shared[-1][1], shared[0][2]
    if w.chance(0.4):
        shared.append(w.weights(into))

    def own(space):
        like, form = [n if w.chance(0.6) else 1 for n in space], w.pick(
            "real", "complex"
        )
        of = [w.weights(space, w=like, kind=form) for _ in range(many)]
        return [w.adjoint(f) for f in of] if w.chance(0.3) else of

    masks = [[w.weights(onto)] * w.chance(0.3) for _ in range(2)]
    first, last = own(onto), own(into) if repeat else None
    terms = [
        w.product(
            *masks[0], first[t], *masks[1], *shared, *([last[t]] if repeat else [])
        )
        for t in range(many)
    ]
    said = ", ".join(["repeat"] * repeat + ["sum"])
    name = w.emit(
        f"mri.batch {', '.join(t[0] for t in terms)} {{{said}}} : "
        f"{', '.join(w.types[t[0]] for t in terms)} as {w.linop(into, onto)}"
    )
    return (name, into, onto), None if repeat else (many, *into)


def grappa(w: Writer):
    """Kernels in k-space between the samples and the coil maps."""
    w.ranks = True
    coils, d, p = w.pick(1, 2, 3), w.pick(1, 2), w.pick(1, 2, 3)
    slices = w.pick(2, 3) if w.chance(0.4) else None
    image = (p * int(w.rng.integers(1, 4)), *w.rng.integers(1, 4, size=d - 1).tolist())
    items, wrap = slices or 1, w.chance(0.85)
    on = np.zeros(image)
    first = int(w.rng.integers(p))
    on[first::p] = 1
    of = {}
    for _ in range(3):  # from one line of the pattern to another where slices part
        far = int(w.rng.integers(-2, 3)) * (p if slices else 1)
        offset = (far, *w.rng.integers(-1, 2, size=d - 1).tolist())
        of[offset] = w.noise((items, coils, coils))
    if slices and not wrap:  # nothing past the edge
        of = {k: v for k, v in of.items() if abs(k[0]) < image[0]}
    of = of or {(0,) * d: w.noise((items, coils, coils))}
    rows = np.exp(2j * np.pi * w.rng.random((slices, image[0]))) if slices else None
    name = len(w.unknown)
    w.unknown[name] = Kernels(of, wrap, rows)

    # What is shared by all coils has axes of size one in front.
    kind = f"tensor<{'?x' * d}f32>"
    lattice = w.argument(on, kind)
    said = ["wrap"] * wrap + ["slices"] * bool(slices)
    said = f" {{{', '.join(said)}}}" if said else ""
    space = (coils, items, *image)
    into = (coils, *image) if slices else space
    text = f"mri.kernels {name}, {lattice} axes {d}{said} : {kind} as "
    G = w.emit(text + w.linop(into, space)), into, space
    maps = w.weights((items, *image), space, space)
    F = _transform(w, space, set(range(2, 2 + d)) if w.chance(0.9) else {1})
    # Without the lines between the samples it is what it was, for slices.
    mask = []
    if slices and w.chance(0.6):
        text = f"mri.multiply {lattice} : {kind} as {w.linop(space)}"
        mask = [(w.emit(text), space, space)]
        mask = [w.adjoint(mask[0])] if w.chance(0.5) else mask
    elif not slices and w.chance(0.2):
        mask = [w.weights(space)]
    more = [w.weights(into)] if w.chance(0.4) else []
    if w.chance(0.5):
        return w.product(w.adjoint(maps), w.adjoint(F), *mask, G, *more)
    mask = [w.adjoint(m) for m in mask]
    return w.product(*map(w.adjoint, more), w.adjoint(G), *mask, F, maps)


FAMILIES = (
    *(anything, cartesian, frames, behind, sums, units, beside),
    *(lattices, slices, trajectories, segments, grappa, ramps),
)


def written(seed: int):
    w = Writer(seed)
    made = FAMILIES[seed % len(FAMILIES)](w)
    f, reads = made if isinstance(made[0], tuple) else (made, None)
    return w, w.function(f, reads)


def rewritten(text: str, *passes: str) -> dict:
    done = subprocess.run(
        [str(OPT), *passes, "--mlir-print-op-generic", "-"],
        input=text,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr[:3000]
    return parse(done.stdout)


def value(w: Writer, f) -> np.ndarray:
    return Meaning(f, w.values, w.unknown, w.seed, w.by_unit).result


def news(before, after) -> set[str]:
    """What only a rule writes: operators that were not there, factors inside of
    units, shorter transforms, sums of weights between ends that terms share."""
    out = {s.name.removeprefix("mri.") for s in after.steps if not before.count(s.name)}
    axes = [
        {tuple(s.attrs["axes"]) for s in f.steps if s.name == "mri.fft"}
        for f in (before, after)
    ]
    if axes[1] - axes[0]:
        out.add("fewer axes")
    between = [
        sum(s.name == "mri.compose" and bool(set(s.operands) & sums) for s in f.steps)
        for f in (before, after)
        for sums in [{s.results[0] for s in f.steps if s.name == "mri.sum"}]
    ]
    if between[1] > between[0]:
        out.add("shared ends")
    made = {s.results[0]: s for s in after.steps if s.results}
    for s in after.steps:
        if s.name == "mri.units" and made[s.operands[0]].name == "mri.compose":
            out.add("inside units")
        if s.name in ("mri.nufft", "mri.each") and s.attrs["operandSegmentSizes"][-1]:
            out.add(f"sum in {s.name.removeprefix('mri.')}")
        if s.name == "mri.convolve" and len(s.operands) > 1:
            out.add("weights in convolve")
    return out


def differences(seeds) -> tuple[dict, collections.Counter]:
    """The products that a rule changed the meaning of, and how often each kind of
    operator that only a rule writes was there."""
    cases = [written(seed) for seed in seeds]
    text = "".join(t for _, t in cases)
    given = rewritten(text)
    wrong, seen = {}, collections.Counter()
    before = {w.seed: value(w, given[f"s{w.seed}"]) for w, _ in cases}
    for way in WAYS:
        after = rewritten(text, *way)
        for w, _ in cases:
            f, y = after[f"s{w.seed}"], before[w.seed]
            seen.update(news(given[f.name], f))
            try:
                off = np.abs(value(w, f) - y).max() / max(np.abs(y).max(), 1e-3)
            except ValueError:  # weights of the wrong shape
                off = np.inf
            if not off < 1e-9:
                wrong[(w.seed, *way)] = float(off)
    return wrong, seen


FIRST, LAST = map(int, os.environ.get("MRLANG_SEEDS", "0:3300").split(":"))
SEEDS = [range(k, min(k + 550, LAST)) for k in range(FIRST, LAST, 550)]
differences_of = functools.cache(differences)


@pytest.mark.parametrize("some", SEEDS, ids=str)
def test_a_rewritten_product_means_what_it_did(some):
    wrong, _ = differences_of(some)
    assert not wrong, f"{len(wrong)} wrong: {dict(list(wrong.items())[:8])}"


def test_every_rule_was_there():
    """What is asked of the products above would hold for none as well."""
    seen = sum((differences_of(some)[1] for some in SEEDS), collections.Counter())
    made = "energy times carried gram normal flat items each zero fold held"
    made = made.split() + ["transfer", "units", "phase", "merged", "convolve"]
    made += ["fewer axes", "inside units", "shared ends"]
    made += ["sum in nufft", "sum in each", "weights in convolve"]
    assert not [name for name in made if seen[name] < 10], seen


def test_what_the_check_found_stays_repaired():
    """Weights stored as pairs have one axis more; an inverse transform with fewer
    axes is still one; coils that share their weights are as many as they are; weights
    below zero have no real root."""
    w = Writer(0)
    space, image = (3, 4, 2), (4, 2)
    of = {}

    def case(name, f):
        out = w.function(f).replace("@s0", f"@{name}")
        of[name] = out, list(w.values)
        w.lines, w.given, w.values, w.count, w.types = [], [], [], 0, {}

    alike = w.weights(space, w=(3, 4, 1), kind="pairs")
    case("fewer_axes", w.around([w.fft(space, (0, 1))], [alike]))
    transform = f"mri.fft {{axes = array<i64: 0, 1>, inverse}} : {w.linop(space)}"
    along = w.weights(space, w=(3, 1, 1))
    case("inverse", w.around([(w.emit(transform), space, space)], [along]))
    fixed = ["varies = 7 : i64"]
    outer = w.weights(space, w=space, kind="pairs", attrs=fixed)
    middle = w.weights(space, w=space, kind="real", attrs=fixed)
    case("weights_around", w.product(w.adjoint(outer), middle, outer))
    case("shared_by_coils", w.around([w.weights(image, (3, *image), (1, *image))]))
    w.ranks = True
    below = np.full((2, 4), -1.5)  # each line starts a third of a place on
    shifted = w.regular(Lattice((6, 8), 3, 0, 1, 2, 0, below, 0, 1, 0), (6, 8))
    case("below_zero", w.around([w.fft((6, 8), (0, 1))], [shifted]))
    G = w.emit(  # kernels in front of an inverse transform are no product
        f"mri.kernels 0, {w.argument(np.ones(4), 'tensor<?xf32>')} axes 1 {{wrap}} : "
        f"tensor<?xf32> as {w.linop((2, 1, 4))}"
    )
    transform = "mri.fft {axes = array<i64: 2>, centered, inverse} : "
    F = w.adjoint((w.emit(transform + w.linop((2, 1, 4))), (2, 1, 4), (2, 1, 4)))
    C = w.adjoint(w.weights((1, 4), (2, 1, 4), (2, 1, 4)))
    kernels = {0: Kernels({(1,): w.noise((1, 2, 2))}, True)}
    case("inverse_kernels", w.product(C, F, (G, (2, 1, 4), (2, 1, 4))))
    text = "".join(t for t, _ in of.values())
    given, after = rewritten(text), rewritten(text, PRODUCT)
    for name, (_, values) in of.items():
        x, y = (Meaning(f[name], values, kernels, 0).result for f in (given, after))
        np.testing.assert_allclose(y, x, rtol=1e-9, atol=1e-9, err_msg=name)
