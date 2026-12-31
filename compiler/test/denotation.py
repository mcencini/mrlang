"""What the operators of the MRI dialect mean, written out as plain sums.

The reference the rules of NormalRules.cpp are checked against
(test_denotation.py): the text ``mrlang-opt --mlir-print-op-generic`` prints is
read, and each operator is a function on arrays in double precision, after its
description in MRIOps.td.  Nothing here is fast, and nothing is taken from the
compiler or the frontend.

An operator the dialect does not know (``mri.opaque``) is a random matrix that
has what its attributes promise and no more, so a rule that uses more shows.
Operators need to be linear over the real numbers only, as ``mri.real_part`` is.

A pattern on a lattice is given as a ``Lattice`` or as ``Slices``: which samples
there are and their weights.  The tables of the folds that lead to short transforms
(``mri.places``) are made here from those, by the sums, and not by the frontend.

Samples off the grid are given as ``Samples``: what the convolution that ``A^H A`` is
multiplies the frequencies by (``mri.transfer``) is made from their places and weights.

Not covered: what a kernel does with any of it.
"""

from __future__ import annotations

import dataclasses
import itertools
import re
from collections.abc import Callable

import numpy as np

# ------------------------------------------------------------------ the text


def _split(text: str) -> list[str]:
    """At the commas outside of brackets."""
    out, depth, last = [], 0, 0
    text = text.replace("->", "\N{RIGHTWARDS ARROW}")
    for i, c in enumerate(text):
        depth += (c in "<([{") - (c in ">)]}")
        if c == "," and depth == 0:
            out.append(text[last:i])
            last = i + 1
    out.append(text[last:])
    return [t.replace("\N{RIGHTWARDS ARROW}", "->").strip() for t in out if t.strip()]


def _attribute(text: str):
    if m := re.fullmatch(r"array<(\w+)(?:: (.*))?>", text):
        read = {"i1": lambda t: t == "true", "f64": float}.get(m[1], int)
        return [read(t.strip()) for t in (m[2] or "").split(",") if t.strip()]
    if text in ("true", "false"):
        return text == "true"
    if text.startswith('"'):
        return text.strip('"')
    value, _, kind = text.partition(" : ")
    return float(value) if kind.startswith("f") else int(value)


def _attributes(text: str | None) -> dict:
    out = {}
    for item in _split(text or ""):
        name, _, value = item.partition(" = ")
        out[name] = _attribute(value) if value else True
    return out


def sizes(tensor: str) -> list[int | None]:
    """Of ``tensor<2x?xf32>``; None where it is not known."""
    dims = re.match(r"tensor<((?:[\d?]+x)*)", tensor)[1].split("x")[:-1]
    return [None if d == "?" else int(d) for d in dims]


def ends(linop: str) -> tuple[list[int | None], list[int | None]]:
    """The sizes of the domain and of the codomain."""
    into, onto = linop.removeprefix("!mri.linop<")[:-1].split(" -> ")
    return sizes(into), sizes(onto)


@dataclasses.dataclass
class Step:
    results: list[str]
    name: str
    operands: list[str]
    attrs: dict
    types: list[str]  # of the results


@dataclasses.dataclass
class Function:
    name: str
    arguments: list[tuple[str, str]]
    steps: list[Step]

    def count(self, name: str) -> int:
        return sum(s.name == name for s in self.steps)


_STEP = re.compile(
    r"(?:(%\S+(?:, %\S+)*) = )?\"([\w.]+)\"\(([^)]*)\)"
    r"(?: <\{(.*?)\}>)?(?: \{(.*?)\})? : \(.*?\) -> (.*)"
)


def parse(text: str) -> dict[str, Function]:
    """The functions of a module printed with ``--mlir-print-op-generic``."""
    out, now = {}, None
    for line in map(str.strip, text.splitlines()):
        if m := re.match(r"\"func.func\"\(\) <\{.*sym_name = \"(\w+)\"", line):
            now = out[m[1]] = Function(m[1], [], [])
        elif line.startswith("^bb0("):
            given = _split(line[5:].removesuffix("):"))
            now.arguments = [tuple(a.split(": ", 1)) for a in given]
        elif now is not None and (m := _STEP.match(line)):
            results = _split(m[1] or "")
            types = _split(m[6]) if results else []
            attrs = _attributes(m[4]) | _attributes(m[5])
            now.steps.append(Step(results, m[2], _split(m[3]), attrs, types))
    return out


# ------------------------------------------------------------- the operators


@dataclasses.dataclass
class Operator:
    there: Callable[[np.ndarray], np.ndarray]
    back: Callable[[np.ndarray], np.ndarray]

    @property
    def adjoint(self) -> Operator:
        return Operator(self.back, self.there)


def compose(factors: list[Operator]) -> Operator:
    def through(way, order):
        def run(x):
            for f in order:
                x = way(f)(x)
            return x

        return run

    return Operator(
        through(lambda f: f.there, factors[::-1]), through(lambda f: f.back, factors)
    )


def weights_of(array: np.ndarray, pairs: bool) -> np.ndarray:
    return array[..., 0] + 1j * array[..., 1] if pairs else array


def multiply(w: np.ndarray, into, onto, each=False) -> Operator:
    lead = len(onto) - len(into)

    def fit(shape):
        if not each:
            return w
        return np.repeat(w, shape[1] // w.shape[1], axis=1)

    def there(x):
        # Sizes the weights do not have come from the type or from the input.
        have = (1,) * (len(onto) - w.ndim) + w.shape
        shape = []
        for axis, (known, wide) in enumerate(zip(onto, have, strict=True)):
            if axis >= lead:
                shape.append(x.shape[axis - lead])
            elif known is None and axis < len(onto) - w.ndim:
                raise ValueError("nothing says how often the input is repeated")
            else:
                shape.append(wide if known is None else known)
        return np.broadcast_to(fit(shape) * x, shape)

    def back(y):
        return (fit(y.shape).conj() * y).sum(tuple(range(lead)))

    return Operator(there, back)


def transform(axes: list[int], centered: bool, inverse: bool) -> Operator:
    def matrix(n):
        at = np.arange(n) - (n // 2 if centered else 0)
        return np.exp(-2j * np.pi * np.outer(at, at) / n) / np.sqrt(n)

    def run(x, turned):
        for axis in axes:
            m = matrix(x.shape[axis])
            x = _along(m.conj().T if turned else m, x, axis)
        return x

    op = Operator(lambda x: run(x, False), lambda y: run(y, True))
    return op.adjoint if inverse else op


def _along(matrix: np.ndarray, x: np.ndarray, axis: int) -> np.ndarray:
    return np.moveaxis(np.tensordot(matrix, x, (1, axis)), 0, axis)


def triangle(i: int, j: int) -> int:
    """BART's order of an upper triangle (upper_triag_idx, src/num/triagmat.c)."""
    return i + j * (j + 1) // 2


def mix(w: np.ndarray, axis: int, packed: bool) -> Operator:
    if packed:
        n = next(n for n in itertools.count(1) if n * (n + 1) // 2 >= len(w))
        full = np.empty((n, n, *w.shape[1:]), complex)
        for i, j in itertools.product(range(n), repeat=2):
            entry = w[triangle(min(i, j), max(i, j))]
            full[i, j] = entry if i <= j else entry.conj()
        w = full

    def run(m, x):
        x = np.moveaxis(x, axis, 0)
        rest = m.reshape(*m.shape[:2], *(1,) * (x.ndim + 1 - m.ndim), *m.shape[2:])
        return np.moveaxis((rest * x).sum(1), 0, axis)

    turned = w.conj().swapaxes(0, 1)
    return Operator(lambda x: run(w, x), lambda y: run(turned, y))


def mix_over(w: np.ndarray, axis: int, over: int) -> Operator:
    """A matrix for each entry of the ``over`` axes before its own."""
    w = np.moveaxis(w, (over, over + 1), (0, 1))  # (out, in, over.., behind..)

    def run(m, x):
        x = np.moveaxis(x, axis, 0)
        behind = m.reshape(
            *m.shape[: 2 + over],
            *(1,) * (x.ndim + 1 - axis - m.ndim + over),
            *m.shape[2 + over :],
        )
        behind = np.expand_dims(behind, tuple(range(2, 2 + axis - over)))
        return np.moveaxis((behind * x).sum(1), 0, axis)

    turned = w.conj().swapaxes(0, 1)
    return Operator(lambda x: run(w, x), lambda y: run(turned, y))


def spread(w: np.ndarray, places: np.ndarray, runs: bool, last: int) -> np.ndarray:
    """A matrix kept at some places, written out at all of them."""
    if not runs:
        return np.where(places < 0, 0, w[:, np.maximum(places, 0)])
    out = np.zeros((len(w), *places.shape[:-1], last), complex)
    for line in np.ndindex(*places.shape[:-1]):
        begin, said = (int(v) for v in places[line])
        for i in range(said >> 16):
            at = ((said & 0xFFFF) + i) % last
            out[(slice(None), *line, at)] = w[:, begin + i]
    return out


def joint(jac: np.ndarray, images: np.ndarray, maps: np.ndarray) -> Operator:
    """The derivative of ``maps[c] images[t]`` by the parameters and the maps."""
    n = jac.shape[1]

    def there(x):
        series = np.einsum("tp...,p...->t...", jac, x[:n])
        return maps[:, None] * series + images * x[n:, None]

    def back(y):
        series = (maps.conj()[:, None] * y).sum(0)
        moved = np.einsum("tp...,t...->p...", jac.conj(), series)
        return np.concatenate([moved, (images.conj() * y).sum(1)])

    return Operator(there, back)


def wavelet_step(filters: np.ndarray, axis: int, extents: list[int]) -> Operator:
    """The low half of a block and then the high, on a block that is periodic."""
    n = extents[axis]
    matrix = np.zeros((n, n))
    for c, k, j in np.ndindex(2, n // 2, filters.shape[1]):
        matrix[c * (n // 2) + k, (2 * k + j) % n] += filters[c, j]
    block = tuple(slice(e) for e in extents)

    def run(m, x):
        out = np.array(x)
        out[block] = _along(m, x[block], axis)
        return out

    return Operator(lambda x: run(matrix, x), lambda y: run(matrix.T, y))


def echo_train(field, runs, weights, steps, folds: int) -> Operator:
    """The lines ``(.., r, k, l, x)`` of runs that go on evenly from their middle."""
    (nz, ny, nx), (shots, lines) = field.shape, weights.shape
    on = 2 * np.arange(lines) - (lines - 1)  # half steps from the middle
    times = runs[:, :1] + on * steps[0]
    ky, kz = ((runs[:, [i]] + on * steps[i]) / 2 for i in (1, 2))
    z, y = (np.arange(n) - n // 2 for n in (nz, ny))
    turns = field[..., None, None] * times
    turns -= (y[:, None, None] * ky / ny)[None, :, None]
    turns -= (z[:, None, None] * kz / nz)[:, None, None]
    phase = weights * np.exp(2j * np.pi * turns)  # (z, y, x, shot, line)
    phase = phase.reshape(folds, nz // folds, ny, nx, shots, lines)

    def there(x):
        x = x.reshape(*x.shape[:-3], folds, nz // folds, ny, nx)
        return np.einsum("qryxkl,...qryx->...rklx", phase, x)

    def back(y):
        x = np.einsum("qryxkl,...rklx->...qryx", phase.conj(), y)
        return x.reshape(*x.shape[:-4], nz, ny, nx)

    return Operator(there, back)


def real_part(count: int, scale: np.ndarray | None) -> Operator:
    s = 1.0 if scale is None else scale

    def there(x):
        return np.concatenate([s * x[:count].real, x[count:]])

    def back(y):
        return np.concatenate([(np.conj(s) * y[:count]).real, y[count:]])

    return Operator(there, back)


def differences(axes: list[int]) -> Operator:
    def back(y):
        return sum(np.roll(p, 1, a) - p for p, a in zip(y, axes, strict=True))

    return Operator(lambda x: np.stack([np.roll(x, -1, a) - x for a in axes]), back)


def ramp(numbers: np.ndarray, axis: int) -> Operator:
    """The lines along ``axis`` moved, between a transform and its adjoint."""

    def turned(x, sign):
        rank, n = x.ndim, x.shape[axis]
        hi, lo = (a for a in range(rank - 3, rank) if a != axis)
        at = np.indices(x.shape)
        by = numbers.reshape(-1, 3)
        by = by[at[rank - 4]] if numbers.ndim == 2 else by[np.zeros(x.shape, int)]
        places = (at[a] - x.shape[a] // 2 for a in (lo, hi))
        moved = by[..., 2] + sum(by[..., i] * c for i, c in enumerate(places))
        return x * _turns(sign * np.fft.fftfreq(n)[at[axis]] * moved)

    return Operator(lambda x: turned(x, 1), lambda y: turned(y, -1))


def dual_ramp(numbers: np.ndarray, by: np.ndarray, axis: int) -> Operator:
    """Of pairs, a ramp on both and the first one's change, for numbers that change."""

    def there(x):
        a, b = np.moveaxis(x, -4, 0)
        out = [ramp(numbers, axis - 1).there(v) for v in (a, b)]
        n, at = a.shape[axis - 1], np.indices(a.shape)[-3:]
        hi, lo = (i for i in range(3) if i != axis - 1)
        moved = by[2]
        for i, k in enumerate((lo, hi)):
            moved = moved + by[i] * (at[k] - a.shape[k - 3] // 2)
        out[1] = out[1] - 2j * np.pi * np.fft.fftfreq(n)[at[axis - 1]] * moved * out[0]
        return np.stack(out, -4)

    def back(y):
        raise NotImplementedError("the adjoint of a ramp on pairs")

    return Operator(there, back)


def lines(at: np.ndarray, weights: np.ndarray, into: tuple[int, ...]) -> Operator:
    """Rows of the last axis, read at places of the two before it."""

    def there(x):
        rows = x.reshape(*x.shape[:-3], -1, x.shape[-1])
        return rows[..., at, :] * (weights * (at >= 0))[:, None]

    def back(y):
        nz, ny = into
        out = np.zeros((*y.shape[:-2], nz * ny, y.shape[-1]), complex)
        for i, place in enumerate(at):
            if place >= 0:
                out[..., place, :] += np.conj(weights[i]) * y[..., i, :]
        return out.reshape(*y.shape[:-2], nz, ny, y.shape[-1])

    return Operator(there, back)


def neighbours(scale: np.ndarray | None) -> Operator:
    """A real image from its neighbours as one complex number."""
    s = 1.0 if scale is None else scale

    def there(x):
        return s * np.stack([x.real, x.imag], -1).reshape(*x.shape[:-1], -1)

    def back(y):
        r = (np.conj(s) * y).real
        return r[..., ::2] + 1j * r[..., 1::2]

    return Operator(there, back)


def pad(sizes: list[int], corner: bool, wraps: bool) -> Operator:
    small, large = np.split(np.asarray(sizes), 2)
    places = []
    for axis, (n, big) in enumerate(zip(small, large, strict=True)):
        if wraps:  # the image's axes alone
            shift = -(n // 2) if axis >= len(small) - 3 else 0
        else:
            shift = 0 if corner else big // 2 - n // 2
        places.append((np.arange(n) + shift) % big)
    at = np.ix_(*places)

    def there(x):
        out = np.zeros(large, complex)
        out[at] = x
        return out

    return Operator(there, lambda y: y[at])


def number(z: complex) -> Operator:
    return Operator(lambda x: z * x, lambda y: np.conj(z) * y)


def total(terms: list[Operator], by: list[complex]) -> Operator:
    pairs = list(zip(by, terms, strict=True))
    return Operator(
        lambda x: sum(z * f.there(x) for z, f in pairs),
        lambda y: sum(f.back(np.conj(z) * y) for z, f in pairs),
    )


# ------------------------------------------------------------- the lattices


def _turns(cycles) -> np.ndarray:
    return np.exp(-2j * np.pi * np.asarray(cycles, float))


def _centred(n: int) -> np.ndarray:
    return np.arange(n) - n // 2


@dataclasses.dataclass
class Table:
    """A fold: place ``r`` of the long grid falls on ``onto[r]`` of the short one,
    or on none where that is negative, times ``phases[r]``."""

    onto: np.ndarray  # (*long, k)
    phases: np.ndarray  # (*long,)
    short: tuple[int, ...]

    def to(self) -> np.ndarray:
        """The same by place of the short grid: ``(many, *short, k)``."""
        falls = {q: [] for q in np.ndindex(*self.short)}
        for r in np.ndindex(*self.phases.shape):
            if self.onto[r][0] >= 0:
                falls[tuple(self.onto[r])].append(r)
        many = max(map(len, falls.values()))
        out = np.full((many, *self.short, len(self.short)), -1)
        for q, places in falls.items():
            for a, r in enumerate(places):
                out[(a, *q)] = r
        return out

    def tables(self) -> tuple:
        return self.to(), self.onto, self.phases

    def swapped(self) -> Table:
        onto = self.onto.swapaxes(0, 1)[..., ::-1]
        return Table(onto, self.phases.T, self.short[::-1])


@dataclasses.dataclass
class Lattice:
    """Real weights that are zero but on a lattice.  On line ``first + p j`` of the
    axis ``lines`` the samples ``start + step j + spacing i`` of the axis ``other``
    (modulo the grid) have ``weights[i, j]``.  Without ``other`` its grid is one."""

    grid: tuple[int, int]  # (other, lines)
    spacing: int
    start: int
    step: int
    p: int
    first: int
    weights: np.ndarray
    other: int
    lines: int
    behind: int  # how many axes follow those of the lattice

    @property
    def flags(self) -> dict[str, bool]:
        w = self.weights
        return {
            "shifted": self.step != 0,
            "together": self.step * w.shape[1] % self.spacing == 0,
            "other_varies": bool((w != w[:1]).any()),
            "lines_vary": bool((w != w[:, :1]).any()),
            "negative": bool((w < 0).any()),
        }

    def samples(self):
        """``(i, j)`` and where on the grid that is."""
        for i, j in np.ndindex(*self.weights.shape):
            at = (self.start + self.step * j + self.spacing * i) % self.grid[0]
            yield (i, j), (at, self.first + self.p * j)

    def _over(self, w: np.ndarray) -> np.ndarray:
        """An array over (other, lines) as weights over the axes of the operator."""
        if self.other < 0:
            w = w[0]
        elif self.other > self.lines:
            w = w.T
        return w.reshape(*w.shape, *(1,) * self.behind)

    def pattern(self) -> np.ndarray:
        out = np.zeros(self.grid)
        for ij, at in self.samples():
            out[at] = self.weights[ij]
        return self._over(out)

    def held(self) -> np.ndarray:
        return self._over(self.weights)

    def places(self, of: str, weighted: bool) -> tuple:
        (n1, n2), (m1, m2) = self.grid, self.weights.shape
        r1, r2 = _centred(n1)[:, None], _centred(n2)[None]
        k1, k2 = self.start - n1 // 2, self.first - n2 // 2
        if of == "lines":
            phases = _turns(k2 * r2[0] / n2) / np.sqrt(self.p)
            return Table((r2[0] % m2)[:, None], phases, (m2,)).tables()
        if of == "other":  # line j starts at a sample of its own
            j = np.arange(m2)[None]
            onto = np.stack(np.broadcast_arrays(r1 % m1, j), -1)
            phases = _turns((k1 + self.step * j) * r1 / n1) / np.sqrt(self.spacing)
            if weighted:
                assert (self.weights == self.weights[:1]).all()
                phases = phases * np.sqrt(self.weights[:1])
        elif of == "both":
            # exp(-2 pi i step j r1 / n1) is a shift along the lines, by whole places
            # for r1 = q1 + m1 a, but for the part of q1.
            q1 = r1 % m1
            by = self.step * (r1 // m1) * m2
            assert (by % self.spacing == 0).all()
            onto = np.stack(np.broadcast_arrays(q1, (r2 + by // self.spacing) % m2), -1)
            phases = _turns(k1 * r1 / n1 + k2 * r2 / n2)
            phases = phases / np.sqrt(self.spacing * self.p)
        else:
            assert of == "samples"
            onto, phases = np.full((n1, n2, 2), -1), np.zeros((n1, n2))
            for ij, at in self.samples():
                onto[at], phases[at] = ij, self.weights[ij]
        table = Table(onto, phases, (m1, m2))
        if self.other < 0:
            return Table(table.onto[0, :, 1:], table.phases[0], (m2,)).tables()
        return (table.swapped() if self.other > self.lines else table).tables()


@dataclasses.dataclass
class Slices:
    """Slices excited together: on line ``first + p j`` the sum over the slices ``s``
    times ``rows[s, j]``, on the lines between nothing.  ``moves``: by how many
    places the phases move each slice, where they do; ``rows[s, j]`` is then
    ``starts[s] size[j] exp(2 pi i moves[s] j / m)``."""

    n: int
    p: int
    first: int
    rows: np.ndarray
    behind: int
    moves: np.ndarray | None = None
    starts: np.ndarray | None = None
    size: np.ndarray | None = None

    def matrix(self) -> np.ndarray:
        out = np.zeros((1, len(self.rows), self.n), complex)
        out[0, :, self.first :: self.p] = self.rows
        return out.reshape(*out.shape, *(1,) * self.behind)

    def held(self) -> np.ndarray:
        return (self.size**2).reshape(1, -1, *(1,) * self.behind)

    def places(self, of: str, weighted: bool) -> tuple:
        count, m = self.rows.shape
        r = _centred(self.n)
        turned = _turns((self.first - self.n // 2) * r / self.n) / np.sqrt(self.p)
        if of == "lines":
            return Table((r % m)[:, None], turned, (m,)).tables()
        if of == "bands":
            onto, phases = np.zeros((count, m, 2), int), self.rows
            onto[..., 1] = np.arange(m)
        elif of == "both":
            onto = np.zeros((count, self.n, 2), int)
            onto[..., 1] = (r - self.moves[:, None]) % m
            phases = turned * self.starts[:, None]
            if weighted:
                assert (self.size == self.size[0]).all()
                phases = phases * self.size[0]
        else:
            assert of == "samples"
            onto, phases = np.full((1, self.n, 2), -1), np.ones((1, self.n))
            onto[0, self.first :: self.p, 0] = 0
            onto[0, self.first :: self.p, 1] = np.arange(m)
        return Table(onto, phases, (1, m)).tables()


@dataclasses.dataclass
class Samples:
    """Places ``at`` in k-space, ``(frames, samples, axes)`` in cycles over the image,
    with weights that are not below zero, ``(frames, samples)``; with a ``basis``
    ``(frames, coefficients)``.  ``grid``: the sizes the convolution is taken on."""

    at: np.ndarray
    weights: np.ndarray
    image: tuple[int, ...]
    grid: tuple[int, ...]
    parity: tuple[int, ...]  # by axis of the image
    periodic: tuple[int, ...]
    centered: bool
    basis: np.ndarray | None = None

    def operator(self) -> Operator:
        """``(*lead, [coefficients], *image)`` to ``(*lead, [frames], samples)``."""
        d = len(self.image)
        r = np.stack(np.meshgrid(*map(_centred, self.image), indexing="ij"), -1)
        # (frames, samples, *image)
        E = _turns(np.tensordot(self.at, r / np.array(self.image), (-1, -1)))
        E = E * np.sqrt(self.weights).reshape(*self.weights.shape, *(1,) * d)
        E = E / np.sqrt(np.prod(self.image))
        if self.basis is None:
            (E,) = E
        else:  # (frames, samples, coefficients, *image)
            B = self.basis.reshape(len(E), 1, -1, *(1,) * d)
            E = B * E[:, :, None]
        own = E.ndim - d - (self.basis is not None)  # axes of the samples
        ours = E.ndim - own

        def there(x):
            return np.tensordot(
                x, E, (range(x.ndim - ours, x.ndim), range(own, E.ndim))
            )

        def back(y):
            return np.tensordot(y, E.conj(), (range(y.ndim - own, y.ndim), range(own)))

        return Operator(there, back)

    def transfer(self, unit: int | None) -> np.ndarray:
        """What stands for ``sum_s w_s exp(2 pi i k_s (r - r') / n)`` between two
        transforms: the sum over the distances there are, at the frequencies of the
        grid, or of the ones of that parity on the grid of twice the size."""
        weights = self.weights[:, :, None]
        if self.basis is not None:
            n = self.basis.shape[1]
            pairs = [(i, j) for j in range(n) for i in range(j + 1)]
            of = [self.basis[:, i].conj() * self.basis[:, j] for i, j in pairs]
            weights = weights * np.stack(of, -1)[:, None]
        # An axis after the other: (frames, samples, frequencies) of each.
        out = weights.reshape(-1, weights.shape[-1]).T
        for axis, (n, big) in enumerate(zip(self.image, self.grid, strict=True)):
            q = np.arange(big) - (big // 2 if self.centered else 0)
            k = self.at[..., axis].reshape(-1, 1)
            apart, scale = np.arange(1 - n, n), 1 / n
            if axis in self.periodic:
                assert big == n
                apart, per = np.arange(n), q / n
            elif axis in self.parity:
                assert big == n
                bit = (unit >> self.parity.index(axis)) & 1
                apart, per, scale = (
                    np.arange(1 - n, n),
                    (2 * q + bit) / (2 * n),
                    0.5 / n,
                )
            else:
                assert big >= 2 * n - 1
                per = q / big
            seen = _turns(-k * apart / n) @ _turns(np.outer(apart, per)) * scale
            out = out[..., None] * seen.reshape(1, len(k), *(1,) * axis, big)
        out = out.sum(1)
        return out[0] if self.basis is None else out


@dataclasses.dataclass
class Kernels:
    """Kernels in k-space from the samples on a pattern: the sum over ``offset`` of
    ``of[offset][item, coil, from]`` times the sample that far on.  With ``rows``,
    ``(slices, lines)``, there is an item for each slice, whose phase goes first."""

    of: dict[tuple[int, ...], np.ndarray]
    wrap: bool
    rows: np.ndarray | None = None

    def operator(self, on: np.ndarray) -> Operator:
        """From ``(coils, [items], *grid)``, or ``(coils, *grid)`` with slices, to
        ``(coils, items, *grid)``."""
        d = on.ndim
        axes = tuple(range(-d, 0))

        def moved(k, offset):
            out = np.roll(k, [-o for o in offset], axes)
            if self.wrap:
                return out
            for axis, o in zip(axes, offset, strict=True):
                n, at = on.shape[axis], [slice(None)] * k.ndim
                at[axis] = slice(max(n - o, 0), None) if o > 0 else slice(0, -o)
                out[tuple(at)] = 0
            return out

        def there(k):
            k = self._apart(k * on, d)
            return sum(
                np.einsum("icd,di...->ci...", W, moved(k, offset))
                for offset, W in self.of.items()
            )

        return Operator(there, None)

    def _apart(self, k: np.ndarray, d: int) -> np.ndarray:
        if self.rows is None:
            return k
        rows = self.rows.conj().reshape(*self.rows.shape, *(1,) * (d - 1))
        return k[:, None] * rows

    def in_the_image(self, on: np.ndarray, image: tuple[int, ...]) -> Operator:
        """``F^H`` of what the kernels make: a sum over the coils, in every place,
        of ``F^H`` of the samples."""
        d = on.ndim
        F = transform(list(range(-d, 0)), True, False)
        r = np.meshgrid(*map(_centred, image), indexing="ij")

        def there(k):
            x = F.back(self._apart(k * on, d))
            W = 0.0
            for offset, w in self.of.items():
                cycles = sum(
                    o * a / n for o, a, n in zip(offset, r, image, strict=True)
                )
                W = W + w.reshape(*w.shape, *(1,) * d) * _turns(cycles)
            return np.einsum("icd...,di...->ci...", W, x)

        return Operator(there, None)


def with_adjoint(op: Operator, into, onto) -> Operator:
    """An operator given one way, with its adjoint read off its matrix."""

    def back(y):
        out = np.zeros(into, complex)
        for at in np.ndindex(*into):
            one = np.zeros(into, complex)
            one[at] = 1
            out[at] = np.vdot(op.there(one), y)
        return out

    return Operator(op.there, back)


def fold(to: np.ndarray, onto: np.ndarray, phases: np.ndarray, axis: int) -> Operator:
    k = onto.shape[-1]
    assert to.shape[-1] == k and phases.shape == onto.shape[:-1]

    def there(x):
        x = np.moveaxis(x, range(axis, axis + k), range(k))
        assert x.shape[:k] == phases.shape
        out = np.zeros((*to.shape[1:-1], *x.shape[k:]), complex)
        for a, *q in np.ndindex(*to.shape[:-1]):
            r = tuple(to[(a, *q)])
            if r[0] >= 0:
                out[tuple(q)] += phases[r] * x[r]
        return np.moveaxis(out, range(k), range(axis, axis + k))

    def back(y):
        y = np.moveaxis(y, range(axis, axis + k), range(k))
        assert y.shape[:k] == to.shape[1:-1]
        out = np.zeros((*phases.shape, *y.shape[k:]), complex)
        for r in np.ndindex(*phases.shape):
            if onto[r][0] >= 0:
                out[r] = np.conj(phases[r]) * y[tuple(onto[r])]
        return np.moveaxis(out, range(k), range(axis, axis + k))

    return Operator(there, back)


# ------------------------------------------------------------- the functions


class Meaning:
    """The operators of one function, for given arguments.

    ``unknown``: for the ``id`` of an ``mri.opaque`` the axis it works along, the
    size of that axis and the one it makes of it.  Those in ``by_unit``, which are
    inside of ``mri.units`` alone, are another matrix in every unit.  ``seed``
    settles all of them, so that a product and what became of it have the same.
    ``rows``: for the places of ``mri.lines`` the two sizes they count, which its
    operands do not say."""

    def __init__(
        self,
        f: Function,
        values: list,
        unknown: dict,
        seed: int,
        by_unit=(),
        rows: dict | None = None,
    ):
        self.f, self.unknown, self.seed = f, unknown, seed
        self.rows = rows or {}
        self.by_unit, self.unit = set(by_unit), None
        self.at = dict(zip((name for name, _ in f.arguments), values, strict=True))
        self.made = {}
        self.result = None
        for step in f.steps:
            self.made[step.results[0] if step.results else step.name] = step
            method = getattr(self, "_" + step.name.replace(".", "_"), None)
            if method is None:
                raise NotImplementedError(step.name)
            given = [self.at[v] for v in step.operands]
            out = method(step, *given)
            if step.results:
                self.at[step.results[0]] = out
            if isinstance(out, tuple):  # printed as %5:3, and used as %5#0
                name = step.results[0].partition(":")[0]
                self.at |= {f"{name}#{i}": v for i, v in enumerate(out)}

    def _func_return(self, step, *y):
        self.result = y[0] if y else self.result

    def _bufferization_to_tensor(self, step, array):
        return array

    def _bufferization_materialize_in_destination(self, step, y, memory):
        self.result = y

    def _mri_apply(self, step, op, x):
        return op.there(x)

    def _mri_compose(self, step, *factors):
        return compose(list(factors))

    def _mri_adjoint(self, step, op):
        return op.adjoint

    def _by_unit(self, make) -> Operator:
        """An operator that is another one in every unit."""
        return Operator(lambda x: make().there(x), lambda y: make().back(y))

    def _mri_nufft(self, step, samples, *rest):
        a, lead = step.attrs, len(ends(step.types[0])[0]) - len(samples.image)
        assert a["axes"] == [lead + i for i in range(len(samples.image))]
        assert a.get("parity", []) == [lead + i for i in samples.parity]
        assert a.get("periodic", []) == [lead + i for i in samples.periodic]
        assert a.get("centered", False) == samples.centered
        assert a.get("basis", False) == (samples.basis is not None)
        along = rest[a["operandSegmentSizes"][1] :]
        if not along:
            return samples.operator()
        return self._side_by_side([samples.operator()], along, adds=True)

    def _mri_transfer(self, step, samples):
        assert step.attrs.get("basis", False) == (samples.basis is not None)
        return lambda: samples.transfer(self.unit)

    def _mri_phase(self, step):
        axis = step.attrs["axis"]

        def make():
            # Which axis of the units it is, the units say; from the first place on,
            # as a number in front is gone behind the adjoint.
            bits = {a: self.unit >> i & 1 for i, a in enumerate(self.parity)}

            def turned(x, sign):
                n = x.shape[axis]
                ramp = _turns(sign * bits.get(axis, 0) * np.arange(n) / (2 * n))
                return x * ramp.reshape(n, *(1,) * (x.ndim - 1 - axis))

            return Operator(lambda x: turned(x, 1), lambda y: turned(y, -1))

        return self._by_unit(make)

    def _mri_kernels(self, step, on):
        a, kernels = step.attrs, self.unknown[step.attrs["id"]]
        d = a["axes"]
        assert on.shape[: on.ndim - d] == (1,) * (on.ndim - d)
        assert a.get("wrap", False) == kernels.wrap
        assert a.get("slices", False) == (kernels.rows is not None)
        on = on.reshape(on.shape[on.ndim - d :])
        coils = next(iter(kernels.of.values())).shape[1]
        items = [] if kernels.rows is None else [len(kernels.rows)]
        into = coils, *(() if items else (1,)), *on.shape
        return with_adjoint(kernels.operator(on), into, None)

    def _mri_merged(self, step, maps, transform, kernels):
        """The maps take the kernels in: no convolution is left, ``in_the_image``."""
        k = self.made[step.operands[2]]
        turned = k.name == "mri.adjoint"
        k = self.made[k.operands[0]] if turned else k
        on = self.at[k.operands[0]]
        on = on.reshape(on.shape[on.ndim - k.attrs["axes"] :])
        of = self.unknown[k.attrs["id"]]
        into = (
            next(iter(of.of.values())).shape[1],
            *(1,) * (of.rows is None),
            *on.shape,
        )
        made = with_adjoint(of.in_the_image(on, on.shape), into, None)
        return compose([made.adjoint, maps] if turned else [maps, made])

    def _mri_multiply(self, step, w):
        if callable(w):
            return self._by_unit(lambda: multiply(w(), *ends(step.types[0])))
        a = step.attrs
        w = weights_of(w, a.get("pairs"))
        return multiply(w, *ends(step.types[0]), a.get("each", False))

    def _mri_fft(self, step):
        a = step.attrs
        return transform(a["axes"], a.get("centered", False), a.get("inverse", False))

    def _mri_readout(self, step):
        """A matrix along one axis; what it is, no rule asks."""
        matrix, axis = self.unknown[step.attrs["id"]], step.attrs["axis"]
        return Operator(
            lambda x: _along(matrix, x, axis),
            lambda y: _along(matrix.conj().T, y, axis),
        )

    def _mri_convolve(self, step, readout, *weights):
        """The convolution as its product; the weights may be adjoints."""
        F = transform(step.attrs["axes"], True, False)
        return compose([F.adjoint, *weights, readout, F])

    def _mri_pad(self, step, *sizes):
        a = step.attrs
        return pad(sizes, a.get("corner", False), a.get("wraps", False))

    def _mri_mix(self, step, w, places=None):
        a = step.attrs
        if a.get("over"):
            return mix_over(w, a["axis"], a["over"])
        if places is not None:

            def at(x):
                w_ = spread(w, places, a.get("runs", False), x.shape[-1])
                return mix(w_, a["axis"], a["packed"])

            return Operator(lambda x: at(x).there(x), lambda y: at(y).back(y))
        if callable(w):
            axis, packed = step.attrs["axis"], step.attrs["packed"]
            return self._by_unit(lambda: mix(w(), axis, packed))
        return mix(w, step.attrs["axis"], step.attrs.get("packed", False))

    def _mri_stencil(self, step, given, *factors):
        # Enumerate forward edges. The adjoint scatters those same edges
        # rather than deriving a second set of displacements.
        periodic = step.attrs["periodic"]
        offsets = step.attrs["offsets"]
        rank = len(periodic)
        clamp = step.attrs.get("clamp", [False] * rank)

        routes = step.attrs.get("routes")
        channels = step.attrs.get("factor_channels")
        active = step.attrs.get("active_terms")
        terms = len(offsets) // rank
        domain, codomain = ends(step.types[0])
        strides = step.attrs.get("strides", [1] * rank)
        grid = (given.shape if step.attrs.get("by_weights") else domain)[-rank:]

        def index(grid, p, source, shifts, t):
            q = []
            for a, n in enumerate(grid):
                i = p[a] * strides[a] + shifts[t * rank + a]
                if clamp[a]:
                    i = max(0, min(i, n - 1))
                if not periodic[a] and not 0 <= i < n:
                    return None
                q.append(i % n)
            return (*source, *q)

        def apply(x, weights, adjoint):
            out = np.zeros(domain if adjoint else codomain, dtype=x.dtype)
            for p in np.ndindex(*codomain[-rank:]):
                for t in range(terms):
                    if active is not None and not active[t]:
                        continue
                    if routes is None:
                        target, source, slot = p, (), t
                    else:
                        o, i, slot = routes[3 * t : 3 * t + 3]
                        target, source = (o, *p), (i,)
                    q = index(grid, p, source, offsets, t)
                    if q is None:
                        continue
                    w = weights[slot] if weights.ndim == 1 else weights[(slot, *p)]
                    for j, factor in enumerate(factors):
                        chosen = source
                        if channels is not None:
                            c = channels[j * terms + t]
                            if c == -1:
                                continue
                            chosen = (c,) if routes is not None else ()
                        shifts = step.attrs["factor_offsets"][j * len(offsets) :]
                        r = index(grid, p, chosen, shifts, t)
                        if r is None:
                            break
                        w = w * factor[r]
                    else:
                        if adjoint:
                            out[q] += w.conjugate() * x[target]
                        else:
                            out[target] += w * x[q]
            return out

        if not step.attrs.get("by_weights"):
            return Operator(
                lambda x: apply(x, given, False), lambda y: apply(y, given, True)
            )

        shape, _ = ends(step.types[0])
        real = "complex<" not in step.types[0].split(" -> ")[0]

        def back(y):
            # Probe coefficient basis vectors through the forward sum.
            result = np.empty(shape, dtype=float if real else complex)
            basis = np.zeros_like(result)
            for i in np.ndindex(*shape):
                basis[i] = 1
                value = np.vdot(apply(given, basis, False), y)
                result[i] = value.real if real else value
                basis[i] = 0
            return result

        return Operator(lambda w: apply(given, w, False), back)

    def _mri_grad(self, step):
        return differences(step.attrs["axes"])

    def _mri_ramp(self, step, numbers):
        return ramp(numbers, step.attrs["axis"])

    def _mri_dual_ramp(self, step, numbers, by):
        assert not step.attrs.get("gathers")
        return dual_ramp(numbers, by, step.attrs["axis"])

    def _mri_lines(self, step, at, weights):
        return lines(at, weights, self.rows[step.operands[0]])

    def _mri_grid(self, step, w, rows=None):
        matrix = self.rows[step.operands[0]].matrix
        size = self.rows[step.operands[0]].size

        def by(m):
            if rows is None:
                return w
            return w * rows.repeat(m // rows.shape[1], 1)

        def there(x):
            y = x.reshape(*x.shape[:-3], -1) @ matrix.T * by(len(matrix))
            return y if rows is None else y.sum(1)

        def back(y):
            y = y if rows is None else y[:, None]
            x = (y * by(len(matrix)).conj()) @ matrix.conj()
            return x.reshape(*x.shape[:-1], *size)

        return Operator(there, back)

    def _mri_expand(self, step, core, *by):
        for i, matrix in enumerate(by):
            core = _along(matrix, core, core.ndim - len(by) + i)
        return core

    def _mri_joint(self, step, jac, images, maps):
        return joint(jac, images, maps)

    def _mri_dwt(self, step, filters, *extents):
        return wavelet_step(filters, step.attrs["axis"], extents)

    def _mri_echoes(self, step, *given):
        return echo_train(*given)

    def _mri_pairs(self, step, scale=None):
        return neighbours(scale)

    def _mri_real_part(self, step, count, scale=None):
        return real_part(count, scale)

    def _mri_scale(self, step):
        return number(step.attrs["re"] + 1j * step.attrs["im"])

    def _mri_zero(self, step):
        return number(0.0)

    def _mri_sum(self, step, *terms):
        a = step.attrs
        by = [complex(*z) for z in zip(a["re"], a["im"], strict=True)]
        if not a.get("apart"):
            return total(list(terms), by)
        n = len(terms)  # blocks along the first axis, as long as each other
        terms = [compose([number(z), t]) for z, t in zip(by, terms, strict=True)]

        def blocks(way):
            return lambda x: np.concatenate(
                [way(t)(p) for t, p in zip(terms, np.split(x, n), strict=True)]
            )

        return Operator(blocks(lambda t: t.there), blocks(lambda t: t.back))

    def _mri_opaque(self, step):
        a = step.attrs
        axis, n, m = self.unknown[a["id"]]

        def matrix():
            unit = self.unit if a["id"] in self.by_unit else 0
            if unit is None:
                raise ValueError("the operator of a unit outside of mri.units")
            rng = np.random.default_rng([self.seed, a["id"], unit])
            w = rng.normal(size=(m, n)) + 1j * rng.normal(size=(m, n))
            if "weights" in a:  # real ones, on the diagonal
                return np.diag(np.diag(w).real)
            if a.get("isometry") or a.get("coisometry"):
                q = np.linalg.qr(w if m >= n else w.conj().T)[0]
                w = q if m >= n else q.conj().T
                if a.get("hermitian"):  # unitary, of eigenvalues 1 and -1
                    w = w * rng.choice([-1, 1], n) @ w.conj().T
            elif a.get("hermitian"):
                w = w + w.conj().T
            return w

        return Operator(
            lambda x: _along(matrix(), x, axis),
            lambda y: _along(matrix().conj().T, y, axis),
        )

    def _mri_normal(self, step, op):
        return compose([op.adjoint, op])

    def _mri_carried(self, step, by, w):
        return compose([by.adjoint, w, by])

    def _mri_energy(self, step, w):
        w = weights_of(w, step.attrs.get("pairs"))
        return (np.abs(w) ** 2).sum(tuple(range(w.ndim - len(sizes(step.types[0])))))

    def _mri_times(self, step, *weights):
        out = 1.0
        for w, turned in zip(weights, step.attrs["adjoint"], strict=True):
            out = out * (np.conj(w) if turned else w)
        return out

    def _mri_gram(self, step, mask, basis):
        m = mask if step.attrs.get("once") else np.abs(mask) ** 2
        frames, n, *own = basis.shape  # and a matrix for each of the last axes
        rank = len(sizes(step.types[0]))  # the matrix, then what follows the frames
        basis = basis.reshape(frames, n, *(1,) * (rank - 1 - len(own)), *own)
        m = m.reshape((1,) * (rank - m.ndim) + m.shape)
        m = np.broadcast_to(m, (frames, *m.shape[1:]))
        out = [
            (basis[:, i].conj() * basis[:, j] * m).sum(0)
            for j in range(n)
            for i in range(j + 1)
        ]
        return np.stack(out)

    def _mri_units(self, step, body):
        parity = step.attrs["parity"]
        units = range(2 ** max(len(parity), 1))

        def added(way):
            def run(x):
                out, self.parity = 0.0, parity
                for self.unit in units:
                    out = out + way(x)
                self.unit = None
                return out

            return run

        return Operator(added(body.there), added(body.back))

    def _mri_regular(self, step, lattice):
        a = step.attrs
        assert (a["other"], a["lines"]) == (lattice.other, lattice.lines)
        assert all(a.get(k, False) == v for k, v in lattice.flags.items())
        return multiply(lattice.pattern(), *ends(step.types[0]))

    def _mri_bands(self, step, slices):
        return mix(slices.matrix(), step.attrs["axis"], False)

    def _mri_places(self, step, lattice):
        return lattice.places(step.attrs["of"], step.attrs.get("weighted", False))

    def _mri_held(self, step, lattice):
        held = lattice.held()
        if not step.attrs.get("one"):
            return held
        assert (held == held.flat[0]).all()
        return held.flat[0]

    def _mri_fold(self, step, to, onto, phases):
        return fold(to, onto, phases, step.attrs["axis"])

    def _side_by_side(self, terms, along=(), repeat=False, adds=False):
        """Along an axis in front; ``repeat`` and ``adds`` leave it out.  ``along``:
        what is applied to the output of each before it is added."""

        def there(x):
            known = {len(of) for of in (terms, along) if len(of) > 1}
            assert len(known) < 2 and (adds or not along)
            many = known.pop() if known else 1 if repeat else len(x)
            y = [
                terms[i % len(terms)].there(x if repeat else x[i]) for i in range(many)
            ]
            y = (
                [along[i % len(along)].there(z) for i, z in enumerate(y)]
                if along
                else y
            )
            return sum(y) if adds else np.stack(y)

        def back(y):
            raise NotImplementedError("the adjoint of operators side by side")

        return Operator(there, back)

    def _mri_batch(self, step, *terms):
        repeat, adds = (step.attrs.get(a, False) for a in ("repeat", "sum"))
        return self._side_by_side(terms, (), repeat, adds)

    def _mri_each(self, step, *given):
        repeat, adds = (step.attrs.get(a, False) for a in ("repeat", "sum"))
        count = step.attrs["operandSegmentSizes"][0]
        return self._side_by_side(given[:count], given[count:], repeat, adds)

    def _mri_items(self, step, *factors):
        return _separate(compose(list(factors)), step.attrs["axis"])

    def _mri_flat(self, step, maps, fft, *rest):
        """``C^H Z^H F^H W F Z C`` without the transforms the rule says cancel, and
        each plane by itself."""
        fill = rest[:1] if step.attrs["operandSegmentSizes"][2] else ()
        weights = rest[len(fill) :]
        made = self.made[step.operands[1]]
        rank = len(ends(step.types[0])[0])
        axis, also = step.attrs["axis"], step.attrs.get("also", ())
        gone = {rank - 3 + 1 + a for a in (axis, *also)}  # coils are in front
        axes = [a for a in made.attrs["axes"] if a not in gone]
        fft = transform(axes, made.attrs.get("centered", False), False)
        right = [fft, *fill, maps]
        whole = compose([f.adjoint for f in right[::-1]] + [*weights, *right])
        return _separate(whole, rank - 3 + axis)


def _separate(whole: Operator, axis: int) -> Operator:
    """What is left of an operator where every entry along ``axis`` is a problem of
    its own: another operator, unless it never joined them."""

    def run(way):
        def one(x):
            out = np.zeros_like(x)
            for i in range(x.shape[axis]):
                at = (slice(None),) * axis + (i,)
                only = np.zeros_like(x)
                only[at] = x[at]
                out[at] = way(only)[at]
            return out

        return one

    return Operator(run(whole.there), run(whole.back))
