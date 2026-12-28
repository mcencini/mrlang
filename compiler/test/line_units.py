"""The products that line kernels are written for (tools/build_lines.py) with sizes and
numbers to run them on, chosen from the text of a form alone."""

import itertools
import math

import numpy as np
from denotation import Lattice, ends, sizes
from test_lowering import stored_as

#: Lengths a transform is taken along: even, and of the factors kernels are made of.
LENGTHS = 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 30, 32


def _tensor(memref: str) -> str:
    return memref.replace("memref", "tensor", 1)


class NoSizes(Exception):
    """What a form asks of its sizes is not known here."""


class Sizes:
    """Sizes of all arrays of a form: which are the same follows from its operators."""

    def __init__(self, f, rng):
        self.rng, self.same, self.known = rng, {}, {}
        self.long, self.wide, self.sums, self.halves = set(), [], [], []
        self.outer = []  # of `wide`, those that are not the readout
        self.few, self.parts = [], []  # not more than; a divisor of
        self.tables = {}  # of places: the weights, the table, the image, the axis, runs
        self.synthesis = set()  # matrices of a transform (mri.expand)
        self.lines = {}  # places: what they are called, the axes they are on
        self.steps = []  # of wavelets: how it is told its block, the axis, the image
        self.samples = []  # off the grid: the weights, the grid, how many
        self.folds = []  # the tables, the axis, the image and the short grid
        self.made = {}  # numbers that come with the sizes
        self.turned = {s.operands[0] for s in f.steps if s.name == "mri.adjoint"}
        self.linops, self.counts = {}, []
        self.shapes = {}  # of the function's arrays
        for name, kind in f.arguments:
            if kind != "index":
                self.shapes[name] = self._new(name, sizes(_tensor(kind)))
        for step in f.steps:
            self._step(step)

    # A size is a pair of a name and an axis, and the first of those it equals.

    def _new(self, name, said):
        for axis, n in enumerate(said):
            if n is not None:
                self._is((name, axis), n)
        return [(name, axis) for axis in range(len(said))]

    def _first(self, at):
        while at in self.same:
            at = self.same[at]
        return at

    def _is(self, at, n: int):
        at = self._first(at)
        if self.known.setdefault(at, n) != n:
            raise NoSizes(f"{self.known[at]} and {n}")

    def _join(self, a, b):
        a, b = self._first(a), self._first(b)
        if a == b:
            return
        n = self.known.pop(a, None)
        self.same[a] = b
        if n is not None:
            self._is(b, n)

    def _alike(self, a, b):
        for x, y in zip(a, b, strict=True):
            self._join(x, y)

    def _fits(self, weights, onto):
        """Weights whose last axes are those of an array; one of them may be one."""
        for w, n in zip(weights[::-1], onto[::-1], strict=False):
            if self.known.get(self._first(w)) != 1:
                self._join(w, n)

    def _step(self, step):
        name, a = step.name, step.attrs
        given = [self.shapes.get(v) for v in step.operands]
        if name in ("func.return", "bufferization.materialize_in_destination"):
            if name.endswith("destination"):
                self._alike(*given)
            return
        out = step.results[0]
        if name == "bufferization.to_tensor":
            self.shapes[out] = given[0]
            return
        if name == "mri.apply":
            into, onto = self.linops[step.operands[0]]
            self._alike(given[1], into)
            self.shapes[out] = onto
            return
        if name == "mri.expand":
            core, *by = given
            self.shapes[out] = made = self._new(out, sizes(step.types[0]))
            lead = len(core) - len(by)
            self._alike(core[:lead], made[:lead])
            for i, matrix in enumerate(by):
                self._alike(matrix, [made[lead + i], core[lead + i]])
            self.few += zip(core[lead:], made[lead:], strict=True)
            self.synthesis.update(matrix[0][0] for matrix in by)
            return
        if not out or "linop" not in step.types[0]:
            raise NoSizes(name)
        if name not in ("mri.adjoint", "mri.compose"):
            said = ends(step.types[0])
            ways = [self._new(f"{out} {i}", n) for i, n in enumerate(said)]
            into, onto = self.linops[out] = tuple(ways)
        if name == "mri.adjoint":
            self.linops[out] = self.linops[step.operands[0]][::-1]
        elif name == "mri.compose":
            factors = [self.linops[v] for v in step.operands]
            for left, right in itertools.pairwise(factors):
                self._alike(left[0], right[1])
            self.linops[out] = factors[-1][0], factors[0][1]
        elif name == "mri.multiply":
            self._fits(into, onto)
            w = given[0][:-1] if a.get("pairs") else given[0]
            if a.get("each"):
                self._fits(w[2:], onto)
                self._join(w[0], onto[0])
                self.parts.append((w[1], onto[1]))
            else:
                self._fits(w, onto)
        elif name == "mri.fft":
            self._alike(into, onto)
            self.long.update(into[i] for i in a["axes"])
        elif name == "mri.pad":
            r = len(into)
            self.counts += zip(step.operands, into + onto, strict=True)
            self.wide += zip(into, onto, strict=True)
            self.outer += zip(into[:-1], onto[:-1], strict=True)
            assert len(step.operands) == 2 * r
        elif name == "mri.mix" and not a.get("over"):
            axis = a["axis"]
            self._alike(into[:axis] + into[axis + 1 :], onto[:axis] + onto[axis + 1 :])
            if a.get("packed"):
                self._join(into[axis], onto[axis])
                self.halves.append((given[0][0], into[axis]))
                if len(given) == 1:
                    self._fits(given[0][1:], into)
                else:
                    self.tables[given[1][0][0]] = given[0][0][0], a.get("runs")
                    last = -1 if a.get("runs") else None
                    self._alike(given[1][:last], into[axis + 1 : last])
                    self.last = into[-1]
            else:
                self._join(given[0][0], onto[axis])
                self._join(given[0][1], into[axis])
                self._fits(given[0][2:], into)
        elif name == "mri.lines":
            self._alike(into[:-3] + into[-1:], onto[:-2] + onto[-1:])
            for w in given:
                self._join(w[0], onto[-2])
            self.lines[given[0][0][0]] = step.operands[0], into[-3:-1]
        elif name == "mri.grid":
            w, *rows = given
            self._alike(into[:1], onto[:1])
            self._join(w[0], onto[1])
            self.long.update(into[-3:])
            if rows:
                self._join(rows[0][0], into[1])
                self.parts.append((rows[0][1], onto[1]))
            if self.samples:  # back from the grid they were read off
                self._alike(into[-3:], self.samples[0][1])
                self._join(onto[1], self.samples[0][2])
            self.samples.append((step.operands[0], into[-3:], onto[1]))
        elif name in ("mri.ramp", "mri.dual_ramp"):
            if a.get("gathers"):
                raise NoSizes("numbers that are added to")
            self._alike(into, onto)
            self.long.add(into[a["axis"]])
            for w in given:
                self._is(w[-1], 3)
            if name == "mri.dual_ramp":
                self._is(into[-4], 2)
        elif name == "mri.dwt":
            self._alike(into, onto)
            self.filters = given[0][1]
            self.steps.append((step.operands[1:], a["axis"], into, out in self.turned))
        elif name == "mri.fold":
            to, places, phases = given
            axis, k = a["axis"], len(phases)
            if a.get("partial"):
                raise NoSizes(f"{name} {a}")
            for table in to, places:
                self._is(table[-1], k)
            self._alike(into[:axis] + into[axis + k :], onto[:axis] + onto[axis + k :])
            self._alike(to[1:-1], onto[axis : axis + k])
            self._alike(places[:-1], phases)
            self._alike(phases, into[axis : axis + k])
            names = [table[0][0] for table in given]
            if names not in [fold[0] for fold in self.folds]:
                self.folds.append((names, axis, into, onto))
        elif name == "mri.real_part":
            self._alike(into, onto)
            self.counts.append((step.operands[0], into[0]))
            if len(given) > 1:
                self._fits(given[1], into)
        elif name == "mri.joint":
            jac, images, maps = given
            self._alike(jac[2:], into[1:])
            self._alike(images, [jac[0], *into[1:]])
            self._alike(maps[1:], into[1:])
            self._alike(onto, [maps[0], jac[0], *into[1:]])
            self.sums.append((into[0], jac[1], maps[0]))
        else:
            raise NoSizes(f"{name} {a}")

    def chosen(self) -> dict:
        """A size for each, by the first of those that are the same."""
        if self.rng.random() < 0.4:  # zero-filled along the readout alone
            for pair in self.outer:
                self._join(*pair)
        n, rng = dict(self.known), self.rng
        first = self._first
        wide = [(first(small), first(big)) for small, big in self.wide]
        wide = [pair for pair in wide if pair[0] != pair[1]]
        long = {first(a) for a in self.long}
        if self.steps:
            self._waves(n)
        if self.folds:
            self._lattice(n, long)
        for _, grid, count in self.samples[:1]:
            n.setdefault(first(count), int(rng.choice([6, 8, 12, 24])))
            if rng.random() < 0.3:  # a second axis that is cut in two
                n.setdefault(first(grid[1]), int(rng.choice([160, 180, 192, 240])))
        for small, big in wide:
            if big in long and small != big:
                n.setdefault(big, int(rng.choice([m for m in LENGTHS if m >= 8])))
        back = {} if rng.random() < 0.8 else None  # a crop to what was zero-filled
        for small, big in wide:
            if big in long and small not in n:
                most = min(n[b] for s, b in wide if s == small and b in long)
                exactly = rng.random() < 0.7
                n[small] = most // 2 if exactly else int(rng.integers(2, most + 1))
                if back is not None:
                    n[small] = min(back.setdefault(big, n[small]), most)
        for small, big in wide:  # an axis that no transform goes along
            if big not in long:
                same = n.get(small, n.get(big, int(rng.integers(1, 5))))
                n.setdefault(small, same)
                n.setdefault(big, n[small])
        for at in map(first, sorted(self.long)):
            n.setdefault(at, int(rng.choice(LENGTHS)))
        for small, big in ((first(s), first(b)) for s, b in self.few):
            if big in n:
                most = min(n[big], 6)  # one sample along an axis is not made on a card
                least = min(most, int(rng.integers(1, 5) > 1) + 1)
                n.setdefault(small, int(rng.integers(least, most + 1)))
        later = {first(w) for w, _ in self.halves} | {first(w) for w, _ in self.parts}
        later |= {first(s) for s, _, _ in self.sums}
        for at in sorted({first(a) for s in self._all() for a in s} - later):
            n.setdefault(at, int(rng.integers(1, 5)))
        derived = [
            (w, lambda k=k: n[first(k)] * (n[first(k)] + 1) // 2)
            for w, k in self.halves
        ]
        derived += [
            (s, lambda a=a, b=b: n[first(a)] + n[first(b)]) for s, a, b in self.sums
        ]
        for w, k in self.parts:
            fits = [m for m in range(1, n[first(k)] + 1) if n[first(k)] % m == 0]
            n.setdefault(first(w), int(rng.choice(fits)))
            if n[first(w)] not in fits:
                raise NoSizes("weights for a part of the coefficients")
        for at, value in derived:
            if n.setdefault(first(at), value()) != value():
                raise NoSizes("a size that follows from two others in two ways")
        for small, big in self.wide:
            if n[first(small)] > n[first(big)]:
                raise NoSizes("a crop that is longer")
        return n

    def _waves(self, n: dict):
        """Blocks that each have half the length of the last, along every axis that has
        wavelets: the first step to be applied is the first level's."""
        rng, first = self.rng, self._first
        axes = {axis for _, axis, _, _ in self.steps}
        levels = len(self.steps) // len(axes)
        image = self.steps[0][2]
        most = {1: 8, 2: 5, 3: 3, 4: 2}.get(levels, 1)
        for axis in axes:
            n.setdefault(first(image[axis]), int(rng.integers(1, most + 1)) * 2**levels)
        # A filter is not longer than the shortest line it goes along.
        shortest = min(n[first(image[axis])] for axis in axes) >> levels - 1
        n[first(self.filters)] = 2 * int(rng.integers(1, min(shortest // 2, 5) + 1))
        for axis in range(len(image)):
            n.setdefault(first(image[axis]), int(rng.integers(1, 4)))
        for i, (names, _, _, turned) in enumerate(self.steps):
            level = i // len(axes) if turned else levels - 1 - i // len(axes)
            for axis, name in enumerate(names):
                size = n[first(image[axis])]
                self.made[name] = size >> level if axis in axes else size

    def _lattice(self, n: dict, long: set):
        """Short transforms of a regular pattern: the places that fall together at once,
        or first those along the lines and after a transform the others."""
        rng, first = self.rng, self._first
        names, axis, into, onto = self.folds[0]
        both = len(self.shapes[names[2]]) == 2
        behind = [i for i in range(2) if first(onto[axis + i]) in long] if both else []
        lines = axis + (behind[0] if behind else int(both))
        other = 2 * axis + 1 - lines if both else 0
        if len(self.folds) == 2:
            _, start, small, _ = self.folds[1]
            other = 2 * start + 1 - lines
            into = [into[i] if i == lines else small[i] for i in range(len(into))]
        single = not both and len(self.folds) == 1
        m1, spacing = (1, 1) if single else map(int, rng.integers(1, 5, size=2))
        m2, p = int(rng.choice(LENGTHS[:8])), int(rng.integers(1, 5))
        step = int(rng.integers(spacing))
        if both and step * m2 % spacing:
            step = 0
        found = Lattice(
            *((m1 * spacing, m2 * p), spacing, int(rng.integers(spacing)), step),
            *(p, int(rng.integers(p)), np.ones((m1, m2))),
            *(-1 if single else other, lines, 1),
        )
        n[first(into[lines])] = m2 * p
        if not single:
            n[first(into[other])] = m1 * spacing
        for i, (tables, _, _, _) in enumerate(self.folds):
            of = "both" if both else "other" if i else "lines"
            made = found.places(of, of == "other" and rng.random() < 0.5)
            for name, table in zip(tables, made, strict=True):
                self.made[name] = table
                for at, size in zip(self.shapes[name], table.shape, strict=True):
                    if n.setdefault(first(at), size) != size:
                        raise NoSizes("a lattice of other sizes")

    def _all(self):
        yield from self.shapes.values()
        for pair in self.linops.values():
            yield from pair


def _synthesis(n: int, m: int, grid: float) -> np.ndarray:
    """From m samples about the centre of k-space to n places (_coils.py)."""
    turns = np.outer(np.arange(n) - n // 2, np.arange(m) - m // 2) / (grid * n)
    return np.exp(2j * np.pi * turns) / math.sqrt(n)


class Samples:
    """Samples off a grid, ``matrix`` times it: any numbers, as where they lie is not in
    a product.  ``touched``: the parts of the grid, four places along x, that count, a
    bit each as in grid.cuh, or None for all."""

    def __init__(self, count, size, rng):
        self.count, self.size, self.touched = count, size, None
        shape = count, math.prod(size)
        self.matrix = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        self.matrix /= math.sqrt(shape[1])
        if rng.random() < 0.5:
            z, y, x = size
            words = -(-x // 128)
            bits = rng.random((z, y, 32 * words)) < 0.3
            of = np.uint32(1) << np.arange(32, dtype=np.uint32)
            by_word = bits.reshape(z, y, words, 32) * of
            self.touched = by_word.sum(-1).astype(np.uint32)
            self.matrix *= bits.repeat(4, -1)[..., :x].reshape(-1)


def numbers(f, rng) -> tuple[list, tuple, dict]:
    """The arguments of a form, but the last, the sizes of what it gives, and those that
    its places are on (``Meaning``)."""
    s = Sizes(f, rng)
    n = s.chosen()
    shape = {k: tuple(n[s._first(a)] for a in v) for k, v in s.shapes.items()}
    if sum(math.prod(v) for v in shape.values()) > 2_000_000:
        raise NoSizes("large")
    packed = {w[0]: k for w, k in s.halves}
    counts = dict(s.counts)
    parts = {step.operands[0] for step in f.steps if step.name == "mri.real_part"}
    tables, kept = {}, {}
    for name, (weights, runs) in s.tables.items():
        at = shape[name]
        if runs:
            many = rng.integers(0, n[s._first(s.last)] + 1, at[:-1])
            begins = np.cumsum(np.append(0, many))[:-1].reshape(at[:-1])
            starts = rng.integers(0, n[s._first(s.last)], at[:-1])
            tables[name], count = (
                np.stack([begins, starts | many << 16], -1),
                many.sum(),
            )
        else:
            on = rng.random(at) < 0.6
            tables[name] = np.where(on, np.cumsum(on).reshape(at) - 1, -1)
            count = on.sum()
        kept[weights] = max(int(count), kept.get(weights, 1))
        shape[weights] = shape[weights][0], kept[weights]
    grid = float(rng.choice([1, 1, 1.25, 2]))
    real = int(rng.choice([0, 1, 2, 100]))  # images that are, the same there and back
    rows = {of: tuple(n[s._first(a)] for a in at) for of, at in s.lines.values()}
    for name, (of, _) in s.lines.items():  # in any order, twice, or none
        s.made[name] = rng.integers(-1, math.prod(rows[of]), shape[name])
    for name, grid_of, count in s.samples:
        size = tuple(n[s._first(a)] for a in grid_of)
        if not rows:
            rows[name] = Samples(n[s._first(count)], size, rng)
        rows[name] = next(iter(rows.values()))
    given = []
    for name, kind in f.arguments[:-1]:
        if name in s.made:
            made = s.made[name]
            given.append(made if kind == "index" else stored_as(made, _tensor(kind)))
            continue
        if kind == "index":
            count = n[s._first(counts[name])]
            given.append(min(real, count) if name in parts else count)
            continue
        if name in tables:
            given.append(stored_as(tables[name], _tensor(kind)))
            continue
        if name in s.synthesis:
            given.append(stored_as(_synthesis(*shape[name], grid), _tensor(kind)))
            continue
        v = rng.normal(size=shape[name])
        if "complex" in kind:
            v = v + 1j * rng.normal(size=shape[name])
        if name in packed:  # Hermitian: a real diagonal
            for i in range(n[s._first(packed[name])]):
                at = i + i * (i + 1) // 2
                v[at] = v[at].real
        given.append(stored_as(v, _tensor(kind)))
    return given, shape[f.arguments[-1][0]], rows
