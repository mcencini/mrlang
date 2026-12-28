"""What the operators of the MRI dialect mean, written out as plain sums.

The reference the rules of NormalRules.cpp are checked against
(test_denotation.py): the text ``mrlang-opt --mlir-print-op-generic`` prints is
read, and each operator is a function on arrays in double precision, after its
description in MRIOps.td.  Nothing here is fast, and nothing is taken from the
compiler or the frontend.

An operator the dialect does not know (``mri.opaque``) is a random matrix that
has what its attributes promise and no more, so a rule that uses more shows.
Operators need to be linear over the real numbers only, as ``mri.real_part`` is.

Not covered: tables made for one lattice or trajectory (``mri.regular``,
``mri.bands``, ``mri.nufft``), whose rules rest on facts about these.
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


def real_part(count: int, scale: np.ndarray | None) -> Operator:
    s = 1.0 if scale is None else scale

    def there(x):
        return np.concatenate([s * x[:count].real, x[count:]])

    def back(y):
        return np.concatenate([(np.conj(s) * y[:count]).real, y[count:]])

    return Operator(there, back)


def pad(sizes: list[int], corner: bool, wraps: bool) -> Operator:
    small, large = np.split(np.asarray(sizes), 2)
    places = []
    for n, big in zip(small, large, strict=True):
        shift = 0 if corner else -(n // 2) if wraps else big // 2 - n // 2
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


# ------------------------------------------------------------- the functions


class Meaning:
    """The operators of one function, for given arguments.

    ``unknown``: for the ``id`` of an ``mri.opaque`` the axis it works along, the
    size of that axis and the one it makes of it.  Those in ``by_unit``, which are
    inside of ``mri.units`` alone, are another matrix in every unit.  ``seed``
    settles all of them, so that a product and what became of it have the same."""

    def __init__(self, f: Function, values: list, unknown: dict, seed: int, by_unit=()):
        self.f, self.unknown, self.seed = f, unknown, seed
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

    def _func_return(self, step, y):
        self.result = y

    def _mri_apply(self, step, op, x):
        return op.there(x)

    def _mri_compose(self, step, *factors):
        return compose(list(factors))

    def _mri_adjoint(self, step, op):
        return op.adjoint

    def _mri_multiply(self, step, w):
        a = step.attrs
        w = weights_of(w, a.get("pairs"))
        return multiply(w, *ends(step.types[0]), a.get("each", False))

    def _mri_fft(self, step):
        a = step.attrs
        return transform(a["axes"], a.get("centered", False), a.get("inverse", False))

    def _mri_pad(self, step, *sizes):
        a = step.attrs
        return pad(sizes, a.get("corner", False), a.get("wraps", False))

    def _mri_mix(self, step, w):
        return mix(w, step.attrs["axis"], step.attrs.get("packed", False))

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
        frames, n = basis.shape
        rank = len(sizes(step.types[0]))  # the matrix, then what follows the frames
        m = m.reshape((1,) * (rank - m.ndim) + m.shape)
        m = np.broadcast_to(m, (frames, *m.shape[1:]))
        out = [
            np.tensordot(basis[:, i].conj() * basis[:, j], m, (0, 0))
            for j in range(n)
            for i in range(j + 1)
        ]
        return np.stack(out)

    def _mri_units(self, step, body):
        units = range(2 ** max(len(step.attrs["parity"]), 1))

        def added(way):
            def run(x):
                out = 0.0
                for self.unit in units:
                    out = out + way(x)
                self.unit = None
                return out

            return run

        return Operator(added(body.there), added(body.back))

    def _side_by_side(self, step, terms):
        """Along an axis in front; ``repeat`` and ``sum`` leave it out."""
        repeat, adds = (step.attrs.get(a, False) for a in ("repeat", "sum"))

        def there(x):
            many = len(terms) if len(terms) > 1 or repeat else len(x)
            of = terms if len(terms) == many else terms * many
            y = [t.there(x if repeat else x[i]) for i, t in enumerate(of)]
            return sum(y) if adds else np.stack(y)

        def back(y):
            raise NotImplementedError("the adjoint of operators side by side")

        return Operator(there, back)

    def _mri_batch(self, step, *terms):
        return self._side_by_side(step, list(terms))

    _mri_each = _mri_batch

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
