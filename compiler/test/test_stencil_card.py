"""Stencils as a card runs them against their sum written out.

Random stencils go through the passes of a card's kernels and run on the processor under
AddressSanitizer, as in test_card_lowering.py: 1 to 3 axes, any offsets and
boundaries, strides, channels that share coefficients, weights for each place, factors
of a product; forwards, and with each of its arrays as the one that is asked for.  The
reference adds up every place and term in double precision.  ``MRLANG_SEEDS=first:last``
takes others.
"""

import collections
import itertools
import os
import re

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import test_card_lowering as card  # noqa: E402
import test_lowering  # noqa: E402
from mrlang import _compile, _stencil, _stencil_response  # noqa: E402

KINDS = {
    torch.float32: np.float32,
    torch.float64: np.float64,
    torch.complex64: np.complex64,
    torch.complex128: np.complex128,
}


def place(at, n, mode):
    """Where a read beyond the grid goes, or None."""
    if mode == "periodic":
        return at % n
    if mode == "clamp":
        return min(max(at, 0), n - 1)
    return at if 0 <= at < n else None


class Case:
    """A stencil, and which of field, weights, answer and factors is asked for."""

    even = False
    responses = (None,)

    def __init__(self, seed: int):
        self.seed, rng = seed, np.random.default_rng(seed)
        pick = lambda *of: of[rng.integers(len(of))]  # noqa: E731
        rank = int(pick(1, 2, 2, 3, 3))
        fine = tuple(int(n) for n in rng.integers(1, 9, rank))
        terms = int(rng.integers(1, 7))
        self.modes = [pick("zero", "periodic", "clamp") for _ in fine]
        reach = pick(1, 2, 12)
        shifts = lambda: tuple(  # noqa: E731
            tuple(int(d) for d in rng.integers(-reach, reach + 1, rank))
            for _ in range(terms)
        )
        steps = tuple(int(pick(1, 1, 2, 3)) for _ in fine)
        coarse = tuple(1 + (n - 1) // s for n, s in zip(fine, steps, strict=True))
        dtype = pick(torch.complex64, torch.float32, torch.complex128)
        real = _stencil._REAL.get(dtype, dtype)
        self.double = real == torch.float64
        inputs, outputs = (int(n) for n in rng.integers(1, 4, 2))
        routed = bool(rng.integers(2))
        slots = int(rng.integers(1, terms + 1)) if routed else terms
        self.routes = tuple(
            tuple(int(rng.integers(n)) for n in (outputs, inputs, slots))
            for _ in range(terms)
        )
        onto = coarse if rng.integers(3) == 0 else ()
        factors = int(pick(0, 0, 1, 2))
        lead = lambda n: (n,) if routed else ()  # noqa: E731
        self.spec = _stencil._Spec(
            shape=(*lead(inputs), *fine),
            dtype=dtype,
            weight_shape=(slots, *onto),
            weight_dtype=pick(dtype, real),
            offsets=shifts(),
            periodic=tuple(m == "periodic" for m in self.modes),
            clamp=tuple(m == "clamp" for m in self.modes),
            output_shape=(*lead(outputs), *coarse),
            routes=self.routes if routed else (),
            factor_offsets=tuple(shifts() for _ in range(factors)),
            strides=steps if any(s > 1 for s in steps) else (),
            factor_shapes=((*lead(inputs), *fine),) * factors,
            response=self.responses[seed % len(self.responses)],
            kind="cuda",
        )
        self.routed, self.steps, self.coarse, self.fine = routed, steps, coarse, fine
        s = self.spec
        self.missing = int(pick(*range(3 + factors))) if s.response is None else 2
        kinds = [
            (s.shape, s.dtype),
            (s.weight_shape, s.weight_dtype),
            (s.output_shape, s.dtype),
            *((n, s.dtype) for n in s.factor_shapes),
        ]
        self.slots = [None if i == self.missing else self.noise(rng, *k)
                      for i, k in enumerate(kinds)]  # fmt: skip
        x, w, y, *z = self.slots
        self.onto, kind = kinds[self.missing]
        if s.response == "pseudo_huber":
            kind = real
        self.output_kind = KINDS[kind]
        self.x = x if y is None else y
        # A factor that is asked for stands for the field.
        self.values = [x if w is None else w, *(x if v is None else v for v in z)]
        text = _stencil._form(s, self.missing)
        self.text = text.replace("@mrlang_kernel(", f"@s{seed}(")

    @staticmethod
    def noise(rng, shape, kind):
        v = rng.standard_normal(shape)
        if kind.is_complex:
            v = v + 1j * rng.standard_normal(shape)
        return v.astype(KINDS[kind])

    def meant(self, _):
        s = self.spec
        x, w, y, *z = (
            None if v is None else v.astype(np.complex128) for v in self.slots
        )
        out = np.zeros(self.onto, np.complex128)
        for p in itertools.product(*map(range, self.coarse)):
            anchor = [i * step for i, step in zip(p, self.steps, strict=True)]
            for t, (o, i, slot) in enumerate(self.routes):
                slot = slot if self.routed else t
                front = lambda c: (c,) if self.routed else ()  # noqa: E731
                reads = []
                for shift in (s.offsets[t], *(f[t] for f in s.factor_offsets)):
                    at = [
                        place(a + d, n, m)
                        for a, d, n, m in zip(
                            anchor, shift, self.fine, self.modes, strict=True
                        )
                    ]
                    reads.append(None if None in at else (*front(i), *at))
                if None in reads:
                    continue
                where = [
                    reads[0],
                    (
                        (slot, *(p if w is None or w.ndim > 1 else ()))
                        if len(s.weight_shape) > 1
                        else (slot,)
                    ),
                    (*front(o), *p),
                    *reads[1:],
                ]
                there = 1.0
                for v, at in zip((x, w, None, *z), where, strict=True):
                    there = there if v is None else there * v[at]
                if self.missing != 2:
                    there = np.conj(there) * y[where[2]]
                out[where[self.missing]] += there
        out = self.answered(out)
        if not np.issubdtype(self.output_kind, np.complexfloating):
            out = out.real
        return out

    def answered(self, u):
        square = np.sqrt(1 + abs(u) ** 2)
        if self.spec.response == "pseudo_huber":
            return square - 1
        if self.spec.response == "influence":
            return u / square
        if self.spec.response is not None:
            return known(torch.from_numpy(u.real)).numpy()
        return u


def known(u):
    return torch.sin(u) + torch.log(1 + u.square()) * torch.cos(3 * u) + torch.exp(-u)


class Response(Case):
    """Roots, exponentials, logarithms and sines, which a card's code writes out."""

    responses = "pseudo_huber", "influence"


class Written(Case):
    responses = (_stencil_response.read(known, torch.float32),)


def wrong(cases):
    patch = pytest.MonkeyPatch()
    # Nothing rewrites a stencil: the reference is the case's own.
    patch.setattr(test_lowering, "rewritten", lambda text: collections.defaultdict(str))
    try:
        return test_lowering.differences(cases, "x86-64", None, card.compiled)
    finally:
        patch.undo()


FIRST, LAST = map(int, os.environ.get("MRLANG_SEEDS", "0:60").split(":"))
SEEDS = [range(k, min(k + 30, LAST)) for k in range(FIRST, LAST, 30)]


@pytest.mark.parametrize("some", SEEDS, ids=str)
def test_a_stencil_is_its_sum_on_a_card(some):
    found = wrong([Case(seed) for seed in some])
    assert not found, f"{len(found)} wrong: {dict(list(found.items())[:8])}"


def test_functions_of_a_sum_need_no_library(tmp_path):
    cases = [Response(seed) for seed in range(12)]
    single = [Written(seed) for seed in range(100, 140)]
    cases += [c for c in single if c.spec.dtype == torch.float32][:8]
    assert not wrong(cases)
    for case in (cases[0], cases[-1]):
        assert "__nv_" not in ptx(case, tmp_path)


def ptx(case, work):
    """The text of a case's kernels, one after the other."""
    patch, kept = pytest.MonkeyPatch(), []

    def keep(code):
        for m in _compile._IMAGE.finditer(code):
            raw = m[3].encode("latin-1")
            byte = lambda e: bytes([int(e[1], 16)])  # noqa: E731
            kept.append(_compile._ESCAPE.sub(byte, raw).decode())
        return code

    patch.setattr(_compile, "_deflate_images", keep)
    try:
        _compile._ir(_stencil._form(case.spec, case.missing), False, "cuda", work)
    finally:
        patch.undo()
    return "\n".join(kept)


def test_a_sum_over_the_grid_is_split(tmp_path):
    """Shared weights of a volume: a sum along each axis with a thread for every place
    of the others, not one thread for a weight."""
    case = Case(0)
    n = (40, 50, 60)
    shifts = ((0, 0, 0), (1, 0, 0), (0, -1, 0))
    case.spec = _stencil._Spec(
        n, torch.complex64, (3,), torch.float32, shifts,
        (False,) * 3, (False,) * 3, n, (), (), (), kind="cuda",
    )  # fmt: skip
    case.missing = 1
    text = ptx(case, tmp_path)
    # Three sums, and what each starts from.
    assert len(re.findall(r"\.visible \.entry", text)) == 6
