"""Several stencils in one launch, whose halos lie in shared memory (WalkStencils.cpp).

Random chains go through the passes of a card's kernels and run on the processor under
AddressSanitizer, as in test_card_lowering.py: 2 to 5 different steps on 2 or 3 axes,
with any offsets and boundaries, channels, weights for each place, transposed steps and
functions between them, and tiles of any size.  Each step of the reference lists what
every term adds, in double precision.
"""

import itertools
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from mrlang import _stencil, _stencil_walk  # noqa: E402
from test_stencil_card import KINDS, place, wrong  # noqa: E402


def taken(spec, transposed, x, w):
    """A stencil of ``x``, or its transpose, every term of every place by itself."""
    routed = bool(spec.routes)
    fine = spec.shape[routed:]
    modes = [
        "periodic" if p else "clamp" if c else "zero"
        for p, c in zip(spec.periodic, spec.clamp, strict=True)
    ]
    out = np.zeros(spec.shape if transposed else spec.output_shape, np.complex128)
    for t, shift in enumerate(spec.offsets):
        o, i, slot = spec.routes[t] if routed else (0, 0, t)
        for p in itertools.product(*map(range, fine)):
            at = [place(*v) for v in zip(np.add(p, shift), fine, modes, strict=True)]
            if None in at:
                continue
            read, to = (*(i,) * routed, *at), (*(o,) * routed, *p)
            v = w[(slot, *p) if w.ndim > 1 else slot]
            if transposed:
                out[read] += np.conj(v) * x[to]
            else:
                out[to] += v * x[read]
    return out


class Chain:
    even = False

    def __init__(self, seed: int, tiled=True):
        rng = np.random.default_rng(seed)
        pick = lambda *of: of[rng.integers(len(of))]  # noqa: E731
        rank = int(pick(2, 3))
        n = tuple(int(v) for v in rng.integers(1, 14 if rank == 2 else 9, rank))
        dtype = pick(torch.complex64, torch.float32, torch.complex128)
        real = _stencil._REAL.get(dtype, dtype)
        self.double = real == torch.float64
        routed = bool(rng.integers(3) == 0)
        channels = int(rng.integers(1, 4))
        modes = [pick("zero", "periodic", "clamp") for _ in n]
        self.steps, self.weights = [], []
        count = int(rng.integers(2, 6))
        lead = lambda c: (c,) if routed else ()  # noqa: E731
        now = channels
        for _ in range(count):
            # Edges are mostly alike from step to step, but need not be.
            edges = [pick(m, m, m, "zero", "periodic") for m in modes]
            onto = int(rng.integers(1, 4)) if routed else 1
            terms = int(rng.integers(1, 6))
            slots = int(rng.integers(1, terms + 1)) if routed else terms
            transposed = "clamp" not in edges and bool(rng.integers(2))
            a, b = (onto, now) if transposed else (now, onto)
            shift = [tuple(map(int, rng.integers(-2, 3, rank))) for _ in range(terms)]
            respond = None if transposed or rng.integers(4) else "influence"
            spec = _stencil._Spec(
                (*lead(a), *n), dtype,
                (slots, *(n if rng.integers(3) == 0 else ())), pick(dtype, real),
                tuple(shift), tuple(m == "periodic" for m in edges),
                tuple(m == "clamp" for m in edges), (*lead(b), *n),
                tuple((int(rng.integers(b)), int(rng.integers(a)),
                       int(rng.integers(slots))) for _ in shift) if routed else (),
                (), (), response=respond, kind="cuda",
            )  # fmt: skip
            self.steps.append((spec, transposed))
            self.weights.append(noise(rng, spec.weight_shape, spec.weight_dtype))
            now = onto
        self.x = noise(rng, (*lead(channels), *n), dtype)
        self.onto = (*lead(now), *n)
        self.values, self.output_kind = self.weights, KINDS[dtype]
        tile = [int(rng.integers(1, min(v, 5) + 1)) for v in n]
        tile[0] = pick(tile[0], n[0])
        self.tile = tuple(tile) if tiled else None
        self.seed, self.threads = seed, int(pick(2, 8, 32))
        self.write()

    def write(self):
        text = _stencil_walk._chain_form(self.steps, self.tile, self.threads)
        self.text = text.replace("@mrlang_kernel(", f"@s{self.seed}(")

    def meant(self, _):
        x = self.x.astype(np.complex128)
        for (spec, transposed), w in zip(self.steps, self.weights, strict=True):
            x = taken(spec, transposed, x, w.astype(np.complex128))
            if spec.response:
                x = x / np.sqrt(1 + abs(x) ** 2)
        return x if np.issubdtype(self.output_kind, np.complexfloating) else x.real

    def fits(self):
        """No halo goes around a periodic axis more than once, or is made by a step
        that does not go around it."""
        n, t = self.x.shape[-len(self.tile) :], self.tile
        for a, size in enumerate(n):
            left = right = 0
            wraps = False
            for k in range(len(self.steps) - 1, 0, -1):
                spec, transposed = self.steps[k]
                d = [v[a] for v in spec.offsets]
                if spec.periodic[a]:
                    d = [(v + (size - 1) // 2) % size - (size - 1) // 2 for v in d]
                elif not spec.clamp[a]:
                    d = [v for v in d if abs(v) < size]
                d = [-v if transposed else v for v in d] or [0]
                left, right = left - min(0, *d), right + max(0, *d)
                if any(d):
                    if wraps and not spec.periodic[a]:
                        return False
                    wraps = spec.periodic[a]
                around = -(-size // t[a]) * t[a] + right > 2 * size
                if wraps and (left > size or around):
                    return False
        return True


def noise(rng, shape, kind):
    v = rng.standard_normal(shape)
    if kind.is_complex:
        v = v + 1j * rng.standard_normal(shape)
    return v.astype(KINDS[kind])


FIRST, LAST = map(int, os.environ.get("MRLANG_SEEDS", "0:90").split(":"))
SEEDS = [range(k, min(k + 30, LAST)) for k in range(FIRST, LAST, 30)]


@pytest.mark.parametrize("some", SEEDS, ids=str)
def test_steps_of_one_launch_are_the_steps(some):
    cases = [case for case in map(Chain, some) if case.fits()]
    assert len(cases) > len(some) / 2
    found = wrong(cases)
    assert not found, f"{len(found)} wrong: {dict(list(found.items())[:8])}"


def test_a_chain_without_a_tile_is_the_same():
    assert not wrong([Chain(seed, tiled=False) for seed in range(6)])


def test_three_steps_at_volume_tile_edges():
    """#1052. Last partial tiles in both directions, wrapping and clamping."""
    cases = []
    for index, edge in enumerate(("periodic", "clamp")):
        case = object.__new__(Chain)
        case.seed = 10520 + index
        rng = np.random.default_rng(case.seed)
        n = (7, 17, 35)
        offsets = ((0, 0, 0),) + tuple(
            tuple(sign * (i == j) for j in range(3))
            for i in range(3)
            for sign in (-1, 1)
        )
        spec = _stencil._Spec(
            n,
            torch.complex64,
            (7,),
            torch.float32,
            offsets,
            (edge == "periodic",) * 3,
            (edge == "clamp",) * 3,
            n,
            (),
            (),
            (),
            kind="cuda",
        )
        case.x = noise(rng, n, torch.complex64)
        case.onto, case.output_kind, case.double = n, np.complex64, False
        case.steps = [(spec, False)] * 3
        case.weights = case.values = [np.array([0.4] + [0.1] * 6, np.float32)] * 3
        case.tile, case.threads = (7, 16, 32), 256
        assert case.fits()
        case.write()
        cases.append(case)
    assert not wrong(cases)
