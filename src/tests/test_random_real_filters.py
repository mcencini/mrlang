"""Filters of real images in k-space (_real_filter.py, runtime/real_filter.h) on chains
of weights, transforms and functions of frequency drawn at random, against transforms of
complex images in double precision.  Whether a chain is taken is the compiler's choice;
the result has to be the same number either way.

    MRLANG_REAL_FILTERS=0:2000 python -m pytest src/tests/test_random_real_filters.py
"""

import collections
import os
import random

import mrlang as mr
import pytest
import torch
from mrlang import _lattice, _real, _real_filter
from mrlang._linop import RealPairs
from test_real_filter import card, device  # noqa: F401  (fixtures)

FIRST, LAST = map(int, os.environ.get("MRLANG_REAL_FILTERS", "0:60").split(":"))
EVEN = [2, 4, 6, 8, 10, 12, 14, 16, 20, 22, 26, 28, 32, 36]
ANY = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16]


class Drawn:
    """A chain, as operators and as what it does to an image in double precision."""

    def __init__(self, seed: int) -> None:
        r, self.g = random.Random(seed), torch.Generator().manual_seed(seed)
        count = r.randint(1, 3)
        front = [r.randint(1, 3) for _ in range(r.randint(0, 3 - count + 1))]
        inner = [r.choice(ANY) for _ in range(count - 1)]
        self.shape = (*front, *inner, r.choice(EVEN))
        self.r, self.dims = r, tuple(range(-count, 0))
        self.centred = r.random() < 0.5
        axes = tuple(range(len(front), len(self.shape)))
        self.F = mr.FFT(self.shape, axes, centred=self.centred)
        self.steps, self.words = [], []
        self.even = r.random() < 0.8  # else functions of any kind
        for _ in range(r.randint(1, 3)):
            self.weigh("v")
            self.add(self.F, self.there, "F")
            self.weigh("h", least=1)
            self.add(self.F.H, self.back, "F'")
        self.weigh("v")
        if r.random() < 0.3:  # stay in k-space
            while self.words[-1] != "F'":
                self.steps.pop(), self.words.pop()
            self.steps.pop(), self.words.pop()

    def add(self, op, does, word):
        self.steps.append((op, does))
        self.words.append(word)

    def there(self, z):
        z = torch.fft.ifftshift(z, dim=self.dims) if self.centred else z
        z = torch.fft.fftn(z, dim=self.dims, norm="ortho")
        return torch.fft.fftshift(z, dim=self.dims) if self.centred else z

    def back(self, z):
        z = torch.fft.ifftshift(z, dim=self.dims) if self.centred else z
        z = torch.fft.ifftn(z, dim=self.dims, norm="ortho")
        return torch.fft.fftshift(z, dim=self.dims) if self.centred else z

    def noise(self, shape, dtype=torch.float64):
        return torch.randn(shape, dtype=dtype, generator=self.g)

    def weigh(self, kind, least=0):
        for _ in range(self.r.choice([least, 1, 1, 2])):
            # One for all along some of the axes, or without the leading ones.
            some = [1 if self.r.random() < 0.2 else n for n in self.shape]
            some = some[self.r.choice([0, 0, 0, self.r.randrange(len(some))]) :]
            cplx = self.r.random() < (0.4 if kind == "h" else 0.03)
            if kind == "h" and self.even:
                axes = tuple(a for a in self.dims if -a <= len(some))
                h = torch.fft.fftn(self.noise(some), dim=axes)
                h = h if cplx else h.real
                if self.centred:  # one for all has its only value at any place
                    h = torch.fft.fftshift(h, dim=axes)
                w = h / h.abs().square().mean().sqrt()
            else:
                w = self.noise(some, torch.complex128 if cplx else torch.float64)
            w = w.to(torch.complex64 if cplx else torch.float32)
            op, z = mr.Diagonal(w, self.shape), w.to(torch.complex128)
            if self.r.random() < 0.3:
                op, z = op.H, z.conj()
            for _ in range(self.r.choice([1, 1, 1, 2])):  # the same array twice
                self.add(op, lambda x, z=z: z * x, kind + "c" * cplx)

    def product(self):
        op = self.steps[0][0]
        for f, _ in self.steps[1:]:
            op = f @ op
        return op

    def and_back(self, weigh=False):
        """Followed by its adjoint, with a weight between the two if asked."""
        steps, words = self.steps[::-1], self.words[::-1]
        if weigh:
            self.weigh("h" if self.words[-1][0] in "Fh" and words[0] != "F'" else "v")
        for (op, does), word in zip(steps, words, strict=True):
            if word[0] == "F":
                does = self.there if word == "F'" else self.back
                self.add(op.H, does, "F" if word == "F'" else "F'")
            else:
                self.add(op.H, lambda z, does=does: does(z.conj()).conj(), word)

    def exact(self, x):
        z = x.to(torch.complex128)
        for _, does in self.steps:
            z = does(z)
        return z.real


def test_random_chains(device):  # noqa: F811
    seen, wrong = collections.Counter(), []
    for seed in range(FIRST, LAST):
        c = Drawn(seed)
        A, shape = c.product().to(device), c.shape
        x = c.noise(shape).float().to(device)
        p = torch.view_as_complex(x.clone().view(*shape[:-1], -1, 2))
        R = RealPairs(shape)
        kind = ("normal", "around a weight", "alone")[(seed % 9 > 3) + (seed % 9 > 7)]
        if kind == "normal":
            op = _real.halved((A @ mr.RealImage(None, shape)).N, device, filters=True)
        if kind != "alone":
            c.and_back(kind != "normal")
        if kind != "normal":
            op = _lattice.stand_in(R.H @ c.product().to(device) @ R, device)
        if not isinstance(op, _real_filter.RealFilter):
            seen["left alone", c.even, kind] += 1
            continue
        want, filters = c.exact(x.cpu()), c.words.count("F")
        q = p.clone()
        try:
            got, inplace = op(q), op._apply_native(q, q)
        except RuntimeError as err:  # a card is asked before it gets such a chain
            assert "a length that a card's lines do not take" in str(err)
            seen["not on a card"] += 1
            continue
        seen["taken", c.even, kind, filters] += 1
        for y in (got, inplace):
            y = torch.view_as_real(y).reshape(shape).cpu()
            off = float((y - want).norm() / want.norm().clamp(min=1e-30))
            if not off < 5e-6 * (1 + filters):
                wrong.append((seed, shape, c.dims, c.centred, kind, c.words, off))
    print(dict(seen))
    assert not wrong, wrong[:5]
    taken = sum(n for k, n in seen.items() if k[0] == "taken" or k == "not on a card")
    assert taken >= (LAST - FIRST) // 6


@pytest.mark.parametrize("domain", ["image", "frequency"])
def test_a_weight_in_the_wrong_place_is_noticed(domain):
    """The check itself: a chain with one weight moved past a transform is wrong."""
    c = next(d for d in map(Drawn, range(100)) if d.even and "v" in d.words)
    x = c.noise(c.shape)
    at = next(i for i, w in enumerate(c.words) if (w[0] == "v") == (domain == "image"))
    want = c.exact(x)
    c.steps[at] = (None, lambda z: 1.001 * z)
    assert (c.exact(x) - want).norm() > 5e-5 * want.norm()
