"""Infimal convolution, ``min_z p1(x - z) + p2(z)``: the second image taken out of
the linear system (BART's ``ictv_reg`` and ``ictgv_reg``, src/iter/tgv.c, which has
conjugate gradients look for both)."""

from __future__ import annotations

import ctypes
import math
from collections.abc import Sequence

import torch

from ._field import Strained
from ._linop import FFT, Gradient, LinearOperator
from ._runtime import solver_library

#: Entries of a spectrum that are worked out at a time, at least.
_ENTRIES = 1 << 20


KINDS = "a b / (a + b)", "a / (a + b)", "1 / (a + b)"


class _Problem(ctypes.Structure):
    """``Symbol`` in runtime/common/symbol.h."""

    AXES = 8

    _fields_ = [
        ("tables", ctypes.c_void_p),
        ("shape", ctypes.c_int64 * AXES),
        ("size", ctypes.c_int64),
        ("a", ctypes.c_double),
        ("b", ctypes.c_double),
        *[(n, ctypes.c_int32) for n in ("rank", "kind", "threads")],
    ]


def _runs(shape: Sequence[int], axes: Sequence[int]) -> tuple[list[int], list]:
    """``shape`` without the axes of one entry, those that are not transformed as
    one where they lie together; and the transforms of neighbouring ``axes``, a shape
    and its axes for each, as there are kernels for."""
    sizes, used = [], []
    for k, n in enumerate(shape):
        if n == 1:
            continue
        if k not in axes and used and not used[-1]:
            sizes[-1] *= n
        else:
            sizes.append(n)
            used.append(k in axes)
    runs, at = [], 0
    while at < len(sizes):
        if not used[at]:
            at += 1
            continue
        end, most = at + 1, 3
        while end < len(sizes) and used[end] and end - at < most:
            end += 1
        if at and end < len(sizes) and end - at == most:
            end -= 1
        before, behind = math.prod(sizes[:at]), math.prod(sizes[end:])
        each = [before] * (at > 0) + sizes[at:end] + [behind] * (end < len(sizes))
        runs.append((each, tuple(range(at > 0, (at > 0) + end - at))))
        at = end
    return sizes or [1], runs


class _Symbol(LinearOperator):
    """``F^H d F``, with ``d`` a function of the eigenvalues ``a`` and ``b`` of two
    differences' ``G^H G``: periodic, so that the transform along their axes makes
    both of them diagonal.  ``d`` is made while it is applied, from one table an
    axis, and never held."""

    _native = _any_precision = _into = True

    def __init__(self, shape: Sequence[int], first, second, kind: str) -> None:
        self.ishape = self.oshape = tuple(shape)
        self.kind, self._scales = kind, []
        for g in (first, second):
            squares = [0.0] * len(self.ishape)
            for a, s in () if g is None else zip(g.axes, g.scales, strict=True):
                squares[a] += s * s
            self._scales.append((float(g is None), squares))
        used = zip(self._scales[0][1], self._scales[1][1], strict=True)
        self.axes = tuple(k for k, both in enumerate(used) if any(both))
        self._label = f"{len(self.axes)} transforms there and back"

    @property
    def H(self) -> LinearOperator:
        return self

    def _name(self) -> str:
        return f"F.H {self.kind} F"

    def _as_steps(self, program, x: int, y: int) -> None:
        """In C++: the transforms, between ``y`` and one array more, and what lies
        between them where that is."""
        pool, (sizes, runs) = program.pool, _runs(self.ishape, self.axes)
        problem, tables = self._problem(sizes, pool.device)
        run = getattr(
            solver_library(pool.device.type), f"mrlang_{pool.device.type}_symbol"
        )
        words = [0, 0, 0, 0, ctypes.addressof(problem)]
        if pool.device.type == "cuda":
            words.append(torch.cuda.current_stream(pool.device).cuda_stream)
        room = pool.temporary(self.ishape) if runs else y
        steps = [FFT(*r, centred=False) for r in runs]
        at = x
        for i, step in enumerate([*steps, *(s.H for s in reversed(steps))]):
            if i == len(runs):
                self._between(program, run, words, at, at, (problem, tables))
            to = y if at == room else room
            program._add(step, at, to)
            at = to
        if not runs:
            self._between(program, run, words, x, y, (problem, tables))
        elif room != y:
            pool.free.append(room)

    @staticmethod
    def _between(program, run, words, x, y, keep) -> None:
        run = ctypes.cast(run, ctypes.c_void_p)
        program.call(run, words, 2, x, y, keep=keep)

    def _problem(self, sizes: list[int], device) -> tuple[_Problem, torch.Tensor]:
        if len(sizes) > _Problem.AXES:
            raise ValueError(f"infimal convolution takes {_Problem.AXES} axes at most")
        left, tables = [k for k, n in enumerate(self.ishape) if n > 1], []
        ones, scales = zip(*self._scales, strict=True)
        for n in sizes:
            k = left.pop(0) if left else 0  # none: one entry in all
            size = self.ishape[k] if self.ishape else 1
            while size < n:  # several that are not transformed
                size *= self.ishape[left.pop(0)]
            f = torch.arange(n, dtype=torch.float64).mul_(math.pi / n).sin_().square_()
            tables += [4.0 * squares[k] * f for squares in scales]
        tables = torch.cat(tables).to(device, torch.float32)
        problem = _Problem(tables.data_ptr(), size=tables.numel(), a=ones[0], b=ones[1])
        problem.shape[: len(sizes)], problem.rank = sizes, len(sizes)
        problem.kind, problem.threads = KINDS.index(self.kind), torch.get_num_threads()
        return problem, tables

    def _tables(self, x: torch.Tensor) -> list:
        """The eigenvalues of both along every axis, to be added up."""
        out, rank = [], len(self.ishape)
        for one, squares in self._scales:
            parts = [x.new_tensor(one).real]
            for k in self.axes:
                n = self.ishape[k]
                f = torch.arange(n, device=x.device, dtype=torch.float64) * math.pi / n
                q = (4.0 * squares[k] * f.sin().square()).to(parts[0].dtype)
                parts.append(q.view(-1, *[1] * (rank - 1 - k)))
            out.append(parts)
        return out

    def _multiply(self, y: torch.Tensor, tables, at: slice) -> None:
        a, b = (
            sum(
                p[at] if p.dim() == len(self.ishape) and len(p) > 1 else p
                for p in parts
            )
            for parts in tables
        )
        both = a + b
        under = torch.where(both > 0, both, 1.0)
        if self.kind == "a b / (a + b)":
            d = a * b / under
        else:
            d = (a if self.kind == "a / (a + b)" else (both > 0)) / under
        y.mul_(d)

    def _apply_native(self, x: torch.Tensor, out=None) -> torch.Tensor:
        y = torch.fft.fftn(x, dim=self.axes) if self.axes else x.clone()
        tables, n = self._tables(x), self.ishape[0]
        step = max(1, n // 8, math.ceil(_ENTRIES * n / max(x.numel(), 1)))
        for at in range(0, n, step):
            part = slice(at, at + step)
            self._multiply(y[part], tables, part)
        if not self.axes:
            return y if out is None else out.copy_(y)
        if out is None or not out.is_contiguous():
            back = torch.fft.ifftn(y, dim=self.axes, out=y)
            return back if out is None else out.copy_(back)
        return torch.fft.ifftn(y, dim=self.axes, out=out)


class Pair:
    """The transforms ``G1`` and ``G2`` of ``p1(G1 (x - z)) + p2(G2 z)``.

    ADMM's linear system for both images, with ``a = G1^H G1``, ``b = G2^H G2`` and
    ``c_j`` the split less its dual, is

        (N + rho a) x - rho a z = rhs + rho G1^H c1
              - a x + (a + b) z = G2^H c2 - G1^H c1

    The differences commute, so the second line gives ``z``, and what is left for
    the image is ``N + rho a b / (a + b)``: this object stands for the transform it
    would come from, whose ``N`` that is.
    """

    def __init__(self, shape: Sequence[int], first, second) -> None:
        for g in (first, second):
            if g is not None and type(g) not in (Gradient, Strained):
                raise TypeError(
                    "infimal convolution takes total variation, total generalized "
                    f"variation and priors on the image itself, not one of {g!r}"
                )
        self.first, self.second = self.parts = [first, second]
        self.N = _Symbol(shape, first, second, "a b / (a + b)")
        self.share = _Symbol(shape, first, second, "a / (a + b)")
        self.rest = _Symbol(shape, first, second, "1 / (a + b)")

    def __repr__(self) -> str:
        return f"Pair({self.first!r}, {self.second!r})"
