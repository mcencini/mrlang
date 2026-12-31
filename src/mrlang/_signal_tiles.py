"""A joint schedule for two CPU formula programs and their two product pairs."""

from dataclasses import dataclass

import torch

from . import _equation, _formula


@dataclass(frozen=True)
class _Pass:
    source: str
    product: str
    first: int
    count: int
    steps: int
    registers: int
    tangent_channels: tuple
    image_channels: tuple
    zero: bool


def _zero(steps, ports, dest):
    """Recognize only emitted programs writing literal +0.

    The layout is Step and Port in runtime/formula.h. Unrecognized or
    arithmetic instructions always keep the native pass. Results are
    pre-zeroed in the forward pass and accumulated in the transpose.
    """
    const = _equation.OPERATIONS.index("const")
    store = len(_equation.OPERATIONS)
    registers = set()
    for op, to, a, b, _, _, lo, hi in steps.view(torch.uint16).tolist():
        if op == const and lo == hi == 0:
            registers.add(to)
        elif op == store and a in registers and b < len(ports) and ports[b][0] == dest:
            continue
        else:
            return False
    return bool(registers and ports)


class _Bound(_formula.Formula):
    """Keep the original programs even across a global program-cache eviction."""

    def __init__(self, formula, source, tiles, schedule):
        vars(self).update(vars(formula))
        self._programs = {}
        self._zeros = set()
        for first, count in tiles:
            for kind, name in (
                (_formula.SIGNAL, "signal"),
                (_formula.PRODUCT, "jvp"),
                (_formula.ADJOINT, "vjp"),
            ):
                key = kind, first, count
                program = self._programs[key] = formula.program(*key)
                steps, table = program.tables
                ports = table.tolist()
                # Arrays from enum Name in runtime/formula.h. Only literal
                # zeros with every port a store need instruction inspection.
                dest = 4 if kind == _formula.ADJOINT else 3
                zero = all(a == dest for a, _, _ in ports) and _zero(steps, ports, dest)
                if zero:
                    self._zeros.add(key)
                schedule.append(
                    _Pass(
                        source,
                        name,
                        first,
                        count,
                        len(steps),
                        program.sizes[2],
                        tuple(sorted({i for a, i, _ in ports if a == 1})),
                        tuple(sorted({first + i for a, i, _ in ports if a == 2})),
                        zero,
                    )
                )

    def program(self, what, first, count):
        return self._programs[what, first, count]

    def _run(self, what, first, count, voxels, adds=False, **arrays):
        if (what, first, count) not in self._zeros:
            super()._run(what, first, count, voxels, adds, **arrays)
        elif not adds:
            arrays["g" if what == _formula.ADJOINT else "y"].zero_()


def bind(primal, mixed, tiles):
    passes = []
    first = _Bound(primal, "primal", tiles, passes)
    second = _Bound(mixed, "directional", tiles, passes)
    unique = set(first._programs.values()) | set(second._programs.values())
    size = sum(t.nbytes for program in unique for t in program.tables)
    return first, second, tuple(passes), size


class _Stream:
    """One explicit complex64 image buffer shared by the two linearizations."""

    def __init__(self, x, f, df, tiles, chunk):
        self.x, self.f, self.df, self.tiles = x, f, df, tiles
        self.buffer = x.new_empty((chunk, *x.shape[:-1]), dtype=torch.complex64)

    def images(self, formula, start, count, v=None):
        out = self.buffer[:count].zero_()
        if v is None:
            formula._run(
                _formula.SIGNAL, start, count, self.x.shape[:-1], x=self.x, y=out
            )
        else:
            formula._run(
                _formula.PRODUCT, start, count, self.x.shape[:-1], x=self.x, d=v, y=out
            )
        if not torch.isfinite(out).all():
            raise FloatingPointError("nonfinite signal derivative product")
        return out

    def contract(self, left, right, v):
        """leftᵀ right v, preserving tile order in the accumulation."""
        out = torch.zeros_like(self.x)
        for start, count in self.tiles:
            y = self.images(right, start, count, v)
            left.adjoint(self.x, y, start, add_to=out)
        return out

    def loss(self, target):
        value = self.x.new_zeros((), dtype=torch.float64)
        grad, first, second = (torch.zeros_like(self.x) for _ in range(3))
        for start, count in self.tiles:
            residual = self.images(self.f, start, count).sub_(
                target[start : start + count]
            )
            if not torch.isfinite(residual).all():
                raise FloatingPointError("nonfinite residual")
            value += torch.linalg.vector_norm(residual, dtype=torch.complex128).square()
            self.f.adjoint(self.x, residual, start, add_to=grad)
            self.df.adjoint(self.x, residual, start, add_to=second)
            dy = self.images(self.df, start, count)
            self.f.adjoint(self.x, dy, start, add_to=first)
        return value / 2, grad, first.add_(second)
