"""The loops a product becomes on a processor against what it means (denotation.py).

Random products go through the passes the kernels are built with (_compile.py) and
clang, and what the code makes of random arrays is to be the sum written out.  The
code runs under AddressSanitizer, each array and each buffer a block of its own, so
reading or writing outside of one, or after it was given back, ends the run.  A
buffer comes full of numbers that are none, and the inputs are to be what they were.
``MRLANG_SEEDS=first:last`` takes other products than the fixed ones.
"""

import atexit
import ctypes
import functools
import os
import pathlib
import pickle
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).parents[2]

#: The memory of the kernels' buffers, in place of runtime/cpu/scratch.cpp.
BUFFERS = """
#include <stdlib.h>
#include <string.h>
static int out;
void *mrlang_take(size_t n) {
  __atomic_add_fetch(&out, 1, __ATOMIC_RELAXED);
  void *p = malloc(n);
  memset(p, 0xff, n);
  return p;
}
void mrlang_give(void *p) {
  if (p) __atomic_sub_fetch(&out, 1, __ATOMIC_RELAXED);
  free(p);
}
int mrlang_kept(void) { return out; }
"""


def _memref(a: np.ndarray) -> list:
    at = ctypes.c_void_p(a.ctypes.data)
    strides = (s // a.itemsize for s in a.strides)
    return [at, at, ctypes.c_int64(0), *map(ctypes.c_int64, (*a.shape, *strides))]


def _run(library: str, runtime: str, work: pathlib.Path) -> None:
    """In a process of its own: applies the functions in ``work / "given"``."""
    ctypes.CDLL(runtime, mode=ctypes.RTLD_GLOBAL)
    lib = ctypes.CDLL(library)
    answers = {}
    for name, given, shape, kind in pickle.loads((work / "given").read_bytes()):
        # Each array a block of its own, with nothing behind it.
        arrays = [np.copy(g) if isinstance(g, np.ndarray) else g for g in given]
        y = np.full(shape, np.nan, kind)
        args = []
        for a in (*arrays, y):
            args += _memref(a) if isinstance(a, np.ndarray) else [ctypes.c_int64(a)]
        print(name, flush=True)
        getattr(lib, name)(*args)
        same = all(
            np.array_equal(a, g, equal_nan=a.dtype.kind in "fc")
            for a, g in zip(arrays, given, strict=True)
            if isinstance(a, np.ndarray)
        )
        answers[name] = y, same, lib.mrlang_kept()
    (work / "made").write_bytes(pickle.dumps(answers))


if __name__ == "__main__":
    _run(*sys.argv[1:3], pathlib.Path(sys.argv[3]))
    sys.exit()

if not all(map(shutil.which, ("clang-18", "gcc"))):
    pytest.skip("needs clang-18 and gcc's sanitizer", allow_module_level=True)

sys.path.insert(0, str(ROOT / "src"))
from denotation import Lattice, Meaning  # noqa: E402
from mrlang import _compile  # noqa: E402
from test_denotation import OPT, Writer, rewritten  # noqa: E402


class Form(Writer):
    """A kernel: arrays in memory, and an operator of what the frontend writes."""

    def __init__(self, seed: int, card=False):
        super().__init__(seed)
        self.known, self.card = False, card
        self.double = self.chance(0.25)
        self.centred = []  # the sizes centred transforms go over
        self.text = self.written()
        self.even = bool(self.centred) and all(n % 2 == 0 for n in self.centred)

    # Each takes the sizes of its input and gives (name, sizes in, sizes out).

    def fft(self, shape, axes=None):
        out = super().fft(shape, axes)
        if ", centered" in self.lines[-1]:
            said = self.lines[-1].partition("i64: ")[2].partition(">")[0]
            self.centred += [shape[int(a)] for a in said.split(",")]
        return out

    def pad(self, shape):
        big = tuple(n + int(self.rng.integers(4)) * self.chance(0.7) for n in shape)
        corner = " {corner}" if self.chance(0.4) else ""
        sizes = ", ".join(self.argument(int(n), "index") for n in (*shape, *big))
        return self.emit(f"mri.pad {sizes}{corner} : {self.linop(shape, big)}"), big

    def grad(self, shape):
        axes = [a for a in range(len(shape)) if self.chance(0.6)] or [0]
        onto = len(axes), *shape
        text = f"mri.grad {{axes = array<i64: {', '.join(map(str, axes))}>}} : "
        return self.emit(text + self.linop(shape, onto)), onto

    def ramp(self, shape):
        axis = len(shape) - 1 - int(self.rng.integers(3))
        each = len(shape) > 3 and self.chance(0.5)
        numbers = self.rng.uniform(-2, 2, (shape[-4], 3) if each else 3)
        kind = f"tensor<{'?x' * numbers.ndim}f64>"
        text = f"mri.ramp {self.argument(numbers, kind)} {{axis = {axis} : i64}} : "
        return self.emit(f"{text}{kind} as {self.linop(shape)}"), shape

    def pairs(self, shape):
        onto = *shape[:-1], 2 * shape[-1]
        scale = ""
        if self.chance(0.5):
            kind = self.tensor(onto)
            scale = f"scale {self.argument(self.noise(onto), kind)} : {kind} "
        return self.emit(f"mri.pairs {scale}as {self.linop(shape, onto)}"), onto

    def fold(self, shape):
        """Over one axis or two, with the tables of a lattice."""
        grid = 2 if len(shape) > 1 and self.chance(0.5) else 1
        first = int(self.rng.integers(len(shape) + 1 - grid))
        sizes = (1, *shape[first : first + grid])[-2:]
        parts = [self.pick(*(d for d in range(1, n + 1) if n % d == 0)) for n in sizes]
        spacing, p = parts if grid == 2 else (1, parts[1])
        short = sizes[0] // spacing, sizes[1] // p
        step = int(self.rng.integers(spacing))
        weights = self.rng.choice([0.0, 1.0, 1.5], short)
        lattice = Lattice(
            *(sizes, spacing, int(self.rng.integers(spacing)), step, p),
            *(int(self.rng.integers(p)), weights, grid - 2, grid - 1, 0),
        )
        of = ["samples", "lines"] if grid == 1 else ["samples"]
        of += ["both"] * (grid == 2 and lattice.flags["together"])
        tables = lattice.places(self.pick(*of), False)
        kinds = [f"tensor<{'?x' * (grid + 2 - i)}i32>" for i in range(2)]
        kinds.append(f"tensor<{'?x' * grid}complex<f32>>")
        names = [self.argument(t, k) for t, k in zip(tables, kinds, strict=True)]
        onto = *shape[:first], *tables[0].shape[1:-1], *shape[first + grid :]
        partial = ", partial" if (tables[0] < 0).any() else ""
        text = f"mri.fold {', '.join(names)} {{axis = {first} : i64{partial}}} : "
        return (
            self.emit(text + f"{', '.join(kinds)} as {self.linop(shape, onto)}"),
            onto,
        )

    def picked(self, shape):
        """The samples of a pattern, on a grid that may have more places than that."""
        grid = 2 if len(shape) > 1 and self.chance(0.5) else 1
        first = int(self.rng.integers(len(shape) + 1 - grid))
        long = shape[first : first + grid]
        short = tuple(int(n) for n in self.rng.integers(1, 6, size=grid))
        many = min(np.prod(short), np.prod(long))
        if self.chance(0.5):  # and samples that go nowhere
            many = int(self.rng.integers(1, many + 1))
        a, q = (np.sort(self.rng.permutation(np.prod(n))[:many]) for n in (long, short))
        to = np.full((1, *short, grid), -1)
        onto = np.full((*long, grid), -1)
        a, q = np.unravel_index(a, long), np.unravel_index(q, short)
        to[(0, *q)], onto[a] = np.stack(a, -1), np.stack(q, -1)
        kinds = [f"tensor<{'?x' * t.ndim}i32>" for t in (to, onto)]
        kinds.append(f"tensor<{'?x' * grid}complex<f32>>")
        given = to, onto, self.noise(long)
        names = [self.argument(t, k) for t, k in zip(given, kinds, strict=True)]
        out = *shape[:first], *short, *shape[first + grid :]
        partial = ", partial" if (to < 0).any() else ""
        text = f"mri.fold {', '.join(names)} {{axis = {first} : i64{partial}}} : "
        F = self.emit(text + f"{', '.join(kinds)} as {self.linop(shape, out)}")
        return F, out

    def maps(self, shape):
        onto = (
            *(int(n) for n in self.rng.integers(1, 4, size=self.pick(1, 1, 2))),
            *shape,
        )
        lead = len(onto) - len(shape)
        w = [n if a < lead or self.chance(0.8) else 1 for a, n in enumerate(onto)]
        return self.weights(shape, onto, w)

    def stored(self, shape):
        """Real weights in half the memory."""
        w = [n if self.chance(0.6) else 1 for n in shape]
        kind = self.tensor(w, "bf16")
        name = self.argument(self.noise(w, True), kind)
        return self.emit(f"mri.multiply {name} : {kind} as {self.linop(shape)}"), shape

    def across(self, shape):
        """A matrix that varies along axes before its own, or is kept in places."""
        rank, real = len(shape), self.chance(0.5)
        kind = "f32" if real else "complex<f32>"
        if rank > 1 and self.chance(0.4):
            axis = int(self.rng.integers(1, rank))
            over = int(self.rng.integers(1, axis + 1))
            out = self.pick(1, 2, 3, 5)
            rest = shape[axis + 1 :] if self.chance(0.3) else ()
            w = (*shape[axis - over : axis], out, shape[axis], *rest)
            onto = (*shape[:axis], out, *shape[axis + 1 :])
            of = self.tensor(w, kind)
            text = f"mri.mix {self.argument(self.noise(w, real), of)} "
            text += f"{{axis = {axis} : i64, over = {over} : i64}} : {of} as "
            return self.emit(text + self.linop(shape, onto)), onto
        # Packed: at some places alone, or in one run a line.
        axis = int(self.rng.integers(rank))
        n, rest = shape[axis], shape[axis + 1 :]
        if not rest:
            return self.weights(shape)[::2]
        runs = self.chance(0.5)
        if runs:
            lines = rest[:-1]
            many = self.rng.integers(0, rest[-1] + 1, lines)
            first = self.rng.integers(0, rest[-1], lines)
            begins = np.cumsum(np.append(0, many))[:-1].reshape(lines)
            places = np.stack([begins, first | many << 16], -1)
            kept = int(many.sum())
        else:
            on = self.rng.random(rest) < 0.6
            places = np.where(on, np.cumsum(on).reshape(rest) - 1, -1)
            kept = int(on.sum())
        value = self.noise((n * (n + 1) // 2, max(kept, 1)), real)
        for i in range(n):
            value[i + i * (i + 1) // 2] = value[i + i * (i + 1) // 2].real
        of = self.tensor(value.shape, kind).replace("tensor<1x", "tensor<?x")
        of = of.replace("x1x", "x?x")
        at = f"tensor<{'?x' * (places.ndim - runs)}{'2x' * runs}i32>"
        names = self.argument(value, of), self.argument(places, at)
        text = f"mri.mix {names[0]} at {names[1]} {{axis = {axis} : i64, packed = true"
        text += f"{', runs = true' * runs}}} : {of}, {at} as {self.linop(shape)}"
        return self.emit(text), shape

    def mirrored(self, shape):
        """A real matrix that is its own mirror image, but for a first row or column."""
        axis = (
            len(shape) - 1 if self.chance(0.7) else int(self.rng.integers(len(shape)))
        )
        out, into = self.pick(1, 2, 3, 6, 9, 24), shape[axis]
        rows, columns = (int(self.chance(0.5) and n > 1) for n in (out, into))
        w = self.noise((out, into), True)
        w[rows:, columns:] += w[rows:, columns:][::-1, ::-1].copy()
        kind = self.tensor(w.shape, "f32")
        how = 1 + 2 * rows + 4 * columns
        onto = *shape[:axis], out, *shape[axis + 1 :]
        text = f"mri.mix {self.argument(w, kind)} {{axis = {axis} : i64, "
        text += f"mirrored = {how} : i64}} : {kind} as {self.linop(shape, onto)}"
        return self.emit(text), onto

    def each(self, shape):
        """Maps that some neighbours along an axis have in common."""
        few = self.pick(*(d for d in range(1, shape[0] + 1) if shape[0] % d == 0))
        onto = int(self.rng.integers(1, 4)), *shape
        rest = [n if self.chance(0.8) else 1 for n in shape[1:]]
        w = self.noise((onto[0], few, *rest), self.chance(0.3))
        # A size of one that is known is read as one for all.
        kind = f"tensor<{onto[0] if onto[0] == 1 else '?'}x?x"
        kind += "".join("1x" if n == 1 else "?x" for n in rest)
        kind += "complex<f32>>" if np.iscomplexobj(w) else "f32>"
        kind = kind.replace("f32", self.number())
        text = f"mri.multiply {self.argument(w, kind)} {{each}} : {kind} as "
        return self.emit(text + self.linop(shape, onto)), onto

    def joint(self, shape):
        parameters = int(self.rng.integers(1, shape[0]))
        images, coils = int(self.rng.integers(1, 4)), shape[0] - parameters
        sizes = (images, parameters), (images,), (coils,)
        given = [self.noise((*n, *shape[1:])) for n in sizes]
        kinds = [f"tensor<{'?x' * g.ndim}complex<{self.number()}>>" for g in given]
        names = [self.argument(g, k) for g, k in zip(given, kinds, strict=True)]
        onto = coils, images, *shape[1:]
        text = f"mri.joint {', '.join(names)} : {', '.join(kinds)} as "
        return self.emit(text + self.linop(shape, onto)), onto

    def dwt(self, shape):
        extents = [
            n if self.chance(0.6) else int(self.rng.integers(1, n + 1)) for n in shape
        ]
        axis = int(np.argmax(shape))
        extents[axis] -= extents[axis] % 2
        if not extents[axis]:
            return self.weights(shape)[::2]
        filters = self.noise((2, self.pick(2, 4, 6, 8)), True)
        name = self.argument(filters, "tensor<2x?xf32>")
        sizes = ", ".join(self.argument(int(n), "index") for n in extents)
        text = f"mri.dwt {name}, {sizes} {{axis = {axis} : i64}} : tensor<2x?xf32> as "
        return self.emit(text + self.linop(shape)), shape

    def train(self):
        """Echo trains through a field map: a kernel of its own (LowerTrains.cpp)."""
        self.double = False
        folds, left = self.pick(1, 1, 2, 3), self.pick(1, 2, 3)
        nz, ny = folds * left, int(self.rng.integers(1, 20))
        nx = int(self.rng.integers(1, 36))
        coils = self.pick(1, 2, 3, 7, 8, 9, 17)
        shots, lines = self.pick(1, 2, 3), self.pick(1, 2, 3, 6, 7, 10, 28, 45)
        run = "?"  # the lines of one, which a card's kernel is written for
        if self.card:
            shots, run = shots * self.pick(1, 5), self.pick(2, 4, 8)
            lines = run
        field = self.noise((nz, ny, nx), True) * self.pick(5, 50, 300)
        runs = np.stack(
            [self.rng.uniform(0, 0.05, shots)]
            + [self.rng.integers(-n, n + 1, shots) for n in (ny, nz)],
            axis=1,
        )
        steps = [
            self.rng.uniform(2e-4, 1e-3),
            self.pick(1, 2, 3, -1),
            self.pick(0, 1, 0.5),
        ]
        given = field, runs, self.noise((shots, lines), True), np.array(steps)
        kinds = [f"tensor<{n}xf32>" for n in ("?x?x?", "?x3", f"?x{run}", "3")]
        names = [self.argument(g, k) for g, k in zip(given, kinds, strict=True)]
        names.append(self.argument(folds, "index"))
        image, stack = (nz, ny, nx), (coils, nz, ny, nx)
        samples = coils, left, shots, lines, nx

        def one():
            text = f"mri.echoes {', '.join(names)} : {', '.join(kinds)} as "
            return self.emit(text + self.linop(stack, samples)), stack, samples

        kind = f"tensor<{'?x' * 4}complex<f32>>"
        maps = self.argument(self.noise(stack), kind)
        text = f"mri.multiply {maps} : {kind} as {self.linop(image, stack)}"
        C, E = (self.emit(text), image, stack), one()
        way = self.pick("there", "back", "both", "both")
        if way == "there":
            return self.product(E, C)
        if way == "back":
            return self.product(self.adjoint(C), self.adjoint(E))
        return self.product(self.adjoint(C), self.adjoint(E), E, C)

    def factor(self, shape):
        rank = len(shape)
        kinds = ["fft", "fft", "weights", "weights", "stored", "matrix", "real", "fold"]
        kinds += ["pad", "crop", "sum", "pairs"]
        kinds += ["maps", "grad"] * (rank < 4) + ["ramp"] * (rank > 2)
        kinds += ["packed", "across", "across", "mirrored", "dwt", "picked"]
        kinds += ["joint"] * (rank > 1 and shape[0] > 1) + ["each"] * (1 < rank < 5)
        kind = self.pick(*kinds)
        if kind == "matrix":
            rest = self.pick(None, None, 1, rank)
            axis = int(self.rng.integers(rank)) if rest is None else 0
            rest = None if rest is None else rank - 1 or None
            turned = self.chance(0.4)
            other = self.pick(1, 2, 3, 5)
            into = (*shape[:axis], other, *shape[axis + 1 :]) if turned else shape
            out = shape[axis] if turned else other
            f = self.matrix(into, axis, out, rest)
            return self.adjoint(f) if turned else f
        if kind == "packed":
            axis = int(self.rng.integers(rank))
            return self.packed(
                shape, axis, shape[axis + 1 :] if self.chance(0.6) else ()
            )
        if kind == "sum":  # the adjoint of maps
            if rank < 2:
                return self.weights(shape)
            return self.adjoint(self.weights(shape[1:], shape, shape))
        if kind == "crop":
            small = tuple(
                n - int(self.rng.integers(n)) * self.chance(0.7) for n in shape
            )
            sizes = ", ".join(self.argument(int(n), "index") for n in (*small, *shape))
            corner = " {corner}" if self.chance(0.4) else ""
            text = f"mri.pad {sizes}{corner} : {self.linop(small, shape)}"
            return self.adjoint((self.emit(text), small, shape))
        f = getattr(self, kind)(shape)
        f = f if len(f) == 3 else (f[0], shape, f[1])
        same = tuple(f[1]) == tuple(f[2])
        return self.adjoint(f) if same and self.chance(0.4) else f

    def written(self):
        if self.chance(0.06):
            return self.kernel(self.train())
        into = [int(n) for n in self.rng.integers(1, 6, size=self.pick(1, 2, 3, 3, 4))]
        if self.chance(0.4):  # as long as registers and longer, or a thread's share
            long = self.pick(8, 16, 17, 33, 40) if self.chance(0.95) else 2100
            into[self.rng.integers(len(into))] = long
        into = tuple(into)
        right, now = [], into
        for _ in range(int(self.rng.integers(1, 5))):
            right.insert(0, self.factor(now))
            now = tuple(right[0][2])
            if np.prod(now) > 3000:
                break
        if self.chance(0.5):
            middle = [self.weights(now)] if self.chance(0.6) else []
            f = self.product(*[self.adjoint(f) for f in right[::-1]], *middle, *right)
        else:
            f = self.product(*right) if len(right) > 1 else right[0]
        return self.kernel(f)

    def tensor(self, shape, element="complex<f32>", known=False):
        return super().tensor(shape, element.replace("f32", self.number()), known)

    def number(self) -> str:
        return "f64" if self.double else "f32"

    def kernel(self, f, storage=None) -> str:
        name, into, self.onto = f
        x, y = storage or (self.tensor(into), self.tensor(self.onto))
        self.x = stored_as(self.noise(into, real="complex<" not in x), x)
        self.output_kind = stored_as(0, y).dtype.type
        self.values = [
            stored_as(v, k) for v, (_, k) in zip(self.values, self.given, strict=True)
        ]
        memory = [("%x", x), *((n, k) for n, k in self.given if k != "index")]
        given = [("%x", x), *self.given]
        lines = [
            f"  {n} = bufferization.to_tensor {n}_m restrict : {_in_memory(k)}"
            for n, k in memory
        ]
        lines += self.lines
        lines.append(f"  %y = mri.apply {name}, %x : {self.types[name]}, {x}")
        lines.append(
            "  bufferization.materialize_in_destination %y in restrict writable %y_m "
            f": ({y}, {_in_memory(y)}) -> ()"
        )
        heads = [
            f"{n}: {k}" if k == "index" else f"{n}_m: {_in_memory(k)}"
            for n, k in (*given, ("%y", y))
        ]
        body = "\n".join(lines)
        return f"func.func @s{self.seed}({', '.join(heads)}) {{\n{body}\n  return\n}}\n"

    def meant(self, f) -> np.ndarray:
        given = [exact(self.x), *map(exact, self.values), None]
        return Meaning(f, given, {}, 0).result


def stored_as(v, kind: str):
    """The numbers a kernel is given."""
    if kind == "index":
        return v
    if "bf16" in kind:
        return (np.asarray(v, np.float32).view(np.uint32) >> 16).astype(np.uint16)
    of = {"i32": np.int32, "f32": np.float32, "f64": np.float64}
    of |= {"complex<f32>": np.complex64, "complex<f64>": np.complex128}
    of = of[re.search(r"(complex<f\d+>|[fi]\d+)>$", kind)[1]]
    return np.array(v, of, order="C")  # one without axes stays that


def exact(v):
    """What was stored, in double precision."""
    if not isinstance(v, np.ndarray) or v.dtype == np.int32:
        return v
    if v.dtype == np.uint16:
        return (v.astype(np.uint32) << 16).view(np.float32).astype(float)
    return v.astype(complex if v.dtype.kind == "c" else float)


def _in_memory(tensor: str) -> str:
    return tensor.replace("tensor", "memref", 1)


#: The levels whose loops this processor runs.
def _levels():
    flags = pathlib.Path("/proc/cpuinfo").read_text()
    return (
        ["x86-64"]
        + ["x86-64-v3"] * ("avx2" in flags)
        + ["x86-64-v4"] * ("avx512bw" in flags)
    )


def instrumented(code: str) -> str:
    """Every function of it."""
    code, checked = re.subn(
        r"^(define .*\)(?: local_unnamed_addr)?(?: #\d+)?)((?: comdat)?) \{$",
        r"\1 sanitize_address\2 {",
        code,
        flags=re.MULTILINE,
    )
    missed = [
        line
        for line in re.findall("^define .*", code, re.MULTILINE)
        if "sanitize_address" not in line
    ]
    assert checked and not missed, missed
    return code


def compiled(forms: list[tuple[str, str, bool]], level: str, work: pathlib.Path) -> str:
    """One library of the functions, instrumented."""
    clang = _compile.tool("CLANG", "clang-18", "clang")
    target, objects = _compile.host_target(), []
    for even in (False, True):
        text = "".join(t for _, t, e in forms if e == even)
        if not text:
            continue
        ll = _compile._ir(text, even, "cpu", work, target, level)
        ll.write_text(instrumented(ll.read_text()))
        obj = ll.with_suffix(".o")
        flags = ["-O2", "-fPIC", "-fsanitize=address", *_compile._level_flags(level)]
        _compile.run([clang, *flags, "-c", "-w", str(ll), "-o", str(obj)])
        objects.append(str(obj))
    (work / "buffers.c").write_text(BUFFERS)
    out = str(work / "kernels.so")
    subprocess.run(
        [
            "gcc",
            "-shared",
            "-fPIC",
            "-O1",
            "-w",
            "-Wl,-Bsymbolic",
            str(work / "buffers.c"),
            *objects,
        ]
        + ["-o", out],
        check=True,
    )
    return out


@functools.cache
def runtime(level: str) -> str:
    """The threads and transforms the kernels call, as they are shipped."""
    where = pathlib.Path(tempfile.mkdtemp())
    atexit.register(shutil.rmtree, where, ignore_errors=True)
    out = where / "runtime_cpu.so"
    _compile.build_runtime("cpu", out)
    return str(_compile.leveled(out, level))


def differences(
    cases, level: str, meant: str | None = None, build=None, *, rtol32=2e-3
) -> dict:
    """What is wrong with the loops of the products, by seed or as the run ended.
    ``meant``: products to compare them with, if not themselves; ``build``: what makes
    a library of them, if not ``compiled``."""
    text = "".join(w.text for w in cases)
    said = rewritten(meant or text)
    names = [f"s{w.seed}" for w in cases]
    given = [
        (
            n,
            [w.x, *w.values],
            tuple(w.onto),
            w.output_kind,
        )
        for n, w in zip(names, cases, strict=True)
    ]
    with tempfile.TemporaryDirectory() as where:
        work = pathlib.Path(where)
        (work / "given").write_bytes(pickle.dumps(given))
        built = (build or compiled)(
            [(n, w.text, w.even) for n, w in zip(names, cases, strict=True)],
            level,
            work,
        )
        env = os.environ | {
            "LD_PRELOAD": _sanitizer(),
            "ASAN_OPTIONS": "detect_leaks=0",
            "OMP_NUM_THREADS": "3",
        }
        done = subprocess.run(
            [sys.executable, __file__, built, runtime(level), where],
            env=env,
            capture_output=True,
            text=True,
        )
        if done.returncode:  # the last name is that of the kernel that ended it
            return {(done.stdout.split() or ["start"])[-1]: done.stderr[:2500]}
        made = pickle.loads((work / "made").read_bytes())
    wrong = {}
    for n, w in zip(names, cases, strict=True):
        y, same, kept = made[n]
        want = w.meant(said[n])
        size = max(np.abs(want).max(initial=0), 1e-2)
        off = np.abs(y - want).max(initial=0) / size
        if not off < (1e-11 if w.double else rtol32):
            wrong[n] = float(off)
        if not same:
            wrong[n] = "an input was written over"
        if kept:
            wrong[n] = f"{kept} buffers kept"
    return wrong


def _sanitizer() -> str:
    ask = ["gcc", "-print-file-name=libasan.so"]
    return subprocess.run(ask, capture_output=True, text=True).stdout.strip()


FIRST, LAST = map(int, os.environ.get("MRLANG_SEEDS", "0:360").split(":"))
SEEDS = [range(k, min(k + 60, LAST)) for k in range(FIRST, LAST, 60)]


@pytest.mark.parametrize("some", SEEDS, ids=str)
def test_the_loops_of_a_product_are_what_it_means(some):
    levels = _levels()  # one after the other
    level = levels[some.start // 60 % len(levels)]
    wrong = differences([Form(seed) for seed in some], level)
    assert not wrong, f"{level}, {len(wrong)} wrong: {dict(list(wrong.items())[:8])}"


def test_every_operator_was_there():
    text = "".join(Form(seed).text for some in SEEDS for seed in some)
    kinds = "multiply fft pad mix real_part pairs fold grad ramp joint dwt echoes"
    kinds = [f"mri.{kind} " for kind in kinds.split()]
    kinds += [
        "over =",
        "packed = true",
        "runs = true",
        "mirrored =",
        "{each}",
        "corner",
    ]
    kinds += ["centered", "inverse", "bf16", "f64", "partial"]
    assert not [kind for kind in kinds if text.count(kind) < 3]


class Fixed(Form):
    """A product of what ``make`` gives instead of a random one."""

    def __init__(self, name: int, make):
        self.make = make
        super().__init__(name)

    def written(self):
        self.double = False
        return self.kernel(self.make(self))


def joint_transformed(w: Form, how="", inverse=""):
    """The derivative by images and coil maps, transformed."""
    shape, onto = (3, 6, 4), (1, 2, 6, 4)
    sizes = (2, 2, 6, 4), (2, 6, 4), (1, 6, 4)
    given = [w.noise(n) for n in sizes]
    kinds = [f"tensor<{'?x' * g.ndim}complex<f32>>" for g in given]
    names = [w.argument(g, k) for g, k in zip(given, kinds, strict=True)]
    J = w.emit(
        f"mri.joint {', '.join(names)} : {', '.join(kinds)} as {w.linop(shape, onto)}"
    )
    F = w.emit(f"mri.fft {{axes = array<i64: 2, 3>{how}{inverse}}} : {w.linop(onto)}")
    w.centred = [6, 4] if how else []
    return w.product((F, onto, onto), (J, shape, onto))


def check_repaired(build=None):
    """A scale and signs that go into a sum go to what it starts at as well: the images
    of moving coil maps, after which those of the parameters are summed."""
    cases = [Fixed(0, joint_transformed)]
    cases.append(Fixed(1, lambda w: joint_transformed(w, ", centered")))
    assert not differences(cases, _levels()[-1], None, build)


def check_noticed(build=None):
    """A sign in the transform, and a size that is not the array's."""
    turned = Fixed(0, lambda w: joint_transformed(w, inverse=", inverse"))
    assert differences([Fixed(0, joint_transformed)], _levels()[-1], turned.text, build)

    said = differences([Fixed(0, _wider)], _levels()[-1], None, build)
    assert "heap-buffer-overflow" in str(said.values())


def _wider(w: Form):
    """The crop of an array that is said to be longer than it is."""
    names = ", ".join(w.argument(n, "index") for n in (4, 4000))
    text = f"mri.pad {names} : {w.linop((4,), (40,))}"
    return w.adjoint((w.emit(text), (4,), (40,)))


def test_what_the_check_found_stays_repaired():
    check_repaired()


def test_a_fault_would_be_noticed():
    check_noticed()


def test_periodic_gradient_channels():
    """Repeated axes, static aliases and dynamic wraps in both directions."""
    cases, extracts = [], []
    for shape, axes, dynamic in (
        ((1, 3), (0, 0), False),
        ((1, 3), (0, 0), True),
        ((1, 2, 5), (2, 0, 2, 1), False),
        ((1, 2, 5), (2, 0, 2, 1), True),
        ((3,), (0, 0), False),
    ):
        for mode in ("forward", "adjoint", "normal"):

            def make(w, shape=shape, axes=axes, dynamic=dynamic, mode=mode):
                w.ranks, w.known = dynamic, not dynamic
                onto = (len(axes), *shape)
                axis_list = ", ".join(map(str, axes))
                text = f"mri.grad {{axes = array<i64: {axis_list}>}} : "
                grad = w.emit(text + w.linop(shape, onto)), shape, onto
                if mode == "forward":
                    return grad
                back = w.adjoint(grad)
                return back if mode == "adjoint" else w.product(back, grad)

            cases.append(Fixed(len(cases), make))
            moved = dynamic or any(shape[d] > 1 for d in axes)
            extracts.append((2 if mode == "normal" else 1) if moved else 0)

    lowered = subprocess.run(
        [OPT, "--mri-lower-to-linalg", "-"],
        input="".join(w.text for w in cases),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    functions = lowered.split("func.func @")[1:]
    for body, count in zip(functions, extracts, strict=True):
        assert "arith.subf" in body  # retain subtraction even for x - x
        assert body.count("tensor.extract ") == count
    assert not differences(cases, _levels()[-1])
