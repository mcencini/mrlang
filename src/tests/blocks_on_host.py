"""What a compiled kernel launches on a card, worked out by NumPy: for a check of the
kernels that the compiler writes as blocks of threads (LowerEchoes.cpp) where there is
no card.

The program is read as MLIR prints it (``--mlir-print-op-generic``) after the pass that
writes the launches.  All threads of a launch take every step together, so a barrier is
nothing, and one that is missing is not found.  What is found: wrong sums, a read or a
write outside an array, and a block that asks for more shared memory than a card has.
"""

import operator
import re

import numpy as np

#: Bytes of shared memory that a block may have on any card.
SHARED = 48 << 10

_OP = re.compile(r'(?:(%\w+)(?::(\d+))? = )?"([\w.]+)"\(([^)]*)\)(.*)$')
_KIND = {"index": np.int64, "i64": np.int64, "i32": np.int32, "f32": np.float32}
_BINARY = {
    "arith.addi": operator.add,
    "arith.subi": operator.sub,
    "arith.muli": operator.mul,
    "arith.divui": operator.floordiv,
    "arith.remui": operator.mod,
    "arith.minui": np.minimum,
    "arith.maxui": np.maximum,
    "arith.andi": operator.and_,
    "arith.addf": operator.add,
    "arith.subf": operator.sub,
    "arith.mulf": operator.mul,
    "arith.divf": operator.truediv,
}
_COMPARE = {0: "eq", 1: "ne", 2: "lt", 3: "le", 4: "gt", 5: "ge"}
_COMPARE |= {6: "lt", 7: "le", 8: "gt", 9: "ge"}  # of numbers that are not negative
_ORDERED = {1: "eq", 2: "gt", 3: "ge", 4: "lt", 5: "le", 6: "ne"}


class Shared:
    """Shared memory of every block, ``(blocks, bytes / 4)`` reals, from a byte on."""

    def __init__(self, reals, first=0, pairs=False, count=None):
        self.reals, self.first, self.pairs, self.count = reals, first, pairs, count


class Program:
    """``Program(text)(*arrays and numbers)`` runs the one function of ``text``."""

    def __init__(self, text: str) -> None:
        lines = [s.strip() for s in text.splitlines()]
        self.launches: list[dict] = []
        self.dry = False  # only what is launched, without running it
        at = next(i for i, s in enumerate(lines) if s.startswith('"func.func"'))
        self.names, self.body, _ = self._block(lines, at + 1)

    def _block(self, lines, at):
        """``(names of the arguments, operations, the line behind them)``."""
        names, ops = [], []
        if lines[at].startswith("^bb"):
            names = re.findall(r"(%\w+):", lines[at])
            at += 1
        while not lines[at].startswith("}"):
            found = _OP.match(lines[at])
            assert found, lines[at]
            result, _, name, given, rest = found.groups()
            blocks = []
            if rest.endswith("({"):
                while True:
                    *block, at = self._block(lines, at + 1)
                    blocks.append(block)
                    rest += lines[at]
                    if not lines[at].endswith("{"):
                        break
            ops.append((result, name, given.split(", ") if given else [], rest, blocks))
            at += 1
        return names, ops, at

    def __call__(self, *given) -> None:
        known = dict(zip(self.names, given, strict=True))
        self.blocks = None  # which one a thread is in
        with np.errstate(all="ignore"):
            self._run(self.body, known, np.bool_(True))

    def _run(self, ops, known, on):
        def value(name):
            head, _, which = name.partition("#")
            found = known[head]
            return found[int(which)] if which else found

        for result, name, given, rest, blocks in ops:
            args = [value(v) for v in given]
            if name in ("scf.yield", "func.return", "gpu.terminator"):
                return args
            got = self._one(name, args, rest, blocks, known, on)
            if result:
                known[result] = got
        return []

    def _one(self, name, args, rest, blocks, known, on):
        if name in _BINARY:
            return _BINARY[name](*args)
        if name == "arith.constant":
            return self._constant(rest)
        if name in ("arith.cmpi", "arith.cmpf"):
            of = _COMPARE if name == "arith.cmpi" else _ORDERED
            how = of[int(re.search(r"predicate = (\d+)", rest)[1])]
            return getattr(operator, how)(*args)
        if name == "arith.select":
            return np.where(*args)
        if name == "arith.negf":
            return -args[0]
        if name in ("arith.index_cast", "arith.sitofp", "arith.fptosi"):
            return np.asarray(args[0]).astype(_KIND[rest.split()[-1]])
        if name == "memref.cast":
            return args[0]
        if name == "memref.dim":
            return np.int64(args[0].shape[int(args[1])])
        if name == "complex.create":
            return args[0] + 1j * args[1]
        if name in ("complex.re", "complex.im"):
            return getattr(args[0], {"re": "real", "im": "imag"}[name[8:]])
        if name.startswith("vector."):
            i = int(re.search(r"static_position = array<i64: (\d)>", rest)[1])
            if name == "vector.extract":
                return args[0][..., i]
            v = np.array(np.broadcast_to(args[1], (*np.shape(args[0]), 2)))
            v[..., i] = args[0]
            return v
        if name == "memref.view":
            space, start, *count = args
            pairs = "vector<2xf32>" in rest.split("->")[-1]
            return Shared(space.reals, int(start), pairs, int(count[0]))
        if name == "memref.load":
            return self._reach(args[0], args[1:], on)
        if name == "memref.store":
            return self._reach(args[1], args[2:], on, args[0])
        if name == "gpu.dynamic_shared_memory":
            return self.shared
        if name == "gpu.barrier":
            return None
        if name == "gpu.launch":
            return self._launch(args, blocks, known)
        if name == "scf.if":
            here = on & args[0]
            assert not blocks[1][1:] or not blocks[1][1]
            return self._run(blocks[0][1], known, here)
        assert name == "scf.for", name
        return self._loop(args, blocks[0], known, on)

    @staticmethod
    def _constant(rest):
        number, kind = re.search(r"value = (.*?)(?: : ([^}]*))?}>", rest).groups()
        if number in ("true", "false"):
            return np.bool_(number == "true")
        if kind.startswith("vector"):
            return np.zeros(2, np.float32)
        return _KIND[kind](float(number) if kind == "f32" else int(number))

    def _loop(self, args, block, known, on):
        first, end, step, *carried = args
        (i, *names), body = block
        carried, at = list(carried), first
        while np.any(here := on & (at < end)):
            known[i] = at
            known.update(zip(names, carried, strict=True))
            new = self._run(body, known, here)
            carried = [np.where(here, a, b) for a, b in zip(new, carried, strict=True)]
            at = at + step
        return carried

    def _reach(self, a, at, on, v=None):
        """Reads ``a[at]``, or writes ``v`` there, for the threads that are ``on``."""
        if isinstance(a, Shared):
            inside = (at[0] >= 0) & (at[0] < a.count)
            size = 2 if a.pairs else 1
            i = a.first // 4 + np.where(on, at[0], 0) * size
            assert np.all(inside | ~on), "outside of shared memory"
            assert np.max(i) + size <= a.reals.shape[1], "more than was asked for"
            i = i[..., None] + np.arange(2) if a.pairs else i
            block = self.blocks[:, None] if a.pairs else self.blocks
            if v is None:
                return a.reals[block, i]
            v = np.broadcast_to(v, i.shape)
            a.reals[np.broadcast_to(block, i.shape)[on], i[on]] = v[on]
            return None
        inside = np.bool_(True)
        for i, n in zip(at, a.shape, strict=True):
            inside = inside & (i >= 0) & (i < n)
        assert np.all(inside | ~on), "outside of an array"
        at = [np.where(on, i, 0) for i in at]
        if v is None:
            return a[tuple(at)]
        at = [np.broadcast_to(i, on.shape)[on] for i in at]
        a[tuple(at)] = np.broadcast_to(v, on.shape)[on]
        return None

    def _launch(self, args, blocks, known):
        *sizes, room = (int(v) for v in args)
        self.launches.append({"blocks": sizes[:3], "threads": sizes[3:], "bytes": room})
        assert room <= SHARED, f"{room} bytes of shared memory for a block"
        if self.dry:
            return
        many = int(np.prod(sizes[:3]))
        self.shared = Shared(np.full((many, room // 4), np.nan, np.float32))
        # The last index of blocks and of threads goes round slowest.
        ids = np.indices((*sizes[2::-1], *sizes[:2:-1])).reshape(6, -1)
        where = [ids[2], ids[1], ids[0], ids[5], ids[4], ids[3]]
        self.blocks = where[0] + sizes[0] * (where[1] + sizes[1] * where[2])
        names, body = blocks[0]
        known.update(zip(names, [*where, *map(np.int64, sizes)], strict=False))
        self._run(body, known, np.ones(len(ids[0]), np.bool_))
        self.blocks = None


def program(op, before=()) -> Program:
    """The kernel of an operator, compiled as far as its launches are blocks of threads.
    ``before``: options of the pass that writes them."""
    import pathlib
    import subprocess
    import tempfile

    import torch
    from mrlang import _compile
    from mrlang._linop import form

    text, given = form(op, device="cuda")
    first = _compile._CUDA[0]
    first = first[: first.index("--mri-lower-echoes")]
    last = "--mri-lower-echoes" + ("=" + " ".join(before) if before else "")
    passes = ["--canonicalize", "--mri-lower-to-linalg", "--mri-share-places"]
    passes += [*_compile._FRONT, *first, last, "--mlir-print-op-generic"]
    tool = str(_compile._ROOT / "build" / "compiler" / "mrlang-opt")
    with tempfile.TemporaryDirectory() as work:
        source = pathlib.Path(work) / "kernel.mlir"
        source.write_text(text)
        command = [_compile.tool("MRLANG_OPT", tool, "mrlang-opt"), str(source)]
        made = subprocess.run(
            [*command, *passes], capture_output=True, text=True, check=True
        )
    made = Program(made.stdout)
    made.given = [v.numpy() if torch.is_tensor(v) else np.int64(v) for v in given]
    return made


def applied(made: Program, x, shape):
    """What the kernel gives for ``x``."""
    import torch

    out = np.full(shape, np.nan, np.complex64)
    made(x.numpy(), *made.given, out)
    return torch.from_numpy(out)
