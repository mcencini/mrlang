"""The passes between a signal model's unknown maps and some images of some coils,
whose maps are unknown too, and what the images say of a voxel's maps together, as
kernels of the compiler::

    images:  u[c, t] = S[c] (w[t] z) + s[t] k[c]
    gather:  z += factor sum_ct conj(w[t] S[c]) u[c, t]
             k[c] += factor sum_t conj(s[t]) u[c, t]

    coupled: B[i, j] = sum_t density[t] Re conj(w[t, i]) w[t, j]

``z`` are the changes of the maps and ``k`` those of the coils' maps, one after the
other in one array.  Forward and adjoint are ``mri.joint``; what makes it one loop over
the voxels, in which all images share what they read, is ``mri-share-places``
(compiler/lib/Dialect/MRI/SharePlaces.cpp).  A kernel takes up to four or eight coils,
whose sums it keeps in registers.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import struct
from collections.abc import Sequence

import torch

from ._call import call, memref
from ._runtime import kernel, spokes

#: The derivative in half precision and the signals; the signals as the derivative's
#: last column times an amplitude; both complex; both made of a decay; and of echoes
#: that decay in time (``_samples.Factors``).
KINDS = ("half", "amplitude", "complex", "decay", "echoes")

#: Coils that a kernel takes, the most first.  Eight at once take up to 128 registers
#: of a card's thread, four 64 at most.
COILS = {"cpu": (8, 4, 2, 1), "cuda": (4, 2, 1)}


def _given(kind: str, maps: int, linear: int, signals: int, slot) -> dict[str, str]:
    """The arrays that the derivative and the signals are, or are made of: their types
    without the word ``tensor`` or ``memref``."""
    pair = "complex<f32>"
    if kind not in ("decay", "echoes"):
        real = "bf16" if kind in ("half", "amplitude") else pair
        given = {"w": f"<?x{maps}x?x{real}>"}
        made = 1
    else:
        table, tissues = f"<?x{maps}x{pair}>", max(slot, default=0) + 1
        given = {"a": table, "b": table, "after": "<?xf32>"}
        given["rates"] = "<?xf32>" if kind == "decay" else f"<{tissues}x?xf32>"
        if kind == "echoes":
            given |= {"late": "<?xf32>", "echo": f"<?x{pair}>"}
        made = maps - linear
    if kind in ("half", "complex"):
        return given | {"s": f"<?x?x{pair}>"}
    return given | {"of": f"<{made}x?x{pair}>"}


def _made(kind: str, maps: int, signals: int, slot, given: dict[str, str]) -> list[str]:
    """The derivative ``%w`` and the signals ``%s`` where formulas make them.  ``%v`` is
    the number of voxels."""
    pair = "complex<f32>"
    s, w = f"<?x?x{pair}>", given.get("w", f"<?x{maps}x?x{pair}>")
    if "of" not in given:
        return []
    series = f"%s = mri.series %w, %of : tensor{w}, tensor{given['of']} -> tensor{s}"
    if kind == "amplitude":
        return [series]
    if kind == "decay":
        types = [f"tensor{given[n]}" for n in ("a", "b", "after", "rates")]
        how = f"{', '.join(types)} -> tensor{w}"
        return [f"%w = mri.decays %a, %b, %after, %rates : {how}", series]
    rest, few = maps - signals, f"tensor<?x{maps - signals}x{pair}>"
    head = f"tensor<?x{signals}x{pair}>"
    lines = [
        "%zero = arith.constant 0 : index",
        f"%n = memref.dim %a_m, %zero : memref{given['a']}",
    ]
    for n, at, count, t in (
        *(("a0", 0, signals, head), ("a1", signals, rest, few)),
        ("b1", signals, rest, few),
    ):
        lines.append(
            f"%{n} = tensor.extract_slice %{n[0]}[0, {at}] [%n, {count}] [1, 1] : "
            f"tensor{given['a']} to {t}"
        )
    part, first = (f"<?x{n}x?x{pair}>" for n in (rest, signals))
    slots = ", ".join(map(str, slot[signals:]))
    lines += [
        f"%decays = mri.decays %a1, %b1, %after, %rates "
        f"{{slots = array<i64: {slots}>}} : {few}, {few}, tensor<?xf32>, "
        f"tensor{given['rates']} -> tensor{part}",
        f"%left = mri.echo_signals %late, %echo : tensor<?xf32>, tensor<?x{pair}> "
        f"-> tensor{s}",
        f"%w1 = mri.weigh %decays, %left : tensor{part}, tensor{s} -> tensor{part}",
        f"%s = mri.series %w1, %of : tensor{part}, tensor{given['of']} -> tensor{s}",
        f"%w0 = mri.weigh %a0, %s : {head}, tensor{s} -> tensor{first}",
        f"%w2 = tensor.empty(%n, %v) : tensor{w}",
        f"%w3 = tensor.insert_slice %w0 into %w2[0, 0, 0] [%n, {signals}, %v] "
        f"[1, 1, 1] : tensor{first} into tensor{w}",
        f"%w = tensor.insert_slice %w1 into %w3[0, {signals}, 0] [%n, {rest}, %v] "
        f"[1, 1, 1] : tensor{part} into tensor{w}",
    ]
    return lines


@functools.cache
def between_form(
    kind: str,
    gather: bool,
    maps: int,
    coils: int = 1,
    linear: int = 0,
    signals: int = 0,
    slot: tuple[int, ...] = (),
) -> str:
    """The MLIR function for that many ``maps`` and ``coils``.  Of decays and echoes the
    signal is linear in the maps from ``linear`` on, and the derivatives by those below
    ``signals`` are the signal times a number; ``slot`` is the tissue of each map."""
    pair = "complex<f32>"
    z, k = f"{maps}x?x{pair}", f"{coils}x?x{pair}"
    x, u = f"{maps + coils}x?x{pair}", f"{coils}x?x?x{pair}"
    given = _given(kind, maps, linear, signals, slot)
    w, s = given.get("w", f"<?x{maps}x?x{pair}>"), f"<?x?x{pair}>"
    given["S"] = f"<{k}>"
    # The unknowns, and the images: of one coil after the other, or of one image.
    ends = [
        f"%x_m: memref<?x?x{pair}>",
        f"%u_m: memref<{u}, strided<[?, ?, 1], offset: ?>>",
    ]
    args = [ends[gather], *(f"%{n}_m: memref{t}" for n, t in given.items())]
    args += ["%first: index"] + ["%number: i64"] * gather + [ends[not gather]]
    lines = [
        f"%{n} = bufferization.to_tensor %{n}_m restrict : memref{t}"
        for n, t in given.items()
    ]
    zm, km = (f"memref<{t}, strided<[?, 1], offset: ?>>" for t in (z, k))
    lines += [
        "%one = arith.constant 1 : index",
        f"%v = memref.dim %x_m, %one : memref<?x?x{pair}>",
        f"%z_m = memref.subview %x_m[0, 0] [{maps}, %v] [1, 1] : "
        f"memref<?x?x{pair}> to {zm}",
        f"%k_m = memref.subview %x_m[%first, 0] [{coils}, %v] [1, 1] : "
        f"memref<?x?x{pair}> to {km}",
        f"%z = bufferization.to_tensor %z_m restrict : {zm}",
        f"%k = bufferization.to_tensor %k_m restrict : {km}",
    ]
    lines += _made(kind, maps, signals, slot, given)
    there = f"!mri.linop<tensor<{x}> -> tensor<{u}>>"
    lines.append(
        f"%J = mri.joint %w, %s, %S : tensor{w}, tensor{s}, tensor<{k}> as {there}"
    )
    um = f"memref<{u}, strided<[?, ?, 1], offset: ?>>"
    store = "bufferization.materialize_in_destination"
    into = "in restrict writable"
    if gather:
        lines += [  # the bits of a number of single precision
            "%bits = arith.trunci %number : i64 to i32",
            "%factor = arith.bitcast %bits : i32 to f32",
            f"%u = bufferization.to_tensor %u_m restrict : {um}",
            f"%JH = mri.adjoint %J : {there}",
            f"%y = mri.apply %JH, %u : "
            f"!mri.linop<tensor<{u}> -> tensor<{x}>>, tensor<{u}>",
        ]
        for n, at, count, t, m in (("z", 0, maps, z, zm), ("k", maps, coils, k, km)):
            lines += [
                f"%{n}1 = tensor.extract_slice %y[{at}, 0] [{count}, %v] [1, 1] : "
                f"tensor<{x}> to tensor<{t}>",
                f"%{n}2 = mri.accumulate %{n}1, %factor, %{n} : tensor<{t}>, f32",
                f"{store} %{n}2 {into} %{n}_m : (tensor<{t}>, {m}) -> ()",
            ]
    else:
        lines += [
            f"%x0 = tensor.empty(%v) : tensor<{x}>",
            f"%x1 = tensor.insert_slice %z into %x0[0, 0] [{maps}, %v] [1, 1] : "
            f"tensor<{z}> into tensor<{x}>",
            f"%x = tensor.insert_slice %k into %x1[{maps}, 0] [{coils}, %v] [1, 1] : "
            f"tensor<{k}> into tensor<{x}>",
            f"%y = mri.apply %J, %x : {there}, tensor<{x}>",
            f"{store} %y {into} %u_m : (tensor<{u}>, {um}) -> ()",
        ]
    lines.append("return")
    return (
        f"func.func @mrlang_kernel({', '.join(args)}) "
        "attributes {mri.places = 1 : i64} {\n  " + "\n  ".join(lines) + "\n}\n"
    )


@functools.cache
def spoke_form(
    kind: str,
    maps: int,
    linear: int = 0,
    signals: int = 0,
    slot: tuple[int, ...] = (),
) -> str:
    """The MLIR function for what stands around the encoding of images of few samples
    on a card.  Of image ``t`` and a voxel: ``seen = w[t] z``, which a coil's map is
    multiplied by; ``signal = s[t]``, which the change of that map is multiplied by;
    and ``back = conj(w[t]) u``.  The arguments with ``mri.value`` are numbers, not
    arrays: they stay in registers of the kernel around it (``mri-emit-spokes``,
    runtime/cuda/lines/spokes.cuh)."""
    pair = "complex<f32>"
    given = _given(kind, maps, linear, signals, slot)
    w, s = given.get("w", f"<?x{maps}x?x{pair}>"), f"<?x?x{pair}>"
    z, zm = f"<{maps}x?x{pair}>", f"memref<{maps}x?x{pair}, strided<[?, 1], offset: ?>>"
    back = f"<?x{maps}x?x{pair}>"
    args = [f"%x_m: memref{s}", *(f"%{n}_m: memref{t}" for n, t in given.items())]
    ends = {"u": s, "seen": s, "signal": s, "back": back}
    args += [f"%{n}_m: memref{t} {{mri.value}}" for n, t in ends.items()]
    lines = [
        f"%{n} = bufferization.to_tensor %{n}_m restrict : memref{t}"
        for n, t in (given | {"u": s}).items()
    ]
    lines += [
        "%one = arith.constant 1 : index",
        "%nil = arith.constant 0 : index",
        f"%v = memref.dim %x_m, %one : memref{s}",
        f"%images = memref.dim %u_m, %nil : memref{s}",
        f"%z_m = memref.subview %x_m[0, 0] [{maps}, %v] [1, 1] : memref{s} to {zm}",
        f"%z = bufferization.to_tensor %z_m restrict : {zm}",
    ]
    lines += _made(kind, maps, signals, slot, given)
    lines.append(f"%seen = mri.series %w, %z : tensor{w}, tensor{z} -> tensor{s}")
    real = "bf16" in w
    elem = "bf16" if real else pair
    lines += [
        f"%none = tensor.empty(%images, %v) : tensor{back}",
        "%told = linalg.generic {indexing_maps = [affine_map<(t, m, v) -> (t, m, v)>, "
        "affine_map<(t, m, v) -> (t, v)>, affine_map<(t, m, v) -> (t, m, v)>], "
        'iterator_types = ["parallel", "parallel", "parallel"]} '
        f"ins(%w, %u : tensor{w}, tensor{s}) outs(%none : tensor{back}) {{",
        f"^bb0(%p: {elem}, %q: {pair}, %r: {pair}):",
        f"%req = complex.re %q : {pair}",
        f"%imq = complex.im %q : {pair}",
    ]
    if real:
        lines += [
            "%half = arith.constant 16 : i32",
            *_widened("p"),
            "%x = arith.mulf %pf, %req : f32",
            "%y = arith.mulf %pf, %imq : f32",
        ]
    else:
        lines += [
            f"%rep = complex.re %p : {pair}",
            f"%imp = complex.im %p : {pair}",
            "%x0 = arith.mulf %rep, %req : f32",
            "%x1 = arith.mulf %imp, %imq : f32",
            "%x = arith.addf %x0, %x1 : f32",
            "%y0 = arith.mulf %rep, %imq : f32",
            "%y1 = arith.mulf %imp, %req : f32",
            "%y = arith.subf %y0, %y1 : f32",
        ]
    lines += [
        f"%xy = complex.create %x, %y : {pair}",
        f"linalg.yield %xy : {pair}",
        f"}} -> tensor{back}",
    ]
    for n, to, t in (("seen", "seen", s), ("s", "signal", s), ("told", "back", back)):
        lines.append(
            f"bufferization.materialize_in_destination %{n} in restrict writable "
            f"%{to}_m : (tensor{t}, memref{t}) -> ()"
        )
    lines.append("return")
    return (
        f"func.func @mrlang_kernel({', '.join(args)}) "
        "attributes {mri.places = 1 : i64, mri.spokes} {\n  "
        + "\n  ".join(lines)
        + "\n}\n"
    )


def _widened(c: str) -> list[str]:
    """A bfloat16 ``%c`` as ``%cf``, by its bits, as cards before sm_80 can."""
    return [
        f"%{c}16 = arith.bitcast %{c} : bf16 to i16",
        f"%{c}32 = arith.extui %{c}16 : i16 to i32",
        f"%{c}h = arith.shli %{c}32, %half : i32",
        f"%{c}f = arith.bitcast %{c}h : i32 to f32",
    ]


@functools.cache
def coupled_form(
    kind: str,
    maps: int,
    linear: int = 0,
    signals: int = 0,
    slot: tuple[int, ...] = (),
) -> str:
    """The MLIR function for ``sum_t density[t] Re conj(w[t, i]) w[t, j]`` of every
    voxel, the lower triangle row by row, and behind it that of the signal with itself.
    The arguments are those of :func:`between_form`."""
    given = _given(kind, maps, linear, signals, slot)
    w = given.get("w", f"<?x{maps}x?xcomplex<f32>>")
    s, count = "<?x?xcomplex<f32>>", maps * (maps + 1) // 2 + 1
    given["density"], out = "<?xf32>", f"<{count}x?xf32>"
    args = [f"%{n}_m: memref{t}" for n, t in given.items()] + [f"%out_m: memref{out}"]
    lines = [
        f"%{n} = bufferization.to_tensor %{n}_m restrict : memref{t}"
        for n, t in given.items()
    ]
    lines += [
        "%one = arith.constant 1 : index",
        f"%v = memref.dim %out_m, %one : memref{out}",
        "%nought = arith.constant 0.0 : f32",
        f"%all0 = tensor.empty(%v) : tensor{out}",
    ]
    lines += _made(kind, maps, signals, slot, given)
    real, at = "bf16" in w, 0
    for i in range(maps + 1):  # a row of the triangle, then the signal
        last = i == maps
        n, of, t = (1, "s", s) if last else (i + 1, "w", w)
        row, elem = f"tensor<{n}x?xf32>", (
            "bf16" if real and not last else "complex<f32>"
        )
        reads = ["(t, v)"] * 2 if last else [f"(t, {i}, v)", "(t, j, v)"]
        ways = [*reads, "(t)", "(j, v)"]
        ways = ", ".join(f"affine_map<(j, v, t) -> {m}>" for m in ways)
        kinds = '"parallel", "parallel", "reduction"'
        lines += [
            f"%e{i} = tensor.empty(%v) : {row}",
            f"%f{i} = linalg.fill ins(%nought : f32) outs(%e{i} : {row}) -> {row}",
            f"%r{i} = linalg.generic {{indexing_maps = [{ways}], "
            f"iterator_types = [{kinds}]}} ins(%{of}, %{of}, %density : tensor{t}, "
            f"tensor{t}, tensor<?xf32>) outs(%f{i} : {row}) {{",
            f"^bb0(%p: {elem}, %q: {elem}, %d: f32, %sum: f32):",
        ]
        if elem == "bf16":
            lines.append("%half = arith.constant 16 : i32")
            for c in "pq":
                lines += _widened(c)
            lines.append("%xy = arith.mulf %pf, %qf : f32")
        else:
            lines += [
                f"%{part}{c} = complex.{part} %{c} : {elem}"
                for c in "pq"
                for part in ("re", "im")
            ]
            lines += [
                "%x = arith.mulf %rep, %req : f32",
                "%y = arith.mulf %imp, %imq : f32",
                "%xy = arith.addf %x, %y : f32",
            ]
        lines += [
            "%dxy = arith.mulf %d, %xy : f32",
            "%next = arith.addf %sum, %dxy : f32",
            "linalg.yield %next : f32",
            f"}} -> {row}",
            f"%all{i + 1} = tensor.insert_slice %r{i} into %all{i}[{at}, 0] "
            f"[{n}, %v] [1, 1] : {row} into tensor{out}",
        ]
        at += n
    lines += [
        f"bufferization.materialize_in_destination %all{maps + 1} in restrict writable "
        f"%out_m : (tensor{out}, memref{out}) -> ()",
        "return",
    ]
    return (
        f"func.func @mrlang_kernel({', '.join(args)}) "
        "attributes {mri.places = 1 : i64} {\n  " + "\n  ".join(lines) + "\n}\n"
    )


def _echoes() -> list[tuple]:
    """What the forms of echoes are compiled for: maps, `linear`, `signals`, `slot`."""
    ways = []
    for signals in (1, 2):  # R2*, and the field
        for slot in ((0, 0, 0), (0, 1, 0, 0, 1, 1)):  # water, and fat
            slot = (0,) * signals + slot
            ways.append((len(slot), signals + max(slot) + 1, signals, slot))
    return ways


def catalog(device: str) -> list[tuple[str, bool]]:
    """What the library of models holds for a kind of device."""
    ways = [(gather, coils) for gather in (False, True) for coils in COILS[device]]
    forms = [
        between_form(kind, gather, maps, coils)
        for kind in KINDS[:3]
        for maps in range(1, 7)
        for gather, coils in ways
    ]
    forms += [coupled_form(kind, maps) for kind in KINDS[:3] for maps in range(1, 7)]
    forms += [between_form("decay", gather, 3, coils, 1) for gather, coils in ways]
    forms.append(coupled_form("decay", 3, 1))
    for maps, *how in _echoes():
        forms += [
            between_form("echoes", gather, maps, coils, *how) for gather, coils in ways
        ]
        if maps <= 6:  # what `mr.Voxelwise` can divide by
            forms.append(coupled_form("echoes", maps, *how))
    return [(text, False) for text in forms]


def spoke_catalog() -> list[str]:
    """The same models inside the encoding of images of few samples, on a card alone
    (tools/build_lines.py)."""
    forms = [spoke_form(kind, maps) for kind in KINDS[:3] for maps in range(1, 7)]
    forms.append(spoke_form("decay", 3, 1))
    return forms + [spoke_form("echoes", *how) for how in _echoes()]


#: What may differ between the calls of a kernel (``Told`` in runtime/series.h).
PARTS = ("first", "places", "t", "count", "u", "x", "room")

#: The kernels found, by the arguments of their forms and the device.
_KERNELS: dict[tuple, object] = {}


class Between:
    """The passes for one derivative ``w``, of all images, and the coils' maps ``S``.
    ``w`` is a tensor or `Factors`; ``s`` the signals of all images, or an amplitude,
    or None with `Factors`."""

    def __init__(self, s: torch.Tensor | None, w, S: torch.Tensor) -> None:
        self.S, self.voxels, self.linear = S.flatten(1), S[0].numel(), 0
        self.formula: tuple = ()
        # What a kernel is given: arrays, whether with a part for each image, and
        # whether for each voxel.
        if s is None:
            self.maps, self.linear = len(w.x), w.linear
            each = [(v, True, False) for v in (w.a, w.b, w.after)]
            of = (w.x[self.linear :].flatten(1), False, True)
            if w.echo is None and not w.signals and len(w.rates) == 1:
                self.kind = "decay"
                self.arrays = [*each, (w.rates.reshape(-1), False, True), of]
            elif w.echo is not None:
                self.kind, self.formula = "echoes", (w.signals, w.slot)
                self.arrays = [*each, (w.rates.flatten(1), False, True)]
                self.arrays += [(w.late, True, False)]
                self.arrays += [(w.echo.reshape(-1), False, True), of]
            else:
                self.kind = None  # no model has it
                return
        else:
            self.maps, one = w.shape[1], s.dim() == S.dim() - 1
            self.kind = "amplitude" if one else "complex" if w.is_complex() else "half"
            signals = s.reshape(1, -1) if one else s.flatten(1)
            self.arrays = [(w.flatten(2), True, True), (signals, not one, True)]
        # Cached memrefs carry addresses and strides, never dtype or device.
        if self.kind in ("decay", "echoes"):
            types = (torch.complex64, torch.complex64, torch.float32, torch.float32)
            if self.kind == "echoes":
                types += (torch.float32, torch.complex64)
            types += (torch.complex64,)
        else:
            types = (
                torch.complex64 if self.kind == "complex" else torch.bfloat16,
                torch.complex64,
            )
        self.images = min(len(v) for v, each, _ in self.arrays if each)
        for (v, _, wide), dtype in zip(self.arrays, types, strict=True):
            if (
                v.dtype != dtype
                or v.device != S.device
                or v.is_neg()
                or v.is_conj()
                or (wide and (v.size(-1) != self.voxels or v.stride(-1) != 1))
            ):
                raise ValueError(
                    "invalid signal or derivative buffer for generated kernel"
                )
        self.words = [
            (memref(v), v.stride(0) * size * each, size * wide)
            for v, each, wide in self.arrays
            for size in [v.element_size()]
        ]
        sizes, self.pieces, c = COILS[S.device.type], [], 0
        while c < len(S):  # the coils that each kernel takes: from where, how many
            self.pieces.append((c, next(n for n in sizes if n <= len(S) - c)))
            c += self.pieces[-1][1]

    def served(self) -> bool:
        """Whether there are kernels for such a derivative: for up to six maps, or by
        one of the formulas, where the models' library is installed."""
        return None not in (self.kernel(False, 1), self.kernel(True, 1))

    def kernel(self, gather: bool, coils: int):
        """The kernel for so many coils, none for :meth:`coupled`; or None."""
        if self.kind is None:
            return None
        way = (self.kind, gather, self.maps, coils) if coils else (self.kind, self.maps)
        which = *way, self.linear, *self.formula
        device = self.S.device.type
        fn = _KERNELS.get((*which, device))
        if fn is None:
            form = between_form if coils else coupled_form
            fn = kernel(form(*which), False, device)
            if fn is not None:
                _KERNELS[(*which, device)] = fn
        return fn

    def missing(self) -> RuntimeError:
        what = f"{self.maps} maps, {self.kind}"
        return RuntimeError(f"the models' library has no kernel for {what}")

    def given(self, t: int, count: int, first=0, places=None) -> list[int]:
        """What a kernel for ``count`` images from ``t`` on, and ``places`` voxels from
        ``first`` on, is told of the arrays."""
        given = []
        for (at, _, zero, size, *rest), step, wide in self.words:
            at += t * step + first * wide
            words = [at, at, zero, count if step else size, *rest]
            if wide:  # the voxels are the last axis
                words[2 + len(rest) // 2 + 1] = (
                    self.voxels if places is None else places
                )
            given += words
        return given

    def calls(
        self, t: int, count: int, gather: bool, factor, apart: bool, x=0, u=0, **part
    ) -> list[tuple]:
        """The kernels of a pass over ``count`` images from ``t`` on, each with its
        arguments and the place among them of the array it writes; ``x`` and ``u``
        are the addresses of the maps and of the images.  ``part``: only ``places``
        voxels from ``first`` on, the images being an array of ``steps``, from a coil
        to the next and from an image to the next, for them alone."""
        first, places = part.get("first", 0), part.get("places", self.voxels)
        given = self.given(t, count, first, places)
        coils, voxels, size = len(self.S), self.voxels, self.S.element_size()
        S, x = self.S.data_ptr() + first * size, x + first * size
        unknowns = [x, x, 0, self.maps + coils, places, voxels, 1]
        # From a coil to the next, and from an image to the next.
        steps = (voxels, coils * voxels) if apart else (count * voxels, voxels)
        steps = part.get("steps", steps)
        number, out = [bits(factor)] * gather, []
        for c, n in self.pieces:
            fn = self.kernel(gather, n)
            if fn is None:
                raise self.missing()
            images = [u, u, c * steps[0], n, count, places, *steps, 1]
            source, target = (images, unknowns) if gather else (unknowns, images)
            at = S + c * voxels * size
            words = [*source, *given, at, at, 0, n, places, voxels, 1]
            words += [self.maps + c, *number]
            out.append((fn, words + target, len(words)))
        return out

    def in_parts(self, gather: bool, together: int) -> list[tuple]:
        """The kernels for code that works on some voxels and images at a time
        (``Kernel`` in runtime/series.h): each with its arguments where all of ``PARTS``
        are zero, and what one more of these adds, as the place of the argument, which
        of them, and how much.  The images are an array for ``together`` of them, each
        with ``room`` for so many voxels."""

        def calls(**told: int) -> list[tuple]:
            of = dict.fromkeys(PARTS, 0) | told
            t, count, x, u, room = (of.pop(n) for n in ("t", "count", "x", "u", "room"))
            of["steps"] = together * room, room
            return self.calls(t, count, gather, 1.0, False, x, u, **of)

        kernels = [(fn, words, []) for fn, words, _ in calls()]
        for which, part in enumerate(PARTS):
            for (_, words, changes), (_, more, _) in zip(
                kernels, calls(**{part: 1}), strict=True
            ):
                pairs = enumerate(zip(words, more, strict=True))
                changes += [(i, which, b - a) for i, (a, b) in pairs if a != b]
        return kernels

    def spokes(self) -> tuple:
        """A card's encoding of images of few samples with this model inside, and what
        it is told of the arrays: the maps, whose address the call gives, and those of
        the model."""
        which = self.kind, self.maps, self.linear, *self.formula
        fn = _KERNELS.get(("spokes", *which)) or spokes(spoke_form(*which))
        if fn is None:
            raise self.missing()
        _KERNELS[("spokes", *which)] = fn
        unknowns = [0, 0, 0, self.maps + len(self.S), self.voxels, self.voxels, 1]
        return fn, unknowns + self.given(0, 0), []

    def __call__(self, t: int, gather: bool, x, u, factor=1.0, apart=False) -> None:
        """Between ``x``, the maps and the coils' changes behind them, and the images
        ``u`` from ``t`` on, ``(coils, images, *spatial)`` or, ``apart``, ``(images,
        coils, *spatial)``."""
        if any(
            v.dtype != torch.complex64
            or v.device != self.S.device
            or not v.is_contiguous()
            or v.is_neg()
            or v.is_conj()
            for v in (x, u, self.S)
        ):
            raise ValueError("expected contiguous complex64 map and image buffers")
        x, u = x.view(-1), u.view(-1)  # in one piece: they are given by address
        count, tail = divmod(len(u), len(self.S) * self.voxels)
        if (
            tail
            or t < 0
            or t + count > self.images
            or len(x) < (self.maps + len(self.S)) * self.voxels
        ):
            raise ValueError("invalid map or image extent for generated kernel")
        if x.is_cuda:
            stream = torch.cuda.current_stream(x.device)
            x.record_stream(stream)
            u.record_stream(stream)
        ends = x.data_ptr(), u.data_ptr()
        calls = self.calls(t, count, gather, factor, apart, *ends)
        self.run([(fn, words) for fn, words, _ in calls])

    def _record_stream(self, stream):
        """Keep all cached addresses live on the consuming CUDA stream."""
        self.S.record_stream(stream)
        for v, _, _ in self.arrays:
            v.record_stream(stream)

    def run(self, calls: list[tuple]) -> None:
        device = self.S.device
        here = device.type == "cpu" or torch.cuda.current_device() == device.index
        with contextlib.nullcontext() if here else torch.cuda.device(device):
            if self.S.is_cuda:
                self._record_stream(torch.cuda.current_stream(device))
            for fn, words in calls:
                call(fn, *words, kind=device.type)

    def coupled(self, density: Sequence[float]) -> torch.Tensor:
        """What all images say of a voxel's maps together, behind a coil of ones: the
        sums over the images, times ``density``, of ``Re conj(w_i) w_j``.  The volumes
        of the lower triangle, row by row, and behind them that of the signal's
        square."""
        fn = self.kernel(False, 0)
        if fn is None:
            raise self.missing()
        weights = torch.tensor(density, dtype=torch.float32, device=self.S.device)
        if weights.ndim != 1 or len(weights) > self.images:
            raise ValueError("invalid density extent for generated kernel")
        count = self.maps * (self.maps + 1) // 2 + 1
        out = weights.new_empty((count, self.voxels))
        ends = *memref(weights), *memref(out)
        self.run([(fn, [*self.given(0, len(density)), *ends])])
        return out

    def add_steps(
        self, program, x: int, u: int, t: int, count: int, gather: bool, factor, apart
    ) -> None:
        """The same as steps of a solver, between its arrays ``x`` and ``u``."""
        for fn, words, slot in self.calls(t, count, gather, factor, apart):
            fn, ends = ctypes.cast(fn, ctypes.c_void_p), (u, x) if gather else (x, u)
            program.call(fn, words, slot, *ends, keep=self, driver=True)


def bits(factor: float) -> int:
    """A number of single precision as a kernel is given it."""
    return int.from_bytes(struct.pack("<f", factor), "little")
