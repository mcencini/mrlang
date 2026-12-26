"""The passes between a signal model's unknown maps and some images of some coils,
whose maps are unknown too, as kernels of the compiler::

    images:  u[c, t] = S[c] (w[t] z) + s[t] k[c]
    gather:  z += factor sum_ct conj(w[t] S[c]) u[c, t]
             k[c] += factor sum_t conj(s[t]) u[c, t]

``z`` are the changes of the maps and ``k`` those of the coils' maps, one after the
other in one array.  Forward and adjoint are ``mri.joint``; what makes it one loop over
the voxels, in which all images share what they read, is ``mri-share-places``
(compiler/lib/Dialect/MRI/SharePlaces.cpp).  A kernel takes up to four or eight coils,
whose sums it keeps in registers.  runtime/series.h has the same by hand.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import struct

import torch

from ._call import blank, call, memref
from ._runtime import kernel

#: The derivative in half precision and the signals; the signals as the derivative's
#: last column times an amplitude; both complex; both made of a decay; and of echoes
#: that decay in time (``_samples.Factors``).
KINDS = ("half", "amplitude", "complex", "decay", "echoes")

#: Coils that a kernel takes, the most first.  Eight at once take up to 128 registers
#: of a card's thread, four 64 at most.
COILS = {"cpu": (8, 4, 2, 1), "cuda": (4, 2, 1)}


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
    formula = kind in ("decay", "echoes")
    made = 1 if kind == "amplitude" else maps - linear if formula else 0
    z, k = f"{maps}x?x{pair}", f"{coils}x?x{pair}"
    x, u = f"{maps + coils}x?x{pair}", f"{coils}x?x?x{pair}"
    w = f"<?x{maps}x?x{'bf16' if kind in ('half', 'amplitude') else pair}>"
    s, of = f"<?x?x{pair}>", f"<{made}x?x{pair}>"
    given = {}
    if formula:
        table, tissues = f"<?x{maps}x{pair}>", max(slot, default=0) + 1
        given |= {"a": table, "b": table, "after": "<?xf32>"}
        given["rates"] = "<?xf32>" if kind == "decay" else f"<{tissues}x?xf32>"
    if kind == "echoes":
        given |= {"late": "<?xf32>", "echo": f"<?x{pair}>"}
    if not formula:
        given["w"] = w
    given |= {"of" if made else "s": of if made else s, "S": f"<{k}>"}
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
    if kind == "decay":
        types = [f"tensor{given[n]}" for n in ("a", "b", "after", "rates")]
        lines.append(
            f"%w = mri.decays %a, %b, %after, %rates : {', '.join(types)} -> tensor{w}"
        )
    if kind == "echoes":
        rest, few = maps - signals, f"tensor<?x{maps - signals}x{pair}>"
        head = f"tensor<?x{signals}x{pair}>"
        lines += [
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
            f"%s = mri.series %w1, %of : tensor{part}, tensor{of} -> tensor{s}",
            f"%w0 = mri.weigh %a0, %s : {head}, tensor{s} -> tensor{first}",
            f"%w2 = tensor.empty(%n, %v) : tensor{w}",
            f"%w3 = tensor.insert_slice %w0 into %w2[0, 0, 0] [%n, {signals}, %v] "
            f"[1, 1, 1] : tensor{first} into tensor{w}",
            f"%w = tensor.insert_slice %w1 into %w3[0, {signals}, 0] [%n, {rest}, %v] "
            f"[1, 1, 1] : tensor{part} into tensor{w}",
        ]
    elif made:
        lines.append(f"%s = mri.series %w, %of : tensor{w}, tensor{of} -> tensor{s}")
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


def catalog(device: str) -> list[tuple[str, bool]]:
    """What the library of models holds for a kind of device."""
    ways = [(gather, coils) for gather in (False, True) for coils in COILS[device]]
    forms = [
        between_form(kind, gather, maps, coils)
        for kind in KINDS[:3]
        for maps in range(1, 7)
        for gather, coils in ways
    ]
    forms += [between_form("decay", gather, 3, coils, 1) for gather, coils in ways]
    for signals in (1, 2):  # R2*, and the field
        for slot in ((0, 0, 0), (0, 1, 0, 0, 1, 1)):  # water, and fat
            slot = (0,) * signals + slot
            linear = signals + max(slot) + 1
            forms += [
                between_form("echoes", gather, len(slot), coils, linear, signals, slot)
                for gather, coils in ways
            ]
    return [(text, False) for text in forms]


#: The kernels found, by the arguments of their forms and the device.
_KERNELS: dict[tuple, object] = {}


class Between:
    """The passes for one derivative ``w``, of all images, and the coils' maps ``S``.
    ``w`` is a tensor or `Factors`; ``s`` the signals of all images, or an amplitude,
    or None with `Factors`."""

    #: Whether these kernels are taken where they are installed.
    GENERATED = True

    def __init__(self, s: torch.Tensor | None, w, S: torch.Tensor) -> None:
        self.S, self.voxels, self.linear = S.flatten(1), S[0].numel(), 0
        self.formula: tuple = ()
        # What a kernel is given: arrays with a part for each image, and others.
        if s is None:
            self.maps, self.linear = len(w.x), w.linear
            each = [(v, True) for v in (w.a, w.b, w.after)]
            of = (w.x[self.linear :].flatten(1), False)
            if w.echo is None and not w.signals and len(w.rates) == 1:
                self.kind = "decay"
                self.arrays = [*each, (w.rates.reshape(-1), False), of]
            elif w.echo is not None:
                self.kind, self.formula = "echoes", (w.signals, w.slot)
                self.arrays = [*each, (w.rates.flatten(1), False), (w.late, True)]
                self.arrays += [(w.echo.reshape(-1), False), of]
            else:
                self.kind = None  # no model has it
                return
        else:
            self.maps, one = w.shape[1], s.dim() == S.dim() - 1
            self.kind = "amplitude" if one else "complex" if w.is_complex() else "half"
            signals = s.reshape(1, -1) if one else s.flatten(1)
            self.arrays = [(w.flatten(2), True), (signals, not one)]
        self.words = [
            (memref(v), v.stride(0) * v.element_size() * each)
            for v, each in self.arrays
        ]
        sizes, self.pieces, c = COILS[S.device.type], [], 0
        while c < len(S):  # the coils that each kernel takes: from where, how many
            self.pieces.append((c, next(n for n in sizes if n <= len(S) - c)))
            c += self.pieces[-1][1]

    def kernel(self, gather: bool, coils: int):
        """The kernel for so many coils, or None."""
        if self.kind is None:
            return None
        which = self.kind, gather, self.maps, coils, self.linear, *self.formula
        device = self.S.device.type
        fn = _KERNELS.get((*which, device))
        if fn is None:
            fn = kernel(between_form(*which), False, device)
            if fn is not None:
                _KERNELS[(*which, device)] = fn
        return fn

    def calls(self, t: int, count: int, gather: bool, factor, apart: bool, x=0, u=0):
        """The kernels of a pass over ``count`` images from ``t`` on, each with its
        arguments and the place among them of the array it writes; ``x`` and ``u``
        are the addresses of the maps and of the images.  None: there are none."""
        if self.kind is None:
            return None
        given = []
        for (at, _, zero, size, *rest), step in self.words:
            at += t * step
            given += [at, at, zero, count if step else size, *rest]
        coils, voxels, S = len(self.S), self.voxels, self.S.data_ptr()
        unknowns = [x, x, *blank((self.maps + coils, voxels))[2:]]
        # From a coil to the next, and from an image to the next.
        steps = (voxels, coils * voxels) if apart else (count * voxels, voxels)
        number, out = [bits(factor)] * gather, []
        for c, n in self.pieces:
            fn = self.kernel(gather, n)
            if fn is None:
                return None
            images = [u, u, c * steps[0], n, count, voxels, *steps, 1]
            source, target = (images, unknowns) if gather else (unknowns, images)
            at = S + c * voxels * self.S.element_size()
            words = [*source, *given, at, at, 0, n, voxels, voxels, 1]
            words += [self.maps + c, *number]
            out.append((fn, words + target, len(words)))
        return out

    def __call__(self, t: int, gather: bool, x, u, factor=1.0, apart=False) -> bool:
        """Between ``x``, the maps and the coils' changes behind them, and the images
        ``u`` from ``t`` on, ``(coils, images, *spatial)`` or, ``apart``, ``(images,
        coils, *spatial)``.  False where there is no such kernel: nothing is done."""
        x, u = x.view(-1), u.view(-1)  # in one piece: they are given by address
        count = len(u) // (len(self.S) * self.voxels)
        ends = x.data_ptr(), u.data_ptr()
        calls, device = (
            self.calls(t, count, gather, factor, apart, *ends),
            self.S.device,
        )
        if calls is None:
            return False
        here = device.type == "cpu" or torch.cuda.current_device() == device.index
        with contextlib.nullcontext() if here else torch.cuda.device(device):
            for fn, words, _ in calls:
                call(fn, *words, kind=device.type)
        return True

    def add_steps(
        self, program, x: int, u: int, t: int, count: int, gather: bool, factor, apart
    ) -> bool:
        """The same as steps of a solver, between its arrays ``x`` and ``u``."""
        calls = self.calls(t, count, gather, factor, apart)
        if calls is None:
            return False
        for fn, words, slot in calls:
            fn, ends = ctypes.cast(fn, ctypes.c_void_p), (u, x) if gather else (x, u)
            program.call(fn, words, slot, *ends, keep=self)
        return True


def bits(factor: float) -> int:
    """A number of single precision as a kernel is given it."""
    return int.from_bytes(struct.pack("<f", factor), "little")
