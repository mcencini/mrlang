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
#: last column times an amplitude; both complex; both made of a decay
#: (``_samples.Factors``).
KINDS = ("half", "amplitude", "complex", "decay")

#: Coils that a kernel takes, the most first.  Eight at once take up to 128 registers
#: of a card's thread, four 64 at most.
COILS = {"cpu": (8, 4, 2, 1), "cuda": (4, 2, 1)}


@functools.cache
def between_form(
    kind: str, gather: bool, maps: int, coils: int = 1, linear: int = 0
) -> str:
    """The MLIR function for that many ``maps`` and ``coils``.  Of a decay the signal is
    linear in the maps from ``linear`` on."""
    pair = "complex<f32>"
    made = {"amplitude": 1, "decay": maps - linear}.get(kind, 0)
    z, k = f"{maps}x?x{pair}", f"{coils}x?x{pair}"
    x, u = f"{maps + coils}x?x{pair}", f"{coils}x?x?x{pair}"
    w = f"<?x{maps}x?x{'bf16' if kind in ('half', 'amplitude') else pair}>"
    s, of = f"<?x?x{pair}>", f"<{made}x?x{pair}>"
    given = {}
    if kind == "decay":
        table = f"<?x{maps}x{pair}>"
        given |= {"a": table, "b": table, "after": "<?xf32>", "rates": "<?xf32>"}
    else:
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
    if made:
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
        self.S, self.voxels = S.flatten(1), S[0].numel()
        self.linear = 0
        if s is None:
            L, D, of, a, b, at, _, rates, after = w.arrays
            slots, signals, self.linear = w.sizes
            self.kind = "decay"
            if L is not None or D is not None or slots != 1 or signals:
                self.kind = None  # more than the formula of `mri.decays`
                return
            self.maps = len(of)
            self.of = of[self.linear :].flatten(1)
            self.each = [a, b, after[at[:, 1].long()]]
            self.same = [rates.reshape(-1)]
        else:
            self.maps, self.each, self.same = w.shape[1], [w.flatten(2)], []
            if s.dim() == S.dim() - 1:
                self.kind, self.of = "amplitude", s.reshape(1, -1)
            else:
                self.kind, self.of = "complex" if w.is_complex() else "half", None
                self.s = s.flatten(1)

    def pieces(self) -> list[tuple[int, int]]:
        """The coils that each kernel takes: from where, and how many."""
        sizes, out, c = COILS[self.S.device.type], [], 0
        while c < len(self.S):
            out.append((c, next(n for n in sizes if n <= len(self.S) - c)))
            c += out[-1][1]
        return out

    def kernel(self, gather: bool, coils: int):
        """The kernel for so many coils, or None."""
        if self.kind is None:
            return None
        which = self.kind, gather, self.maps, coils, self.linear
        device = self.S.device.type
        fn = _KERNELS.get((*which, device))
        if fn is None:
            fn = kernel(between_form(*which), False, device)
            if fn is not None:
                _KERNELS[(*which, device)] = fn
        return fn

    def given(self, t: int, count: int, c: int, coils: int) -> list:
        """What a kernel is told of ``count`` images from ``t`` on and of the coils
        from ``c`` on, between the unknowns and the images."""
        of = self.s[t : t + count] if self.of is None else self.of
        each = [v[t : t + count] for v in self.each]
        return [*each, *self.same, of, self.S[c : c + coils], self.maps + c]

    def __call__(self, t: int, gather: bool, x, u, factor=1.0, apart=False) -> bool:
        """Between ``x``, the maps and the coils' changes behind them, and the images
        ``u`` from ``t`` on, ``(coils, images, *spatial)`` or, ``apart``, ``(images,
        coils, *spatial)``.  False where there is no such kernel: nothing is done."""
        pieces = self.pieces()
        kernels = [self.kernel(gather, n) for _, n in pieces]
        if None in kernels:
            return False
        S, x = self.S, x.view(len(x), -1)
        # Views, not copies: one of them is written to.
        if apart:
            u = u.view(-1, len(S), self.voxels).transpose(0, 1)
        else:
            u = u.view(len(S), -1, self.voxels)
        number = [bits(factor)] * gather
        with torch.cuda.device(S.device) if S.is_cuda else contextlib.nullcontext():
            for fn, (c, n) in zip(kernels, pieces, strict=True):
                images = u[c : c + n]
                source, target = (images, x) if gather else (x, images)
                given = self.given(t, u.shape[1], c, n)
                call(fn, source, *given, *number, target, kind=S.device.type)
        return True

    def add_steps(
        self, program, x: int, u: int, t: int, count: int, gather: bool, factor, apart
    ) -> bool:
        """The same as steps of a solver, between its arrays ``x`` and ``u``."""
        pieces = self.pieces()
        kernels = [self.kernel(gather, n) for _, n in pieces]
        if None in kernels:
            return False
        coils, voxels = len(self.S), self.voxels
        unknowns = blank((self.maps + coils, voxels))
        # From a coil to the next, and from an image to the next.
        steps = (voxels, coils * voxels) if apart else (count * voxels, voxels)
        number = [bits(factor)] * gather
        for fn, (c, n) in zip(kernels, pieces, strict=True):
            images = [0, 0, c * steps[0], n, count, voxels, *steps, 1]
            source, target = (images, unknowns) if gather else (unknowns, images)
            given = self.given(t, count, c, n)
            words = [*source]
            for g in given:
                words += memref(g) if isinstance(g, torch.Tensor) else [g]
            words += number
            ends = (u, x) if gather else (x, u)
            at = ctypes.cast(fn, ctypes.c_void_p)
            program.call(at, [*words, *target], len(words), *ends, keep=given)
        return True


def bits(factor: float) -> int:
    """A number of single precision as a kernel is given it."""
    return int.from_bytes(struct.pack("<f", factor), "little")
