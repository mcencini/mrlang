"""The passes between a signal model's unknown maps and some images of one coil, whose
map is unknown too, as kernels of the compiler::

    images:  u[t] = S (w[t] z) + s[t] k
    gather:  z += factor sum_t conj(w[t] S) u[t],  k += factor sum_t conj(s[t]) u[t]

``z`` are the changes of the maps and ``k`` that of the coil's map, one after the
other in one array.  Forward and adjoint are ``mri.joint``; what makes it one loop over
the voxels, in which all images share what they read, is ``mri-share-places``
(compiler/lib/Dialect/MRI/SharePlaces.cpp).  runtime/series.h has the same by hand, for
any number of coils and maps.
"""

from __future__ import annotations

import contextlib
import functools
import struct

import torch

from ._call import call
from ._runtime import kernel

#: The derivative in half precision and the signals; the signals as the derivative's
#: last column times an amplitude; both complex; both made of a decay
#: (``_samples.Factors``).
KINDS = ("half", "amplitude", "complex", "decay")


@functools.cache
def between_form(kind: str, gather: bool, maps: int, linear: int = 0) -> str:
    """The MLIR function for that many ``maps``.  Of a decay the signal is linear in the
    maps from ``linear`` on."""
    pair = "complex<f32>"
    made = {"amplitude": 1, "decay": maps - linear}.get(kind, 0)
    z, u = f"<{maps + 1}x?x{pair}>", f"<1x?x?x{pair}>"
    w = f"<?x{maps}x?x{'bf16' if kind in ('half', 'amplitude') else pair}>"
    s, one, of = f"<?x?x{pair}>", f"<1x?x{pair}>", f"<{made}x?x{pair}>"
    source, target = (u, z) if gather else (z, u)
    given = {"x": source}
    if kind == "decay":
        table = f"<?x{maps}x{pair}>"
        given |= {"a": table, "b": table, "after": "<?xf32>", "rates": "<?xf32>"}
    else:
        given["w"] = w
    given |= {"s" if not made else "of": of if made else s, "S": one}
    args = [f"%{n}_m: memref{t}" for n, t in given.items()]
    args += ["%number: i64"] * gather + [f"%out_m: memref{target}"]
    lines = [
        f"%{n} = bufferization.to_tensor %{n}_m restrict : memref{t}"
        for n, t in given.items()
    ]
    if gather:  # the bits of a number of single precision
        lines += ["%bits = arith.trunci %number : i64 to i32"]
        lines += ["%factor = arith.bitcast %bits : i32 to f32"]
    if kind == "decay":
        types = [f"tensor{given[n]}" for n in ("a", "b", "after", "rates")]
        lines.append(
            f"%w = mri.decays %a, %b, %after, %rates : {', '.join(types)} -> tensor{w}"
        )
    if made:
        lines.append(f"%s = mri.series %w, %of : tensor{w}, tensor{of} -> tensor{s}")
    there = f"!mri.linop<tensor{z} -> tensor{u}>"
    lines.append(
        f"%J = mri.joint %w, %s, %S : tensor{w}, tensor{s}, tensor{one} as {there}"
    )
    out = "%y"
    if gather:
        back = f"!mri.linop<tensor{u} -> tensor{z}>"
        lines += [
            f"%JH = mri.adjoint %J : {there}",
            f"%y = mri.apply %JH, %x : {back}, tensor{u}",
            f"%before = bufferization.to_tensor %out_m restrict : memref{z}",
            f"%after_all = mri.accumulate %y, %factor, %before : tensor{z}, f32",
        ]
        out = "%after_all"
    else:
        lines.append(f"%y = mri.apply %J, %x : {there}, tensor{z}")
    lines += [
        f"bufferization.materialize_in_destination {out} in restrict writable %out_m : "
        f"(tensor{target}, memref{target}) -> ()",
        "return",
    ]
    return (
        f"func.func @mrlang_kernel({', '.join(args)}) "
        "attributes {mri.places = 1 : i64} {\n  " + "\n  ".join(lines) + "\n}\n"
    )


def catalog() -> list[tuple[str, bool]]:
    """What the card's library of models holds."""
    forms = [
        (kind, gather, maps)
        for kind in KINDS[:3]
        for maps in range(1, 7)
        for gather in (False, True)
    ]
    forms += [("decay", gather, 3, 1) for gather in (False, True)]
    return [(between_form(*f), False) for f in forms]


#: The kernels found, by the arguments of their forms and the device.
_KERNELS: dict[tuple, object] = {}


def between(
    s: torch.Tensor | None,
    w,
    t: int,
    S: torch.Tensor,
    gather: bool,
    x,
    u,
    factor: float,
) -> bool:
    """The pass between ``x``, the maps and the coil's change behind them, and the
    images ``u`` from ``t`` on.  ``w`` is the derivative of all images or `Factors`;
    ``s`` are the signals of these, or an amplitude, or None with `Factors`.  False
    where there is no such kernel, and nothing is done."""
    voxels, images, maps = S.numel(), len(u), len(x) - 1
    linear = 0
    if s is None:
        L, D, of, a, b, at, _, rates, after = w.arrays
        slots, signals, linear = w.sizes
        if L is not None or D is not None or slots != 1 or signals:
            return False
        kind = "decay"
        every = at[t : t + images, 1]
    elif s.numel() == voxels and len(s.shape) == len(S.shape) - 1:
        kind = "amplitude"
    else:
        kind = "complex" if w.is_complex() else "half"
    which = kind, gather, maps, linear
    fn = _KERNELS.get((*which, S.device.type))
    if fn is None:
        fn = kernel(between_form(*which), False, S.device.type)
        if fn is None:
            return False
        _KERNELS[(*which, S.device.type)] = fn
    if kind == "decay":
        given = [a[t : t + images], b[t : t + images], after[every.long()]]
        given += [rates.reshape(voxels), of[linear:].reshape(-1, voxels)]
    else:
        given = [w[t : t + images].flatten(2), s.reshape(-1, voxels)]
    given.append(S.reshape(1, voxels))
    x, u = x.reshape(-1, voxels), u.reshape(1, images, voxels)
    source, target = (u, x) if gather else (x, u)
    number = [int.from_bytes(struct.pack("<f", factor), "little")] * gather
    where = torch.cuda.device(S.device) if S.is_cuda else contextlib.nullcontext()
    with where:
        call(fn, source, *given, *number, target, kind=S.device.type)
    return True
