"""What the parts of a schedule cost, counted, not timed: the bytes a convolution
holds, the lengths worth zero-filling to, when it pays to turn or to scatter an
image.  The arithmetic, with what it was measured on, is the planner's:
runtime/common/cost.h.  Which schedule and which kernel run is chosen from the
seconds that ``_choices.py`` and ``_schedules.py`` predict.
"""

from __future__ import annotations

import os

import torch

from ._call import extension

COMPLEX = 8  # bytes of a complex64 value
REAL = 4


def between(spatial: tuple[int, ...], lengths: tuple[int, ...], host=False) -> int:
    """Bytes a line kernel keeps between its passes for one volume."""
    return extension().between(tuple(spatial), tuple(lengths), host)


def shared(
    spatial: tuple[int, ...],
    rank: int = 1,
    real: bool = True,
    storage: int = REAL,
    host: bool = False,
    lengths: tuple[int, ...] | None = None,
) -> int:
    """Bytes the schedule with every set at once on the zero-filled grid holds
    for one coil."""
    lengths = tuple(2 * n for n in spatial) if lengths is None else tuple(lengths)
    return extension().shared(tuple(spatial), rank, real, storage, host, lengths)


def streamed(
    spatial: tuple[int, ...],
    rank: int = 1,
    real: bool = True,
    storage: int = REAL,
    unit: int = 1,
    slots: int = 2,
) -> int:
    """Bytes bartorch's schedule holds on the device for one coil: ``slots``
    slots of ``unit`` sets of the function."""
    return extension().streamed(tuple(spatial), rank, real, storage, unit, slots)


def accepted(held: int, reference: int, budget: int) -> bool:
    """Whether a generated schedule holds no more than bartorch's schedule for
    the same problem, or no more than what is free."""
    return extension().accepted(held, reference, budget)


def turned(
    places: int, plane: tuple[int, ...], coils: int, count: int, applications: int
) -> bool:
    """Whether a solve gains from having ``places`` flat problems in front of a
    volume (``_layout.py``)."""
    threads = torch.get_num_threads()
    return extension().turned(places, tuple(plane), coils, count, applications, threads)


def shortened(device, together: bool = True, one_pass: bool = False) -> bool:
    """Whether a regular pattern takes short transforms (``_lattice.py``);
    ``together``: both axes fold at once; ``one_pass``: the card has the kernel
    that does all of it in one pass (runtime/cuda/lines/fold.cuh).

    Measured with 12 coils, normal operator, whole transforms to short ones.  4
    cores, ms and MiB added: 32 x 432 x 496 with every 8th line 595 and 314 to 129
    and 104, 40 x 270 x 310 with every 6th 387 and 127 to 59 and 0, 90 x 128 x 128
    with every 6th 69 and 56 to 46 and 63.  A40, ms and MiB on the card: 29.1 and
    1196 to 12.2 and 1170, 15.3 and 1112 to 6.8 and 750; but where the axes fold
    one after the other 4.3 to 10.1 (90 x 128 x 128) and 0.40 to 0.47 (5 x 136 x
    156): more passes over the coils than the line kernels of the whole transforms
    make.  Those timings are of the plain kernels; the one pass reads the image
    and every map once.  ``MRLANG_SHORT`` = 0 or 1 decides for all.
    """
    asked = os.environ.get("MRLANG_SHORT")
    if asked in ("0", "1"):
        return asked == "1"
    return device.type == "cpu" or together or one_pass


def scattered(count: int, copy: int, budget: int, inside: bool) -> bool:
    """Whether coil maps that such a solve wants in another order are gathered
    a few places at a time from where they lie, and not copied."""
    return extension().scattered(count, copy, budget, inside)


def line(n: int, library: str = "torch") -> float:
    """What a point of a transform of length ``n`` costs on the CPU, in ns."""
    return extension().line(n, library)


def zero_filled(n: int, library: str = "torch") -> int:
    """The length an axis of ``n`` is zero-filled to on the CPU for a convolution."""
    return extension().zero_filled(n, library)


def convolved(
    spatial: tuple[int, ...],
    whole: tuple[bool, ...],
    library: str = "torch",
    lengths: tuple[int, ...] | None = None,
) -> float:
    """Nanoseconds of one core for a convolution of one image of one coil:
    with ``lengths``, the zero-filled passes, each shared by all frequencies;
    without, a frequency set after the other at the image's own size."""
    if lengths is None:
        return extension().by_sets(tuple(spatial), tuple(whole), library)
    return extension().by_lines(tuple(spatial), tuple(lengths), library)
