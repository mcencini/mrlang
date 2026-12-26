"""What the parts of a schedule cost, counted, not timed: the bytes a convolution
holds, the lengths worth zero-filling to, when it pays to turn or to scatter an
image.  The arithmetic, with what it was measured on, is the planner's:
runtime/common/cost.h.  Which schedule and which kernel run is chosen from the
seconds that ``_choices.py`` and ``_schedules.py`` predict.
"""

from __future__ import annotations

import math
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


def shortened(device, together: bool = True, normal: bool = True) -> bool | None:
    """Whether a regular pattern takes short transforms (``_lattice.py``);
    ``together``: both axes fold at once; ``normal``: transforms there and back, not one
    way.  None where the cost formula has to
    say (``_lattice._quicker``).

    Measured with 12 coils, normal operator, whole transforms to short ones.  4
    cores, ms and MiB added: 32 x 432 x 496 with every 8th line 595 and 314 to 129
    and 104, 40 x 270 x 310 with every 6th 387 and 127 to 59 and 0, 90 x 128 x 128
    with every 6th 69 and 56 to 46 and 63.  A40, ms and MiB on the card: 26.6 and
    1144 to 4.3 and 1102, 18.2 and 726 to 2.7 and 712; 4 x 240 x 240 with every 3rd
    line 0.75 to 0.22.  Where the axes fold one
    after the other a card gains with a kernel of its own and an image that fills
    it: 4.3 and 506 to 0.74 and 486 at 90 x 128 x 128, 0.40 and 358 to 0.81 and 338
    at 5 x 136 x 156; the plain kernels take 10.2 and 0.48.  One way alone short ones
    are faster at every size, ms and MiB on the card, samples to image: 2.45 and 634 to
    1.09 and 720, 0.23 and 356 to 0.09 and 352 at the last two sizes.
    ``MRLANG_SHORT`` = 0 or 1 decides for all.
    """
    asked = os.environ.get("MRLANG_SHORT")
    if asked in ("0", "1"):
        return asked == "1"
    return True if device.type == "cpu" or together or not normal else None


def columned(coils: int, image, card: bool = False) -> bool:
    """Whether a pattern alike along the readout goes without the transform there:
    on a processor a few places at a time through all coils, on a card a coil at a
    time in three passes for five (``_layout.columns``).

    A40, 32 x 432 x 496, random lines: 12 coils 29.1 ms and 105 MiB to 14.9 and 52, 32
    coils 78.1 and 105 to 39.7 and 52.  From 48 MiB of coil images on a card, 256 on a
    processor.
    ``MRLANG_COLUMNS`` = 0 or 1 decides for all.
    """
    asked = os.environ.get("MRLANG_COLUMNS")
    if asked in ("0", "1"):
        return asked == "1"
    return extension().columned(coils, tuple(image), card)


def columned_with_basis(coils: int, image) -> bool:
    """The same on a processor for slices whose ``image`` has the coefficients of a
    temporal basis in front.  4 cores, 4 coefficients, 8 coils, ms: 8 x 256^2 250 to 28,
    2 x 256^2 with maps for each 17 to 5, one 384^2 9.4 to 7.1, one 256^2 the same."""
    asked = os.environ.get("MRLANG_COLUMNS")
    if asked in ("0", "1"):
        return asked == "1"
    return 8 * coils * math.prod(image) >= 16 << 20


def made_inside(coils: int, image) -> bool:
    """Whether a processor makes maps kept as k-space kernels inside the kernel of a
    regular pattern (``_layout.maps_inside``), and not once, in full, beside it."""
    return extension().made_inside(coils, tuple(image))


def scattered(count: int, copy: int, budget: int, inside: bool) -> bool:
    """Whether coil maps that such a solve wants in another order are gathered
    a few places at a time from where they lie, and not copied."""
    return extension().scattered(count, copy, budget, inside)


def lent_on_card(applications: int) -> bool:
    """Whether a solve on a card turns the coil maps where they lie, and back."""
    return extension().lent_on_card(applications)


def copied_on_card(applications: int, copy: int, points: int, spare: int) -> bool:
    """Whether a solve on a card copies the coil maps once, into its own order."""
    return extension().copied_on_card(applications, copy, points, spare)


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
