"""Ready-made encodings: the usual products, under one name.

They return ordinary products of the elementary operators, so everything that
works on those (``.H``, ``.N``, ``@``, ``plan()``) works on them.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence

import torch

from . import _coils, _line_times, _stream
from ._autograd import constant, live, recorded, remember
from ._call import extension
from ._linop import (
    FFT,
    Coils,
    Diagonal,
    LinearOperator,
    Mix,
    Pad,
    RealPart,
    Sampling,
    _Adjoint,
    _product,
    as_given,
    bare,
)
from ._nufft import NUFFT
from ._partial_fourier import RealImage
from ._sampled import Sampled
from ._shape import Permute
from ._wave import written_out


def Sense(  # noqa: N802
    maps: torch.Tensor,
    image_shape: Sequence[int] | None = None,
    *,
    mask: torch.Tensor | None = None,
    traj: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    basis: torch.Tensor | None = None,
    storage: torch.dtype | None = None,
    positions: torch.Tensor | None = None,
    places: torch.Tensor | None = None,
    sets: bool = False,
    slice_phase: torch.Tensor | None = None,
    kernels: bool | int | Sequence[int] = False,
    phase: torch.Tensor | None = None,
    toeplitz_storage: torch.dtype | None = None,
    **nufft,
) -> LinearOperator:
    """Parallel-imaging encoding: image to every coil's k-space.

    Cartesian unless ``traj`` is given:

    =====================  ===============================================
    ``mask``               ``Sampling(mask) @ FFT @ Coils(maps)``
    ``mask``, ``basis``    ``Sampling(mask) @ Mix(basis) @ FFT @ Coils(maps)``
    ``positions``          ``Sampled(positions) @ FFT @ Coils(maps)``
    ``traj``               ``NUFFT(traj) @ Coils(maps)``
    ``traj``, ``basis``    ``NUFFT(traj, basis=basis) @ Coils(maps)``
    =====================  ===============================================

    Parameters
    ----------
    maps : tensor ``(coils, [z,] y, x)``
        Coil sensitivities.
    image_shape : tuple, optional
        Defaults to the maps' ``([z,] y, x)``, or ``(coefficients, [z,] y, x)``
        with a basis.  Leading axes (echoes, frames) share the maps.
    mask : tensor broadcasting over one coil's k-space, optional
        ``([frames,] [z,] y, x)``, one where a sample was acquired.
    traj : tensor ``(*samples, ndim)``, optional
        Trajectory in grid units, as for ``NUFFT``; with a basis,
        ``(frames, *samples, ndim)``.
    positions : integer tensor ``([frames,] shots, d)``, optional
        The places of the grid that were sampled, as for ``Sampled``: whole
        readouts at phase encodes, or with one index per spatial axis single
        samples on the grid (gridded non-Cartesian data, as after iGROG).
        The normal operator is then that of a Cartesian scan on the image's
        own grid.
    places : integer tensor ``([frames,] *samples)``, optional
        ``positions`` as one number each: the index into the image's grid
        ravelled with its last axis fastest, or -1 for a sample to leave out.
        Kept as it is where it has 32 bits.
    weights : tensor broadcasting over the samples, optional
        With ``traj`` or ``positions``: applied on the forward, conjugated on
        the adjoint.
    basis : tensor ``(coefficients, frames)``, optional
        Temporal basis, laid out as in bartorch.  The unknowns are then
        coefficient images, and the normal operator never forms the frames.

        A tuple describes several extra axes (cardiac and respiratory
        phases, contrasts), one entry per axis in the order the sampling has
        them in front: a basis compresses its axis, ``None`` keeps the axis
        item by item.  ``traj`` is then ``(*axes, *samples, ndim)`` (``mask``
        and ``positions`` likewise) and the image has, per axis, the
        coefficients or the items: ``basis=(B_cardiac, None, B_contrast)``
        gives ``(K_cardiac, respiratory, K_contrast, [z,] y, x)``.  The
        normal operator holds one function per item, with an entry per pair
        of coefficients of all the bases together.
    storage : ``torch.bfloat16`` or ``torch.complex64``, optional
        Keeps the maps in half the memory; ``torch.complex64`` has every kernel
        read them as they are.  See ``Multiply``.
    sets : bool
        The maps are ``(sets, coils, [z,] y, x)``: several sets of maps
        (ESPIRiT's second map, or the slices of a simultaneous multislice
        scan).  The image is ``(sets, [z,] y, x)`` and a coil's samples are
        the sum over the sets.  With a ``basis`` the image is
        ``(sets, coefficients, [z,] y, x)``.  With a tuple of bases, of which only
        the last may be one, ``(*items, sets, [coefficients,] [z,] y, x)``.
    slice_phase : tensor ``(sets, ...)`` broadcasting over one coil's k-space, optional
        Implies ``sets``: each set's samples times its own phase before the
        sets add up (the CAIPI shifts of simultaneous multislice), as
        bartorch's phase-per-set form.  With a trajectory it is
        ``(sets, *samples)``, or over the leading sample axes alone (a
        phase per shot).
    kernels : bool, int or a size per axis
        ``True``: ``maps`` are k-space kernels ``(coils, *size)``, as NLINV
        finds them, and ``image_shape`` gives the image's size.  Full maps are
        never made: a coil's map is made on the device when its turn comes, and
        the next one takes its place.  A number, such as 24: the kernels are
        made from full ``maps``, the centre of each map's spectrum, which
        smooths the maps slightly.  A ``CoilKernels`` as ``maps`` is taken as it
        is, with its oversampling and scale.  Not with ``sets`` or ``storage``.
    phase : tensor over the image or its last axes, optional
        The image's phase, of unit magnitude, where it is known: the unknown is
        then the real image under it, for partial Fourier data.  The encoding
        followed by ``mr.RealImage(phase)``; see there.
    toeplitz_storage : ``torch.float32`` or ``torch.bfloat16``, optional
        With ``traj``: how the function of the normal operator is kept.  Large
        ones are rounded to bfloat16 unless told otherwise, which moves the
        gradient through a long solve by a few per cent; ``torch.float32`` keeps
        them exact at twice the memory.  Figures under ``storage`` of ``NUFFT``.
    **nufft
        Further options of ``NUFFT`` (``tolerance``, ``toeplitz``, ...).
        ``stack=False`` keeps a stack of stars or spirals as the 3-D
        transform it was given as.
    """
    if toeplitz_storage is not None:
        if traj is None:
            raise ValueError("toeplitz_storage: only for a trajectory")
        nufft["storage"] = toeplitz_storage
    if phase is not None:
        nufft.pop("storage", None)
        E = Sense(
            *(maps, image_shape),
            mask=mask,
            traj=traj,
            weights=weights,
            basis=basis,
            storage=storage,
            positions=positions,
            places=places,
            sets=sets,
            slice_phase=slice_phase,
            kernels=kernels,
            toeplitz_storage=toeplitz_storage,
            **nufft,
        )
        return E @ RealImage(phase, E.ishape)
    if places is not None:
        if positions is not None or traj is not None:
            raise ValueError("samples are given by one of traj, positions, places")
        if sets or slice_phase is not None or isinstance(basis, tuple | list):
            raise ValueError("places go with one set of maps and at most one basis")
        positions = torch.as_tensor(places)
    if kernels is not False or isinstance(maps, _coils.CoilKernels):
        if sets or slice_phase is not None or storage is not None:
            raise ValueError("kernels go with one set of maps and no storage")
        if image_shape is None and mask is not None and kernels is True:
            image_shape = _covered(maps.dim() - 1, mask, basis)
        maps = _coils.read_maps(maps, kernels, image_shape)
    if sets or slice_phase is not None:
        if positions is not None:
            raise ValueError("sets of maps go with a mask or a trajectory")
        if isinstance(basis, tuple | list):
            how = dict(storage=storage, slice_phase=slice_phase, sets=True, **nufft)
            return _sets_by_item(
                maps, image_shape, mask, traj, weights, tuple(basis), how
            )
        if basis is not None and slice_phase is not None:
            raise ValueError("a phase per set goes without a basis")
        return _with_sets(
            maps, image_shape, mask, traj, weights, storage, slice_phase, nufft, basis
        )
    if maps.dim() not in (3, 4):
        raise ValueError(
            f"maps are (coils, y, x) or (coils, z, y, x), not {tuple(maps.shape)}"
        )
    if isinstance(basis, tuple | list):
        return _over_axes(
            maps,
            image_shape,
            mask,
            traj,
            weights,
            tuple(basis),
            storage,
            positions,
            nufft,  # noqa: E501
        )
    coils, spatial = maps.shape[0], tuple(maps.shape[1:])
    if basis is not None and (basis.dim() < 2 or (basis.dim() > 2 and traj is None)):
        raise ValueError(f"a basis is (coefficients, frames), not {tuple(basis.shape)}")
    if image_shape is None:
        image_shape = spatial if basis is None else (basis.shape[0], *spatial)
    image_shape = tuple(image_shape)
    if image_shape[-len(spatial) :] != spatial:
        raise ValueError(f"maps over {spatial} do not cover an image of {image_shape}")
    # With a mask, axes between the coefficients and the grid are items
    # (see ``_over_axes``): the basis acts along the first axis.
    between = (
        basis is not None and mask is not None and image_shape[:1] == (basis.shape[0],)
    )
    if basis is not None and image_shape != (basis.shape[0], *spatial) and not between:
        raise ValueError(
            f"with {basis.shape[0]} coefficients the image is {(basis.shape[0], *spatial)}, "  # noqa: E501
            f"not {image_shape}"
        )
    several = len(image_shape) > len(spatial) + 1 and basis is None
    if several and traj is None and positions is None and weights is None and not nufft:
        return _flattened(maps, image_shape, mask, storage)
    C = _coils.coils_of(maps, image_shape, storage)
    if traj is not None:
        if mask is not None:
            raise ValueError("a trajectory takes weights, not a mask")
        if traj.shape[-1] != len(spatial):
            raise ValueError(
                f"a trajectory with {traj.shape[-1]} coordinates does not sample maps over {spatial}"  # noqa: E501
            )
        stack = None if basis is not None else _stack(traj, weights, spatial)
        if stack is not None and nufft.get("stack", True):
            # kz on the grid, the same spokes at every kz: a 2-D transform of
            # every slice and an FFT along z are the same operator, and in
            # the normal the FFT cancels (bartorch plan.cartesian).  The
            # samples go through the 3-D transform as given (on an RTX 4060
            # it is the faster of the two forwards); the normal is the 2-D
            # function of the plane, applied to every slice.
            nufft.pop("stack", None)
            plane, w = stack
            T = NUFFT(traj, C.oshape, weights=weights, **nufft)
            T._stack_plane = NUFFT(plane, C.oshape, weights=w, **nufft)
            T._stack_plane._stack_why = (
                f"a stack: {spatial[0]} positions along z with the same "
                "in-plane samples, so one 2-D function shared by the slices "
                "and 2-D transforms"
            )
            return T @ C
        kept = nufft.pop("stack", True)
        E = NUFFT(traj, C.oshape, weights=weights, basis=basis, **nufft) @ C
        if kept and basis is not None:
            E._make_normal = _stacked(traj, weights, basis, C, nufft)
        return E
    if positions is not None:
        if mask is not None or nufft:
            raise ValueError("positions take weights, not a mask or NUFFT options")
        rank = len(C.oshape)
        F = FFT(C.oshape, axes=range(rank - len(spatial), rank))
        S = Sampled(
            torch.as_tensor(positions).to(maps.device),
            C.oshape,
            ndim=len(spatial),
            weights=weights,
            basis=basis,
            flat=places is not None,
        )
        return S @ F @ C
    if weights is not None or nufft:
        extra = ["weights"] * (weights is not None) + sorted(nufft)
        raise ValueError(f"{', '.join(extra)}: only for a trajectory or positions")
    rank = len(C.oshape)
    A = FFT(C.oshape, axes=range(rank - len(spatial), rank)) @ C
    if basis is not None:
        A = Mix(basis.T, (coils, *image_shape), axis=1) @ A
    return A if mask is None else Sampling(mask, A.oshape) @ A


def _flattened(maps, image_shape, mask, storage) -> LinearOperator:
    """``Sense`` on images with several axes in front that share maps (frames of
    echoes), as one axis: there are kernels for one.  The images are not moved."""
    from ._shape import Reshape

    ndim = maps.dim() - 1
    lead, spatial = image_shape[:-ndim], image_shape[-ndim:]
    together = (math.prod(lead), *spatial)
    if mask is not None and mask.dim() > ndim:
        own = tuple(mask.shape[-ndim:])  # sizes of one stay
        mask = mask.expand(*lead, *own).reshape(-1, *own)
    inner = Sense(maps, together, mask=mask, storage=storage)
    lay = Reshape(together, image_shape)
    E = Reshape((maps.shape[0], *image_shape), inner.oshape) @ inner @ lay
    E._make_normal = lambda: lay.H @ inner.N @ lay
    return E


def _covered(ndim: int, mask: torch.Tensor, basis) -> tuple[int, ...]:
    """The image under a mask that has all of its sizes."""
    spatial = tuple(mask.shape[-ndim:])
    if isinstance(basis, tuple | list):
        return (
            *(
                n if B is None else B.shape[0]
                for n, B in zip(mask.shape, basis, strict=False)
            ),
            *spatial,
        )
    return spatial if basis is None else (basis.shape[0], *spatial)


def DynamicNUFFT(  # noqa: N802
    traj: torch.Tensor,
    image_shape: Sequence[int],
    weights: torch.Tensor | None = None,
    slice_phase: torch.Tensor | None = None,
    **nufft,
) -> LinearOperator:
    """A non-Cartesian transform per frame: image ``t`` along
    ``traj[t]``, with every frame an unknown of its own.

    From ``(*batch, frames, [z,] y, x)``, such as the images of
    ``JointCoils`` around a model without a basis, to ``(*batch, frames,
    *samples)`` for a trajectory ``(frames, *samples, ndim)``.  What BART's
    ``moba`` and ``nlinv`` encode with.  ``NUFFT(basis=...)`` is the transform
    for a series that the user chose to describe by few images instead.

    ``slice_phase``, ``(frames, slices, ...)`` or for every frame ``(slices,
    ...)``: the images are of slices excited together, ``(*batch, frames, slices,
    y, x)``, and what is measured is their sum, each times its own phase over the
    leading axes of the samples (one a spoke: ``exp(-2j pi p s / slices)`` for
    slice ``s`` under the phases of partition ``p``).  BART's ``moba -M`` and
    ``nlinv --sms``, whose k-space has the partitions on an axis of their own.

    ``weights`` broadcast over ``(frames, *samples)``; ``nufft`` are further
    options of ``NUFFT``.
    """
    from ._algebra import _Block
    from ._nufft import share_the_card

    frames, ndim = traj.shape[0], traj.shape[-1]
    image_shape = tuple(image_shape)
    own, phases = ndim, None  # the axes of an image
    if slice_phase is not None:
        phases = torch.as_tensor(slice_phase).to(traj.device, torch.complex64)
        leading = traj.shape[1:-1]

        def fits(p: torch.Tensor) -> bool:
            along = tuple(p.shape[2:])
            return (
                p.dim() > 2
                and p.shape[0] == frames
                and along == tuple(leading[: len(along)])
                and image_shape[-own:-ndim] == (p.shape[1],)
            )

        own = ndim + 1
        if not fits(phases):  # of one frame, for all of them
            phases = phases.expand(frames, *phases.shape)
        if not fits(phases):
            raise ValueError(
                f"a phase per slice is ([{frames}, ]slices, *leading axes of "
                f"{tuple(leading)}) for images (.., {frames}, slices, *spatial), "
                f"not {tuple(slice_phase.shape)} for {image_shape}"
            )
    batch, spatial = image_shape[: -own - 1], image_shape[-own:]
    if len(image_shape) <= own or image_shape[-own - 1] != frames:
        raise ValueError(
            f"{frames} frames take an image (.., {frames}, *spatial), not {image_shape}"
        )
    if weights is not None:
        weights = weights.expand(traj.shape[:-1])
    # A lone batch axis as well: the frames are laid on the axis after it.
    transforms = [
        NUFFT(
            traj[t],
            (*batch, *spatial),
            weights=None if weights is None else weights[t],
            basis=None if phases is None else phases[t].contiguous(),
            **nufft,
        )
        for t in range(frames)
    ]
    if phases is not None and len(batch) == 1:
        for t, A in enumerate(transforms):
            _give_partitions(A, None if weights is None else weights[t], nufft)
    axis = len(batch)
    E = _Block([(1.0, A) for A in transforms], axis, axis, True, True)
    E._why = share_the_card(transforms, traj.device)
    return E


def _give_partitions(A: NUFFT, weights, nufft: dict) -> None:
    """Where the spokes of slices excited together have no more kinds of phases
    than there are slices: a transform for the samples of each kind.

    ``A^H A`` is then ``P^H (N_1 + .. ) P``, side by side, with the few phases ``P``
    in front of the transforms and one real function a partition.  BART keeps as
    many (``psf`` of ``moba -M``); a function for every pair of slices is complex,
    ``slices + 1`` times as many numbers."""
    rows = A.basis.mT.reshape(-1, A.basis.shape[0])  # (phases, slices)
    # What is meant to be the same phase is so up to rounding.
    kinds, of = torch.unique(
        torch.view_as_real(rows * 2.0**16).round().flatten(1),
        dim=0,
        return_inverse=True,
    )
    if len(kinds) > rows.shape[1] or live(A) or A.toeplitz is not True:
        return
    of = of.reshape(A.basis.shape[1:])
    chosen = [of == p for p in range(len(kinds))]
    P = torch.stack([A.basis[:, one][:, 0] for one in chosen])
    A._partitions = (
        P,
        [
            NUFFT(
                A.traj[one].contiguous(),
                (A.batch[0], *A.spatial),
                weights=None if weights is None else weights[one].contiguous(),
                **nufft,
            )
            for one in chosen
        ],
    )


def partitions_normal(P: torch.Tensor, transforms, coils: int) -> LinearOperator:
    """See ``_give_partitions``; of the images ``(coils, slices, *spatial)``."""
    from ._algebra import _Block

    spatial = transforms[0].spatial
    normals = [A._slab(coils, None).N for A in transforms]
    N = items_normal(normals, coils, spatial)
    if N is None:
        N = _Block([(1.0, one) for one in normals], 1, 1, True, True)
    M = Mix(P, (coils, P.shape[1], *spatial), axis=1)
    return M.H @ N @ M


def slices_normal(transforms, coils: int) -> LinearOperator | None:
    """The normal operator of several images of slices excited together, of
    ``(coils, images, slices, *spatial)``: all partitions of all images side by side.
    None where the images have not the same phases in partitions."""
    if not all("_partitions" in A.__dict__ for A in transforms):
        return None
    P, first = transforms[0]._partitions
    if any(not torch.equal(A._partitions[0], P) for A in transforms):
        return None
    each = [one for A in transforms for one in A._partitions[1]]
    spatial, count = first[0].spatial, len(transforms)
    N = items_normal([A._normal() for A in each], coils, spatial)
    if N is None:
        return None
    return _SlicesNormal(Mix(P, (coils, count, P.shape[1], *spatial), axis=2), N)


class _SlicesNormal(LinearOperator):
    """``M.H @ N @ M`` for :func:`slices_normal`, where ``N`` counts the partitions
    of all images along one axis: the same memory."""

    _native = True
    _label = "phases, some images at a time"

    def __init__(self, M: Mix, N: LinearOperator) -> None:
        self.M, self.middle = M, N
        self.ishape = self.oshape = M.ishape

    @property
    def H(self) -> LinearOperator:
        return self

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        u = self.M(x)
        u = self.middle(u.view(self.middle.ishape))
        return self.M.H(u.view(self.M.oshape))

    def _as_steps(self, program, x: int, y: int) -> None:
        pool = program.pool
        u, v = pool.temporary(self.M.oshape), pool.temporary(self.M.oshape)
        program._add(self.M, x, u)
        program._add(self.middle, u, v)
        program._add(self.M.H, v, y)
        pool.free += [u, v]

    def _name(self) -> str:
        return "M.H @ N @ M"


def items_normal(normals, coils, spatial, maps=None, storage=None):
    """One normal operator for all the items of a non-Cartesian scan without
    a basis, or None where their own ``normals`` are not plain frequency sets:
    of ``(items, *spatial)`` seen through ``maps``, or without them of every
    coil's images, ``(coils, items, *spatial)``.

    Each item has its function; the sets are the same for all of them, so a
    set is one kernel over (coils, items, *spatial) with the functions side
    by side, and the coils are looped once for all the items (bartorch keeps
    a kernel per item under one coil loop, ``_item_vector`` in
    src/bartorch/linop/_sense.py and ``slab_normal`` in src/csrc/ops/sense.c).
    """
    from ._algebra import total
    from ._beside import factors_beside

    count = len(normals)
    if type(normals[0]).__name__ == "_SetWalk":
        return None  # streamed from the host a set at a time: item by item
    sets = [
        N.terms if getattr(N, "_sets", False) and hasattr(N, "terms") else [(1.0, N)]
        for N in normals
    ]
    if any(len(s) != len(sets[0]) for s in sets):
        return None
    C = None
    if maps is not None:
        C = _coils.coils_of(maps, (count, *spatial), storage=storage)
    terms = []
    for one in zip(*sets, strict=True):
        each = [t._factors() for _, t in one]
        # A convolution on the zero-filled grid, or frequency sets.  Units of
        # one, and the doubled grid of a card, go item by item.
        pads = [f.corner for f in each[0] if type(f) is Pad]
        if pads != ([True] if len(sets[0]) == 1 else []):
            return None
        factors = factors_beside(each, len(spatial))
        if factors is None:
            return None
        for f in factors:
            if type(f) is Diagonal and len(sets[0]) == 1:
                f._why = f"{count} items, each with its function, side by side"
        op = _product(factors)
        terms.append((one[0][0], op if C is None else C.H @ op @ C))
    return total(terms)


def _zero_filled_items(terms, coils: int):
    """The functions of the numbers times encodings in ``terms``, an image
    each, on one zero-filled grid, made one after the other as they are asked
    for, with that grid's transform; None where the transforms are not alike
    or have a basis, or are better on a grid that is not doubled."""
    transforms = [bare(A) for _, A in terms]
    if type(transforms[0]) is not NUFFT:
        return None
    spatial = transforms[0].spatial
    if not all(
        type(A) is NUFFT
        and not A.adjoint
        and A.basis is None
        and A.toeplitz in (True, "lines")
        and tuple(A.ishape) == (coils, *spatial)
        for A in transforms
    ):
        return None
    if all(any(A._whole_axes()) for A in transforms):
        return None  # stacks

    def made():
        for (a, _), A in zip(terms, transforms, strict=True):
            alone = copy.copy(A)
            alone.toeplitz, alone.storage, alone._splits = "lines", None, 0
            # One spoke along an axis lies on the grid across it.
            alone._whole_axes = lambda: (False,) * len(spatial)
            factors = alone._toeplitz_made()._factors()
            if [type(f) for f in factors] != [_Adjoint, _Adjoint, Diagonal, FFT, Pad]:
                yield None  # a unit at a time
                return
            yield factors[2].weights * abs(a) ** 2, factors[3]

    return made(), transforms[0].storage


def series_normal(terms, coils: int):
    """The normal operator of a number times an encoding for every image
    (``terms``: the pairs of them), ``(coils, images, *spatial)``, as one
    convolution on the zero-filled grid with the images' functions side by
    side: what ``Joint.H @ N @ Joint`` turns into one line kernel.  None where
    the transforms are not alike or have a basis.

    The functions are made one after the other into their places, in bfloat16
    once they are large (bartorch's ``to_bf16``)."""
    found = _zero_filled_items(terms, coils)
    if found is None:
        return None
    made, storage = found
    functions, count = None, len(terms)
    for t, one in enumerate(made):
        if one is None:
            return None
        weights, F = one
        if functions is None:
            size = 4 * count * weights.numel()
            kept = storage or (torch.bfloat16 if extension().large(size) else None)
            functions = torch.empty(
                (count, *weights.shape),
                dtype=kept or torch.float32,
                device=weights.device,
            )
        functions[t] = weights
        del weights, one
    grid, axes = F.ishape[1:], tuple(range(2, 2 + len(F.ishape[1:])))
    half = torch.bfloat16 if functions.dtype == torch.bfloat16 else None
    spatial, full = bare(terms[0][1]).spatial, (coils, count, *grid)
    Z = Pad((coils, count, *spatial), full, corner=True)
    G = FFT(full, axes=axes, centred=F.centered)
    return Z.H @ G.H @ Diagonal(functions, full, storage=half) @ G @ Z


#: Whether items (frames, contrasts) make one operator, with one coil loop and
#: one normal kernel, or an operator each.  None: as ``_choices.together`` finds.
_ITEMS_TOGETHER: bool | None = None


def _items_together(maps, count: int, rank: int, spatial, traj: bool) -> bool:
    if _ITEMS_TOGETHER is not None:
        return _ITEMS_TOGETHER
    from ._choices import together

    return together(maps.shape[0], count, rank, spatial, traj, maps.device)


def _coefficients_together(maps, count: int, rank: int, spatial, mask) -> bool:
    """Whether the normal operator of items (contrasts) in the coefficients of a
    temporal basis is one kernel, whose maps are written out for every item and
    coefficient: where they are few enough to be kept so, or where whole lines are
    sampled, whose kernel reads one set (``_layout.series``).  Else an operator each.
    8 contrasts of 256^2, 4 coefficients, 8 coils, points at random, 4 cores: 264 ms
    together, the maps written out for every coil anew, and 28 one by one."""
    if _ITEMS_TOGETHER is not None:
        return _ITEMS_TOGETHER
    from . import _layout
    from ._linop import Spread

    image, coils = (rank, count, *spatial), maps.shape[0]
    if maps.element_size() * coils * math.prod(image) < Spread.LEAST:
        return True
    return _layout.takes_with_basis(coils, image, maps.device) and (
        mask.shape[-1] == 1 or _layout._same(mask, mask.dim() - 1)
    )


def _over_axes(
    maps, image_shape, mask, traj, weights, bases, storage, positions, nufft, each=False
):  # noqa: E501
    """``Sense`` over several extra axes: see ``basis`` there.

    bartorch's encoding axes (src/bartorch/linop/_sense.py, ``_item_vector``
    and ``_encoding_placement``): an axis the image and the sampling both
    carry is an item with a transform and a normal kernel of its own, and a
    basis contracts an axis.  Several bases are one basis, their Kronecker
    product, over the contracted axes taken together.
    """
    import math

    from ._algebra import _Block
    from ._shape import Permute, Reshape

    given = [v for v in (mask, traj, positions) if v is not None]
    if len(given) != 1:
        raise ValueError("several axes need one of mask, traj or positions")
    sampling, n = given[0], len(bases)
    spatial = tuple(maps.shape[1:])
    sizes = tuple(sampling.shape[:n])
    for j, B in enumerate(bases):
        if B is not None and (B.dim() != 2 or B.shape[1] != sizes[j]):
            raise ValueError(
                f"axis {j} has {sizes[j]} entries; its basis is (coefficients, "
                f"{sizes[j]}), not {tuple(B.shape)}"
            )
    items = [j for j in range(n) if bases[j] is None]
    kept = [j for j in range(n) if bases[j] is not None]
    dims = tuple(sizes[j] if bases[j] is None else bases[j].shape[0] for j in range(n))
    shape = (*dims, *spatial)
    if image_shape is not None and tuple(image_shape) != shape:
        raise ValueError(f"the image over these axes is {shape}, not {image_shape}")
    count = math.prod(sizes[j] for j in items)
    frames = math.prod(sizes[j] for j in kept)
    B = None
    for j in kept:
        B = bases[j] if B is None else torch.kron(B, bases[j])
    inner = spatial if B is None else (B.shape[0], *spatial)

    def per_item(a):
        """An array over the axes as (items, [frames,] rest)."""
        rest = tuple(range(n, a.dim()))
        a = a.permute(*items, *kept, *rest)
        return a.reshape(count, *((frames,) if kept else ()), *a.shape[n:])

    if (
        mask is not None
        and kept
        and items
        and not each
        and not isinstance(maps, _coils.KernelMaps)  # one axis before the grid
        and _items_together(maps, count, B.shape[0], spatial, False)
    ):
        # A mask over items and frames: one operator for all the items, the
        # image laid (coefficients, items, *spatial), so the coils are
        # looped once and the normal is one kernel whose matrix is per item
        # and per sample (bartorch keeps a kernel per item, `_item_vector`;
        # here the items are an axis of one function).
        rest = tuple(range(n, mask.dim()))
        table = mask.permute(*kept, *items, *rest)
        table = table.reshape(frames, count, *mask.shape[n:])  # sizes of one stay
        together = (B.shape[0], count, *spatial)
        inner = Sense(maps, together, mask=table, basis=B, storage=storage)
        order = (*kept, *items, *range(n, len(shape)))
        P = Permute(shape, order)
        lay = Reshape(together, P.oshape) @ P
        E = inner @ lay
        coils = E.oshape[0]
        laid = (coils, *(sizes[j] for j in kept), *(sizes[j] for j in items), *spatial)
        back = [0] * n
        for place, j in enumerate((*kept, *items)):
            back[j] = 1 + place
        out = (0, *back, *range(n + 1, len(laid)))
        whole = Permute(laid, out) @ Reshape(laid, E.oshape) @ E

        # What is done to the samples after the mask only moves them, so the
        # normal is the inner one, mask and basis collapsed, between the
        # two layouts of the image.
        def normal():
            if _coefficients_together(maps, count, B.shape[0], spatial, mask):
                return lay.H @ inner.N @ lay
            given = maps, image_shape, mask, traj, weights, bases, storage, positions
            return _over_axes(*given, nufft, each=True).N

        whole._make_normal = normal
        return whole
    if (
        mask is not None
        and items
        and not kept
        and weights is None
        and maps.dim() == len(spatial) + 1
        and _items_together(maps, count, 1, spatial, False)
    ):
        # A mask per item and nothing else along the axes (cine, phases,
        # contrasts): the items are an axis of one operator, so the coils
        # are looped once and the normal is one kernel with the mask read
        # per item, where bartorch keeps a kernel per item (`_item_vector`).
        # 4 CPU cores, 8 coils, 20 frames of 192^2: 9.1 ms against 11.6 ms
        # item by item; 6 items of 48^3: 9.4 against 9.4 ms.
        together = (count, *spatial)
        lay = Reshape(together, shape)
        C = _coils.coils_of(maps.unsqueeze(1), together, storage=storage)
        axes = range(2, 2 + len(spatial))
        inner = Sampling(per_item(mask), C.oshape) @ FFT(C.oshape, axes=axes) @ C
        E = inner @ lay
        whole = Reshape((E.oshape[0], *shape), E.oshape) @ E
        whole._make_normal = lambda: lay.H @ inner.N @ lay
        return whole
    if weights is not None:
        target = sampling.shape[:-1] if mask is None else sampling.shape
        weights = per_item(weights.expand(target))
    table = per_item(sampling)
    blocks = []
    for i in range(count):
        one = {"mask": None, "traj": None, "positions": None}
        one[("mask", "traj", "positions")[[mask, traj, positions].index(sampling)]] = (
            table[i]
        )
        blocks.append(
            Sense(
                maps,
                weights=None if weights is None else weights[i],
                basis=B,
                storage=storage,
                **one,
                **nufft,
            )
        )
    E = (
        blocks[0]
        if count == 1
        else _Block([(1.0, b) for b in blocks], 0, 0, True, True)
    )
    together = None
    if traj is not None and count > 1:
        from ._nufft import share_the_card
        from ._samples import FewSamples, FewSamplesNormal

        E._why = share_the_card([b._factors()[0] for b in blocks], traj.device)
        few = None
        whole = not isinstance(maps, _coils.KernelMaps)  # read by voxels there
        if B is None and whole and maps.dim() == len(spatial) + 1:
            terms = [(1.0, b._factors()[0]) for b in blocks]
            few = FewSamples.serves(terms, spatial, traj.device, known=True)
        if few:
            together = lambda: FewSamplesNormal(FewSamples(terms), maps)  # noqa: E731
        elif B is None and _items_together(maps, count, 1, spatial, True):
            # 4 CPU cores, 8 coils, 6 items: 128^2 9.1 ms item by item, 6.5
            # together (4 kernels for 24); 48^3 179 against 185 ms.
            transforms = [b._factors()[0] for b in blocks]
            together = lambda: items_normal(  # noqa: E731
                [T.N for T in transforms], maps.shape[0], spatial, maps, storage
            )
    # The image as (items, coefficients, *spatial), and the samples back as
    # (coils, *axes, *samples).
    order = (*items, *kept, *range(n, len(shape)))
    P = Permute(shape, order)
    lead = (count,) if count > 1 else ()
    lay = Reshape((*lead, *inner), P.oshape) @ P
    E = E @ lay
    coils, tail = blocks[0].oshape[0], blocks[0].oshape[1 + bool(kept) :]
    laid = (*(sizes[j] for j in items), coils, *(sizes[j] for j in kept), *tail)
    R = Reshape(laid, E.oshape)
    back = [0] * n
    for place, j in enumerate(items):
        back[j] = place
    for place, j in enumerate(kept):
        back[j] = len(items) + 1 + place
    out = (len(items), *back, *range(n + 1, len(laid)))
    whole = Permute(laid, out) @ R @ E
    if together is not None:
        # The samples are only moved after the transforms.  Made when the
        # normal is first asked for, as the items' functions are.
        def normal():
            inner = together()
            return None if inner is None else lay.H @ inner @ lay

        whole._make_normal = normal
    return whole


#: How far a stack's kz may lie from a whole position of the image's grid
#: (bartorch's ``_on_grid``).
_ON_GRID = 1e-4


def _stacked(traj, weights, basis, C, nufft):
    """What makes the normal operator of a full stack whose frames have a basis
    (radial or spiral shots that turn from frame to frame, all of kz in each):
    the transform along kz cancels, so the coefficients of every slice go through
    one 2-D function, a matrix across them.  None from what is no such stack,
    where the volume keeps its function.

    The slices lie in front of the coefficients there, which is the order
    ``_places.py`` solves them in, a few at a time."""
    from . import _layout, _runtime

    def normal():
        whole = nufft.get("toeplitz", "auto") in (True, "auto") and len(C.ishape) == 4
        if not whole or type(C) is not Coils or basis.dim() != 2 or traj.dim() != 4:
            return None
        given = None if weights is None else weights.expand(traj.shape[:-1])
        planes = []
        for f in range(traj.shape[0]):
            w = None if given is None else given[f]
            planes.append(_stack(traj[f], w, C.ishape[1:]))
            if planes[-1] is None:
                return None
        plane = torch.stack([p for p, _ in planes])
        w = None if given is None else torch.stack([w for _, w in planes])
        coils, coefficients, slices, *flat = C.oshape
        how = {**nufft, "toeplitz": "lines"}
        shape = (coils, coefficients, *flat)
        N = NUFFT(plane, shape, weights=w, basis=basis, **how).N
        parts = N._factors()
        if [type(f) for f in parts] != [_Adjoint, _Adjoint, Mix, FFT, Pad]:
            return None
        K, F, Z = parts[2:]
        order = (1, 0, 2, 3)
        maps = C.weights.permute(0, 2, 1, *range(3, C.weights.dim()))
        found = _layout.Flat(
            *(coils, order, maps, C.pairs, K.weights),
            *((F.centered, Z.corner), C.ishape),
        )
        made = found.around(maps.contiguous(), K.weights)
        if not _runtime.line_kernel(made, plane.device):
            return None
        there = Permute(C.ishape, order)
        N = there.H @ made @ there
        N._apart = found
        for f in N._factors():
            if type(f) is Mix:
                f._why = (
                    f"a stack: {slices} positions along z with the same in-plane "
                    "samples, so one 2-D function shared by the slices and 2-D "
                    "transforms"
                )
        return N

    return normal


def _stack(traj, weights, spatial):
    """The in-plane trajectory and weights of a full stack, or None.

    bartorch's ``_stack`` (src/bartorch/linop/_sense.py) with its conditions:
    the shots in contiguous blocks of one length, each block at one whole kz
    of the image's z grid, no position twice, with the same in-plane
    trajectory and the same weights in every block.  Here also: every
    position present, in order; a stack with positions missing or shuffled
    stays a 3-D transform (with 4 frequency sets instead of 8).
    """
    if len(spatial) != 3 or traj.dim() != 3:
        return None
    z, shots = int(spatial[0]), int(traj.shape[0])
    if z < 2 or shots % z:
        return None
    kz = traj[..., 2]
    per_shot = kz[:, :1]
    if float((kz - per_shot).detach().abs().max()) > _ON_GRID:
        return None
    whole = per_shot[:, 0].round()
    if float((per_shot[:, 0] - whole).abs().max()) > _ON_GRID:
        return None
    spokes = shots // z
    want = torch.arange(z, device=traj.device).repeat_interleave(spokes) - z // 2
    if not torch.equal(whole.to(want.dtype), want):
        return None
    blocks = traj.reshape(z, spokes, *traj.shape[1:])
    plane = blocks[..., :2]
    if float((plane - plane[:1]).abs().max()) > _ON_GRID:
        return None
    w = None
    if weights is not None:
        w = weights.expand(traj.shape[:-1]).reshape(z, spokes, -1)
        if not torch.equal(w, w[:1].expand_as(w)):
            return None
        w = w[0].contiguous()
    return plane[0].contiguous(), w


def _segments_together(encoding, b, c, form: str) -> LinearOperator | None:
    """``Segmented`` as one operator: the images times ``c`` are a stack
    through one coil loop and one transform (or two, with a wave), and ``b``
    adds them at every sample.  Which factors the segments share, and where
    ``b`` goes, is the compiler's to say (``_beside``)."""
    from . import _apply
    from ._beside import factors_beside
    from ._shape import Reshape

    count, ndim = int(b.shape[0]), len(encoding.ishape)
    chain = written_out(encoding._factors())
    if count == 1:  # nothing to put together: every factor counts as shared
        return None
    samples = next((f for f in chain if isinstance(f, NUFFT)), None)
    if form == "auto":
        if samples is not None:
            sizes = math.prod(samples.samples), math.prod(encoding.ishape)
            room = _stream.budget(samples.traj.device)
            axes = samples.traj.shape[-1]
            if not extension().segments_stacked(count, *sizes, axes, room):
                return None
        else:
            largest = max(math.prod(f.oshape) for f in chain)
            if not extension().segments_in_cache(count, largest):
                return None
    if samples is not None:
        device = samples.traj.device
    else:  # an image laid out anew, or its phase, may come before the maps
        maps = (f for f in chain if isinstance(f, Coils | _coils.CoilKernels))
        maps = next(maps, None)
        if maps is None:
            return None
        device = (maps.kernels if hasattr(maps, "kernels") else as_given(maps)).device
    b, c = b.to(device), c.to(device)
    if samples is not None and b.dim() - 1 <= len(samples.samples):
        # Against the last axes, as ``Diagonal`` has it: a basis is read from the
        # first, and where there are as many shots as samples in one both fit.
        try:
            b = b.reshape(
                count, *(1,) * (len(samples.samples) + 1 - b.dim()), *b.shape[1:]
            )
            b = b.expand(count, *samples.samples)
        except RuntimeError:
            return None  # the chains say what does not fit
    try:
        ends = Diagonal(b[0], encoding.oshape), Diagonal(c[0], encoding.ishape)
    except ValueError:
        return None  # the chains say what does not fit
    # The rule asks what kind of factor each is, so the first segment's ends
    # stand for all; the arrays themselves are taken whole.
    others = [Diagonal(b[-1], encoding.oshape), Diagonal(c[-1], encoding.ishape)]
    terms = [[ends[0], *chain, ends[1]]]
    terms += [[others[0], *chain, others[1]]] * (count - 1)
    factors = factors_beside(terms, ndim, added=b, repeated=c)
    if factors is None:
        return None
    out = _product(factors)
    if samples is None:
        # In no more passes than the segments one by one, and each with a kernel.
        alone = _product([ends[0], *chain, ends[1]])
        try:
            passes = _apply.kernels(out, device)
        except _apply.MissingKernel:
            return None
        if passes > count * _apply.kernels(alone, device):
            return None
    if out.oshape != encoding.oshape:
        out = Reshape(encoding.oshape, out.oshape) @ out
    return out


def _without_real_part(encoding: LinearOperator):
    """``encoding`` as what follows an image of known phase (``RealImage``), and that
    image; or ``encoding`` and None."""
    factors = encoding._factors()
    at = next((i for i, f in enumerate(factors) if isinstance(f, RealPart)), 0)
    if at == 0:
        return encoding, None
    while at > 1 and getattr(factors[at - 1], "_view", False):
        at -= 1
    return _product(factors[:at]), _product(factors[at:])


def Segmented(  # noqa: N802
    encoding: LinearOperator,
    b: torch.Tensor,
    c: torch.Tensor,
    form: str = "auto",
) -> LinearOperator:
    r"""``sum_l diag(b_l) E diag(c_l)``: an encoding with an effect along the
    readout that separates into ``L`` terms (off-resonance, T2* decay).

    ``b`` is ``(L, *samples)`` and ``c`` is ``(L, *image)``, each
    broadcasting over the encoding's codomain and domain.

    Over ``Sense(maps, traj=...)`` without a basis, with ``b`` along one
    coil's samples and ``c`` along the voxels, the sum is one operator
    (bartorch ``_SegmentedSense`` and ``contracted``,
    src/bartorch/linop/_mri.py): ``c`` expands the image to one image per
    segment, ``b`` is a basis along the samples, and the normal operator is
    the Toeplitz one with a function per pair of segments, upper triangle
    only, instead of two transforms per segment and coil.  Otherwise the
    result is the sum of the ``L`` chains.

    Over ``Sense(maps, mask=...)`` without a basis the segments likewise go
    through one coil loop and one transform, ``b`` adding them at every
    sample; by default only while that stack of images is small
    (``cost::segments_in_cache``).

    ``form`` is "auto" (the one operator where it fits and the samples are
    many enough for it to be the faster normal, see ``cost::segments_stacked``),
    "basis" (the one operator wherever it fits) or "chains".
    """
    if form not in ("auto", "basis", "chains"):
        raise ValueError('form is "auto", "basis" or "chains"')
    b, c = torch.as_tensor(b), torch.as_tensor(c)
    if b.dim() < 2 or c.dim() < 2 or b.shape[0] != c.shape[0]:
        raise ValueError(
            f"segments are b (L, *samples) and c (L, *image) with one L, not "
            f"{tuple(b.shape)} and {tuple(c.shape)}"
        )
    encoding, real = _without_real_part(encoding)
    if real is not None:  # the segments are phases: before the imaginary part goes
        return Segmented(encoding, b, c, form) @ real
    count = int(b.shape[0])
    together = None
    if form != "chains":
        together = _segments_together(encoding, constant(b), constant(c), form)
    if together is not None and not recorded(b, c) and not live(encoding):
        return together
    terms = [
        Diagonal(b[part], encoding.oshape)
        @ encoding
        @ Diagonal(c[part], encoding.ishape)
        for part in range(count)
    ]
    if together is not None:  # derivatives go by the chains
        return remember(together, "sum", [(1.0, term) for term in terms])
    return sum(terms[1:], start=terms[0])


def FieldCorrected(  # noqa: N802
    encoding: LinearOperator,
    field_map: torch.Tensor | None = None,
    readout_time: torch.Tensor | None = None,
    *,
    mask: torch.Tensor | None = None,
    segments: int = -1,
    method: str = "svd",
    coefficients: tuple[torch.Tensor, torch.Tensor] | None = None,
    tolerance: float = 1e-4,
) -> LinearOperator:
    r"""Off-resonance-corrected encoding.

    A voxel off resonance by ``f`` Hz accrues the phase ``exp(2 pi i f t)``
    at sample time ``t``.  ``field_map`` broadcasts over the image,
    ``readout_time`` (seconds) over one coil's samples; ``mask`` is the field
    map's support.

    Where the time depends on the phase-encode line alone, as in echo-planar
    imaging (``readout_time`` of shape ``(lines, 1)``), and the encoding is
    Cartesian, the operator is exact: a small matrix for every place along the
    readout (``_line_times.py``).

    Else it is approximated by time segments, ``sum_l diag(b_l) E diag(c_l)``
    (see ``Segmented``): as few as keep the phase of every voxel and sample
    within ``tolerance``.  With ``segments`` given, or ``method`` "mti" or "mfi",
    the factors are fitted by ``mri-nufft`` (``pip install mri-nufft``) over 1024
    bins of the field map, as in bartorch's ``FieldCorrected``
    (src/bartorch/linop/_mri.py).  Or they are given as ``coefficients=(b, c)``.
    """
    if coefficients is not None:
        b, c = coefficients
        return Segmented(encoding, b, c)
    if field_map is None or readout_time is None:
        raise ValueError("give a field map and readout times, or coefficients")
    if recorded(*map(torch.as_tensor, (field_map, readout_time))):
        raise NotImplementedError(
            "the segments are fitted outside PyTorch, so the field map and the readout "
            "times get no gradient: detach them, or give coefficients=(b, c)"
        )
    encoding, real = _without_real_part(encoding)
    if real is not None:  # off resonance has a phase: before the imaginary part goes
        given = dict(mask=mask, segments=segments, method=method, tolerance=tolerance)
        return FieldCorrected(encoding, field_map, readout_time, **given) @ real
    if segments == -1 and method == "svd":
        field = torch.broadcast_to(torch.as_tensor(field_map), encoding.ishape)
        support = None
        if mask is not None:
            support = torch.as_tensor(mask).to(field.device) != 0
            support = torch.broadcast_to(support, field.shape)
            field = torch.where(support, field, 0.0)
        inside = field if support is None else field[support]
        if inside.numel() and bool(inside.min() == inside.max()):
            raise ValueError(ONE_VALUE)
        made = _line_times.with_line_times(encoding, field, readout_time)
        if made is not None:
            return made
        b, c = _line_times.fitted(
            field, torch.as_tensor(readout_time), inside, tolerance
        )
        return Segmented(encoding, b, c)
    try:
        import numpy as np
        from mrinufft.extras import get_orc_factorization
    except ImportError as e:
        raise ImportError(
            "fitting the segments needs mri-nufft (pip install mri-nufft); "
            "or pass coefficients=(b, c)"
        ) from e
    factors = encoding._factors()
    coil = factors[0] if isinstance(factors[0], NUFFT) else None
    samples = coil.samples if coil is not None else tuple(encoding.oshape[1:])
    image = tuple(encoding.ishape)
    voxels = torch.broadcast_to(torch.as_tensor(field_map), image)
    times = torch.broadcast_to(torch.as_tensor(readout_time), samples)
    flat_map = voxels.reshape(-1).cpu().numpy().astype(np.float32)
    flat_times = times.reshape(-1).cpu().numpy().astype(np.float32)
    support = (
        np.ones(flat_map.shape, dtype=bool)
        if mask is None
        else torch.broadcast_to(torch.as_tensor(mask), image)
        .reshape(-1)
        .cpu()
        .numpy()
        .astype(bool)
    )
    if flat_map[support].size and 0.0 == float(np.ptp(flat_map[support])):
        raise ValueError(ONE_VALUE)
    b, c, _ = get_orc_factorization(method)(
        flat_map, flat_times, support, L=segments, n_bins=FIELD_MAP_BINS
    )
    b = torch.from_numpy(np.asarray(b).T.copy(order="C")).reshape(-1, *samples)
    c = torch.from_numpy(np.asarray(c).copy(order="C")).reshape(-1, *image)
    return Segmented(encoding, b.to(torch.complex64), c.to(torch.complex64))


#: Histogram bins of the field map the segment factors are fitted over
#: (bartorch's FIELD_MAP_BINS: mri-nufft's own choice bins coarsely enough to
#: change exp(i w t) by up to 5 %).
FIELD_MAP_BINS = 1024

ONE_VALUE = (
    "a field map with one value has nothing to segment: demodulate the "
    "samples or chain one Diagonal instead"
)


def _with_sets(
    maps, image_shape, mask, traj, weights, storage, phase, nufft, basis=None
):
    """``Sense`` with several sets of maps: see ``sets`` and ``slice_phase``.

    bartorch contracts the sets inside its coil loop (src/bartorch/linop/
    _sense.py, the MAPS dimension; ``_slice_layout`` in _mri.py for the phase
    per set).  Here the contraction is an operator the compiler has: a
    matrix per voxel from the sets to the coils (``Mix``), before the
    transform, so the transform sees the coils and not coils times sets.
    With a phase per set the sets go through the transform apart, and the
    matrix that adds them is one row of phases per sample.

    With a basis the image is ``(sets, coefficients, *spatial)``: the same
    matrix per voxel serves every coefficient, and what follows is the
    subspace encoding of the coils, so its normal keeps the packed function
    (Cartesian) or the Toeplitz sets with the maps of every set inside.
    """
    from ._shape import Reshape

    if traj is not None:
        # Gridding holds the coil images here, as no step takes maps of several
        # sets into the transform: only where it is asked for.
        nufft.setdefault("toeplitz", True)
    if maps.dim() not in (4, 5):
        raise ValueError(
            f"sets of maps are (sets, coils, [z,] y, x), not {tuple(maps.shape)}"
        )
    count, coils, spatial = maps.shape[0], maps.shape[1], tuple(maps.shape[2:])
    lead = () if basis is None else (int(basis.shape[0]),)
    image = (count, *lead, *spatial)
    if image_shape is not None and tuple(image_shape) != image:
        raise ValueError(
            f"with {count} sets the image is {image}, not {tuple(image_shape)}"
        )
    by_coil = maps.transpose(0, 1).contiguous()  # (coils, sets, *spatial)
    full = (coils, *lead, *spatial)
    axes = range(len(full) - len(spatial), len(full))
    if phase is None:
        M = Mix(by_coil, image, axis=0)
        if traj is not None:
            if mask is not None:
                raise ValueError("a trajectory takes weights, not a mask")
            nufft.pop("stack", None)
            F = NUFFT(traj, full, weights=weights, basis=basis, **nufft)
            # No catalog form of the convolution with coefficients here yet.
            F._sets_only = basis is not None
            return F @ M
        if weights is not None or nufft:
            raise ValueError("weights and NUFFT options go with a trajectory")
        A = FFT(full, axes=axes) @ M
        if basis is not None:
            if basis.dim() != 2:
                raise ValueError(
                    f"a basis is (coefficients, frames), not {tuple(basis.shape)}"
                )
            A = Mix(basis.T, full, axis=1) @ A
        return A if mask is None else Sampling(mask, A.oshape) @ A
    if traj is not None:
        # Non-Cartesian: the phases are a basis along the samples, one
        # coefficient per set, as the segments of ``Segmented`` are (bartorch
        # ``_nufft_contraction``, src/bartorch/linop/_mri.py).  The normal is
        # then a function per pair of sets.
        if mask is not None:
            raise ValueError("a trajectory takes weights, not a mask")
        nufft.pop("stack", None)
        along = torch.as_tensor(phase).to(maps.device).to(torch.complex64)
        if along.shape[0] != count or tuple(along.shape[1:]) != tuple(
            traj.shape[: along.dim() - 1]
        ):
            raise ValueError(
                f"a phase per set along the samples is ({count}, *leading sample "
                f"axes of {tuple(traj.shape[:-1])}), not {tuple(along.shape)}"
            )
        C = Coils(by_coil, image, storage=storage)
        F = NUFFT(traj, C.oshape, weights=weights, basis=along, **nufft)
        return F @ C
    if weights is not None or nufft:
        raise ValueError("weights and NUFFT options go with a trajectory")
    # The sets are added by a matrix of one row, which leaves an axis of
    # length one where they were; everything up to there is one kernel, and
    # dropping the axis moves nothing.
    inner = _slices(by_coil, image, mask, phase, storage)
    return Reshape(full, inner.oshape) @ inner


def _sets_by_item(maps, image_shape, mask, traj, weights, bases, how):
    """``_with_sets`` for every entry of the axes in front of the sampling, such as the
    frames of slices excited together, each with lines of its own: an operator an entry,
    as each has a regular pattern, and so short transforms, that all together have not.
    """
    from ._algebra import _Block
    from ._shape import Permute, Reshape

    if (mask is None) == (traj is None):
        raise ValueError("sets of maps go with a mask or a trajectory")
    n = len(bases) - (bases[-1] is not None)
    if any(B is not None for B in bases[:n]):
        raise ValueError("with sets of maps only the last axis may have a basis")
    sampling = traj if mask is None else mask
    axes = tuple(sampling.shape[:n])
    if weights is not None:
        weights = weights.expand(traj.shape[:-1]).flatten(0, n - 1) if n else weights
    if n == 0:
        some = [
            Sense(maps, mask=mask, traj=traj, weights=weights, basis=bases[-1], **how)
        ]
    else:
        name = "traj" if mask is None else "mask"
        some = [
            Sense(
                maps,
                weights=None if weights is None else weights[i],
                basis=bases[n] if n < len(bases) else None,
                **{name: one},
                **how,
            )
            for i, one in enumerate(sampling.flatten(0, n - 1))
        ]
    image = (*axes, *some[0].ishape)
    if image_shape is not None and tuple(image_shape) != image:
        raise ValueError(f"the image over these axes is {image}, not {image_shape}")
    if n == 0:
        return some[0]
    E = _Block([(1.0, one) for one in some], 0, 0, True, True)
    laid = (*axes, *some[0].oshape)
    out = (n, *range(n), *range(n + 1, len(laid)))
    return Permute(laid, out) @ Reshape(laid, E.oshape) @ E @ Reshape(E.ishape, image)


def _row(phase: torch.Tensor, image) -> torch.Tensor:
    """The matrix ``(1, sets, ...)`` that adds ``image[0]`` sets up under
    ``phase``.  Phases that are the same for every line (segments along the
    readout) are kept for one line, not for the volume."""
    sets = image[0]
    phase = phase.reshape(*(1,) * (len(image) - phase.dim()), *phase.shape)
    if phase[0].numel() == phase.shape[-1]:
        phase = phase.reshape(phase.shape[0], -1).expand(sets, image[-1])
    else:
        phase = torch.broadcast_to(phase, tuple(image))
    return phase.to(torch.complex64).unsqueeze(0).contiguous()


def _asks_gradient(mask) -> bool:
    return isinstance(mask, torch.Tensor) and mask.requires_grad


def _slices(by_coil, image, mask, phase, storage=None, row=None) -> LinearOperator:
    """``Sampling @ Mix(phases) @ FFT @ Coils``: ``(sets, *spatial)`` to
    ``(coils, 1, *spatial)``.  ``row``: the matrix instead of the phases, as
    ``Segmented`` keeps it for one line (``_row``)."""
    spatial = tuple(image[1:])
    C = _coils.coils_of(by_coil, image, storage)
    each = C.oshape  # (coils, sets, *spatial)
    if row is None:
        # For the whole grid, also where every line has the same: the kernels of masks
        # read them so.
        phase = torch.as_tensor(phase).to(by_coil.device, torch.complex64)
        row = torch.broadcast_to(phase, tuple(image)).unsqueeze(0)
        if mask is not None and not (row.requires_grad or _asks_gradient(mask)):
            # The samples left out have no phase: one factor less, and equidistant
            # lines are seen for what they are (``_lattice._bands``).
            some = torch.as_tensor(mask).to(row.device).expand(spatial)
            mask, row = None, row * some
        # For the whole grid, also where every line has the same: the kernels of
        # masks read them so.
        row = row.contiguous()
    A = Mix(row, each, axis=1) @ FFT(each, axes=range(2, 2 + len(spatial))) @ C
    return A if mask is None else Sampling(mask, A.oshape) @ A
