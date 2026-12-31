"""Ready-made encodings: the usual products, under one name.

They return ordinary products of the elementary operators, so everything that
works on those (``.H``, ``.N``, ``@``, ``plan()``) works on them.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence

import torch

from . import _coils, _line_times, _stream, _voxel_basis
from ._autograd import constant, live, no_gradient, off_resonance, recorded, remember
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
    _once,
    _product,
    as_given,
    bare,
)
from ._nufft import NUFFT
from ._origin import noted
from ._partial_fourier import RealImage
from ._sampled import Sampled
from ._shape import Permute
from ._wave import written_out


@noted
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

    Keep weights created inside ``torch.inference_mode()`` fixed for the
    lifetime of this operator and its derivatives. They have no version
    counters. For in-place updates, create the weights outside inference
    mode, even when running the operator inside it.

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
        ``(sets, coefficients, [z,] y, x)``.  With a tuple of bases the sets come
        behind the last axis that is kept: ``basis=(None, B)`` gives ``(items,
        sets, coefficients, [z,] y, x)``.
    slice_phase : tensor ``(sets, ...)`` broadcasting over one coil's k-space, optional
        Implies ``sets``: each set's samples times its own phase before the
        sets add up (the CAIPI shifts of simultaneous multislice), as
        bartorch's phase-per-set form.  With a trajectory it is
        ``(sets, *samples)``, or over the leading sample axes alone (a
        phase per shot).  With a ``basis`` the phases are the same for every
        frame, or have the axes of the frames in front, behind the sets'.
    kernels : bool, int or a size per axis
        ``True``: ``maps`` are k-space kernels ``(coils, *size)``, as NLINV
        finds them, and ``image_shape`` gives the image's size.  Full maps are
        never made: a coil's map is made on the device when its turn comes, and
        the next one takes its place.  A number, such as 24: the kernels are
        made from full ``maps``, the centre of each map's spectrum, which
        smooths the maps slightly.  A ``CoilKernels`` as ``maps`` is taken as it
        is, with its oversampling and scale.  Not with ``storage``.  Of several
        ``sets`` the maps are made once and kept, as the sets add up at every voxel.
    phase : tensor over the image or its last axes, optional
        The image's phase, of unit magnitude, where it is known: the unknown is
        then the real image under it, for partial Fourier data.  The encoding
        followed by ``mr.RealImage(phase)``; see there.
    toeplitz_storage : ``torch.float32`` or ``torch.bfloat16``, optional
        With ``traj``: how the function of the normal operator is kept.
        Unless told otherwise, here or by ``MRLANG_HALVES=0``,
        large ones are rounded to bfloat16, which moves the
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
        positions = torch.as_tensor(places)
    flat = places is not None
    if sets or slice_phase is not None:
        if image_shape is None and mask is not None and kernels is True:
            image_shape = _covered(maps.dim() - 2, mask, None)
        maps = _coils.read_sets(maps, kernels, image_shape)
        if image_shape is not None and tuple(image_shape) == tuple(maps.shape[2:]):
            image_shape = None  # the size of the maps, not every axis of the image
    elif kernels is not False or isinstance(maps, _coils.CoilKernels):
        if storage is not None:
            raise ValueError("kernels go without a storage")
        if image_shape is None and mask is not None and kernels is True:
            image_shape = _covered(maps.dim() - 1, mask, basis)
        maps = _coils.read_maps(maps, kernels, image_shape)
    if sets or slice_phase is not None:
        if maps.dim() not in (4, 5):
            raise ValueError(
                f"sets of maps are (sets, coils, [z,] y, x), not {tuple(maps.shape)}"
            )
        given = maps, image_shape, mask, traj, weights
        if isinstance(basis, tuple | list):
            how = positions, nufft, False, True, slice_phase
            return _over_axes(*given, tuple(basis), storage, *how, flat=flat)
        return _with_sets(*given, storage, slice_phase, nufft, basis, positions, flat)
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
            flat=flat,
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
    #: What the same encoding is made from with another basis (``_voxel_basis``).
    again = maps, {
        "mask": mask,
        "traj": traj,
        "weights": weights,
        "storage": storage,
        "positions": None if places is not None else positions,
        "places": places,
        **nufft,
    }
    several = len(image_shape) > len(spatial) + 1 and basis is None
    if several and traj is None and positions is None and weights is None and not nufft:
        return _flattened(maps, image_shape, mask, storage)
    C = _coils.coils_of(maps, image_shape, storage, spatial_ndim=len(spatial))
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
        return _rebased(E, basis, again)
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
            flat=flat,
        )
        return _rebased(S @ F @ C, basis, again)
    if weights is not None or nufft:
        extra = ["weights"] * (weights is not None) + sorted(nufft)
        raise ValueError(f"{', '.join(extra)}: only for a trajectory or positions")
    rank = len(C.oshape)
    A = FFT(C.oshape, axes=range(rank - len(spatial), rank)) @ C
    if basis is not None:
        A = Mix(basis.T, (coils, *image_shape), axis=1) @ A
    A = A if mask is None else Sampling(mask, A.oshape) @ A
    return _rebased(A, basis, again)


def _rebased(E: LinearOperator, basis, again) -> LinearOperator:
    if basis is not None and basis.dim() == 2:
        E._basis = basis, *again
    return E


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


@noted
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
    # On a card the kernel for functions side by side takes three times as long as
    # the partitions one by one (A40, 8 coils of 192 x 192: 0.67 ms and 0.22 for
    # three); with the copies there and back the fit took 14.6 s in place of 26.6.
    N = None
    if transforms[0].traj.device.type != "cuda":
        N = items_normal(normals, coils, spatial)
    if N is None:
        N = _Block([(1.0, one) for one in normals], 1, 1, True, True)
    M = Mix(P, (coils, P.shape[1], *spatial), axis=1)
    return M.H @ N @ M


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
        and (A.storage, A._unrounded)
        == (transforms[0].storage, transforms[0]._unrounded)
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

    return made(), torch.float32 if transforms[0]._unrounded else transforms[0].storage


def series_normal(terms, coils: int):
    """The normal operator of a number times an encoding for every image
    (``terms``: the pairs of them), ``(coils, images, *spatial)``, as one
    convolution on the zero-filled grid with the images' functions side by
    side: what ``Joint.H @ N @ Joint`` turns into one line kernel.  None where
    the transforms are not alike or have a basis.

    The functions are made one after the other into their places, in bfloat16
    once they are large and rounding is enabled (bartorch's ``to_bf16``)."""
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
    maps,
    image_shape,
    mask,
    traj,
    weights,
    bases,
    storage,
    positions,
    nufft,
    each=False,
    sets=False,
    phase=None,
    encode=None,
    over=None,
    flat=False,
):
    """``Sense`` over several extra axes: see ``basis`` there.  ``encode``: another
    encoding with its arguments (``mr.Wave``), whose k-space is ``over`` such sizes.
    ``flat``: ``positions`` are one number each (``places``).

    bartorch's encoding axes (src/bartorch/linop/_sense.py, ``_item_vector``
    and ``_encoding_placement``): an axis the image and the sampling both
    carry is an item with a transform and a normal kernel of its own, and a
    basis contracts an axis.  Several bases are one basis, their Kronecker
    product, over the contracted axes taken together.  Sets of maps are an axis
    of the image alone, behind the last item (``_with_sets``).
    """
    import math

    from ._algebra import _Block
    from ._shape import Permute, Reshape

    given = [v for v in (mask, traj, positions) if v is not None]
    if len(given) != 1:
        raise ValueError("several axes need one of mask, traj or positions")
    sampling, n = given[0], len(bases)
    spatial = tuple(maps.shape[1 + sets :])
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
    behind = 1 + max(items, default=-1) if sets else n + 1  # where the sets are
    if sets:
        dims = (*dims[:behind], maps.shape[0], *dims[behind:])
    shape = (*dims, *spatial)
    if image_shape is not None and tuple(image_shape) != shape:
        raise ValueError(f"the image over these axes is {shape}, not {image_shape}")
    count = math.prod(sizes[j] for j in items)
    frames = math.prod(sizes[j] for j in kept)
    B = None
    for j in kept:
        B = bases[j] if B is None else torch.kron(B, bases[j])
    inner = spatial if B is None else (B.shape[0], *spatial)
    if sets:
        inner = (maps.shape[0], *inner)
    if phase is not None:
        given = sampling, mask is not None, positions, maps.shape[0], over or spatial
        phase = _phase_of(phase, maps, sizes, *given, flat)
        phase = phase.movedim(0, n)  # an item's are (sets, [frames,] ...)
        for j in items:
            phase = phase.expand(*phase.shape[:j], sizes[j], *phase.shape[j + 1 :])
        if any(phase.shape[j] > 1 for j in kept):
            phase = phase.expand(*sizes, *phase.shape[n:])
        rest = phase.shape[n + 1 :]
        some = (math.prod(phase.shape[j] for j in kept),) if kept else ()
        phase = phase.permute(*items, n, *kept, *range(n + 1, phase.dim()))
        phase = phase.reshape(count, maps.shape[0], *some, *rest)

    def per_item(a):
        """An array over the axes as (items, [frames,] rest)."""
        rest = tuple(range(n, a.dim()))
        a = a.permute(*items, *kept, *rest)
        return a.reshape(count, *((frames,) if kept else ()), *a.shape[n:])

    if (
        encode is None
        and mask is not None
        and kept
        and items
        and not each
        and not sets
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
        encode is None
        and mask is not None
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
        target = sampling.shape[:-1] if mask is None and not flat else sampling.shape
        weights = per_item(weights.expand(target))
    table = per_item(sampling)
    name = "mask" if mask is not None else "traj" if traj is not None else "positions"
    name = "places" if flat else name
    blocks = []
    for i in range(count):
        one = {}
        if sets:
            one["sets"] = True
            one["slice_phase"] = None if phase is None else phase[i]
        one[name] = table[i]
        blocks.append(
            (encode or Sense)(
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
        if B is None and whole and not sets and maps.dim() == len(spatial) + 1:
            terms = [(1.0, b._factors()[0]) for b in blocks]
            few = FewSamples.serves(terms, spatial, traj.device, known=True)
        if few:
            together = lambda: FewSamplesNormal(FewSamples(terms), maps)  # noqa: E731
        elif B is None and not sets and _items_together(maps, count, 1, spatial, True):
            # 4 CPU cores, 8 coils, 6 items: 128^2 9.1 ms item by item, 6.5
            # together (4 kernels for 24); 48^3 179 against 185 ms.
            transforms = [b._factors()[0] for b in blocks]
            together = lambda: items_normal(  # noqa: E731
                [T.N for T in transforms], maps.shape[0], spatial, maps, storage
            )
    # The image as (items, coefficients, *spatial), and the samples back as
    # (coils, *axes, *samples).
    at = [j + (j >= behind) for j in range(n)]  # an axis's place in the image
    order = (*(at[j] for j in items), *([behind] if sets else []))
    order += (*(at[j] for j in kept), *range(n + sets, len(shape)))
    P = Permute(shape, order)
    lead = (count,) if count > 1 else ()
    lay = Reshape((*lead, *inner), P.oshape) @ P
    if count == 1 and E.__dict__.get("_make_normal") is not None:
        alone = E
        together = lambda: alone.N  # noqa: E731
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
    lines = encode is None and mask is not None and maps.dim() == 4
    if lines and count > 1 and phase is not None:
        # Whole lines of slices excited together: frames, contrasts and repetitions
        # beside each other in one kernel, as those of one slice are.
        P = Permute(shape, (behind, *(at[j] for j in (*kept, *items)), n + 1, n + 2))
        rank = 1 if B is None else len(B)
        into = Reshape((maps.shape[0] * rank, count, *spatial), P.oshape) @ P

        def one_pass():
            inner = _slices_in_one_pass(maps, table, phase, B, storage)
            return None if inner is None else into.H @ inner @ into

        whole._make_normal = one_pass
        return whole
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


def _each_whole(w: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    """Weights ``(terms, ...)`` over the last axes of ``shape``, over all of them."""
    lead = (1,) * (len(shape) + 1 - w.dim())
    return w.reshape(len(w), *lead, *w.shape[1:]).expand(len(w), *shape)


def _within_views(encoding, b, c):
    """``encoding`` without the views and permutations at its ends, those of either end,
    and the weights ``(terms, ...)`` before and behind it as they are inside of them."""
    from ._shape import Permute, Reshape

    chain, count = written_out(encoding._factors()), int(b.shape[0])
    kept = [k for k, f in enumerate(chain) if not isinstance(f, Permute | Reshape)]
    if not kept or len(kept) == len(chain):
        return encoding, b, c, [], []

    left, right = chain[: kept[0]], chain[kept[-1] + 1 :]
    try:
        for f in left:
            b = _once(f._under(count)._looked_at(_each_whole(b, f.oshape)), 1)
        for f in reversed(right):
            c = f.H._under(count)._looked_at(_each_whole(c, f.ishape))
    except RuntimeError:  # they vary along a part of an axis there, or do not fit
        return encoding, b, c, [], []
    return _product(chain[kept[0] : kept[-1] + 1]), b, c, left, right


def _segments_of_blocks(blocks, b, c, form: str) -> LinearOperator:
    """The segments of every frame or contrast by themselves, as these meet nowhere."""
    from ._algebra import _Block, _part

    b, c = _each_whole(b, blocks.oshape), _each_whole(c, blocks.ishape)

    def of(w, axis, new, k):
        return _once(_part(w, axis + 1, new, k), 1)

    terms = []
    for (a, t), i, o in zip(blocks.terms, blocks._iparts, blocks._oparts, strict=True):
        bk, ck = of(b, blocks.oaxis, blocks.onew, o), of(
            c, blocks.iaxis, blocks.inew, i
        )
        terms.append((a, Segmented(t, bk, ck, form)))
    return _Block(terms, blocks.iaxis, blocks.oaxis, blocks.inew, blocks.onew)


def _of_maps(chain) -> torch.device | None:
    """Where the coil maps of a product are."""
    maps = (f for f in chain if isinstance(f, Coils | _coils.CoilKernels))
    maps = next(maps, None)
    if maps is None:
        return None
    return (maps.kernels if hasattr(maps, "kernels") else as_given(maps)).device


def _segments_by_score(transform, images: int) -> tuple[float, float]:
    """The seconds of A^H A on a card with so many images beside each other, as a pair
    of NUFFTs for each and as one convolution; 0 and 0 where a block does not hold a
    line of all of them (``cost::segments_stacked``)."""
    from . import _choices, _nufft, _runtime, _schedules

    device, n = transform.traj.device, tuple(transform.spatial)
    long = _nufft._line_lengths(n, device)
    if _runtime.lines() is None or not _runtime.series_fits(max(long), images):
        return 0.0, 0.0
    card = _choices.machine(device)
    (coils, _, _), asked = transform._asked()
    of = card, coils, images, n
    grid = _schedules.gridded(*of, *asked)
    lines = _schedules.found(*of, long, real=False, has=("lines",))
    return grid.seconds, min(way.seconds for way in lines)


def _segments_together(encoding, b, c, form: str) -> LinearOperator | None:
    """``Segmented`` as one operator: the images times ``c`` are a stack
    through one coil loop and one transform (or two, with a wave), and ``b``
    adds them at every sample, with the basis over the frames where there is one.
    Which factors the segments share, and where ``b`` goes, is the compiler's to say
    (``_beside``)."""
    from . import _apply
    from ._algebra import _Block
    from ._beside import factors_beside
    from ._shape import Reshape

    count = int(b.shape[0])
    whole = b, c
    inner, b, c, left, right = _within_views(encoding, b, c)
    if left or right:
        one = _segments_together(inner, b, c, form)
        if one is not None:
            out = _product([*left, one, *right])
            # The entries of the samples are all there, whatever their order.
            behind = _product(right) if right else None
            if "_make_normal" in one.__dict__ or isinstance(one, _Block):
                out._make_normal = lambda: (
                    one.N if behind is None else behind.H @ one.N @ behind
                )
            return out
        b, c = whole
    if isinstance(encoding, _Block) and None not in (encoding.iaxis, encoding.oaxis):
        return _segments_of_blocks(encoding, b, c, form)
    if count == 1:  # nothing to put together: every factor counts as shared
        return None
    ndim = len(encoding.ishape)
    chain = written_out(encoding._factors())
    try:
        c = _each_whole(c, encoding.ishape)
    except RuntimeError:
        return None  # the chains say what does not fit
    samples = next((f for f in chain if isinstance(f, NUFFT)), None)
    if form == "auto":
        if samples is not None:
            # A coefficient of a basis takes part as a segment does.
            voxels = math.prod(samples.spatial)
            images = count * math.prod(encoding.ishape) // voxels
            sizes = math.prod(samples.samples), voxels, samples.traj.shape[-1]
            device = samples.traj.device
            room, card = _stream.budget(device), device.type == "cuda"
            both = _segments_by_score(samples, images) if card else (0.0, 0.0)
            if not extension().segments_stacked(images, *sizes, room, card, *both):
                return None
        else:
            largest = max(math.prod(f.oshape) for f in chain)
            device = _of_maps(chain) or b.device
            room = _stream.budget(device)
            # Samples picked one by one: not measured on a card.
            card = device.type == "cuda" and not isinstance(chain[0], Sampled)
            if not extension().segments_in_cache(count, largest, room, card):
                return None
    if isinstance(chain[0], Sampled):
        return _segments_at_positions(chain, b, c)
    if samples is not None:
        device = samples.traj.device
    else:  # an image laid out anew, or its phase, may come before the maps
        device = _of_maps(chain)
        if device is None:
            return None
    b, c = b.to(device), c.to(device)
    while samples and b.dim() - 1 > len(samples.samples) and b.shape[1] == 1:
        b = b.squeeze(1)  # alike for every coil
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


def _segments_at_positions(chain, b, c) -> LinearOperator | None:
    """Segments of samples at places of the grid, ``c`` over the image: as sets of maps
    with phases of their own that share their maps; None where the samples are of images
    without a basis over them."""
    from ._beside import _repeated, more_images

    S, *middle, C = chain
    ndim, count = len(S.spatial), len(b)
    if not isinstance(C, Coils | _coils.CoilKernels) or S.adjoint or live(S):
        return None
    if len(S.batch) != 1 and S.batch[1:] != (1,):
        return None
    # (terms, frames, shots, *readout), with one entry where they are alike.
    behind = tuple(S.oshape[len(S.batch) :])
    phase = b
    while phase.dim() - 1 > len(behind) and phase.shape[1] == 1:
        phase = phase.squeeze(1)
    if phase.dim() - 1 > len(behind):
        return None  # one of its own for every coil
    phase = _once(_each_whole(phase, behind), 1).to(S._made, torch.complex64)
    made = more_images([*middle, C], count, ndim)
    if made is None:
        return None
    *middle, C = made
    lay, by = _repeated(tuple(c.shape[1:]), ndim, count, c.to(S._made))
    E = _added_at_positions(
        _product(middle), C, lay, S.positions, S.weights, phase, S.basis
    )
    out = E @ by
    if out.oshape != chain[0].oshape:
        return None
    out._make_normal = lambda: by.H @ E.N @ by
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


@noted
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

    Over ``Sense(maps, traj=...)``, with ``b`` along one coil's samples and
    ``c`` along the voxels, the sum is one operator (bartorch
    ``_SegmentedSense`` and ``contracted``, src/bartorch/linop/_mri.py): ``c``
    expands the image to one image per segment, ``b`` is a basis along the
    samples, and the normal operator is the Toeplitz one with a function per
    pair of segments, upper triangle only, instead of two transforms per
    segment and coil.  A temporal basis of the encoding becomes part of that
    basis: coefficients and segments together.  Otherwise the result is the
    sum of the ``L`` chains.

    Over ``Sense(maps, mask=...)`` and ``positions`` the segments likewise go
    through one coil loop and one transform, ``b`` adding them at every
    sample; by default only while that stack of images is small
    (``cost::segments_in_cache``).  Frames or contrasts that each have maps or a
    trajectory of their own have their segments each by themselves.

    Over an encoding with a basis over the frames, with ``b`` that depends on the frame
    alone, it is the encoding with a few more coefficients behind a small matrix for
    every voxel (``_voxel_basis.py``).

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
    if form != "chains":
        own = _voxel_basis.of_segments(encoding, b, c)
        if own is not None:
            return own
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


@noted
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

    Where the encoding has a basis over the frames and the time is that of the frame
    alone (echoes, ``(frames, 1, ...)``), it is the encoding with a few more
    coefficients behind a small matrix for every voxel (``_voxel_basis.py``), within
    ``tolerance``.

    Else it is approximated by time segments, ``sum_l diag(b_l) E diag(c_l)``
    (see ``Segmented``): as few as keep the phase of every voxel and sample
    within ``tolerance``.  With ``segments`` given, or ``method`` "mti" or "mfi",
    the factors are fitted by ``mri-nufft`` (``pip install mri-nufft``) over 1024
    bins of the field map, as in bartorch's ``FieldCorrected``
    (src/bartorch/linop/_mri.py).  Or they are given as ``coefficients=(b, c)``.

    A ``field_map`` that requires a gradient gets one, whichever way was taken: that of
    the exact phase, for one more run of the encoding.
    """
    if coefficients is not None:
        b, c = coefficients
        return Segmented(encoding, b, c)
    if field_map is None or readout_time is None:
        raise ValueError("give a field map and readout times, or coefficients")
    no_gradient("FieldCorrected", readout_time=torch.as_tensor(readout_time))
    encoding, real = _without_real_part(encoding)
    if real is not None:  # off resonance has a phase: before the imaginary part goes
        given = dict(mask=mask, segments=segments, method=method, tolerance=tolerance)
        return FieldCorrected(encoding, field_map, readout_time, **given) @ real
    if recorded(field_map):
        given = dict(mask=mask, segments=segments, method=method, tolerance=tolerance)
        still = FieldCorrected(encoding, constant(field_map), readout_time, **given)
        if mask is not None:  # what is outside is not read
            on = torch.as_tensor(mask).to(field_map.device) != 0
            field_map = torch.where(on, field_map, 0.0)
        return off_resonance(still, field_map, torch.as_tensor(readout_time))
    if segments == -1 and method == "svd":
        own = _voxel_basis.of_field(encoding, field_map, readout_time, mask, tolerance)
        if own is not None:
            return own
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
    maps,
    image_shape,
    mask,
    traj,
    weights,
    storage,
    phase,
    nufft,
    basis=None,
    positions=None,
    flat=False,
):
    """``Sense`` with several sets of maps: see ``sets`` and ``slice_phase``.  ``flat``:
    ``positions`` are one number each (``places``).

    bartorch contracts the sets inside its coil loop (src/bartorch/linop/
    _sense.py, the MAPS dimension; ``_slice_layout`` in _mri.py for the phase
    per set).  Here the contraction is an operator the compiler has: a
    matrix per voxel from the sets to the coils (``Mix``), before the
    transform, so the transform sees the coils and not coils times sets.
    Phases that only move the slices by whole places leave it at that
    (``_moved``).  With others the sets go through the transform apart, and the
    matrix that adds them is one row of phases per sample.

    With a basis the image is ``(sets, coefficients, *spatial)``: the same
    matrix per voxel serves every coefficient, and what follows is the
    subspace encoding of the coils, so its normal keeps the packed function
    (Cartesian) or the Toeplitz sets with the maps of every set inside.  With
    phases as well, the matrix of the samples is over sets and coefficients
    together (``_phases_and_basis``).
    """
    from ._shape import Reshape

    if traj is not None:
        # Gridding holds the coil images here, as no step takes maps of several
        # sets into the transform: only where it is asked for.
        nufft.setdefault("toeplitz", True)
    count, coils, spatial = maps.shape[0], maps.shape[1], tuple(maps.shape[2:])
    lead = () if basis is None else (int(basis.shape[0]),)
    image = (count, *lead, *spatial)
    if image_shape is not None and tuple(image_shape) != image:
        raise ValueError(
            f"with {count} sets the image is {image}, not {tuple(image_shape)}"
        )
    if traj is not None and (mask is not None or positions is not None):
        raise ValueError("a trajectory takes weights, not a mask")
    if positions is not None and (mask is not None or nufft):
        raise ValueError("positions take weights, not a mask or NUFFT options")
    if traj is None and (nufft or (weights is not None and positions is None)):
        raise ValueError("weights and NUFFT options go with a trajectory")
    if basis is not None and basis.dim() != 2:
        raise ValueError(f"a basis is (coefficients, frames), not {tuple(basis.shape)}")
    full = (coils, *lead, *spatial)
    axes = range(len(full) - len(spatial), len(full))
    nufft.pop("stack", None)
    if positions is not None:
        positions = torch.as_tensor(positions).to(maps.device)
    if phase is not None:
        sizes = () if basis is None else (int(basis.shape[1]),)
        sampling = next((v for v in (mask, traj, positions) if v is not None), None)
        whole = traj is None and positions is None
        given = sampling, whole, positions, count, spatial
        phase = _phase_of(phase, maps, sizes, *given, flat)
        if whole and not _lines_on_a_card(maps, mask, phase, basis):
            moved = _moved(maps, mask, phase, basis)
            if moved is not None:
                maps, there = moved
                E = _with_sets(maps, None, mask, None, None, storage, None, {}, basis)
                return E @ there
    by_coil = maps.transpose(0, 1).contiguous()  # (coils, sets, *spatial)
    if phase is None:
        M = Mix(by_coil, image, axis=0)
        if traj is not None:
            return NUFFT(traj, full, weights=weights, basis=basis, **nufft) @ M
        A = FFT(full, axes=axes) @ M
        if positions is not None:
            how = dict(ndim=len(spatial), weights=weights, basis=basis, flat=flat)
            return Sampled(positions, full, **how) @ A
        if basis is not None:
            A = Mix(basis.T, full, axis=1) @ A
        return A if mask is None else Sampling(mask, A.oshape) @ A
    if positions is not None:
        if not flat:
            given = by_coil, positions, weights, phase, basis, storage
            return _phases_at_positions(*given)
        n, onto = len(sizes), (coils, *positions.shape)
        phase = phase.reshape(*phase.shape, *(1,) * (len(onto) - phase.dim()))
        phase = phase.expand(*phase.shape[: 1 + n], *onto[1 + n :]).flatten(1 + n)
        if weights is not None:
            weights = weights.flatten(n)
        given = by_coil, _by_axis(positions.flatten(n), spatial), weights, phase
        E = _phases_at_positions(*given, basis, storage)
        whole = Reshape(onto, E.oshape) @ E
        whole._make_normal = lambda: E.N
        return whole
    if basis is not None:
        given = by_coil, mask, traj, weights, storage, phase, nufft, basis
        return _phases_and_basis(*given)
    if traj is not None:
        # Non-Cartesian: the phases are a basis along the samples, one
        # coefficient per set, as the segments of ``Segmented`` are (bartorch
        # ``_nufft_contraction``, src/bartorch/linop/_mri.py).  The normal is
        # then a function per pair of sets.
        C = Coils(by_coil, image, storage=storage)
        F = NUFFT(traj, C.oshape, weights=weights, basis=phase.contiguous(), **nufft)
        return F @ C
    # The sets are added by a matrix of one row, which leaves an axis of
    # length one where they were; everything up to there is one kernel, and
    # dropping the axis moves nothing.
    inner = _slices(by_coil, image, mask, phase, storage)
    A = Reshape(full, inner.oshape) @ inner
    if mask is not None and len(spatial) == 2:
        lay = Reshape((count, 1, *spatial), image)

        def normal():
            given = maps, torch.as_tensor(mask)[None], phase[None], None, storage
            one = _slices_in_one_pass(*given)
            return None if one is None else lay.H @ one @ lay

        A._make_normal = normal
    return A


def _by_axis(places, spatial) -> torch.Tensor:
    """Places given as one number each, as an index along every axis; -1 stays."""
    at, left = [], places
    for n in reversed(spatial):
        at.insert(0, torch.where(places < 0, places, left % n))
        left = left.div(n, rounding_mode="floor")
    return torch.stack(at, -1)


def _phase_of(
    phase,
    like,
    sizes,
    sampling,
    whole: bool,
    positions,
    count: int,
    spatial,
    flat=False,
) -> torch.Tensor:
    """The phases of the sets as ``(sets, *axes, ...)``: ``axes`` are as long as
    ``sizes`` or of length one, and behind them are those of the grid (``whole``: all of
    them, some of length one) or the leading ones of the samples."""
    phase = torch.as_tensor(phase).to(like.device).to(torch.complex64)
    given, n = tuple(phase.shape[1:]), len(sizes)
    behind = tuple(spatial)
    if not whole:
        behind = tuple(sampling.shape[n:] if flat else sampling.shape[n:-1])
        if positions is not None and not flat:
            behind += tuple(spatial[positions.shape[-1] :])

    def alike(some, all_of) -> bool:
        return all(p in (1, q) for p, q in zip(some, all_of, strict=True))

    if phase.shape[0] == count and whole:
        if len(given) <= len(behind):  # the same for every entry of the axes
            given = (*(1,) * (n + len(behind) - len(given)), *given)
        if len(given) == n + len(behind) and alike(given, (*sizes, *behind)):
            return phase.reshape(count, *given)
    elif phase.shape[0] == count:
        own = given[n:]
        if len(given) >= n and alike(given[:n], sizes) and own == behind[: len(own)]:
            return phase
        if given == behind[: len(given)]:
            return phase.reshape(count, *(1,) * n, *given)
    along = f"a grid of {behind}" if whole else f"samples {behind}"
    raise ValueError(
        f"a phase per set along the samples is ({count}, [*{sizes},] ...) over "
        f"{along}, not {tuple(phase.shape)}"
    )


def _lines_on_a_card(maps, mask, phase, basis) -> bool:
    """Whether a card's kernel takes whole lines of slices excited together in one pass:
    faster than moving them (``_moved``).  A40, 4 slices of 256^2, 2 coefficients, 16
    coils: 0.49 ms, 4 MiB for 1.06 ms, 9 MiB."""
    from . import _layout

    if maps.device.type != "cuda" or maps.dim() != 4 or mask is None:
        return False
    count, coils, *spatial = maps.shape
    rank = 1 if basis is None else len(basis)
    return _layout.takes_with_basis(
        coils, (count * rank, 1, *spatial), maps.device
    ) and all(w.shape[-1] == 1 or _layout._same(w, w.dim() - 1) for w in (mask, phase))


def _moved(maps, mask, phase, basis):
    """Phases of the sets that move each by a whole number of places, as the maps
    moved with the images and the operator that moves the images; else None.  Then the
    sets add up in front of the transform, which is made for the coils and not for the
    coils of every set.  4 CPU cores, 4 slices of 256^2 with 16 coils and random lines:
    the normal operator 5.1 ms for 12.1, the operator 1.4 for 5.0.

    A regular pattern of lines takes shorter transforms with the sets apart
    (``_lattice._bands``), and stays as it is.
    """
    from ._algebra import _Block
    from ._lattice import read
    from ._shape import Roll

    learned = phase.requires_grad or _asks_gradient(mask)
    if learned or (basis is not None and phase.shape[1] > 1):
        return None
    spatial = tuple(maps.shape[2:])
    phase = phase.reshape(phase.shape[0], *phase.shape[-len(spatial) :])
    taken = None
    if mask is not None:
        taken = torch.as_tensor(mask).to(phase.device) != 0
        taken = taken.reshape(-1, *taken.shape[-len(spatial) :]).any(0)
        for d in range(taken.dim()):  # a mask written out along whole lines
            one = taken.narrow(d, 0, 1)
            taken = one if bool((taken == one).all()) else taken
        line = [d for d, n in enumerate(taken.shape) if n > 1]
        if basis is None and len(line) == 1 and phase[0].numel() == taken.numel():
            if read(taken.reshape(1, -1).float()) is not None:
                return None
        # Only the samples there are have to have the phase, along the axes it has.
        for d, n in enumerate(phase.shape[1:]):
            if n == 1:
                taken = taken.any(d, keepdim=True)
        phase = phase * taken
    found = _whole_places(phase, taken, spatial)
    if found is None:
        return None
    shifts, turns = found
    dims = tuple(range(1, 1 + len(spatial)))
    moved = [
        torch.roll(m, by, dims) * t
        for m, by, t in zip(maps, shifts, turns, strict=True)
    ]
    shape = (*(() if basis is None else (basis.shape[0],)), *spatial)
    each = []
    for by in shifts:
        one = None
        for d, r in enumerate(by):
            if r or (one is None and d + 1 == len(spatial)):
                R = Roll(shape, r, d - len(spatial))
                one = R if one is None else R @ one
        each.append((1.0, one))
    return torch.stack(moved), _Block(each, 0, 0, True, True)


def _whole_places(phase, taken, spatial):
    """Of phases ``(sets, *grid)``, zero where ``taken`` is, how many places each moves
    its image by and the phase that is left, or None.  A linear phase is one point in
    the transform."""
    grid = tuple(phase.shape[1:])
    many = math.prod(grid) if taken is None else int(taken.expand(grid).sum())
    if many == 0:
        return None
    dims = tuple(range(1, phase.dim()))
    peaks = torch.fft.ifftn(phase, dim=dims, norm="forward").reshape(len(phase), -1)
    size, at = peaks.abs().max(1)
    if bool(((size - many).abs() > 1e-4 * many).any()):
        return None
    at = torch.stack(torch.unravel_index(at.cpu(), grid), -1).tolist()
    shifts, turns, k = [], [], [torch.arange(n, dtype=torch.float64) for n in grid]
    for row, p in zip(phase, at, strict=True):
        line = 0
        for d, (r, n) in enumerate(zip(p, grid, strict=True)):
            cycles = (k[d] - n // 2) * r / n
            line = line + cycles.reshape(-1, *(1,) * (len(grid) - 1 - d))
        exact = torch.polar(torch.ones_like(line), -2 * math.pi * (line % 1))
        exact = exact.to(phase.dtype).to(phase.device)
        turn = (row * exact.conj()).sum() / many
        exact = exact * turn if taken is None else exact * turn * taken
        # What an angle of some hundred radians in single precision is off by.
        if bool((row - exact).abs().max() > 5e-5):
            return None
        shifts.append(tuple(p))
        turns.append(turn)
    return shifts, turns


def _served(by_coil, rank: int, storage, spatial=()) -> Coils:
    """The coils of ``(sets * rank, *spatial)`` images, ``rank`` of every set one behind
    the other, from maps ``(coils, sets, *spatial)``."""
    if rank > 1:
        return _coils.Served(by_coil, rank, storage, spatial)
    spatial = tuple(spatial) or by_coil.shape[2:]
    return Coils(by_coil, (by_coil.shape[1], *spatial), storage=storage)


def _grid(shape, spatial: int, transform=None) -> LinearOperator:
    """The transform of images ``(coils, sets, *spatial)`` to the samples' grid."""
    if transform is not None:
        return transform(shape)
    return FFT(shape, axes=range(len(shape) - spatial, len(shape)))


def _phases_and_basis(
    by_coil,
    mask,
    traj,
    weights,
    storage,
    phase,
    nufft,
    basis,
    transform=None,
    lines=None,
):
    """Sets of maps with phases of their own and a basis over the frames.  Set ``s`` and
    coefficient ``k`` are one image with its own weight at every sample, phase times
    basis, so the normal has one matrix over all of them.  (bartorch has no such
    form.)  ``transform``: in place of the Fourier transform (``_wave.Wave``);
    ``lines``: the normal from the coils and a matrix that is one along the readout,
    None where it does not make one."""
    from ._shape import Reshape

    coils, count, *spatial = by_coil.shape
    rank, frames = basis.shape
    basis = basis.to(by_coil.device, torch.complex64)
    lay = Reshape((count * rank, *spatial), (count, rank, *spatial))
    C = _served(by_coil, rank, storage)
    weight = basis.reshape(1, rank, frames, *(1,) * (phase.dim() - 2))
    if traj is not None:
        weight = (phase.unsqueeze(1) * weight).flatten(0, 1).contiguous()
        F = NUFFT(traj, C.oshape, weights=weights, basis=weight, **nufft)
        return F @ C @ lay
    F = _grid(C.oshape, len(spatial), transform)
    given = torch.ones((1,) * len(spatial), device=by_coil.device)
    if mask is not None:
        given = torch.as_tensor(mask).to(by_coil.device)
    given = given.reshape(*(1,) * (1 + len(spatial) - given.dim()), *given.shape)
    E = _sets_to_frames(count, rank, F.oshape, phase, given, basis) @ F @ C @ lay

    def normal():
        G = _across_sets(phase, given, basis)
        made = lines(C, G) if lines is not None and G.shape[-1] == 1 else None
        if made is not None:
            return lay.H @ made @ lay
        G = G.expand(-1, *F.oshape[2:])
        return lay.H @ C.H @ F.H @ Mix(G, F.oshape, axis=1, packed=True) @ F @ C @ lay

    if count * rank < 4 * frames and not (
        recorded(phase, basis) or _asks_gradient(mask)
    ):
        E._make_normal = normal
    return E


def _slices_in_one_pass(maps, masks, phases, basis, storage) -> LinearOperator | None:
    """The normal operator of items (frames, contrasts) of slices excited together,
    ``(sets * coefficients, items, y, x)``, where the pattern and the phases are alike
    along the readout and one kernel takes it (``_layout.series``); else None.
    Regular lines without a basis take shorter transforms instead (``_lattice``).
    ``masks``: ``(items, [frames,] ...)``, ``phases``: ``(items, sets, [frames,] ...)``.
    """
    from . import _lattice, _layout

    if (
        recorded(phases)
        or _asks_gradient(masks)
        or (basis is not None and recorded(basis))
    ):
        return None
    count, by_coil = len(masks), maps.transpose(0, 1)
    alone = basis is None
    if alone:
        basis = torch.ones(1, 1)
        masks, phases = masks.unsqueeze(1), phases.unsqueeze(2)
    coils, sets, ny, nx = by_coil.shape
    image = (sets * len(basis), count, ny, nx)
    if not _layout.takes_with_basis(coils, image, maps.device):
        return None
    masks = masks.reshape(*masks.shape[:2], *(1,) * (4 - masks.dim()), *masks.shape[2:])
    for w in (masks, phases):
        if w.shape[-1] != 1 and not _layout._same(w, w.dim() - 1):
            return None
    if alone and all(
        _lattice.read(m[0, :, 0].expand(ny)[None]) is not None for m in masks
    ):
        return None  # regular lines: shorter transforms
    basis = basis.to(maps.device, torch.complex64)
    masks, phases = masks[..., :1].to(maps.device), phases[..., :1]
    G = [_across_sets(p, m, basis) for p, m in zip(phases, masks, strict=True)]
    G = torch.stack([g.expand(-1, ny, 1) for g in G], 1).expand(-1, -1, -1, nx)
    # The items share their maps.
    C = _served(by_coil.unsqueeze(2), len(basis), storage, image[1:])
    F = FFT(C.oshape, axes=(3, 4))
    return C.H @ F.H @ Mix(G, F.oshape, axis=1, packed=True) @ F @ C


def _sets_to_frames(count, rank, shape, phase, mask, basis) -> LinearOperator:
    """The spectra ``(coils, sets * rank, *spatial)`` to those of the frames."""
    from ._shape import Reshape

    coils, _, *spatial = shape
    frames = basis.shape[1]
    grid = [max(a, b) for a, b in zip(phase.shape[2:], mask.shape[1:], strict=True)]
    whole = (coils, frames, *spatial)
    basis = basis.contiguous()
    if math.prod(grid) * spatial[-1] <= math.prod(spatial):  # alike along the readout
        table = (phase * mask).unsqueeze(1)
        table = table * basis.reshape(1, rank, frames, *(1,) * len(spatial))
        table = table.flatten(0, 1).transpose(0, 1)
        return Mix(table.expand(frames, count * rank, *spatial), shape, axis=1)
    each = (coils, count, frames, *spatial)
    # Places in two axes, as no kernel has more.
    apart = (coils, count, rank, math.prod(spatial[:-1]), spatial[-1])
    M = Mix(basis.T, apart, axis=2)
    A = Reshape(each, M.oshape) @ M @ Reshape(apart, shape)
    return Sampling(mask, whole) @ _sum_of_sets(phase.expand(each[1:]), each) @ A


def _sum_of_sets(phase, shape) -> LinearOperator:
    """``(coils, sets, ...)`` to ``(coils, ...)``: the sets times their phases."""
    from ._shape import Reshape

    coils, count, *rest = shape
    lay = Reshape((coils, count, math.prod(rest[:-1]), rest[-1]), shape)
    add = Mix(phase.reshape(1, *lay.oshape[1:]), lay.oshape, axis=1)
    return Reshape((coils, *rest), add.oshape) @ add @ lay


def _across_sets(phase, mask, basis) -> torch.Tensor:
    """The packed matrix over sets and coefficients of the normal operator at every
    sample, ``(entries, *spatial)`` with ones where all is alike."""
    power = mask.abs().to(torch.float32) ** 2
    out = 0
    for f in range(basis.shape[1]):
        out = out + _pairs(phase, basis, f) * power[min(f, len(power) - 1)]
    return out


def _pairs(phase, basis, frame: int) -> torch.Tensor:
    """What frame ``frame`` adds to the packed matrix of ``_across_sets``."""
    p = phase[:, min(frame, phase.shape[1] - 1)]
    row = p.unsqueeze(1) * basis[:, frame].reshape(1, -1, *(1,) * (p.dim() - 1))
    row = row.flatten(0, 1)
    pairs = ((a, b) for b in range(len(row)) for a in range(b + 1))
    i, j = map(list, zip(*pairs, strict=True))
    return row[i].conj() * row[j]


def _phases_at_positions(
    by_coil, positions, weights, phase, basis, storage, transform=None, lines=None
):
    """Sets of maps with phases of their own, sampled at places of the grid
    (``_added_at_positions``)."""
    from ._shape import Reshape

    coils, count, *spatial = by_coil.shape
    lead = () if basis is None else (basis.shape[0],)
    rank = math.prod(lead)
    lay = Reshape((count * rank, *spatial), (count, *lead, *spatial))
    C = _served(by_coil, rank, storage)
    F = _grid(C.oshape, len(spatial), transform)
    return _added_at_positions(F, C, lay, positions, weights, phase, basis, lines)


def _added_at_positions(F, C, lay, positions, weights, phase, basis, lines=None):
    """Images ``(count, [coefficients,] *spatial)``, as ``lay`` has them for the coils
    ``C`` and the transform ``F``, sampled at places of the grid: the samples of every
    one of ``count``, times its ``phase``, added up.  The normal has a matrix over them
    and the coefficients at every place, summed from the samples once
    (``Sampled._normal``)."""
    from ._shape import Reshape

    coils, count, spatial = C.oshape[0], len(phase), F.oshape[2:]
    lead = () if basis is None else (basis.shape[0],)
    rank = math.prod(lead)
    apart = (coils, count, *lead, *spatial)
    how = dict(ndim=len(spatial), weights=weights, basis=basis)
    S = Sampled(positions, apart, **how)
    samples = S.oshape[2:]
    row = phase.reshape(*phase.shape, *(1,) * (len(samples) - phase.dim() + 1))
    add = _sum_of_sets(row.expand(count, *samples), S.oshape)
    E = add @ S @ Reshape(apart, F.oshape)

    def normal():
        B = torch.ones(1, 1) if basis is None else basis
        # (sets, frames, shots, *readout) and the same for places and weights.
        across = phase.reshape(count, *(1,) * (not lead), *phase.shape[1:])
        at = positions.reshape(B.shape[1], -1, positions.shape[-1])
        size = None if weights is None else weights.reshape(at.shape[:2])
        d = at.shape[-1]
        short = across.shape[2:] or (1,)
        across = across.reshape(*across.shape[:2], *short)
        across = across.reshape(
            *across.shape, *(1,) * (1 + len(spatial) - d - len(short))
        )
        B = B.to(phase.device, torch.complex64)
        grid = (*spatial[:d], *across.shape[3:])
        n = count * rank
        out = torch.zeros(n * (n + 1) // 2, *grid, dtype=B.dtype, device=B.device)
        flat = out.reshape(len(out), math.prod(spatial[:d]), *grid[d:])
        for f, p in enumerate(at):
            kept = p[:, 0] >= 0
            place = 0
            for a in range(d):
                place = place * spatial[a] + p[:, a]
            each = _pairs(across, B, f).expand(-1, len(p), *grid[d:])
            if size is not None:
                each = each * (size[f].abs() ** 2).reshape(-1, *(1,) * len(grid[d:]))
            flat.index_add_(1, place[kept].long(), each[:, kept])
        made = lines(C, out) if lines is not None and out.shape[-1] == 1 else None
        if made is not None:
            return lay.H @ made @ lay
        G = Mix(out.expand(-1, *spatial), F.oshape, axis=1, packed=True)
        return lay.H @ C.H @ F.H @ G @ F @ C @ lay

    whole = E @ F @ C @ lay
    if not recorded(phase, *(v for v in (weights, basis) if v is not None)):
        whole._make_normal = normal
    return whole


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
