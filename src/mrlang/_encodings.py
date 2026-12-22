"""Ready-made encodings: the usual products, under one name.

They return ordinary products of the elementary operators, so everything that
works on those (``.H``, ``.N``, ``@``, ``plan()``) works on them.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ._linop import FFT, Coils, LinearOperator, Mix, Sampling
from ._nufft import NUFFT
from ._sampled import Sampled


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
    storage : ``torch.bfloat16``, optional
        Keeps the maps in half the memory; see ``Multiply``.
    **nufft
        Further options of ``NUFFT`` (``tolerance``, ``toeplitz``, ...).
        ``stack=False`` keeps a stack of stars or spirals as the 3-D
        transform it was given as.
    """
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
    if basis is not None and basis.dim() != 2:
        raise ValueError(f"a basis is (coefficients, frames), not {tuple(basis.shape)}")
    if image_shape is None:
        image_shape = spatial if basis is None else (basis.shape[0], *spatial)
    image_shape = tuple(image_shape)
    if image_shape[-len(spatial) :] != spatial:
        raise ValueError(f"maps over {spatial} do not cover an image of {image_shape}")
    if basis is not None and image_shape != (basis.shape[0], *spatial):
        raise ValueError(
            f"with {basis.shape[0]} coefficients the image is {(basis.shape[0], *spatial)}, "  # noqa: E501
            f"not {image_shape}"
        )
    C = Coils(maps, image_shape, storage=storage)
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
        nufft.pop("stack", None)
        return NUFFT(traj, C.oshape, weights=weights, basis=basis, **nufft) @ C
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


def _over_axes(
    maps, image_shape, mask, traj, weights, bases, storage, positions, nufft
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
    if traj is not None and count > 1:
        from ._nufft import share_the_card

        E._why = share_the_card([b._factors()[0] for b in blocks], traj.device)
    # The image as (items, coefficients, *spatial), and the samples back as
    # (coils, *axes, *samples).
    order = (*items, *kept, *range(n, len(shape)))
    P = Permute(shape, order)
    lead = (count,) if count > 1 else ()
    E = E @ Reshape((*lead, *inner), P.oshape) @ P
    coils, tail = blocks[0].oshape[0], blocks[0].oshape[1 + bool(kept) :]
    laid = (*(sizes[j] for j in items), coils, *(sizes[j] for j in kept), *tail)
    R = Reshape(laid, E.oshape)
    back = [0] * n
    for place, j in enumerate(items):
        back[j] = place
    for place, j in enumerate(kept):
        back[j] = len(items) + 1 + place
    out = (len(items), *back, *range(n + 1, len(laid)))
    return Permute(laid, out) @ R @ E


#: How far a stack's kz may lie from a whole position of the image's grid
#: (bartorch's ``_on_grid``).
_ON_GRID = 1e-4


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
    if float((kz - per_shot).abs().max()) > _ON_GRID:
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
