"""Fits of whole volumes that begin on a smaller grid (``tools.coarse_to_fine``)."""

import copy
import math
from collections.abc import Callable, Sequence

import torch

from ._coils import _resize_centre
from ._encodings import DynamicNUFFT
from ._joint import JointCoils
from ._model import irgnm
from ._nlop import NonlinearOperator
from ._precond import Voxelwise
from .priors import Parts


def _centre(y: torch.Tensor, traj: torch.Tensor, share: Sequence[float]):
    """The samples in the ellipsoid that holds ``share`` of the width of k-space."""
    out = torch.zeros(traj.shape[:-1], device=traj.device)
    for axis, half in enumerate(share):
        out.addcmul_(traj[..., axis], traj[..., axis], value=half**-2)
    near = out < 1 - 1e-4  # one side of the edge for all spokes, however rounded
    count = near.sum(1)
    if int(count.min()) != int(count.max()):
        raise ValueError(
            "the images have between "
            f"{int(count.min())} and {int(count.max())} samples on the smaller grid: "
            "coarse_to_fine needs the same number in each"
        )
    few = y.new_empty(y.shape[0], traj.shape[0], int(count[0]))
    for into, coil in zip(few, y, strict=True):
        into.copy_(coil[near].view_as(into))
    return few, traj[near].view(*few.shape[1:], -1).contiguous()


def _resized(v: torch.Tensor, spatial: Sequence[int]) -> torch.Tensor:
    """One map on another grid over the same field of view: the centre of its
    k-space on a smaller one, linear between the points on a larger one."""
    for axis, (n, m) in enumerate(zip(v.shape, spatial, strict=True)):
        if m < n:
            k = torch.fft.ifftshift(v, axis)
            k = torch.fft.fftshift(torch.fft.fft(k, dim=axis), axis)
            k = torch.fft.ifftshift(_resize_centre(k, axis, m), axis)
            v = torch.fft.fftshift(torch.fft.ifft(k, dim=axis), axis) * (m / n)
        elif m > n:
            at = (torch.arange(m, device=v.device) - m // 2) * (n / m) + n // 2
            low = at.floor().long().clamp(0, n - 1)
            part = (at - low).view(-1, *(1,) * (v.dim() - 1 - axis)).to(v)
            high = (low + 1).clamp(max=n - 1)
            v = torch.lerp(v.index_select(axis, low), v.index_select(axis, high), part)
    return v


def _carried(x: torch.Tensor, G: JointCoils, to: JointCoils) -> torch.Tensor:
    """The unknowns ``x`` of ``G`` for another grid."""
    out = torch.zeros(to.ishape, dtype=x.dtype, device=x.device)
    for k in range(G.maps):
        out[k] = _resized(x[k], to.ishape[1:])
    c, into = G.coefficients(x), to.coefficients(out)
    for axis in range(1, c.dim()):
        c = _resize_centre(c, axis, into.shape[axis])
    # From one unitary transform to the other.
    grown = math.prod(to.ishape[1:]) / math.prod(G.ishape[1:])
    into.copy_(c).mul_(math.sqrt(grown))
    return out


def coarse_to_fine(
    G: JointCoils,
    y: torch.Tensor,
    traj: torch.Tensor,
    x0: torch.Tensor,
    model: Callable[[tuple[int, ...]], NonlinearOperator],
    steps: Sequence[int] = (5, 1),
    *,
    weight: float = 1.0,
    encoding: dict | None = None,
    prior=None,
    ridge: float = 1.0,
    **settings,
) -> torch.Tensor:
    """The fit ``mr.irgnm(weight * (mr.DynamicNUFFT(traj, G.oshape) @ G), y, x0)`` of
    parameter maps and coils, its first Gauss-Newton steps on smaller grids.

    ``steps`` says how many on each: the last number on the grid of ``G``, the ones
    before on half the side of the next, from the samples at the centre of k-space.
    A step on half the side of a volume costs an eighth.  ``(6,)`` is ``irgnm``.

    The unknowns, ``G``'s in ``x0`` and in what is returned, are the same on every
    grid: the coils stay as smooth, and data and encoding are scaled so that prior
    and regularization weigh as much against them.  ``model(spatial)`` makes
    ``G.model`` on a grid.  Start with coils on the full scan (:func:`nlinv`): the
    fit itself hardly moves them.

    ``prior`` is of the maps alone and ``ridge`` the Tikhonov weight of the coils;
    maps have none under a prior.  ``encoding`` are options of ``DynamicNUFFT``, the
    rest settings of ``irgnm``, whose steps count on from grid to grid.  ``precond``
    may be a list, one for each grid or a list for each of its steps.

    A Bloch T1 and T2 fit at 192^3 on an A40: ``(6,)`` 147 s, ``(5, 1)`` 44 s, equally
    far from the truth (within 0.4 points in every tissue), the same 5.0 GiB.  A T1 fit
    by ``fista``: ``(4,)`` 202 s, ``(3, 1)`` 104 s, the same maps.  Exactness is cheap
    on the smaller grid, and only its last step needs it, after which one step of
    little work ends the fit: with ::

        rough, exact = mr.Voxelwise(iters=5), mr.Voxelwise(iters=20)
        precond = [[rough] * 4 + [exact], mr.Voxelwise(iters=1, cg_iters=4)]

    these take 40 and 37 s, with errors 9 to 25 % smaller than by ``mr.Voxelwise()``
    alone.  Not for objects a few voxels of the smaller grid wide: at 64^3 a T2 of
    200 ms in a small ball came out 12 % high.
    """
    steps, spatial = [int(v) for v in steps], tuple(G.ishape[1:])
    if not steps or min(steps) < 0:
        raise ValueError(f"steps are Newton steps on each grid, not {steps}")
    halvings = len(steps) - 1
    if any(n % 2**halvings or n < 2 ** (halvings + 2) for n in spatial):
        raise ValueError(f"{spatial} cannot be halved {halvings} times")
    if "xref" in settings:
        raise ValueError("coarse_to_fine pulls towards zero: xref is not supported")
    x, last = x0, G
    for k, iters in enumerate(steps):
        part = 2 ** (halvings - k)
        side = tuple(n // part for n in spatial)
        if part == 1:
            here, ys, ks, w = G, y, traj, weight
        else:
            here = JointCoils(model(side), G.coils, G.smooth.on_grid(side))
            ys, ks = _centre(y, traj, [n / 2 for n in side])
            # As dense a normal operator as on the full grid, and images as large
            # under a unitary transform of fewer points.
            share = part ** -len(spatial)
            w = weight * math.sqrt(share * traj.shape[1] / ks.shape[1])
            ys.mul_(w / weight * math.sqrt(share))
        if here is not last:
            x, last = _carried(x, last, here), here
        how = dict(settings)
        if prior is not None:
            how["prior"] = Parts((G.maps, prior), (here.pages, None))
            pulls = [0.0] * G.maps + [float(ridge)] * here.pages
            how["ridge"] = torch.tensor(pulls).view(-1, *(1,) * len(spatial))
        F = w * (DynamicNUFFT(ks, here.oshape, **(encoding or {})) @ here)
        ways = how.pop("precond", None)
        ways = ways[k] if isinstance(ways, list | tuple) else ways
        # One for all steps on this grid, or one for each.
        ways = ways if isinstance(ways, list | tuple) else [ways]
        if len(ways) not in (1, iters):
            raise ValueError(f"{len(ways)} preconditioners for {iters} steps")
        for i, way in enumerate(ways):
            if part > 1 and isinstance(way, Voxelwise):
                way = copy.copy(way)
                way.last = 0  # that is for the end of the fit
            count, first = iters if len(ways) == 1 else 1, sum(steps[:k]) + i
            x = irgnm(F, ys, x, iters=count, first=first, precond=way, **how)
        del F, ys, ks
    return x
