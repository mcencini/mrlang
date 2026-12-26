"""iGROG: non-Cartesian samples moved to the grid, for :mod:`mrlang.tools`.

A port of bartorch's (src/bartorch/tools/_igrog.py; the kernels in
runtime/igrog.h) and of the calibration that mri2qmap-bartorch takes from the
scan itself (``calibration`` in its src/mri2qmap/encoding.py).  The kernels
and so the samples are theirs; less is held on the way, see runtime/igrog.h.
"""

from __future__ import annotations

import ctypes
import dataclasses
import math
from collections.abc import Sequence

import torch

from ._linop import FFT
from ._nufft import NUFFT

MAX_SOURCES = 16  # runtime/igrog.h


@dataclasses.dataclass(frozen=True)
class Gridded:
    """What :func:`igrog` made of the samples, laid out as they were."""

    #: ``(coils, *samples)``; zero where a sample lies off the grid.
    samples: torch.Tensor
    #: The grid point of every sample, ``(*samples,)`` in 32 bits: its place
    #: with the image's last axis fastest, or -1 off the grid.
    places: torch.Tensor
    #: What its kernel does to the variance of white noise, ``(*samples,)``.
    noise: torch.Tensor
    #: The grid, ``([z,] y, x)``.
    spatial: tuple[int, ...]

    def weights(self) -> torch.Tensor:
        """``1 / sqrt(noise)`` with a mean square of one, and zero off the
        grid: it evens out the noise of the moved samples (not its
        correlation).  Times the root of a density, if one is wanted."""
        inside = self.places >= 0
        w = self.noise.clamp(min=1e-12).rsqrt_().mul_(inside)
        power = float(torch.linalg.vector_norm(w, dtype=torch.float64))
        return w.mul_(math.sqrt(int(inside.sum())) / max(power, 1e-30))


class _Problem(ctypes.Structure):
    """``Problem`` of runtime/igrog.h."""

    _fields_ = [
        *[(n, ctypes.c_void_p) for n in ("table", "traj", "arc", "samples", "out")],
        *[(n, ctypes.c_void_p) for n in ("places", "noise", "status", "rows")],
        *[(n, ctypes.c_int64) for n in ("count", "coils", "sources", "repeats")],
        *[(n, ctypes.c_int64) for n in ("readouts", "length", "reach", "upsample")],
        ("axes", ctypes.c_int64),
        ("grid", ctypes.c_int64 * 3),
        *[(n, ctypes.c_float) for n in ("lam", "spacing")],
        ("few", ctypes.c_int32),
        ("at_once", ctypes.c_int32),
    ]


#: Read half of the nodes of the correlation's table (``run`` in runtime/igrog.h).  A
#: trial, for bench/gridding_accuracy.py: its interpolation error is 10 to 15 % larger.
_FEW = False
#: Runs of that table a thread of a card asks for at once: 1, 4 or 16; 0 for its choice.
_AT_ONCE = 0


def _table(calib: torch.Tensor, reach: int, upsample: int) -> torch.Tensor:
    """The coils' correlation ``Q(d) = sum_r m(r) m(r)^H exp(-2 pi i d r / n)``
    at displacements ``1 / upsample`` apart, ``(first, nodes[, nodes], C, C)``
    in complex64 with the trajectory's axes in order, from calibration k-space
    ``(C, [z,] y, x)``: bartorch's ``_correlation``.  Along the first axis from
    one node before zero, the rest being its adjoint, and written a plane at a
    time, so that the table is most of what is held."""
    coils, d = calib.shape[0], calib.dim() - 1
    axes = tuple(range(1, d + 1))
    m = torch.fft.ifftshift(calib.to(torch.complex128), dim=axes)
    m = torch.fft.fftshift(torch.fft.ifftn(m, dim=axes, norm="forward"), dim=axes)
    steps = torch.arange(-reach * upsample, reach * upsample + 1).double() / upsample
    first = torch.arange(-1, reach * upsample + 1).double() / upsample

    def turns(where, n):
        r = torch.arange(n, dtype=torch.float64) - n // 2
        T = torch.exp(-2j * math.pi * torch.outer(where, r) / n)
        return T.to(m.device)

    # The image's last axis is the trajectory's first.
    q = (m[:, None] * m[None].conj()).reshape(coils**2, *calib.shape[1:])
    q = torch.movedim(q @ turns(first, q.shape[-1]).T, -1, 0)  # (first, CC, [z,] y)
    if d == 3:
        q = q @ turns(steps, q.shape[-1]).T  # (first, CC, z, nodes)
        q = q.transpose(-1, -2)
    q = q.reshape(len(first), coils**2, -1, calib.shape[1])
    last = turns(steps, calib.shape[1]).T
    size = (len(first), q.shape[2], len(steps), coils**2)
    out = torch.empty(size, dtype=torch.complex64, device=m.device)
    for plane, into in zip(q, out, strict=True):
        into.copy_((plane @ last).permute(1, 2, 0))
    return out.reshape(len(first), *(len(steps),) * (d - 1), coils, coils)


def calibration(
    y: torch.Tensor,
    traj: torch.Tensor,
    size: int = 24,
    density: torch.Tensor | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """The centre of k-space on the grid, ``(coils, *(size,) * ndim)``, from
    the samples there: the gridding adjoint of those within the central
    ``size`` lines, as mri2qmap-bartorch calibrates iGROG on the scan itself.

    ``y`` is ``(coils, *samples)`` along ``traj``, ``(*samples, ndim)``, and
    ``density`` the samples' share of k-space, ``(*samples,)``; without one the
    grid is over-weighted where the samples crowd, at the centre of radial and
    spiral scans, which blurs what the kernels are made from.  For a contrast
    that changes over the scan, one calibration for each part of it.  Only the
    samples used go to ``device``, by default where ``y`` lies.
    """
    ndim, coils = traj.shape[-1], y.shape[0]
    near = traj.abs().amax(-1) < size / 2 - 0.5
    if not bool(near.any()):
        raise ValueError(f"no samples in the {size} central lines")
    grid = (coils, *(size,) * ndim)
    device = y.device if device is None else device
    part = y[:, near.to(y.device)].to(device, torch.complex64)
    if density is not None:
        part *= density.expand(near.shape)[near.to(density.device)].to(device)
    k = traj[near].to(device, torch.float32).contiguous()
    images = NUFFT(k, grid, toeplitz=False).H(part)
    return FFT(grid, axes=range(1, ndim + 1))(images)


def _lengths(traj: torch.Tensor) -> torch.Tensor:
    """The length along each readout ``(readouts, samples)``, in double."""
    step = torch.linalg.vector_norm(traj[:, 1:] - traj[:, :-1], dim=-1)
    out = torch.zeros(traj.shape[:-1], dtype=torch.float64, device=traj.device)
    torch.cumsum(step, 1, dtype=torch.float64, out=out[:, 1:])
    return out


def _run(kind: str, stream, **given) -> None:
    from ._runtime import card_hint, igrog_library

    lib = igrog_library(kind)
    if lib is None:
        raise RuntimeError(
            f"mrlang's iGROG library for {kind} is missing{card_hint(kind)} "
            "(in a source checkout, run tools/build_modules.py)"
        )
    given = {
        k: v.data_ptr() if isinstance(v, torch.Tensor) else v for k, v in given.items()
    }
    problem = _Problem(**given)
    last = () if kind == "cpu" else (ctypes.c_void_p(stream),)
    err = getattr(lib, f"mrlang_{kind}_igrog")(ctypes.byref(problem), *last)
    if kind == "cuda" and err:
        raise RuntimeError(
            "igrog: sources x coils do not fit a card's shared memory, or it "
            "refused the kernel; compress the coils or use device='cpu'"
        )


def _checked(status: torch.Tensor, limit: float) -> None:
    code, far = status.tolist()
    if code == 3:
        raise ValueError(
            f"sources lie {far / 1000:.2f} grid cells apart along an axis; the "
            f"kernels reach {limit:.2f} (reach=, and calibration lines to match)"
        )
    if code == 2:
        raise RuntimeError("igrog: a kernel's system is not definite; raise lam")
    if code:
        raise MemoryError("igrog: out of memory")


def igrog(
    y: torch.Tensor,
    traj: torch.Tensor,
    spatial: Sequence[int],
    calib: torch.Tensor | Sequence[torch.Tensor] | None = None,
    *,
    group: torch.Tensor | None = None,
    sources: int = 3,
    lam: float = 1e-3,
    spacing: float | None = 1.0,
    reach: int = 4,
    upsample: int = 8,
    device: torch.device | str | None = None,
    batch: int = 1 << 20,
    out: torch.Tensor | None = None,
) -> Gridded:
    """Non-Cartesian samples moved to their nearest grid points (iGROG).

    Every sample becomes one on the grid by a GRAPPA kernel over ``sources``
    samples of its readout in every coil.  iGROG (Abraham et al.,
    arXiv:2310.10823) learns the kernels; these are bartorch's, in closed form:
    the least-squares interpolator under the coils' correlation in ``calib``.
    The scan is then a Cartesian one, whose normal operator transforms the
    image's own grid once, where a trajectory's needs the work of a grid twice
    as large along every axis::

        g = tools.igrog(y, traj, shape, calib)
        w = g.weights()
        A = mr.Sense(coils, shape, places=g.places, weights=w)
        x = mr.cg(A.N, A.H(g.samples * w))

    With a temporal ``basis`` the frames are the first axis of the samples.

    **It is an approximation, and yours to choose**: nothing in mrlang does
    this by itself.  The kernels rest on what the coils see being what they
    were calibrated on.  On real data with signal from outside the field of
    view, artifacts were left unless the coils had been compressed with ROVir
    beforehand.  ``mr.Sense(coils, traj=...)``, without gridding, has no such
    condition and stays the default.

    Parameters
    ----------
    y : tensor ``(coils, *repeats, *readouts, length)``
        Samples.  ``repeats`` are any axes the trajectory does not have: they
        share its kernels, which are solved once (frames of one trajectory, a
        draw of noise beside the data).
    traj : tensor ``(*readouts, length, ndim)``
        In grid units, the image's last axis first, as for ``NUFFT``.
    spatial : ``([z,] y, x)``
        The grid.
    calib : tensor ``(coils, [z,] y, x)``, or several
        Fully sampled k-space about the centre, index ``n // 2``, on the grid's
        spacing; by default :func:`calibration` of ``y``, which knows no
        density.  Several, with ``group``, where the contrast changes.
    group : integer tensor ``(*readouts,)``
        Which calibration each readout takes; broadcasts from the left, so one
        number a frame will do.
    sources, spacing : samples a kernel combines, and how far apart along the
        readout they are, in grid cells; ``spacing=None`` takes neighbours.
    lam : Tikhonov weight, relative to the coils' mean power.
    reach, upsample : the correlation's table, in cells and in nodes a cell.
    device : where the kernels are solved, by default where ``y`` lies.  Samples
        in host memory go through a card ``batch`` of them at a time.
    out : tensor like ``y``, optional
        Where the samples go; ``y`` itself to overwrite it.
    """
    ndim, length = traj.shape[-1], traj.shape[-2]
    lead, spatial = tuple(traj.shape[:-2]), tuple(int(n) for n in spatial)
    where = torch.device(y.device if device is None else device)
    if ndim not in (2, 3) or len(spatial) != ndim:
        raise ValueError(f"{ndim} coordinates a sample, for a grid of {spatial}")
    if tuple(y.shape[y.dim() - len(lead) - 1 :]) != (*lead, length) or (
        y.dim() < len(lead) + 2
    ):
        raise ValueError(f"samples {tuple(y.shape)} along {tuple(traj.shape)}")
    if not 1 <= sources <= min(length, MAX_SOURCES):
        raise ValueError(f"{sources} sources, of readouts of {length} samples")
    if math.prod(spatial) >= 2**31:
        raise ValueError(f"a grid of {spatial} has places beyond 32 bits")
    if reach < 1 or upsample < 1 or reach * upsample < 3:
        raise ValueError(f"no table of {reach} cells, {upsample} nodes each")
    if spacing is not None and spacing < 0:
        raise ValueError(f"sources {spacing} cells apart")
    if out is not None and (
        (out.shape, out.dtype, out.device) != (y.shape, torch.complex64, y.device)
    ):
        raise ValueError("out is complex64, as large as the samples and beside them")
    if calib is None:
        if y.dim() != len(lead) + 2:
            raise ValueError("samples with repeats need a calibration")
        calib = calibration(y, traj, device=where)
    calibs = [calib] if isinstance(calib, torch.Tensor) else list(calib)
    for c in calibs:
        if c.dim() != ndim + 1 or c.shape[0] != y.shape[0]:
            raise ValueError(
                f"a calibration of {tuple(c.shape)}, for {y.shape[0]} coils in {ndim}-D"
            )
    readouts = math.prod(lead)
    if group is None:
        if len(calibs) > 1:
            raise ValueError("several calibrations need the group of each readout")
        rows = [torch.arange(readouts)]
    else:
        group = group.cpu().reshape(*group.shape, *(1,) * (len(lead) - group.dim()))
        group = group.expand(lead).reshape(-1)
        if bool(((group < 0) | (group >= len(calibs))).any()):
            raise ValueError("a group names no calibration")
        rows = [torch.nonzero(group == g).squeeze(1) for g in range(len(calibs))]

    coils, repeats = y.shape[0], math.prod(y.shape[1 : y.dim() - len(lead) - 1])
    given = y.detach().resolve_conj().to(torch.complex64).contiguous()
    result = torch.empty_like(given) if out is None else out
    into = result if result.is_contiguous() else torch.empty_like(given)
    flat = (coils, repeats, readouts, length)
    source, into_flat = given.view(flat), into.view(flat)
    places = torch.empty((readouts, length), dtype=torch.int32, device=y.device)
    noise = torch.empty((readouts, length), dtype=torch.float32, device=y.device)
    k = traj.detach().reshape(readouts, length, ndim)
    status = torch.zeros(2, dtype=torch.int32, device=where)
    fixed = {
        **dict(status=status, coils=coils, sources=sources, repeats=repeats),
        **dict(length=length, reach=reach, upsample=upsample, axes=ndim, lam=lam),
        "grid": (ctypes.c_int64 * 3)(*spatial[::-1]),
        "spacing": -1.0 if spacing is None else spacing,
        "few": _FEW,
        "at_once": _AT_ONCE,
    }
    limit = reach - 2 / upsample
    whole = where.type == "cpu" and y.device.type == "cpu"
    if whole:
        k = k.to("cpu", torch.float32).contiguous()
    for one, mine in zip(calibs, rows, strict=True):
        if not len(mine):
            continue
        table = _table(one.detach().cpu(), reach, upsample).to(where)
        if whole:
            _run(
                "cpu",
                None,
                **dict(table=table, traj=k, samples=source, out=into_flat),
                **dict(places=places, noise=noise, rows=mine, count=len(mine)),
                **dict(readouts=readouts, **fixed),
            )
            _checked(status, limit)
            continue
        for some in mine.split(max(1, batch // (length * repeats))):
            _through(some, table, k, source, into_flat, places, noise, where, fixed)
        _checked(status, limit)
    if into is not result:
        result.copy_(into)
    shape = (*lead, length)
    return Gridded(
        result.view(y.shape) if out is None else result,
        places.view(shape),
        noise.view(shape),
        spatial,
    )


def _through(some, table, k, source, into, places, noise, where, fixed) -> None:
    """Some readouts on ``where``, from arrays that may lie elsewhere."""
    count = len(some)
    # A run of readouts is a view; others are picked.
    run = int(some[-1]) - int(some[0]) + 1 == count
    here = slice(int(some[0]), int(some[0]) + count) if run else some.to(k.device)
    traj = k[here].to(where, torch.float32).contiguous()
    here = here if run else some.to(source.device)
    x = source[:, :, here].to(where).contiguous()
    out = torch.empty_like(x)
    at = torch.empty(traj.shape[:-1], dtype=torch.int32, device=where)
    gain = torch.empty(traj.shape[:-1], dtype=torch.float32, device=where)
    arc = _lengths(traj) if fixed["spacing"] >= 0 else None
    stream = None
    if where.type == "cuda":
        stream = torch.cuda.current_stream(where).cuda_stream
    with torch.cuda.device(where if where.type == "cuda" else -1):
        _run(
            where.type,
            stream,
            **dict(table=table, traj=traj, arc=arc, samples=x, out=out),
            **dict(places=at, noise=gain, count=count, readouts=count, **fixed),
        )
    into[:, :, here] = out.to(into.device)  # picked ones do not cross by themselves
    places[here], noise[here] = at.to(places.device), gain.to(noise.device)
