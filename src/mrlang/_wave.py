"""Wave-CAIPI encoding.

Ported from bartorch ``src/bartorch/linop/_mri.py`` (``WaveSense``,
``_wave_psf``, ``_wave_phase_per_cm``), itself BART's ``src/wave.c`` and
``wavepsf``.  bartorch needs a kernel of its own for the chain
(``_WaveNative``); here it is a product of operators the compiler already
has, and the kernels are generated from it::

    Sampling . FFT(phase encodes) . Diagonal(psf) . FFT(readout) . Resize . Coils
"""

from __future__ import annotations

import functools
import math
import operator
from collections.abc import Sequence

import torch

from . import _coils, _runtime
from ._autograd import recorded
from ._linop import FFT, Diagonal, LinearOperator, Mix, Resize, Sampling, as_given
from ._origin import noted

#: The gyromagnetic ratio of hydrogen, in Hz per Gauss, as BART's ``wavepsf`` has it.
_LARMOR = 4257.56


def _fftc1(x: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """The centred unitary transform of a vector of even length."""
    fn = torch.fft.ifft if inverse else torch.fft.fft
    return torch.fft.fftshift(fn(torch.fft.ifftshift(x), norm="ortho"))


def _wave_phase_per_cm(
    readout, cycles, max_grad, max_slew, adc, cosine, delay=0.0, scale=1.0
) -> torch.Tensor:
    """Phase per cm along an oversampled readout of a sine or cosine gradient wave.

    BART's ``wavepsf``: the wave on a 10 us raster over ``adc`` milliseconds,
    as strong as the amplitude and the slew allow, its phase integrated with
    the trapezoid rule from the pre-phase that centres the sine, and resampled
    to ``readout`` points by zero-filling its centred spectrum.

    ``scale`` multiplies the phase and ``delay``, in milliseconds, moves it
    later in time: a linear phase on its spectrum, so a delay need not fall on
    the raster.  At their defaults the function is BART's.
    """
    dt = 1e-5
    points = int(round(adc * 1e-3 / dt))
    w = 2 * math.pi * cycles / (points * dt)
    amp = max_grad if max_slew >= w * max_grad else max_slew / w

    t = torch.arange(points, dtype=torch.float64) * dt
    g = amp * (torch.cos(w * t) if cosine else torch.sin(w * t))
    before = torch.cumsum(g, 0) - g
    phase = 2 * math.pi * _LARMOR * ((before + g / 2) * dt - amp / w)

    spectrum = _fftc1(phase.to(torch.complex128))
    if delay:
        frequency = (torch.arange(points, dtype=torch.float64) - points // 2) / (
            points * dt
        )
        spectrum = spectrum * torch.exp(-2j * math.pi * frequency * (delay * 1e-3))
    start = abs(readout // 2 - points // 2)
    if readout >= points:
        resized = torch.zeros(readout, dtype=torch.complex128)
        resized[start : start + points] = spectrum
    else:
        resized = spectrum[start : start + readout]
    return scale * _fftc1(resized, inverse=True).real * math.sqrt(readout / points)


def _per_axis(value, n: int, what: str) -> tuple[float, ...]:
    """One value for each of ``n`` phase-encode axes, ``(z, y)`` or ``(y,)``."""
    values = (
        tuple(float(v) for v in value)
        if isinstance(value, tuple | list)
        else (float(value),) * n
    )
    if len(values) != n:
        raise ValueError(f"{what} has {len(values)} values for {n} phase-encode axes")
    return values


def wave_psf(
    readout: int,
    encodes: Sequence[int],
    max_grad: float,
    max_slew: float,
    cycles: int,
    adc: float,
    resolution,
    offset=0.0,
    delay=0.0,
    scale=1.0,
) -> torch.Tensor:
    """The wave point-spread function over ``(*encodes, readout)``.

    A sine wave drives y and, in 3-D, a cosine wave drives z; each axis
    contributes ``exp(-i phase_per_cm * location)``, with a location in cm
    measured from the middle voxel and shifted by ``offset``.  ``max_grad``
    in G/cm, ``max_slew`` in G/cm/s, ``adc`` in ms, ``resolution`` in cm;
    ``delay`` (ms) and ``scale`` are each axis's gradient delay and
    amplitude error.
    """
    encodes = tuple(int(n) for n in encodes)
    resolutions = _per_axis(resolution, len(encodes), "resolution")
    offsets = _per_axis(offset, len(encodes), "offset")
    delays = _per_axis(delay, len(encodes), "delay")
    scales = _per_axis(scale, len(encodes), "scale")

    out = torch.ones((*encodes, readout), dtype=torch.complex128)
    for axis, (n, step, shift) in enumerate(
        zip(encodes, resolutions, offsets, strict=True)
    ):
        cosine = len(encodes) == 2 and axis == 0
        ppcm = _wave_phase_per_cm(
            readout, cycles, max_grad, max_slew, adc, cosine, delays[axis], scales[axis]
        )
        location = step * (torch.arange(n, dtype=torch.float64) - n // 2) - shift
        shape = [1] * len(encodes) + [readout]
        shape[axis] = n
        out = out * torch.exp(-1j * location[:, None] * ppcm[None, :]).reshape(shape)
    return out.to(torch.complex64)


def _along(kind: type, diag: torch.Tensor, shape: Sequence[int]) -> Diagonal:
    """A diagonal of that kind whose size-one axes stay so in the kernel."""
    op = object.__new__(kind)
    op._shared = tuple(d for d, n in enumerate(diag.shape) if n == 1)
    op.__init__(diag, shape)
    return op


def _factors(psf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``psf`` over (z, y, readout) as a factor over (z, 1, readout) times one over
    (1, y, readout), as gradients along two axes make it (``wave_psf``); None
    where it is not that, to rounding, or is being differentiated: every one of its
    values then has a gradient of its own.

    Two small arrays for one of a volume, 96 MiB at 64 x 256 x 256 with three
    times the readout, which a kernel would read twice for every coil."""
    if psf.requires_grad:
        return None
    first = psf[:1, :1]
    if bool((first.abs() < 1e-3).any()):
        return None
    z, y = psf[:, :1] / first, psf[:1].clone()
    worst = max(float((z[i] * y[0] - psf[i]).abs().max()) for i in range(len(psf)))
    return (z, y) if worst <= 2e-6 * float(psf.abs().max()) else None


def _alike(mask: torch.Tensor, over: Sequence[int]) -> torch.Tensor | None:
    """``mask`` over (z, y, 1), if it does not vary along the readout."""
    whole = mask.reshape((1,) * (len(over) - mask.dim()) + tuple(mask.shape))
    one = whole[..., :1]
    if whole.shape[-1] > 1 and not bool((whole == one).all()):
        return None
    return one.expand(*over[:-1], 1).contiguous()


def _in_lines(C, G, psf: torch.Tensor, centred: bool) -> LinearOperator | None:
    """``_line_normal`` where a kernel was compiled for it, or None."""
    made = _line_normal(C, G, psf, centred)
    some = made is not None and any(_runtime.has_kernel(made, G.device))
    return made if some else None


def _line_normal(C, G, psf: torch.Tensor, centred: bool) -> LinearOperator | None:
    """The normal operator of whole readouts as one kernel: ``C`` gives the images of
    every coil, ``(coils, n, [z,] y, x)``, ``G`` is the packed matrix across the ``n``
    over the phase encodes, ``(entries, [z,] y, 1)``, and ``psf`` is over ``([z,] y,
    readout)``, or has an axis of the ``n`` in front.  None for a volume whose phase is
    not two factors.

    One value a readout, and a volume's phase as two factors, for arrays over the whole
    longer readout that every coil would read twice (4 coefficients at 64 x 256 x 256,
    three times the readout: 500 MB and 96 MB).  ``emitChain`` (EmitLines.cpp) has
    the passes."""
    from ._layout import _LineMix

    spatial = C.oshape[2:]
    d = len(spatial)
    over = (*spatial[:-1], psf.shape[-1])
    full, n = (*C.oshape[:2], *over), d + 2
    if centred:
        # Between the transforms there and back only frequencies count, not signs.
        psf = torch.fft.ifftshift(psf, -1)
        G = torch.fft.ifftshift(G, tuple(range(1, d)))
    parts = [psf]
    if d == 3:
        each = [_factors(p) for p in psf.reshape(-1, *over)]
        if any(p is None for p in each):
            return None
        parts = [
            torch.stack(p) if psf.dim() > d else p[0] for p in zip(*each, strict=False)
        ]
    phase = [_along(Diagonal, p.contiguous(), full) for p in parts]
    G = G.expand(-1, *over[:-1], 1).contiguous()
    A = (
        FFT(full, axes=range(2, n - 1), centred=False)
        @ functools.reduce(operator.matmul, phase)
        @ FFT(full, axes=n - 1, centred=False)
        @ Resize(full, C.oshape)
        @ C
    )
    return A.H @ _LineMix(G, full) @ A


def written_out(factors: Sequence[LinearOperator]) -> list[LinearOperator]:
    """The factors of an encoding with the phase of a wave as one array and its mask
    in full, for a rule that knows a volume's weights only so."""
    if not any(type(f) in (Diagonal, Sampling) and f._ones for f in factors):
        return list(factors)
    out: list[LinearOperator] = []
    for f in factors:
        if type(f) in (Diagonal, Sampling) and f._ones:
            w = as_given(f)
            f = type(f)(w.expand(f.oshape[-w.dim() :]).contiguous(), f.ishape)
        if type(f) is Diagonal and out and type(out[-1]) is Diagonal:
            f = Diagonal(as_given(out.pop()) * as_given(f), f.ishape)
        out.append(f)
    return out


def _spread(psf, readout: int, spatial, wave: dict, device) -> torch.Tensor:
    """The point-spread function over the phase encodes and the longer readout, with an
    axis of slices in front where ``psf`` has one."""
    readout = int(readout)
    if readout < spatial[-1]:
        raise ValueError(
            f"an oversampled readout of {readout} is shorter than "
            f"the image's {spatial[-1]}"
        )
    over = (*spatial[:-1], readout)
    if psf is None:
        asked = "max_grad", "max_slew", "cycles", "adc", "resolution"
        missing = [k for k in asked if k not in wave]
        if missing:
            raise ValueError(
                f"give psf, or the gradient wave: {', '.join(missing)} missing"
            )
        psf = wave_psf(readout, spatial[:-1], **wave).to(device)
    elif wave:
        raise ValueError(
            "psf is the point-spread function the gradient wave would make; "
            "give one or the other"
        )
    shape = (*psf.shape[: -len(over)], *over)
    return torch.broadcast_to(psf, shape).to(torch.complex64).contiguous()


def _of_sets(
    maps,
    readout,
    psf,
    mask,
    positions,
    weights,
    basis,
    centred,
    storage,
    image_shape,
    kernels,
    phase,
    wave,
) -> LinearOperator:
    """``Wave`` with several sets of maps (``_encodings._with_sets``)."""
    from . import _encodings
    from ._sampled import Sampled

    maps = _coils.read_sets(maps, kernels, image_shape)
    if image_shape is not None and tuple(image_shape) == tuple(maps.shape[2:]):
        image_shape = None
    if maps.dim() not in (4, 5):
        raise ValueError(
            f"sets of maps are (sets, coils, [z,] y, x), not {tuple(maps.shape)}"
        )
    if positions is not None and mask is not None:
        raise ValueError("give a mask or positions, not both")
    if weights is not None and positions is None:
        raise ValueError("weights go with positions")
    if basis is not None and basis.dim() != 2:
        raise ValueError(f"a basis is (coefficients, frames), not {tuple(basis.shape)}")
    count, coils, *spatial = maps.shape
    d, lead = len(spatial), () if basis is None else (int(basis.shape[0]),)
    rank, image = math.prod(lead), (count, *lead, *spatial)
    if image_shape is not None and tuple(image_shape) != image:
        raise ValueError(f"the image is {image}, not {tuple(image_shape)}")
    psf = _spread(psf, readout, spatial, wave, maps.device)
    if psf.dim() not in (d, d + 1) or psf.shape[:-d] not in ((), (1,), (count,)):
        raise ValueError(
            f"a point-spread function a slice is ({count}, [z,] y, readout), "
            f"not {tuple(psf.shape)}"
        )
    over = tuple(psf.shape[-d:])
    if positions is not None:
        positions = torch.as_tensor(positions).to(maps.device)
    each = psf if psf.shape[:-d] == (count,) else psf.reshape(over)

    def transform(shape) -> LinearOperator:
        full, n = (*shape[:-d], *over), len(shape)
        w = each
        if w.dim() > d and rank > 1:  # of every coefficient
            w = w.repeat_interleave(rank, 0)
        return (
            FFT(full, axes=range(n - d, n - 1), centred=centred)
            @ Diagonal(w, full)
            @ FFT(full, axes=n - 1, centred=centred)
            @ Resize(full, shape)
        )

    def lines(C, G) -> LinearOperator | None:
        w = each if each.dim() == d else each.repeat_interleave(rank, 0)
        return None if each.requires_grad else _in_lines(C, G, w, centred)

    by_coil = maps.transpose(0, 1).contiguous()
    if phase is None and each.dim() == d:
        # The sets add up as images of the coils.
        full = (coils, *lead, *over)
        A = transform((coils, *lead, *spatial)) @ Mix(by_coil, image, axis=0)
        if positions is not None:
            how = dict(ndim=d, weights=weights, basis=basis)
            return Sampled(positions, full, **how) @ A
        if basis is not None:
            A = Mix(basis.T, full, axis=1) @ A
        return A if mask is None else Sampling(mask, A.oshape) @ A
    if phase is None:
        phase = torch.ones(count, *(1,) * (d if positions is None else 0))
    sizes = () if basis is None else (int(basis.shape[1]),)
    sampling = mask if positions is None else positions
    whole = positions is None
    phase = _encodings._phase_of(
        phase, by_coil, sizes, sampling, whole, positions, count, over
    )
    if positions is not None:
        given = by_coil, positions, weights, phase, basis, storage
        return _encodings._phases_at_positions(*given, transform, lines)
    from ._shape import Reshape

    B = torch.ones(1, 1) if basis is None else basis
    phase = phase if basis is not None else phase.unsqueeze(1)
    if mask is not None and mask.shape[-1] > 1 and bool((mask == mask[..., :1]).all()):
        mask = mask[..., :1]
    given = by_coil, mask, None, None, storage, phase, {}, B, transform, lines
    E = _encodings._phases_and_basis(*given)
    if basis is not None:
        return E
    lay = Reshape(E.ishape, image)
    out = Reshape((coils, *over), E.oshape) @ E @ lay
    if "_make_normal" in E.__dict__:
        out._make_normal = lambda: lay.H @ E.N @ lay
    return out


def _over_axes(
    maps,
    readout,
    psf,
    mask,
    positions,
    weights,
    bases,
    centred,
    storage,
    image_shape,
    kernels,
    sets,
    phase,
    wave,
) -> LinearOperator:
    """``Wave`` over several extra axes, one operator an item
    (``_encodings._over_axes``)."""
    from . import _encodings

    if weights is not None and positions is None:
        raise ValueError("weights go with positions")
    read = _coils.read_sets if sets else _coils.read_maps
    maps = read(maps, kernels, image_shape)
    spatial = tuple(maps.shape[1 + sets :])
    if image_shape is not None and tuple(image_shape) == spatial:
        image_shape = None
    psf = _spread(psf, readout, spatial, wave, maps.device)

    def encode(maps, traj=None, **how):
        return Wave(maps, readout, psf, centred=centred, **how)

    if mask is not None:
        mask = torch.as_tensor(mask).to(maps.device)
    if positions is not None:
        positions = torch.as_tensor(positions).to(maps.device)
    given = maps, image_shape, mask, None, weights, bases, storage, positions, {}
    over = tuple(psf.shape[-len(spatial) :])
    how = {"sets": sets, "phase": phase, "encode": encode, "over": over}
    return _encodings._over_axes(*given, **how)


@noted
def Wave(  # noqa: N802
    maps: torch.Tensor,
    readout: int,
    psf: torch.Tensor | None = None,
    *,
    mask: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    basis: torch.Tensor | Sequence[torch.Tensor | None] | None = None,
    centred: bool = True,
    storage: torch.dtype | None = None,
    image_shape: Sequence[int] | None = None,
    kernels: bool | int | Sequence[int] = False,
    sets: bool = False,
    slice_phase: torch.Tensor | None = None,
    **wave,
) -> LinearOperator:
    """Wave-CAIPI encoding: image to every coil's oversampled k-space.

    ``Sampling(mask) @ [Mix(basis) @] FFT(phase encodes) @ Diagonal(psf) @
    FFT(readout) @ Resize @ Coils(maps)``: the readout is zero-filled about
    its centre to ``readout`` points and transformed, the point-spread
    function of the wave gradients multiplies it in the hybrid space, and
    the phase encodes are transformed.

    Parameters
    ----------
    maps : tensor ``(coils, [z,] y, x)``
    readout : int
        Oversampled readout length (BART's ``wx``), at least ``x``.
    psf : tensor ``([z,] y, readout)``, optional
        Point-spread function.  Without it, give the gradient wave as for
        ``wave_psf``: ``max_grad``, ``max_slew``, ``cycles``, ``adc``,
        ``resolution`` and optionally ``offset``, ``delay``, ``scale``.
    mask : tensor broadcasting over ``([frames,] [z,] y, readout)``, optional
    positions : integer tensor ``([frames,] shots, 1 or 2)``, optional
        Instead of a mask: the phase encodes that were acquired, each a
        whole oversampled readout (``-1`` pads), as ``mr.Sense(...,
        positions=...)`` and bartorch's ``_WaveNative`` take them.  The
        samples are then ``(coils, [frames,] shots, readout)``.
    weights : tensor over the shots, optional
        With positions.
    basis : tensor ``(coefficients, frames)``, optional
        Temporal basis (wave shuffling): the image is then
        ``(coefficients, [z,] y, x)`` and the samples have frames.  A tuple, one
        entry an axis in front of the samples', as for ``mr.Sense``: ``None`` for
        frames or contrasts of their own.
    centred : bool
        Centred transforms.  They are unitary either way, as every FFT of
        mrlang (BART's ``wave`` is uncentred and unnormalised, ``wshfl``
        centred).
    image_shape, kernels
        As for ``mr.Sense``: with ``kernels=True`` the maps are k-space
        kernels and ``image_shape`` gives the size of the image.
    sets, slice_phase
        As for ``mr.Sense``: the maps are ``(sets, coils, [z,] y, x)`` and the samples
        the sum over the sets, each times its phases over the k-space ``([frames,]
        [z,] y, readout)`` or, with positions, ``([frames,] shots[, readout])``.  The
        ``psf`` may have an axis of the sets in front: slices excited together lie
        where the gradient wave has turned them by another phase.
    """
    if isinstance(basis, tuple | list):
        return _over_axes(
            maps,
            readout,
            psf,
            mask,
            positions,
            weights,
            tuple(basis),
            centred,
            storage,
            image_shape,
            kernels,
            sets or slice_phase is not None,
            slice_phase,
            wave,
        )
    if sets or slice_phase is not None:
        given = maps, readout, psf, mask, positions, weights, basis, centred, storage
        return _of_sets(*given, image_shape, kernels, slice_phase, wave)
    maps = _coils.read_maps(maps, kernels, image_shape)
    if maps.dim() not in (3, 4):
        raise ValueError(
            f"maps are (coils, y, x) or (coils, z, y, x), not {tuple(maps.shape)}"
        )
    from . import _encodings

    coils, spatial = maps.shape[0], tuple(maps.shape[1:])
    psf = _spread(psf, readout, spatial, wave, maps.device)
    over = tuple(psf.shape)
    lead = () if basis is None else (int(basis.shape[0]),)
    image = (*lead, *spatial)
    if image_shape is not None and tuple(image_shape) not in (spatial, image):
        raise ValueError(f"the image is {image}, not {tuple(image_shape)}")
    C = _coils.coils_of(maps, image, storage, spatial_ndim=len(spatial))
    full = (coils, *lead, *over)
    rank = len(full)
    # A volume's phase is two factors, and its mask one value a readout, where
    # there are kernels for that; those for a basis, for positions and for a mask
    # that varies along the readout have both written out.
    apart = along = None
    if len(over) == 3 and centred and basis is None and positions is None:
        if mask is None or mask.dim() <= 3:
            along = None if mask is None else _alike(mask, over)
            apart = _factors(psf) if mask is None or along is not None else None
    if apart is None:
        phase, along = [Diagonal(psf, full)], None
    else:
        phase = [_along(Diagonal, f, full) for f in apart]
    A = (
        FFT(full, axes=range(rank - len(over), rank - 1), centred=centred)
        @ functools.reduce(operator.matmul, phase)
        @ FFT(full, axes=rank - 1, centred=centred)
        @ Resize(full, C.oshape)
        @ C
    )
    if positions is not None:
        if mask is not None:
            raise ValueError("give a mask or positions, not both")
        from ._sampled import Sampled

        S = Sampled(
            torch.as_tensor(positions).to(maps.device),
            full,
            ndim=len(over),
            weights=weights,
            basis=basis,
        )
        E = S @ A
        # Whole readouts: a value, or a matrix, for each.
        if S.d < len(over) and not recorded(
            psf, *(v for v in (weights, basis) if v is not None)
        ):
            if basis is not None:
                E._make_normal = lambda: _in_lines(
                    C, S._on_encodes()[..., None], psf, centred
                )
        return E
    if weights is not None:
        raise ValueError("weights go with positions")
    if basis is not None:
        if basis.dim() != 2:
            raise ValueError(
                f"a basis is (coefficients, frames), not {tuple(basis.shape)}"
            )
        E = Mix(basis.T, full, axis=1) @ A
        if mask is not None:
            E = Sampling(mask, E.oshape) @ E
        given = mask
        if mask is not None and mask.shape[-1] > 1 and mask.dim() > 1:
            given = mask[..., :1]
            given = given if bool((mask == given).all()) else None
        if given is None or given.shape[-1] > 1 or recorded(psf, basis, mask):
            return E

        def normal() -> LinearOperator | None:
            some = given.reshape(*(1,) * (1 + len(over) - given.dim()), *given.shape)
            ones = torch.ones(1, 1, *(1,) * len(over), device=maps.device)
            B = basis.to(maps.device, torch.complex64)
            G = _encodings._across_sets(ones, some.to(maps.device), B)
            G = G if basis.is_complex() and bool((basis.imag != 0).any()) else G.real
            return _in_lines(C, G, psf, centred)

        if lead[0] < 4 * basis.shape[1]:
            E._make_normal = normal
        return E
    if along is not None:
        return _along(Sampling, along, A.oshape) @ A
    return A if mask is None else Sampling(mask, A.oshape) @ A
