"""Gradient or spin echoes that decay and turn: the signal of BART's ``moba -G``
and ``moba -T`` (``src/moba/meco.c``, ``src/moba/exp.c``)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch

from ._autograd import tracked
from ._joint import SmoothUnknown
from ._linop import Diagonal, LinearOperator, Mix, RealPart
from ._nlop import NonlinearOperator, narrowed, refreshed, written_over
from ._samples import Factors

#: The proton gyromagnetic ratio over 2 pi, in Hz/T.
GAMMA_BAR_HZ_PER_T = 42.57747892e6

#: Fat spectra: chemical shift from water in ppm and relative amplitude of each
#: peak (BlochSim ``models/gradient_echo.py``, BART ``calc_fat_modulation``).
FAT_SPECTRA = {
    # Middleton, M. S., Hamilton, G., Bydder, M., Sirlin, C. B., "How much fat
    # is under the water peak in liver fat MR spectroscopy?", Proc. ISMRM 17
    # (2009), p. 4331.
    "middleton2009": (
        (-3.80, 0.087),
        (-3.40, 0.693),
        (-2.60, 0.128),
        (-1.94, 0.004),
        (-0.39, 0.039),
        (+0.60, 0.048),
    ),
    # Hamilton, G., Yokoo, T., Bydder, M., et al., "In vivo characterization of
    # the liver fat 1H MR spectrum", NMR in Biomedicine 24.7 (2011),
    # pp. 784-790. https://doi.org/10.1002/nbm.1622
    "hamilton2011": (
        (-3.80, 0.086),
        (-3.40, 0.537),
        (-2.60, 0.165),
        (-1.94, 0.046),
        (-0.39, 0.052),
        (+0.60, 0.114),
    ),
}


def fat_signal(
    times: torch.Tensor | Sequence[float],
    tesla: float,
    spectrum: str = "hamilton2011",
) -> torch.Tensor:
    """What fat of unit amplitude gives at the echo ``times`` in seconds, water
    being on resonance: the ``fat`` of :class:`MultiEcho`.  The spectrum is
    BART's default; it shows: with the wrong one of the two the fit of
    ``tests/bench_bart_echoes.py`` is 3 % off in the field and 5 points in fat."""
    if spectrum not in FAT_SPECTRA:
        raise ValueError(f"fat spectrum {spectrum!r} is not in {sorted(FAT_SPECTRA)}")
    t = torch.as_tensor(times, dtype=torch.float64).reshape(-1)
    out = torch.zeros(t.shape, dtype=torch.complex128, device=t.device)
    for ppm, part in FAT_SPECTRA[spectrum]:
        out += part * torch.exp(
            2j * math.pi * GAMMA_BAR_HZ_PER_T * tesla * ppm / 1e6 * t
        )
    return out.to(torch.complex64)


def _numbers(v: torch.Tensor):
    """The entries as numbers, or as tensors where one of them is learned."""
    # Tensor-to-list conversion loses forward tangents under no_grad,
    # and transformed tensors need not have accessible storage.
    if v.device.type == "cpu" and (
        torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
    ):
        return v
    return v if torch.is_grad_enabled() and tracked(v) else v.tolist()


class MultiEcho(NonlinearOperator):
    """Echoes at ``times`` (seconds) of water, or of water and fat, that decay
    and are off resonance::

        (W exp(-R2 t) + F fat(t) exp(-R2_fat t)) exp(2 pi i field t)

    From ``(maps, *spatial)`` to ``(times, *spatial)``.  The maps in their
    order, ``names``: the real ones first, ``R2`` in 1/s (or R2*), ``R2_fat``,
    ``field`` in Hz, then the complex amplitudes ``water`` and ``fat``.

    ``fat``: its signal at the times (:func:`fat_signal`), or None for water
    alone.  ``decay``: False for none, ``"each"`` for one of fat's own.
    ``field=False`` for spin echoes, with nothing off resonance.

    ``scale`` divides unknowns, by name: ``{"R2": 100.0, "field": 100.0}``
    brings them to the size of the amplitudes (``moba --other pscale``).
    ``smooth = (a, b)``: the unknown of the field is a block of k-space under
    the weights of :func:`SmoothUnknown`, as BART has it by default (222, 32);
    None for the field itself.  :meth:`split` gives every map by its name.

    ``basis`` ``(K, times)`` projects the echoes: another problem, and yours to
    choose.

    On CPU with smooth=None, calling the model on differentiable maps
    records the signal expression for higher derivatives, including at
    fixed echo times. Use linearize(x) for a reusable first derivative.
    """

    def __init__(
        self,
        times: torch.Tensor | Sequence[float],
        spatial: Sequence[int],
        *,
        fat: torch.Tensor | None = None,
        decay: bool | str = True,
        field: bool = True,
        scale: Mapping[str, float] | None = None,
        smooth: tuple[float, float] | None = None,
        basis: torch.Tensor | None = None,
    ) -> None:
        self.times = torch.as_tensor(times, dtype=torch.float32).reshape(-1)
        self.fat, self.basis = fat, basis
        count = len(self.times)
        if decay not in (True, False, "each") or (decay == "each" and fat is None):
            raise ValueError('decay is True, False, or with fat "each"')
        if fat is not None and tuple(fat.shape) != (count,):
            raise ValueError(f"fat's signal is one number for each of {count} times")
        if basis is not None and basis.shape[-1] != count:
            raise ValueError(
                f"a basis is (coefficients, {count} times), not {tuple(basis.shape)}"
            )
        self._decays = 0 if not decay else 2 if decay == "each" else 1
        names = ["R2", "R2_fat"][: self._decays] + ["field"] * bool(field)
        #: How many unknowns are real.
        self.reals = len(names)
        self._called((*names, "water", *(["fat"] if fat is not None else [])), scale)
        self.ishape = (len(self.names), *spatial)
        self.oshape = (count if basis is None else basis.shape[0], *spatial)
        self._field = names.index("field") if field else None
        self._smoothed(smooth)

    def _called(self, names: tuple, scale: Mapping[str, float] | None) -> None:
        self.names, scale = names, dict(scale or {})
        if unknown := set(scale) - set(self.names):
            raise ValueError(f"no map is called {', '.join(sorted(unknown))}")
        self.scale = tuple(float(scale.get(n, 1.0)) for n in self.names)

    def _smoothed(self, smooth: tuple[float, float] | None) -> None:
        self._smooth = None
        if smooth is not None:
            if self._field is None:
                raise ValueError("only the field is smooth, and there is none")
            self._smooth = SmoothUnknown(self.ishape, self._field, *smooth)

    def initial(self, *, device=None, **maps: complex) -> torch.Tensor:
        """The unknowns for numbers (or images) by name, zero where not given.
        A smooth field starts at zero.  By default they lie where the images given
        lie, or else the echo times."""
        if unknown := set(maps) - set(self.names):
            raise ValueError(f"no map is called {', '.join(sorted(unknown))}")
        if self._smooth is not None and "field" in maps:
            raise ValueError("a smooth field starts at zero")
        if device is None:
            images = (v.device for v in maps.values() if isinstance(v, torch.Tensor))
            device = next(images, self.times.device)
        x = torch.zeros(self.ishape, dtype=torch.complex64, device=device)
        for i, (name, by) in enumerate(zip(self.names, self.scale, strict=True)):
            if name in maps:
                x[i] = maps[name] / by
        return x

    def split(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Every map by its name, in 1/s and Hz."""
        x = self._maps(x)
        return {
            n: x[i].real if i < self.reals else x[i] for i, n in enumerate(self.names)
        }

    def _maps(self, x: torch.Tensor) -> torch.Tensor:
        x = x[: len(self.names)]
        x = x if self._smooth is None else self._smooth(x)
        by = torch.tensor(self.scale, device=x.device)
        return x * by.reshape(-1, *(1,) * (x.dim() - 1))

    def _voxels(self, axis: int, at: int, count: int):
        return None if self._smooth is not None else narrowed(self, axis, count)

    def _run(self, x: torch.Tensor, w: torch.Tensor | None, bare: bool):
        """The signal; into ``w`` its derivatives by the unknowns, ``bare`` of
        the amplitude, which is then the only one, in those by a real map."""
        p, count, r = self._maps(x), len(self.times), self.reals
        times = _numbers(self.times)
        y = torch.zeros(self.oshape, dtype=torch.complex64, device=x.device)
        fat = None if self.fat is None else _numbers(self.fat)
        B = None if self.basis is None else self.basis.to(x.device)
        decays, water, scale = self._decays, p[r], self.scale

        def add(to, value, t: int) -> None:
            """One image of the series, or its share of the coefficients."""
            if B is None:
                to[t].copy_(value)
            else:
                for k in range(len(B)):
                    to[k].add_(value * B[k, t])

        for t in range(count):  # an image at a time: nothing else is held
            s = times[t]
            turn = None
            if self._field is not None:
                angle = p[self._field].real * (2 * math.pi * s)
                turn = torch.polar(torch.ones_like(angle), angle)
            e = torch.exp(-s * p[0].real) if decays else None
            f = torch.exp(-s * p[1].real) if decays == 2 else e
            # What each amplitude is multiplied by.
            by = [v for v in (e, turn) if v is not None]
            by = by[0] * by[1] if len(by) == 2 else by[0] if by else None
            by = torch.ones_like(water.real) if by is None else by
            parts = [by * water]
            if fat is not None:
                other = by if f is e else f * turn if turn is not None else f
                other = other * fat[t]
                parts.append(other * p[r + 1])
            image = sum(parts)
            add(y, image, t)
            if w is None:
                continue
            if decays:
                d = by if bare else parts[0] if decays == 2 else image
                add(w[:, 0], (-s * scale[0]) * d, t)
            if decays == 2:
                add(w[:, 1], (-s * scale[1]) * parts[1], t)
            if self._field is not None:
                i = self._field
                add(w[:, i], (2j * math.pi * s * scale[i]) * image, t)
            add(w[:, r], scale[r] * by, t)
            if fat is not None:
                add(w[:, r + 1], scale[r + 1] * other, t)
        return y, p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # Keep the signal expression live for input curvature even when
        # the acquisition is fixed. Forward AD also tracks model parameters
        # under no_grad, where the generic path only sees input tangents.
        if (
            x.device.type == "cpu"
            and self._smooth is None
            and (
                (torch.is_grad_enabled() and x.requires_grad)
                or torch.autograd.forward_ad._current_level >= 0
                or torch._C._are_functorch_transforms_active()
            )
        ):
            self._check(x)
            return self._recorded(x)
        return super().__call__(x)

    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        return self._run(x, None, False)[0]

    def _derivative(self, x: torch.Tensor, real: bool, J=None):
        x = x.detach()
        shape = (self.oshape[0], *self.ishape)
        dtype = torch.bfloat16 if real else torch.complex64
        w = written_over(J, shape, dtype)
        if w is None:
            w, J = torch.zeros(shape, dtype=dtype, device=x.device), None
        else:
            w.zero_()
        y, p = self._run(x, w, real)
        scale = p[self.reals] if real else None
        if J is not None:
            return y, refreshed(J, scale)
        # A copy: the next derivative is written over this one, and ``x`` is not ours.
        R = RealPart(self.ishape, self.reals, scale.clone() if real else None)
        J = Mix(w, self.ishape) @ R
        return y, J if self._smooth is None else J @ self._smooth

    def _evaluate_and_linearize(self, x: torch.Tensor):
        return self._derivative(x, False)

    def _approximate(self, x: torch.Tensor, J: LinearOperator | None):
        # Real but for one amplitude, and in half precision, as LookLocker's.
        real = self._field is None and self.fat is None and self.reals == 1
        real = real and (self.basis is None or not self.basis.is_complex())
        return self._derivative(x, real and 1 <= len(self.ishape) - 1 <= 3, J)

    def linearize(self, x: torch.Tensor) -> LinearOperator:
        return self._evaluate_and_linearize(x)[1]

    def __repr__(self) -> str:
        return f"MultiEcho({len(self.times)} times, {', '.join(self.names)})"


class InversionMultiEcho(MultiEcho):
    """Echo trains at ``inversions`` seconds after an inversion, read by small
    pulses: what :class:`LookLocker` gives for water, and for fat, in the place
    of the amplitudes of :class:`MultiEcho`::

        W(TI) = Mss - (Mss + M0) exp(-TI R1*)

    To ``(inversions * times, *spatial)``, the echoes of one inversion time
    after the other.  ``names``, the real ones first: ``field``, ``R2`` (R2*),
    shared by water and fat, ``R1s``, ``R1s_fat``, then ``Mss``, ``M0``,
    ``Mss_fat``, ``M0_fat``.  The other arguments are those of
    :class:`MultiEcho`; :meth:`T1` gives the relaxation times.  (BART
    ``src/moba/meco.c``, ``moba -D``.)

    The derivative holds a complex number for every image and unknown.  With
    unknown coils and an encoding for every image, a fit holds none of it and
    not the images either: the kernels work them out from the maps (``_made_of``).
    """

    def __init__(
        self,
        inversions: torch.Tensor | Sequence[float],
        times: torch.Tensor | Sequence[float],
        spatial: Sequence[int],
        *,
        fat: torch.Tensor | None = None,
        field: bool = True,
        scale: Mapping[str, float] | None = None,
        smooth: tuple[float, float] | None = None,
    ) -> None:
        super().__init__(times, spatial, fat=fat, field=field)
        self.inversions = torch.as_tensor(inversions, dtype=torch.float32).reshape(-1)
        tissues = [""] if fat is None else ["", "_fat"]
        reals = ["field"] * bool(field) + ["R2"] + [f"R1s{t}" for t in tissues]
        amplitudes = [f"{name}{t}" for t in tissues for name in ("Mss", "M0")]
        self.reals, self._r2 = len(reals), int(field)
        self._field = 0 if field else None
        self._called((*reals, *amplitudes), scale)
        self.ishape = (len(self.names), *spatial)
        self.oshape = (len(self.inversions) * len(self.times), *spatial)
        self._smoothed(smooth)

    def T1(self, x: torch.Tensor, delay: float = 0.0) -> dict[str, torch.Tensor]:
        """T1 of water, ``"T1"``, and of fat, ``"T1_fat"``: ``M0 / (Mss R1*) +
        2 delay``, zero where that is not finite."""
        maps, out = self.split(x), {}
        for t in ("",) if self.fat is None else ("", "_fat"):
            T1 = maps[f"M0{t}"].abs() / (maps[f"Mss{t}"].abs() * maps[f"R1s{t}"].abs())
            out[f"T1{t}"] = torch.where(T1.isfinite(), T1 + 2 * delay, 0.0)
        return out

    def _run(self, x: torch.Tensor, w: torch.Tensor | None, bare: bool):
        p, r, scale = self._maps(x), self.reals, self.scale
        y = torch.zeros(self.oshape, dtype=torch.complex64, device=x.device)
        tissues = 1 if self.fat is None else 2
        first = r - tissues  # of the R1*
        fat = None if self.fat is None else _numbers(self.fat)
        count = len(self.times)
        for t, s in enumerate(_numbers(self.times)):
            echo = torch.exp(-s * p[self._r2].real)
            if self._field is not None:
                echo = torch.polar(echo, p[self._field].real * (2 * math.pi * s))
            for i, after in enumerate(_numbers(self.inversions)):
                at, image = i * count + t, y[i * count + t]
                for j in range(tissues):
                    by = echo if j == 0 else echo * fat[t]
                    decay = torch.exp(-after * p[first + j].real)
                    steady, start = p[r + 2 * j], p[r + 2 * j + 1]
                    image += by * (steady - (steady + start) * decay)
                    if w is None:
                        continue
                    k = r + 2 * j
                    slope = after * scale[first + j] * decay * (steady + start)
                    w[at, first + j] = by * slope
                    w[at, k] = scale[k] * by * (1 - decay)
                    w[at, k + 1] = -scale[k + 1] * by * decay
                if w is not None:
                    w[at, self._r2] = (-s * scale[self._r2]) * image
                    if self._field is not None:
                        f = self._field
                        w[at, f] = (2j * math.pi * s * scale[f]) * image
        return y, p

    def _approximate(self, x: torch.Tensor, J: LinearOperator | None):
        return self._derivative(x, False, J)

    def _made_of(self, x: torch.Tensor) -> tuple[Factors, LinearOperator]:
        """The signal and its derivative without an array over all images, and
        what follows it, the same for every image (``FrameByFrame``)."""
        x = x.detach()
        p, r, scale = self._maps(x), self.reals, self.scale
        tissues = 1 if self.fat is None else 2
        first, after, field = r - tissues, self.inversions, self._field
        echo = p[self._r2].real + 0j  # and its phase, which turns the other way
        if field is not None:
            echo -= 2j * math.pi * p[field].real
        # Of the unknowns for each image: a + b D, the first ones the signal's.
        a = torch.zeros((len(after), len(self.times), len(p)), dtype=torch.complex64)
        b = torch.zeros_like(a)
        t, TI = self.times, self.inversions[:, None]
        a[:, :, self._r2] = -t * scale[self._r2]
        if field is not None:
            a[:, :, field] = 2j * math.pi * t * scale[field]
        for j in range(tissues):
            by, k = 1.0 if j == 0 else self.fat.cpu(), r + 2 * j
            b[:, :, first + j] = TI * scale[first + j] * by
            a[:, :, k], b[:, :, k] = scale[k] * by, -scale[k] * by
            b[:, :, k + 1] = -scale[k + 1] * by
        slot = [0] * first + list(range(tissues))
        slot += [j for j in range(tissues) for _ in range(2)]
        by = torch.tensor(scale, device=x.device).reshape(-1, *(1,) * (p.dim() - 1))
        w = Factors(
            *(p / by, a.flatten(0, 1), b.flatten(0, 1)),
            *(after.repeat_interleave(len(t)), p[first:r].real),
            **dict(slot=slot, linear=r, signals=first),
            **dict(late=t.repeat(len(after)), echo=echo),
        )
        # The derivatives by R1* have the amplitude of their tissue.
        amplitude = torch.ones_like(p)
        for j in range(tissues):
            amplitude[first + j] = p[r + 2 * j] + p[r + 2 * j + 1]
        real = Diagonal(amplitude) @ RealPart(self.ishape, r)
        return w, real if self._smooth is None else real @ self._smooth

    def __repr__(self) -> str:
        return (
            f"InversionMultiEcho({len(self.inversions)} x {len(self.times)} times, "
            f"{', '.join(self.names)})"
        )
