"""Gradient or spin echoes that decay and turn: the signal of BART's ``moba -G``
and ``moba -T`` (``src/moba/meco.c``, ``src/moba/exp.c``)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch

from ._joint import SmoothMaps
from ._linop import LinearOperator, Mix, RealPart
from ._nlop import NonlinearOperator
from ._torchop import TorchOp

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
    the weights of :func:`SmoothMaps`, as BART has it by default (222, 32);
    None for the field itself.  :meth:`split` gives every map by its name.

    ``basis`` ``(K, times)`` projects the echoes: another problem, and yours to
    choose.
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
        self.names = (*names, "water", *(["fat"] if fat is not None else []))
        scale = dict(scale or {})
        if unknown := set(scale) - set(self.names):
            raise ValueError(f"no map is called {', '.join(sorted(unknown))}")
        self.scale = tuple(float(scale.get(n, 1.0)) for n in self.names)
        self.ishape = (len(self.names), *spatial)
        self.oshape = (count if basis is None else basis.shape[0], *spatial)
        self._field = names.index("field") if field else None
        self._smooth = None
        if smooth is not None:
            if not field:
                raise ValueError("only the field is smooth, and there is none")
            self._smooth = self._smoothing(*smooth)

    def _smoothing(self, a: float, b: float) -> LinearOperator:
        """The unknowns with the field made from its block of k-space, which
        fills the first places of its image."""
        spatial, at = self.ishape[1:], self._field
        W = SmoothMaps(1, spatial, a, b)
        block = tuple(W.ishape)
        size = math.prod(block)

        def forward(x: torch.Tensor) -> torch.Tensor:
            out = x.clone()
            out[at] = W(x[at].reshape(-1)[:size].reshape(block))[0]
            return out

        def adjoint(y: torch.Tensor) -> torch.Tensor:
            out = y.clone()
            out[at] = 0
            out[at].view(-1)[:size] = W.H(y[at][None].contiguous()).reshape(-1)
            return out

        return TorchOp(
            forward, self.ishape, self.ishape, adjoint=adjoint, name="SmoothField"
        )

    def initial(self, *, device=None, **maps: complex) -> torch.Tensor:
        """The unknowns for numbers (or images) by name, zero where not given.
        A smooth field starts at zero."""
        if unknown := set(maps) - set(self.names):
            raise ValueError(f"no map is called {', '.join(sorted(unknown))}")
        if self._smooth is not None and "field" in maps:
            raise ValueError("a smooth field starts at zero")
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

    def _run(self, x: torch.Tensor, w: torch.Tensor | None, bare: bool):
        """The signal; into ``w`` its derivatives by the unknowns, ``bare`` of
        the amplitude, which is then the only one, in those by a real map."""
        p, count, r = self._maps(x), len(self.times), self.reals
        times = self.times.tolist()
        y = torch.zeros(self.oshape, dtype=torch.complex64, device=x.device)
        fat = None if self.fat is None else self.fat.tolist()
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

    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        return self._run(x, None, False)[0]

    def _derivative(self, x: torch.Tensor, real: bool):
        x = x.detach()
        shape = (self.oshape[0], *self.ishape)
        dtype = torch.bfloat16 if real else torch.complex64
        w = torch.zeros(shape, dtype=dtype, device=x.device)
        y, p = self._run(x, w, real)
        R = RealPart(self.ishape, self.reals, p[self.reals] if real else None)
        J = Mix(w, self.ishape) @ R
        return y, J if self._smooth is None else J @ self._smooth

    def _evaluate_and_linearize(self, x: torch.Tensor):
        return self._derivative(x, False)

    def _approximate(self, x: torch.Tensor, J: LinearOperator | None):
        # Real but for one amplitude, and in half precision, as LookLocker's.
        real = self._field is None and self.fat is None and self.reals == 1
        real = real and (self.basis is None or not self.basis.is_complex())
        return self._derivative(x, real and 1 <= len(self.ishape) - 1 <= 3)

    def linearize(self, x: torch.Tensor) -> LinearOperator:
        return self._evaluate_and_linearize(x)[1]

    def __repr__(self) -> str:
        return f"MultiEcho({len(self.times)} times, {', '.join(self.names)})"
