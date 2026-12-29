"""The rotation a shaped pulse performs, across the slice and over the flip.

Ported from BlochSim, ``sequence/_transition.py`` (``compose_spinor``,
``transition_table``) and ``models/_pulses.py`` (``windowed_sinc``).  A pulse
is integrated once, in double precision on the host, at every slice position
and on a grid of flip angles; the kernel reads the table at the voxel's own
flip.  A slice profile is therefore not a scaling of the flip angle, which a
Bloch response is not proportional to.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable

import torch

from ._pulse import _Play

BINS = 64
#: Up to where a table goes at least, in radians, and the largest flip: pulses that
#: saturate off resonance have more than a full turn.
THETA_MAX, FARTHEST = 2.0 * math.pi, 8.0 * math.pi


def _piece_stamp(waveform) -> tuple | None:
    """A waveform whose PyTorch writes can be seen, and not a live graph."""
    # A tensor subclass may have its own, opaque mutation semantics.
    if (
        type(waveform) is not torch.Tensor
        or waveform.is_inference()
        or waveform.requires_grad
    ):
        return None
    try:
        # Forward tangents have their own storage and mutation version. A
        # live dual must not authorize reuse of split numerical pieces.
        with torch.inference_mode(False):
            if torch.autograd.forward_ad.unpack_dual(waveform).tangent is not None:
                return None
        return (
            id(waveform),
            waveform._version,
            waveform.data_ptr(),
            waveform.device,
            waveform.dtype,
            tuple(waveform.shape),
            waveform.stride(),
        )
    except RuntimeError:
        return None  # an opaque tensor: do not keep numerical pieces


@dataclasses.dataclass(frozen=True, eq=False)
class PulseShape:
    """The envelope of an RF pulse, samples of ``dwell_s`` seconds.

    Its scale does not matter: a pulse is played at the flip angle the train
    gives it.  The phase of its integral adds to that of the pulse.
    ``bandwidth_hz`` is how far the resonance moves across one slice thickness
    while it plays; zero selects no slice.  ``bands`` are how far from the
    spins' resonance it is played, in Hz, and the power there relative to that of
    the envelope: see ``off_resonance``.
    """

    waveform: torch.Tensor
    dwell_s: float
    bandwidth_hz: float = 0.0
    bands: tuple[tuple[float, float], ...] = ((0.0, 1.0),)

    def off_resonance(self, offset_hz, powers=1.0) -> PulseShape:
        """The same pulse played ``offset_hz`` above the spins' resonance.

        One that selects a slice then selects another, at the position
        ``-offset_hz / bandwidth_hz`` in thicknesses; one that does not barely turns the
        spins once the offset is past its bandwidth, and still saturates a
        semisolid pool.  Its phase is that at the middle of the pulse.

        Several offsets play the envelope at all of them at once, each with its
        share of ``powers``, or all with that one: ``off_resonance((-7e3, 7e3),
        0.5)`` has as much power as one at 7 kHz, and leaves no dipolar order
        behind, which is what inhomogeneous magnetization transfer compares.
        ``off_resonance((0, -8e3, 8e3), (1, 2, 2))`` excites with the flip angle
        and saturates with four times its power beside."""
        several = isinstance(offset_hz, Iterable)
        offsets = [float(f) for f in (offset_hz if several else (offset_hz,))]
        if not isinstance(powers, Iterable):
            powers = [powers] * len(offsets)
        bands = tuple(zip(offsets, map(float, powers), strict=True))
        if not bands or min(p for _, p in bands) < 0:
            raise ValueError("a pulse needs an offset, and no power below zero")
        if bands == self.bands:
            return self
        cache = self.__dict__.setdefault("_played_at", {})
        if bands not in cache:
            cache[bands] = dataclasses.replace(self, bands=bands)
        return cache[bands]

    @property
    def phase(self) -> float:
        """Phase of the envelope's integral, in radians (BlochSim's
        ``RfDefinition.flip_angle``)."""
        area = complex(torch.as_tensor(self.waveform).to(torch.complex128).sum())
        return math.atan2(area.imag, area.real)

    @property
    def deposit(self) -> float:
        """What it deposits in a semisolid pool, per squared radian of flip
        and unit of its lineshape: ``pi int |w|^2 dt / |int w dt|^2`` in 1/s
        (BlochSim's ``RfDefinition.saturation``).  Of the envelope: a band has
        its power times as much."""
        w = torch.as_tensor(self.waveform).detach().cpu().to(torch.complex128)
        if w.numel() < 2:  # BlochSim's instantaneous pulse
            return 2 * math.pi**2
        area = torch.trapezoid(w).abs().square() * self.dwell_s
        return math.pi * float(torch.trapezoid(w.abs().square()) / area)

    def pieces(self, count: int) -> list[tuple[float, float, PulseShape]]:
        """The pulse in ``count`` pieces of equal length: for each the fraction
        of the flip angle, how long it lasts in seconds, and its shape.

        A piece is as long as the whole pulse, and zero but for its own
        samples.  Every shape turns spins off resonance about the middle of its
        pulse, so pieces that share the middle multiply to the whole pulse.
        One whose samples cancel has no flip angle and joins the next.

        Reuse pieces only while the waveform and its cached parts have not
        changed. Make a fresh shape after a write PyTorch cannot see (such
        as through NumPy). Pieces already put in a train are not updated.
        """
        stamp = _piece_stamp(self.waveform)
        if stamp is None:
            self.__dict__.pop("_pieces", None)
            self.__dict__.pop("_pieces_stamp", None)
            return self._cut(count)
        if self.__dict__.get("_pieces_stamp") != stamp:
            # Superseded pieces are held only by the trains that use them.
            self.__dict__["_pieces"] = {}
            self.__dict__["_pieces_stamp"] = stamp
        cache = self.__dict__["_pieces"]  # one table a piece
        if count in cache:
            pieces, stamps = cache[count]
            if stamps == tuple(_piece_stamp(p.waveform) for _, _, p in pieces):
                return list(pieces)
        pieces = self._cut(count)
        stamps = tuple(_piece_stamp(p.waveform) for _, _, p in pieces)
        if None not in stamps:
            # Keep the piece identities (the train can share their tables),
            # but not a list that a caller can rearrange or empty.
            cache[count] = tuple(pieces), stamps
        else:
            cache.pop(count, None)
        return pieces

    def _cut(self, count: int) -> list[tuple[float, float, PulseShape]]:
        w = torch.as_tensor(self.waveform)
        if not 1 <= count <= w.numel():
            raise ValueError(f"{count} pieces of a pulse of {w.numel()} samples")
        area = complex(w.sum())
        edges = [w.numel() * i // count for i in range(count + 1)]
        found, start = [], 0
        for i, stop in enumerate(edges[1:], 1):
            own = w[start:stop]
            if abs(complex(own.sum())) < 1e-2 * float(own.abs().sum()):
                if i < count:
                    continue
                if float(own.abs().sum()) and not found:
                    raise ValueError("the samples of the pulse cancel")
                if float(own.abs().sum()):  # the last joins the one before
                    start = found.pop()[0]
                    own = w[start:stop]
            found.append((start, stop))
            start = stop
        out = []
        for start, stop in found:
            piece = torch.zeros_like(w)
            piece[start:stop] = w[start:stop]
            fraction = abs(complex(piece.sum())) / abs(area)
            seconds = (stop - start) * self.dwell_s
            out.append((fraction, seconds, dataclasses.replace(self, waveform=piece)))
        return out

    @staticmethod
    def sinc(
        duration_ms: float,
        bandwidth_time: float = 4.0,
        *,
        window: float = 0.46,
        samples: int = 256,
    ) -> PulseShape:
        """A windowed sinc with ``bandwidth_time`` zero crossings, selecting
        a slice.  ``window`` 0.46 is Hamming's, 0.5 Hanning's."""
        crossings = bandwidth_time * (
            (torch.arange(samples, dtype=torch.float64) + 0.5) / samples - 0.5
        )
        shape = (1 - window) + window * torch.cos(
            math.pi * crossings / (bandwidth_time / 2)
        )
        duration = 1e-3 * duration_ms
        return PulseShape(
            shape * torch.sinc(crossings), duration / samples, bandwidth_time / duration
        )


#: What an ideal rotation is where other pulses of the train have a shape.
HARD = PulseShape(torch.ones(1, dtype=torch.float64), 1e-6)


def slice_positions(points: int, extent: float) -> torch.Tensor:
    """Where across the slice, in slice thicknesses from its centre."""
    if points < 1:
        raise ValueError(f"a slice needs at least one position, got {points}")
    if points == 1:
        return torch.zeros(1, dtype=torch.float64)
    return torch.linspace(-extent / 2, extent / 2, points, dtype=torch.float64)


def _composed(weight, theta, turn_z):
    """The pairs ``(turn_z, theta)`` of a pulse of samples ``weight * theta``
    that turns spins by ``turn_z`` more in each, and their derivatives by
    ``theta``."""
    points = len(turn_z) * len(theta)
    flips = torch.zeros((1, points, 2), dtype=torch.float64)
    flips[0, :, 0] = theta.repeat(len(turn_z))
    start = torch.zeros((4, points), dtype=torch.float64)
    start[0] = 1
    drive = torch.view_as_real(weight[None].resolve_conj()).contiguous()
    turns = turn_z.to(torch.float64).repeat_interleave(len(theta))
    with torch.enable_grad():
        flips.requires_grad_()
        pair = _Play.apply(drive, flips, None, None, turns, None, None, start)
        # Points do not depend on each other: one sweep per number of a pair.
        slopes = [
            torch.autograd.grad(pair[i].sum(), flips, retain_graph=True)[0][0, :, 0]
            for i in range(4)
        ]
    parts = [*pair.detach(), *slopes]
    shaped = [x.reshape(len(turn_z), len(theta)) for x in parts]
    return [torch.complex(*shaped[i : i + 2]) for i in range(0, 8, 2)]


def reach_of(flips) -> float:
    """How far in flip angles the table of a pulse goes that is played with these,
    with room for a B1 of 1.5."""
    return max(THETA_MAX, 1.5 * max(map(abs, flips), default=0.0))


def transition_table(
    shape: PulseShape, positions: torch.Tensor, reach: float = THETA_MAX
) -> torch.Tensor:
    """``(positions, BINS, 8)``: the pair (a, b) at every knot and its
    derivative by the flip angle, real before imaginary; the last is at ``reach``."""
    envelope = torch.as_tensor(shape.waveform).detach().cpu().to(torch.complex128)
    envelope = envelope.reshape(-1)
    area = envelope.sum()
    if not envelope.numel() or area.abs() <= 1e-6 * envelope.abs().sum():
        raise ValueError("a pulse that integrates to nothing has no flip angle")
    # Divided by its own integral: a spin on resonance turns through the flip
    # angle, about the axis at zero; the phase of the integral is the event's.
    theta = torch.linspace(0.0, reach, BINS, dtype=torch.float64)
    rate = 2 * math.pi * shape.bandwidth_hz * positions[:, None]
    # Off resonance the phase falls through the pulse, whose middle is where
    # the event sits (BlochSim's ``carrier_ramp``).
    samples = torch.arange(envelope.numel(), dtype=torch.float64)
    middle = (samples - 0.5 * (envelope.numel() - 1)) * shape.dwell_s
    weight = torch.zeros_like(envelope)
    for offset, power in shape.bands:
        turned = -2 * math.pi * offset * middle
        weight += torch.polar(torch.full_like(turned, math.sqrt(power)), turned)
    weight = envelope / area * weight
    a, b, da, db = _composed(weight, theta, rate[:, 0] * shape.dwell_s)
    # Referenced to the middle of the pulse, where the instantaneous event it
    # stands for sits; what a spin turns under the slice gradient either side
    # of it is what the rephaser rewinds.
    centre = torch.exp(0.5j * rate * shape.dwell_s * envelope.numel())
    parts = (a * centre, b, da * centre, db)
    parts = [torch.view_as_real(t.expand(len(positions), BINS)) for t in parts]
    return torch.cat(parts, -1).to(torch.float32)
