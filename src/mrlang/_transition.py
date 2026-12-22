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

import torch

BINS = 64
THETA_MAX = 2.0 * math.pi


@dataclasses.dataclass(frozen=True, eq=False)
class PulseShape:
    """The envelope of an RF pulse, samples of ``dwell_s`` seconds.

    Its scale does not matter: a pulse is played at the flip angle the train
    gives it.  The phase of its integral adds to that of the pulse.
    ``bandwidth_hz`` is how far the resonance moves across one slice thickness
    while it plays; zero selects no slice.
    """

    waveform: torch.Tensor
    dwell_s: float
    bandwidth_hz: float = 0.0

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
        (BlochSim's ``RfDefinition.saturation``)."""
        w = torch.as_tensor(self.waveform).detach().cpu().to(torch.complex128)
        if w.numel() < 2:  # BlochSim's instantaneous pulse
            return 2 * math.pi**2
        area = torch.trapezoid(w).abs().square() * self.dwell_s
        return math.pi * float(torch.trapezoid(w.abs().square()) / area)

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


def compose_spinor(drive: torch.Tensor, tangent: torch.Tensor, turn_z: torch.Tensor):
    """The Cayley-Klein pair of a pulse and its derivative along ``tangent``.

    One SU(2) rotation per sample (first dimension of ``drive``), in play
    order, about ``(drive.real, drive.imag, turn_z)`` in radians per sample.
    """
    spins = torch.broadcast_shapes(drive.shape[1:], turn_z.shape)
    a = torch.ones(spins, dtype=torch.complex128)
    b, da, db = torch.zeros_like(a), torch.zeros_like(a), torch.zeros_like(a)
    for sample, change in zip(drive, tangent, strict=True):
        square = sample.real**2 + sample.imag**2 + turn_z**2
        slope = 2 * (sample.real * change.real + sample.imag * change.imag)
        # Smooth functions of the squared angle, taken by series near the
        # origin, where the root has no derivative.
        turning = square > 1e-6
        safe = torch.where(turning, square, 1.0)
        angle = torch.sqrt(safe)
        cosine = torch.where(
            turning, torch.cos(angle / 2), 1 - square / 8 + square**2 / 384
        )
        scale = torch.where(
            turning, torch.sin(angle / 2) / angle, 0.5 - square / 48 + square**2 / 3840
        )
        dcosine = -0.25 * scale * slope
        dscale = slope * torch.where(
            turning, (0.5 * cosine - scale) / (2 * safe), -1 / 48 + square / 1920
        )
        across, dacross = sample.conj(), change.conj()
        step_a = cosine - 1j * turn_z * scale
        dstep_a = dcosine - 1j * turn_z * dscale
        step_b = -1j * across * scale
        dstep_b = -1j * (dacross * scale + across * dscale)
        a, b, da, db = (
            step_a * a - step_b * b.conj(),
            step_b * a.conj() + step_a * b,
            dstep_a * a + step_a * da - dstep_b * b.conj() - step_b * db.conj(),
            dstep_b * a.conj() + step_b * da.conj() + dstep_a * b + step_a * db,
        )
    return a, b, da, db


def slice_positions(points: int, extent: float) -> torch.Tensor:
    """Where across the slice, in slice thicknesses from its centre."""
    if points < 1:
        raise ValueError(f"a slice needs at least one position, got {points}")
    if points == 1:
        return torch.zeros(1, dtype=torch.float64)
    return torch.linspace(-extent / 2, extent / 2, points, dtype=torch.float64)


def transition_table(shape: PulseShape, positions: torch.Tensor) -> torch.Tensor:
    """``(positions, BINS, 8)``: the pair (a, b) at every knot and its
    derivative by the flip angle, real before imaginary."""
    envelope = torch.as_tensor(shape.waveform).detach().cpu().to(torch.complex128)
    envelope = envelope.reshape(-1)
    area = envelope.sum()
    if not envelope.numel() or area.abs() <= 1e-6 * envelope.abs().sum():
        raise ValueError("a pulse that integrates to nothing has no flip angle")
    # Divided by its own integral: a spin on resonance turns through the flip
    # angle, about the axis at zero; the phase of the integral is the event's.
    weight = (envelope / area)[:, None, None]
    theta = torch.linspace(0.0, THETA_MAX, BINS, dtype=torch.float64)
    rate = 2 * math.pi * shape.bandwidth_hz * positions[:, None]
    a, b, da, db = compose_spinor(
        weight * theta, weight.expand(-1, 1, BINS), rate * shape.dwell_s
    )
    # Referenced to the middle of the pulse, where the instantaneous event it
    # stands for sits; what a spin turns under the slice gradient either side
    # of it is what the rephaser rewinds.
    centre = torch.exp(0.5j * rate * shape.dwell_s * envelope.numel())
    parts = (a * centre, b, da * centre, db)
    parts = [torch.view_as_real(t.expand(len(positions), BINS)) for t in parts]
    return torch.cat(parts, -1).to(torch.float32)
