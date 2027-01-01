"""Signal models simulated by the compiled EPG kernel.

A sequence class writes its pulse train (``train()``); ``operator`` turns it
into the nonlinear operator a reconstruction composes with::

    fse = mr.FSE(flip=[160.0] * 16, ESP=8.0, TR=2500.0)
    M = fse.operator((256, 256), "T1", "T2",
                     bounds={"T1": (100, 5000), "T2": (10, 500)})
    F = E @ M                                   # E: any linear encoding
    x = mr.gauss_newton(F, y, M.initial(T1=1000.0, T2=80.0))
    maps = M.split(x)                           # T1, T2, amplitude

Names, units (ms, degrees) and defaults are BlochSim's, whose models are the
reference for the results.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping, Sequence

import torch

from ._adjoint import signal
from ._epg import (
    DRIVEN,
    NOT_ANALYTIC,
    PAIRS,
    PER_PULSE,
    PROPERTIES,
    Tables,
    Train,
    _lapses,
    beside,
    fitted,
    packed_products,
    products,
    simulate,
    simulation_kind,
)
from ._linop import LinearOperator, Mix, RealPart
from ._nlop import NonlinearOperator, narrowed
from ._pools import POOL_PROPERTIES
from ._pulse import GAMMA, spinors
from ._settling import carries_one_order, probes, steady
from ._stream import _SETTINGS, free_memory
from ._torchop import TorchOp
from ._transition import PulseShape, slice_positions

# Times enter the kernels as rates, and air is often exactly zero in a map: its
# infinite rate over an interval of zero would be NaN in every sample.  A
# clamped voxel has no signal after any real interval, and no derivative by the
# clamped time.  From BlochSim, ``sequence/_simulation.py``.
MINIMUM_RELAXATION_TIME_MS = 1e-6


def _numbers(value) -> list:
    """Numbers as floats, or as tensors where a gradient by them is asked for."""
    v = torch.as_tensor(value).to("cpu", torch.float64).reshape(-1)
    return list(v.unbind()) if v.requires_grad else v.tolist()


def _number(value):
    (v,) = _numbers(value)
    return v


def _radians(degrees):
    return degrees * (math.pi / 180.0)


def _per_pulse(value, count: int, what: str) -> list:
    v = _numbers(value)
    if len(v) == 1:
        v = v * count
    if len(v) != count:
        raise ValueError(f"{len(v)} values of {what} for {count} pulses")
    return v


def _tables_of(kind: str) -> dict[str, bool]:
    of = dict(field=bool(kind), diffusion="diffusion" in kind, pools="pools" in kind)
    return of | {k: True for k in ("flow", "shims") if k in kind}


def _repetitions(value: int | str) -> int | str:
    if value == "auto":
        return value
    if isinstance(value, str) or int(value) != value or value < 1:
        raise ValueError(f'repetitions is a positive number or "auto", not {value!r}')
    return int(value)


def _driven(size: torch.Tensor, phase: torch.Tensor) -> dict[str, torch.Tensor]:
    """The ``DRIVEN`` maps of shims, ``(shims, *voxels)``, behind that of no shim."""
    out = {}
    for name, v, idle in zip(DRIVEN, (size, phase), (1.0, 0.0), strict=True):
        none = v.new_full((1, *v.shape[1:]), idle)
        out[name] = torch.cat([none, v]).movedim(0, -1)
    return out


def _root_power(b1: torch.Tensor, dt, fields: torch.Tensor) -> torch.Tensor:
    """The root of the integral of ``|gamma B1|^2`` in each voxel, in rad/s^(1/2),
    without its samples: from what the channels' waveforms have in common."""
    together = (b1 * torch.as_tensor(dt, device=b1.device)) @ b1.mH
    power = (fields.conj() * (together.mT @ fields)).sum(0).real
    return 2 * math.pi * GAMMA * power.clamp_min(1e-30).sqrt()


class EPGSequence:
    """A pulse sequence simulated with extended phase graphs.

    Subclass it and return a ``mr.Train`` from ``train``; or pass a train.
    ``states`` is the number of dephasing orders kept, order zero included:
    raise it until the signal stops changing, or give ``"auto"`` for all the
    train reaches (8 to 64).  Diffusion and flow need the geometry of
    the gradient that makes one order: ``crusher_dephasing_rad``, the phase it
    winds across a voxel of ``voxel_size_m``.  Tissue that flows leaves its
    voxel, and what takes its place is at rest; ``inflow=False`` follows the
    same spins all the way.

    Angles and times may be tensors that require a gradient.  They are read
    when the sequence is made: make it again after changing them.

    ``repetitions="auto"`` gives the signal of the last of infinitely many
    playings of the train, from a few of them.

    A transmit array is given as ``transmit``, the complex field of each
    channel, ``(channels, *voxels)``, and by the ``shim`` its pulses are
    played with; B1 multiplies what they add up to.  One channel, without a
    shim, is a B1 with a phase.  PyTorch differentiates by both.  For the pulses
    of ``Train.array_pulse``, whose channels play a waveform each, ``positions``
    ``(3, *voxels)`` in m says where the voxels are in their gradients.  B0 turns
    spins by ``exp(-2j pi B0 t)``, during those pulses as well; ``mr.spinors``
    and ``mr.design`` count the other way, so a pulse is designed for ``-B0``.

    Pulses with a ``mr.PulseShape`` are followed at ``slice_samples`` places
    over ``slice_extent`` slice thicknesses, and the signal is their mean.
    """

    #: What every sample is multiplied by (the receiver's phase).
    receiver: complex = 1.0

    def __init__(
        self,
        train: Train | None = None,
        *,
        states: int | str = 10,
        crusher_dephasing_rad: float = 0.0,
        voxel_size_m: float | None = None,
        slice_samples: int = 1,
        slice_extent: float = 2.0,
        repetitions: int | str = 1,
        inflow: bool = True,
    ) -> None:
        self.repetitions = _repetitions(repetitions)
        self.inflow = bool(inflow)
        self._train = train
        if states == "auto":  # BlochSim's rule: all that is reached
            wound = sum(e[1] for e in self.train().events if e[0] == "dephase")
            wound *= 64 if self.settles else self.repetitions
            states = max(8, min(64, 1 + wound))
        self.states = int(states)
        self.slice_samples, self.slice_extent = int(slice_samples), slice_extent
        self.crusher_dephasing_rad = float(crusher_dephasing_rad)
        self.voxel_size_m = voxel_size_m

    def train(self) -> Train:
        if self._train is None:
            raise NotImplementedError("a sequence returns its Train from train()")
        t = Train()
        t.events, t.leaves = list(self._train.events), self._train.leaves
        t.shims, t.arrays = self._train.shims, self._train.arrays
        return t

    @property
    def settles(self) -> bool:
        return self.repetitions == "auto"

    def played(self) -> Train:
        """The train as often as it is played, the last playing recorded."""
        return self.train().repeat(1 if self.settles else self.repetitions)

    @property
    def tables(self) -> Tables:
        if "_tables" not in self.__dict__:
            self._tables = self._make_tables()
        return self._tables

    def _make_tables(
        self, train: Train | None = None, receiver: complex | None = None, **kind
    ) -> Tables:
        if kind.get("flow"):
            kind["flow"] = self.dephasing_per_m
            kind["washout"] = 1 / self.voxel_size_m if self.inflow else 0.0
        return (train or self.played()).tables(
            self.states,
            self.receiver if receiver is None else receiver,
            positions=slice_positions(self.slice_samples, self.slice_extent),
            **kind,
        )

    def tables_to_differentiate(self, properties: tuple[str, ...]) -> Tables:
        """The tables for derivatives by the sequence (see ``_adjoint``)."""
        cache = self.__dict__.setdefault("_tables_to_differentiate", {})
        kind = self._kind_to_differentiate(properties)
        if kind not in cache:
            cache[kind] = self._make_tables(self.played(), links=True, **dict(kind))
        return cache[kind]

    @staticmethod
    def _kind_to_differentiate(properties: tuple[str, ...]) -> tuple:
        pools = bool(set(POOL_PROPERTIES) & set(properties))
        flow = "velocity" in properties
        of_field = {"B0", "inv_efficiency", "D", "velocity"}
        kind = [
            ("field", pools or bool(of_field & set(properties))),
            ("diffusion", "D" in properties),
            ("pools", pools),
        ]
        shims = DRIVEN[0] in properties
        return tuple(kind + [("flow", True)] * flow + [("shims", True)] * shims)

    def tables_for(self, kind: str) -> Tables:
        """The tables for tissue of a kind (see ``simulation_kind``)."""
        if not kind:
            return self.tables
        cache = self.__dict__.setdefault("_tables_for", {})
        if kind not in cache:
            cache[kind] = self._make_tables(**_tables_of(kind))
        return cache[kind]

    def playings_for(self, kind: str, times: int, every: int = 1):
        """The tables of ``times`` recorded playings (see ``_settling``)."""
        return self._playings(tuple(_tables_of(kind).items()), times, every)

    def playings_to_differentiate(
        self, properties: tuple[str, ...], times: int, every: int = 1
    ):
        """The same for derivatives by the sequence."""
        kind = self._kind_to_differentiate(properties)
        return self._playings((*kind, ("links", True)), times, every)

    @functools.cached_property
    def tells_unrefocused_time(self) -> bool:
        """Whether orders and time grow together, which T2' needs."""
        return _lapses(
            (self.train().repeat(2) if self.settles else self.played()).events
        )[0]

    @functools.cached_property
    def duration(self) -> float:
        """Of one playing of the train, in seconds."""
        return self.train().duration

    def _playings(self, kind: tuple, times: int, every: int):
        cache = self.__dict__.setdefault("_playings_for", {})
        if (kind, times, every) not in cache:
            train = self.train()
            how = dict(kind)
            if times:
                made = self._make_tables(train.play(times, every), **how)
                made.parts = times
            elif carries_one_order(train) and not how.get("pools"):
                made = [
                    tuple(self._make_tables(t, 1.0, **how) for t in pair)
                    for pair in probes(train)
                ]
            else:
                made = None
            cache[kind, times, every] = made
        return cache[kind, times, every]

    @property
    def damping_scale(self) -> float:
        """What a diffusion coefficient in um^2/ms is multiplied by to give
        the rate the first order is damped at, in 1/s: k0^2, in SI units."""
        return self.dephasing_per_m**2 * 1e-9

    @property
    def dephasing_per_m(self) -> float:
        """What one order winds, in rad/m."""
        if not self.crusher_dephasing_rad or self.voxel_size_m is None:
            raise ValueError(
                "diffusion and flow need the sequence's crusher_dephasing_rad and "
                "voxel_size_m"
            )
        return self.crusher_dephasing_rad / self.voxel_size_m

    @functools.cached_property
    def _played_shims(self) -> tuple[list[torch.Tensor], bool]:
        """The shims, and whether every pulse has the same one."""
        train = self.train()
        used = {e[6] for e in train.events if e[0] == "pulse"}
        return train.shims, len(used) < 2

    def _drive(self, maps: Mapping, by=()) -> tuple[dict, torch.Tensor | None]:
        """The maps with ``transmit`` resolved, and the phase it gives the
        signal, or None (BlochSim, ``sequence/_transmit.py``).

        One shim for the whole train is a B1 and a phase of the voxel.  Several
        take ``DRIVEN`` maps, whose last axis is the shim; so does one where a
        derivative ``by`` B1 is asked for."""
        maps = {k: v for k, v in maps.items() if v is not None}
        fields, (shims, alike) = maps.pop("transmit", None), self._played_shims
        positions, arrays = maps.pop("positions", None), self.train().arrays
        if arrays:
            return self._rotations(maps, fields, positions, by), None
        if fields is None and not shims:
            return maps, None
        given = [v for v in (fields, *maps.values()) if isinstance(v, torch.Tensor)]
        device = given[0].device if given else torch.device("cpu")
        if not shims:
            shims = [torch.ones(1, dtype=torch.float32)]
        size, phase = self._fields(shims, fields, device)
        if alike and "B1" not in by:
            maps["B1"] = maps.get("B1", 1.0) * size[0]
            return maps, torch.polar(torch.ones_like(phase[0]), phase[0])
        return maps | _driven(size, phase), None

    @staticmethod
    def _fields(shims, fields, device) -> tuple[torch.Tensor, torch.Tensor]:
        """Size and phase of what the channels add up to, ``(shims, *voxels)``."""
        if len({w.shape for w in shims}) > 1:
            raise ValueError("the shims have different numbers of channels")
        weights = torch.stack([w.to(device, torch.complex64) for w in shims])
        if fields is None:
            field = weights.sum(1)
        else:
            fields = torch.as_tensor(fields, device=device).to(torch.complex64)
            if fields.dim() == 0 or fields.shape[0] != weights.shape[1]:
                raise ValueError(
                    f"transmit of shape {tuple(fields.shape)} for shims of "
                    f"{weights.shape[1]} channel(s), which are its first axis"
                )
            field = torch.tensordot(weights, fields, 1)
        return field.abs(), field.angle()

    def _rotations(self, maps: dict, fields, positions, by) -> dict:
        """The maps with what the pulses of an array do to each voxel, and the train's
        shims beside them."""
        if stray := {"B1", "B0"} & set(by):
            raise NotImplementedError(
                f"no derivative by {' and '.join(sorted(stray))} beside the signal for "
                "pulses with a waveform per channel, which they reshape; PyTorch "
                "differentiates the signal by them"
            )
        if self.slice_samples > 1:
            raise ValueError(
                "slice_samples is for shaped pulses; give the places across the slice "
                "as voxels with their positions"
            )
        if fields is None:
            raise ValueError("a pulse with a waveform per channel needs transmit")
        train, fields = self.train(), torch.as_tensor(fields)
        device, fields = fields.device, fields.to(torch.complex64)
        b0, b1 = (
            torch.as_tensor(maps.get(n, d)) for n, d in (("B0", 0.0), ("B1", 1.0))
        )
        b0, b1 = b0.to(device), b1.to(device)
        shapes = [fields.shape[1:], b0.shape, b1.shape]
        if positions is not None:
            positions = torch.as_tensor(positions, device=device)
            shapes.append(positions.shape[1:])
        voxels = torch.broadcast_shapes(*shapes)
        fields = fields.expand(-1, *voxels).flatten(1)
        driven = b1.expand(voxels).reshape(-1) * fields
        still = "B0" not in maps
        b0 = b0.expand(voxels).reshape(-1)
        if positions is not None:
            positions = positions.expand(-1, *voxels).flatten(1).mT
        columns = []
        for w in train.arrays:
            if w.b1.shape[0] != fields.shape[0]:
                raise ValueError(
                    f"b1 of {w.b1.shape[0]} channels for transmit of {fields.shape[0]}"
                )
            if w.gradient is not None and positions is None:
                raise ValueError("a pulse with a gradient needs the voxels' positions")
            b1, dt, scale, gradient = (
                x.to(device) if isinstance(x, torch.Tensor) else x
                for x in (w.b1, w.dt, w.scale, w.gradient)
            )
            b1 = scale * b1.to(torch.complex64)
            a, b = spinors(
                *(b1, dt),
                gradient=gradient,
                positions=None if gradient is None else positions,
                off_resonance=None if still else -b0,  # the train's sense
                maps=driven,
            )
            if not still:  # the waits around the pulse have its precession
                turned = -math.pi * w.seconds.to(device) * b0
                a = a * torch.polar(torch.ones_like(turned), turned)
            columns += [a.real, a.imag, b.real, b.imag]
            columns.append(_root_power(b1, dt, driven))
        shims = train.shims
        if shims:
            size, phase = self._fields(shims, fields, device)
        else:
            size = phase = torch.zeros(
                (0, fields.shape[1]), dtype=torch.float32, device=device
            )
        out = {**_driven(size, phase), PAIRS: torch.stack(columns, -1)}
        out = {k: v.reshape(*voxels, v.shape[-1]) for k, v in out.items()}
        return maps | out

    def __call__(self, T1, T2, B1=None, M0=1.0, **more) -> torch.Tensor:
        """The signal ``(samples, *voxels)`` of tissue given in ms; ``more``
        are other properties (see ``SequenceModel``).

        PyTorch differentiates it backward by the numbers of the sequence that
        were given as tensors requiring a gradient, and by the tissue."""
        maps, phase = self._drive(given := {"T1": T1, "T2": T2, "B1": B1, **more})
        shape, device = _common(maps, M0, phase)
        if torch.is_grad_enabled() and (
            self._designed or any(map(_wants_grad, (*maps.values(), phase)))
        ):
            y = signal(self, self._tissue(maps, shape, device))
            y = y.reshape(-1, *shape)
            if phase is not None:
                y = y * phase
            return y * torch.as_tensor(M0, device=device)
        M = self.operator(shape or (1,), known=given)
        x = torch.as_tensor(M0, device=device).to(torch.complex64)
        y = M(x.expand(shape or (1,))[None].contiguous())
        return y if shape else y[:, 0]

    @functools.cached_property
    def _designed(self) -> bool:
        """Whether a gradient by the sequence is asked for."""
        return bool(self.train().leaves)

    def _tissue(self, maps: Mapping, shape, device) -> dict[str, torch.Tensor]:
        """Maps in the units of the kernels, flat, for ``_adjoint``."""
        out = {}
        for name, v in maps.items():
            if v is None:
                continue
            v = torch.as_tensor(v, dtype=torch.float32, device=device)
            if name in PER_PULSE:
                out[name] = v.expand(*shape, v.shape[-1]).reshape(-1, v.shape[-1])
                continue
            v = v.expand(shape).reshape(-1)
            if name in ("T1", "T2"):
                v = v.clamp(min=MINIMUM_RELAXATION_TIME_MS)
            out[name] = v * self.damping_scale if name == "D" else v
        return out

    def derivatives(self, *names: str, **maps) -> torch.Tensor:
        """The signal of unit amplitude followed by its derivatives by the
        tissue properties ``names``: ``(1 + names, samples, *voxels)``.

        PyTorch differentiates it backward by the sequence and the tissue, as
        the signal, so that a sequence can be designed for the precision of a
        fit::

            flips.requires_grad_()
            J = mr.MRF(flips, TR=12.0, TI=20.0).derivatives("T1", "T2", T1=t1, T2=t2)
        """
        missing = [n for n in names if maps.get(n) is None]
        if missing:
            raise ValueError(f"derivatives by {missing} need their values")
        maps, phase = self._drive(maps, names)
        shape, device = _common(maps, phase)
        tissue = self._tissue(maps, shape, device)
        y = signal(self, tissue, names)
        y = y.movedim(1, 0) if names else y[None]
        if "D" in names:
            scale = torch.ones(1 + len(names), dtype=torch.float32, device=device)
            scale[1 + names.index("D")] = self.damping_scale
            y = y * scale[:, None, None]
        if phase is not None:
            y = y * phase.expand(shape).reshape(-1)
        return y.reshape(*y.shape[:2], *shape)

    def operator(
        self,
        shape: Sequence[int],
        *unknown: str,
        known: Mapping[str, object] | None = None,
        bounds: Mapping[str, tuple[float | None, float | None]] | None = None,
        scale: Mapping[str, float] | None = None,
        basis: torch.Tensor | None = None,
        rates: Sequence[str] = (),
        around: Mapping[str, float] | None = None,
    ) -> SequenceModel:
        """The sequence as an operator from maps to images; see SequenceModel."""
        return SequenceModel(
            self, shape, unknown, known, bounds, scale, basis, rates, around
        )


def _is_time(name: str) -> bool:
    return name.endswith(("T1", "T2", "T1D")) or name == "T2prime"


def _wants_grad(v) -> bool:
    return isinstance(v, torch.Tensor) and v.requires_grad


def _common(maps: Mapping, *more) -> tuple[torch.Size, torch.device]:
    """The voxels of the maps, and where they are."""
    given = [v for v in (*maps.values(), *more) if isinstance(v, torch.Tensor)]
    device = given[0].device if given else torch.device("cpu")
    shapes = [v.shape for v in more if isinstance(v, torch.Tensor)]
    for name, v in maps.items():
        if isinstance(v, torch.Tensor):
            shapes.append(v.shape[:-1] if name in PER_PULSE else v.shape)
    return torch.broadcast_shapes(*shapes), device


#: Bytes of derivatives made at a time where they are used up on the way.  On
#: four CPU cores 16 MiB took less time than 4 or 64; a card needs many voxels
#: at once to be busy.
SETTLING = {"cpu": 1 << 25, "cuda": 1 << 26}  # bytes, for a train until it repeats
SLAB = {"cpu": 16 << 20, "cuda": 64 << 20}


def jacobian_room(device: torch.device) -> int:
    """Bytes a kept Jacobian may take on ``device`` (see ``mr.memory``)."""
    settings = _SETTINGS.get()
    if settings.budget is not None:
        return settings.budget
    # Half of what may be planned with: the iterations on it need room too.
    return int(free_memory(device) * (1 - settings.headroom) / 2)


def _transposed(basis: torch.Tensor) -> torch.Tensor:
    """``basis.mT``, the same object every time (tables are cached by it)."""
    if "_mrlang_transposed" not in basis.__dict__:
        basis.__dict__["_mrlang_transposed"] = beside(basis).mT
    return basis.__dict__["_mrlang_transposed"]


class Halves:
    """Images ``amplitude * signal`` whose real signal is the last column of the
    derivative ``w (images, parameters, *spatial)`` in bfloat16, and beside it
    ``rest``, what that rounding left out.  2^-17 of the signal is lost, and two
    bytes a voxel and image are held beside ``w`` in the place of eight."""

    def __init__(self, w: torch.Tensor, rest: torch.Tensor, amplitude) -> None:
        self.w, self.rest, self.amplitude = w, rest, amplitude

    def __getitem__(self, t: int) -> torch.Tensor:
        v = self.w[t, -1].float()
        return (v if self.rest is None else v.add_(self.rest[t])) * self.amplitude

    def round(self) -> None:
        """From here on as exact as the derivative is."""
        self.rest = None


class SequenceModel(NonlinearOperator):
    """``x (parameters, *shape) -> images (samples, *shape)``.

    ``x`` is complex.  Its first entries are the unknown properties, in the
    order given, of which only the real part counts; the last is the complex
    amplitude (proton density and receive phase).  A property with ``bounds``
    is solved for through a variable that cannot leave them (BlochSim's
    transforms), one without in units of its ``scale``, counted from
    ``around`` (zero where not given); ``initial`` and ``split`` convert.  A
    relaxation time named in ``rates`` is solved for through its rate, in 1/s
    over its ``scale``, as BART's ``moba`` does: the signal is closer to
    linear in it, and sparse maps are maps of rates.

    ``known`` gives the other properties, as numbers or maps: T1 and T2 in
    ms, B1 relative, B0 in Hz, ``inv_efficiency`` (the fraction of a perfect
    inversion), T2prime in ms the diffusion coefficient D in um^2/ms
    and the velocity along the gradient in m/s, which adds phase as B0 does.
    One that is not named costs nothing.

    More pools of the voxel exchange with its free water when they are named,
    as in BlochSim: ``poolB_fraction``, ``_exchange`` (1/s), ``_T1``, ``_T2``
    and ``_shift`` (Hz), then ``poolC`` and so on, and a semisolid pool by
    ``bound_fraction``, ``bound_exchange``, ``bound_T1`` and ``bound_T2``.
    Pulses saturate that one, by the power their ``mr.PulseShape`` has.  With
    ``bound_T1D`` (ms) it holds dipolar order as well, which pulses off resonance
    turn its magnetization into, unless they are played on both sides at once
    (inhomogeneous magnetization transfer).

    ``basis`` ``(coefficients, samples)``, with orthonormal rows, makes the
    output the coefficients of the train on it: the train is projected while
    it is simulated and its samples are never stored.

    ``linearize(x)`` simulates once, with derivatives, and returns a compiled
    linear operator: one small matrix per voxel.  Iterations on it do not
    simulate again, and it fuses with the encoding around it.  When those
    matrices would not fit in memory (see ``mr.memory``) it simulates per
    application instead, a chunk of voxels at a time; ``plan`` says which.
    """

    def __init__(
        self,
        sequence: EPGSequence,
        shape: Sequence[int],
        unknown: Sequence[str] = (),
        known: Mapping[str, object] | None = None,
        bounds: Mapping | None = None,
        scale: Mapping | None = None,
        basis: torch.Tensor | None = None,
        rates: Sequence[str] = (),
        around: Mapping[str, float] | None = None,
    ) -> None:
        self.sequence, self.shape = sequence, tuple(shape)
        self.rates = frozenset(rates)
        self.unknown = tuple(unknown)
        self.bounds, self.scale = dict(bounds or {}), dict(scale or {})
        self.around = dict(around or {})
        known, self._phase = sequence._drive(known or {}, self.unknown)
        self._driven = {k: known.pop(k) for k in PER_PULSE if k in known}
        for name in (*self.unknown, *known):
            if name not in PROPERTIES:
                raise ValueError(
                    f"{name!r} is not a property of this model: {', '.join(PROPERTIES)}"
                )
        if len(set(self.unknown)) != len(self.unknown) or set(self.unknown) & set(
            known
        ):
            raise ValueError("a property is named twice")
        for name in ("T1", "T2"):
            if name not in self.unknown and name not in known:
                raise ValueError(f"{name} is neither unknown nor given in known=")
        for label, given in (("bounds", self.bounds), ("scale", self.scale)):
            if set(given) - set(self.unknown):
                raise ValueError(
                    f"{label} of {sorted(set(given) - set(self.unknown))}, "
                    "which is not solved for"
                )
        for name in self.rates:
            if name not in self.unknown or not _is_time(name):
                raise ValueError(f"{name} in rates= is no relaxation time solved for")
            if name in self.bounds:
                raise ValueError(f"{name} has bounds or is a rate, not both")
        for name in self.around:
            if name not in self.unknown or name in self.bounds or name in self.rates:
                raise ValueError(
                    f"{name} in around= is no unknown without bounds and rates"
                )
        for name, (low, high) in self.bounds.items():
            if low is not None and high is not None and not low < high:
                raise ValueError(f"the bounds of {name} are not increasing")
        self.known = {
            k: torch.as_tensor(v, dtype=torch.float32).resolve_neg()
            for k, v in known.items()
        }
        self.kind = simulation_kind((*self.unknown, *known, *self._driven))
        if "flow" in self.kind:
            sequence.dephasing_per_m  # noqa: B018  (raises where it is not known)
        if "diffusion" in self.kind:
            self._damping = sequence.damping_scale
        if "T2prime" in (*self.unknown, *known) and not sequence.tells_unrefocused_time:
            raise ValueError(NOT_ANALYTIC)
        samples = sequence.tables.samples
        if basis is not None:
            if basis.dim() != 2 or basis.shape[1] != samples:
                raise ValueError(
                    f"a basis of shape {tuple(basis.shape)} for {samples} samples"
                )
        self.basis = None if basis is None else _transposed(basis)
        self._given_basis = basis
        self.rows = samples if basis is None else basis.shape[0]
        self.ishape = (len(self.unknown) + 1, *self.shape)
        self.oshape = (self.rows, *self.shape)
        self._on: dict = {}

    def _moved(self, move) -> SequenceModel:
        new = super()._moved(move)
        new._on = {}  # kept by device
        return new

    @property
    def tables(self) -> Tables:
        return self.sequence.tables_for(self.kind)

    def _voxels(self, axis: int, at: int, count: int):
        if self._driven or self._phase is not None:
            return None  # what the pulses are at every voxel
        few, size = narrowed(self, axis, count), self.shape[axis]
        few.shape, few._on, behind = few.ishape[1:], {}, len(self.shape) - axis
        few.known = {
            k: (
                v.narrow(-behind, at, count)
                if v.dim() >= behind and v.shape[-behind] == size > 1
                else v
            )
            for k, v in self.known.items()
        }
        return few

    # -- between variables and properties ---------------------------------------

    def _natural(self, name: str, x: torch.Tensor):
        """A property and its derivative by the variable that stands for it."""
        low, high = self.bounds.get(name, (None, None))
        scale = float(self.scale.get(name, 1.0))
        v = x * scale
        if name in self.rates:
            # A rate of zero or less is that of the longest time, far below the
            # bounds that priors put on rates (BART's 1e-3): a voxel held at a
            # bound must have a derivative, or it never leaves it.
            time = 1e3 / v.clamp_min(1e-6)
            return time, torch.where(v > 1e-6, -1e-3 * scale * time * time, 0.0)
        if low is not None and high is not None:
            s = torch.sigmoid(v)
            return low + (high - low) * s, (high - low) * scale * s * (1 - s)
        if low is not None:
            return low + torch.nn.functional.softplus(v), scale * torch.sigmoid(v)
        if high is not None:
            return high - torch.nn.functional.softplus(-v), scale * torch.sigmoid(-v)
        return v + self.around.get(name, 0.0), torch.full_like(v, scale)

    def initial(self, amplitude=1.0, **values) -> torch.Tensor:
        """The variables that stand for ``values`` of the unknown properties
        (numbers or maps).  One left out starts in the middle of its bounds."""
        stray = set(values) - set(self.unknown)
        if stray:
            raise ValueError(f"{sorted(stray)} is not solved for")
        device = next(
            (v.device for v in (*values.values(), amplitude) if torch.is_tensor(v)),
            torch.device("cpu"),
        )
        rows = []
        for name in self.unknown:
            low, high = self.bounds.get(name, (None, None))
            if name in values:
                v = torch.as_tensor(values[name], dtype=torch.float32, device=device)
            elif low is not None and high is not None:
                v = torch.tensor(0.5 * (low + high), dtype=torch.float32, device=device)
            else:
                raise ValueError(f"{name} needs a starting value")
            if (low is not None and bool((v <= low).any())) or (
                high is not None and bool((v >= high).any())
            ):
                raise ValueError(f"{name} starts outside its bounds ({low}, {high})")
            if name in self.rates:
                v = 1e3 / v
            elif low is not None and high is not None:
                v = torch.logit((v - low) / (high - low))
            elif low is not None:
                v = _softplus_inverse(v - low)
            elif high is not None:
                v = -_softplus_inverse(high - v)
            else:
                v = v - self.around.get(name, 0.0)
            rows.append(v.expand(self.shape) / float(self.scale.get(name, 1.0)))
        rho = torch.as_tensor(amplitude, device=device).to(torch.complex64)
        rows = [r.to(torch.complex64) for r in rows] + [rho.expand(self.shape)]
        return torch.stack(rows)

    def split(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """The property maps, in their units, and the complex amplitude."""
        out = {
            name: self._natural(name, x[k].real)[0]
            for k, name in enumerate(self.unknown)
        }
        return {**out, "amplitude": x[-1]}

    # -- simulation ---------------------------------------------------------------

    def _learned(self) -> bool:
        return super()._learned() or self.sequence._designed

    def _recorded(self, x: torch.Tensor) -> torch.Tensor:
        """The signal for derivatives by what the operator was given too: known
        maps, transmit fields, the basis, the sequence's numbers."""
        maps = {**self.known, **self._driven, **self.split(x)}
        amplitude = maps.pop("amplitude")
        y = signal(self.sequence, self.sequence._tissue(maps, self.shape, x.device))
        if self._given_basis is not None:
            y = self._given_basis.conj().to(x.device, y.dtype) @ y
        if self._phase is not None:
            amplitude = amplitude * self._phase
        return y.reshape(self.oshape) * amplitude

    def _known(self, device: torch.device) -> dict[str, torch.Tensor]:
        if device not in self._on:
            self._on[device] = {
                k: (
                    v.to(device).expand(self.shape).reshape(-1)
                    if v.dim()
                    else v.to(device).expand(math.prod(self.shape))
                )
                for k, v in self.known.items()
            }
            for k, v in self._driven.items():
                v = v.detach().to(device, torch.float32)
                v = v.expand(*self.shape, v.shape[-1]).reshape(-1, v.shape[-1])
                self._on[device][k] = v
        return self._on[device]

    def _tissue(self, x: torch.Tensor, voxels: slice):
        """The properties at ``x (parameters, V)``, as the simulation takes them,
        and their derivatives by the unknowns."""
        tissue = {n: v[voxels] for n, v in self._known(x.device).items()}
        slopes = []
        for i, name in enumerate(self.unknown):
            tissue[name], slope = self._natural(name, x[i].real)
            slopes.append(slope)
        times = [n for n in PROPERTIES if _is_time(n)]
        for name in times:
            if name in self.unknown:
                at = self.unknown.index(name)
                slopes[at] = slopes[at] * (tissue[name] > MINIMUM_RELAXATION_TIME_MS)
            if name in tissue:
                tissue[name] = tissue[name].clamp_min(MINIMUM_RELAXATION_TIME_MS)
        if "D" in tissue:
            tissue["D"] = tissue["D"] * self._damping
            slopes = [
                s * self._damping if n == "D" else s
                for n, s in zip(self.unknown, slopes, strict=True)
            ]
        return tissue, slopes

    def _phases(self, device: torch.device, voxels: slice) -> torch.Tensor:
        return self._phase.detach().to(device).expand(self.shape).reshape(-1)[voxels]

    def _sums(self) -> bool:
        """Whether a kernel makes ``_products``."""
        if self.basis is not None or self.sequence.settles:
            return False
        return fitted(self.tables, self.unknown, self.kind) is not None

    def _products(
        self, x: torch.Tensor, y: torch.Tensor, derivatives: bool = True
    ) -> torch.Tensor:
        """The products ``v_a^H v_b``, ``a <= b``, of every voxel's columns
        ``[J, M(x) - y]``, summed by the kernel while it simulates: ``(n, n, V)``,
        and no signal is stored.  ``x`` is ``(parameters, V)``, ``y (rows, V)``.
        Without ``derivatives`` the columns are the last two."""
        tissue, slopes = self._tissue(x, slice(None))
        amplitude, turn = self._turned(x[-1], slice(None))
        wrt = self.unknown if derivatives else ()
        G = products(self.tables, tissue, y, amplitude, wrt=wrt)
        scale = [x[-1] * f for f in slopes] if derivatives else []
        for i, f in enumerate(scale):
            G[i] *= f.conj()
            G[:, i] *= f
        if turn is not None:
            G[:-1, -1] *= turn.conj()
        return G

    def _packed(self, x, y, derivatives: bool, voxels: slice):
        """The ``products`` of the kernel at ``x (parameters, V)``, the ``voxels``,
        which of its columns are which, and what ``_products`` multiplies them by: the
        slopes of the unknowns, and the phase or None."""
        tissue, slopes = self._tissue(x, voxels)
        amplitude, turn = self._turned(x[-1], voxels)
        wrt = self.unknown if derivatives else ()
        packed, at = packed_products(self.tables, tissue, y, amplitude, wrt=wrt)
        return packed, at, slopes if derivatives else [], turn

    def _turned(self, amplitude: torch.Tensor, voxels: slice):
        """The amplitude with the phase of the signal, and that phase or None."""
        if self._phase is None:
            return amplitude, None
        turn = self._phases(amplitude.device, voxels)
        return amplitude * turn, turn

    def _simulate(
        self,
        x: torch.Tensor,
        derivatives: bool,
        voxels: slice | None = None,
        sliced: bool = False,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The Jacobian ``(rows, parameters, V)`` of some voxels, whose last
        column is the signal of a unit amplitude; that column alone without
        ``derivatives``.  ``sliced``: ``x`` holds those voxels only."""
        voxels = slice(None) if voxels is None else voxels
        x = x.reshape(x.shape[0], -1)
        if not sliced:
            x = x[:, voxels]
        k, count = len(self.unknown), x.shape[1]
        tissue, slopes = self._tissue(x, voxels)
        columns = k + 1 if derivatives else 1
        J = out
        if J is None:
            shape = (self.rows, columns, count)
            J = torch.empty(shape, dtype=torch.complex64, device=x.device)
        if not self.rows and x.device.type == "cpu":
            # No coefficients to simulate. Steady-state sizing divides by
            # the bytes per voxel and requires a nonempty projection.
            return J
        more = {}
        if derivatives and k:
            more = dict(
                wrt=self.unknown,
                amplitude=x[-1].resolve_conj(),
                chain=torch.stack(slopes),
                jacobian=J[:, :k],
            )
        if self.sequence.settles:
            steady(
                functools.partial(self.sequence.playings_for, self.kind),
                self.sequence.duration,
                self.sequence.receiver,
                tissue,
                J[:, -1],
                room=min(SETTLING[x.device.type], jacobian_room(x.device) // 4),
                basis=self.basis,
                **more,
            )
        else:
            simulate(self.tables, tissue, J[:, -1], basis=self.basis, **more)
        if self._phase is not None:
            J.mul_(self._phases(x.device, voxels))
        return J

    def _evaluate(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(torch.complex64)
        y = self._simulate(x, False)[:, 0]
        return y.mul_(x[-1].reshape(-1)).reshape(self.oshape)

    def _fits(self, device: torch.device) -> tuple[bool, int, int]:
        """Whether the Jacobian fits, its bytes, and the bytes it may take."""
        need = 8 * self.rows * math.prod(self.ishape)
        room = jacobian_room(device)
        return need <= room, need, room

    def _slabs(self, device: torch.device, each: int | None = None) -> list[slice]:
        """The voxels, as many at a time as have matrices of ``SLAB`` bytes, or
        of what there is room for; ``each``: the bytes of one."""
        voxels = math.prod(self.shape)
        if each is None:
            each = 8 * self.rows * (len(self.unknown) + 1)
        room = min(jacobian_room(device), SLAB.get(device.type, 64 << 20))
        step = max(1, min(voxels, room // each))
        if step > 64:
            step = step // 64 * 64  # whole vectors of the kernels
        return [slice(v, min(v + step, voxels)) for v in range(0, voxels, step)]

    def _evaluate_and_linearize(self, x: torch.Tensor):
        x = x.detach().to(torch.complex64)
        fits, _, _ = self._fits(x.device)
        if not fits:
            return self._evaluate(x), self._per_application(x)
        J = self._simulate(x, True)
        y = (J[:, -1] * x[-1].reshape(-1)).reshape(self.oshape)
        return y, self._jacobian(J)

    def _relinearize(self, x: torch.Tensor, J: LinearOperator | None):
        if (
            J is None
            or isinstance(J, TorchOp)
            or (not self.rows and x.device.type == "cpu")
        ):
            return self._evaluate_and_linearize(x)
        held = J._factors()[0].weights
        columns = held.reshape(self.rows, self.ishape[0], -1)
        self._simulate(x, True, out=columns)
        held[:0].zero_()  # what is derived from it sees that it changed
        return (columns[:, -1] * x[-1].reshape(-1)).reshape(self.oshape), J

    #: How a solver keeps the derivative where it is real but for the
    #: amplitude: a rounding of 2^-9 of each entry changes the way to the
    #: solution, not where the data are met, and takes a third of the memory.
    #: None: complex, in single precision.
    storage: torch.dtype | None = torch.bfloat16
    _turns = False  # whether a signal turned out not to be real

    def _stored(self, device: torch.device) -> bool:
        """Whether the derivative can be kept in ``storage``."""
        if (
            (not self.rows and device.type == "cpu")
            or self._phase is not None
            or self._turns
            or self.storage is None
        ):
            return False
        need = 2 * self.rows * math.prod(self.ishape)
        # The ranks that have kernels.
        return 1 <= len(self.shape) <= 3 and need <= jacobian_room(device)

    def _fill(self, x: torch.Tensor, w: torch.Tensor, keep) -> bool:
        """The derivative for amplitudes of one into ``w``, some voxels at a
        time; ``keep(voxels, signal)`` takes the signal.  False where they are not
        real."""
        flat = x.reshape(self.ishape[0], -1)
        for part in self._slabs(x.device):
            at = flat[:, part].clone()
            at[-1] = 1.0
            columns = self._simulate(at, True, part, sliced=True)
            # The phase of a receiver that alternates is only as exact as pi.
            size = columns.real.abs().amax((0, 2))
            if bool((columns.imag.abs().amax((0, 2)) > 2**-20 * size).any()):
                self._turns = True
                return False
            keep(part, columns[:, -1])
            w.view(self.rows, self.ishape[0], -1)[:, :, part] = columns.real
        return True

    def _halves(self, x: torch.Tensor) -> tuple[Halves, LinearOperator] | None:
        """The images as `Halves`, which hold the derivative too, and what
        follows its matrices; None where it cannot be kept so."""
        self._check(x)
        x = x.detach().to(torch.complex64)
        if not self._stored(x.device):
            return None
        w = x.new_empty((self.rows, *self.ishape), dtype=self.storage)
        rest = w.new_empty((self.rows, math.prod(self.shape)))

        def keep(part: slice, signal: torch.Tensor) -> None:
            rest[:, part] = (signal.real - signal.real.to(w.dtype)).to(w.dtype)

        if not self._fill(x, w, keep):
            return None
        amplitude = x[-1].clone()
        real = RealPart(self.ishape, len(self.unknown), amplitude)
        return Halves(w, rest.view(self.oshape), amplitude), real

    def _framed_linearization(self, x):
        from ._rounding import halves

        if halves() or not self._stored(x.device) or not self._fits(x.device)[0]:
            return super()._framed_linearization(x)
        # WithinVoxels needs derivatives at unit amplitude, even where
        # amplitude is zero. Keep both components of the unrounded model.
        unit = x.detach().to(torch.complex64).clone()
        amplitude = unit[-1].clone()
        unit[-1] = 1
        w = self._simulate(unit, True).reshape(self.rows, *self.ishape)
        size = w.real.abs().amax((0, 1))
        if bool((w.imag.abs().amax((0, 1)) > 2**-20 * size).any()):
            return self._evaluate_and_linearize(x)
        real = RealPart(self.ishape, len(self.unknown), amplitude)
        return w[:, -1] * amplitude, Mix(w, self.ishape, axis=0) @ real

    def _approximate(self, x: torch.Tensor, J: LinearOperator | None):
        self._check(x)
        x = x.detach().to(torch.complex64)
        if not self._stored(x.device):
            return self._relinearize(x, J)
        voxels = math.prod(self.shape)
        kept = None if J is None or isinstance(J, TorchOp) else J._factors()
        if kept is not None and kept[1].scale is None:
            return self._relinearize(x, J)
        amplitude = x[-1].reshape(-1).clone()
        if kept is None:
            w = torch.empty(
                (self.rows, *self.ishape), dtype=self.storage, device=x.device
            )
        else:
            w = kept[0].weights
        y = torch.empty((self.rows, voxels), dtype=x.dtype, device=x.device)

        def keep(part: slice, signal: torch.Tensor) -> None:
            torch.mul(signal, amplitude[part], out=y[:, part])

        if not self._fill(x, w, keep):
            return self._relinearize(x, None)
        y, amplitude = y.reshape(self.oshape), amplitude.reshape(self.shape)
        if kept is not None:
            kept[1].scale.copy_(amplitude)
            w[:0].zero_()
            return y, J
        real = RealPart(self.ishape, len(self.unknown), amplitude)
        return y, Mix(w, self.ishape, axis=0) @ real

    def linearize(self, x: torch.Tensor) -> LinearOperator:
        self._check(x)
        x = x.detach().to(torch.complex64)
        fits, _, _ = self._fits(x.device)
        if not fits:
            return self._per_application(x)
        return self._jacobian(self._simulate(x, True))

    def _jacobian(self, J: torch.Tensor) -> LinearOperator:
        if not self.rows and J.device.type == "cpu":
            from ._algebra import Zero

            return Zero(self.oshape, self.ishape)
        mix = Mix(J.reshape(self.rows, *self.ishape), self.ishape, axis=0)
        return mix @ RealPart(self.ishape, len(self.unknown))

    def _per_application(self, x: torch.Tensor) -> LinearOperator:
        """The Jacobian when it is too large to keep: each product simulates
        again, a chunk of voxels at a time."""
        voxels, k = math.prod(self.shape), len(self.unknown)
        chunks = self._slabs(x.device)

        def forward(d):
            d = d.to(torch.complex64).reshape(k + 1, voxels)
            d = torch.cat([d[:k].real.to(d.dtype), d[k:]])
            out = torch.empty((self.rows, voxels), dtype=d.dtype, device=d.device)
            for c in chunks:
                J = self._simulate(x, True, c)
                out[:, c] = torch.einsum("rkv,kv->rv", J, d[:, c])
            return out.reshape(self.oshape)

        def adjoint(y):
            y = y.to(torch.complex64).reshape(self.rows, voxels)
            out = torch.empty((k + 1, voxels), dtype=y.dtype, device=y.device)
            for c in chunks:
                J = self._simulate(x, True, c)
                out[:, c] = torch.einsum("rkv,rv->kv", J.conj(), y[:, c])
            out[:k].imag.zero_()
            return out.reshape(self.ishape)

        return TorchOp(
            forward,
            self.ishape,
            self.oshape,
            adjoint=adjoint,
            name=f"Jacobian of {type(self.sequence).__name__}, simulated per "
            f"application in {len(chunks)} chunk(s)",
        )

    def _describe(self, device: str) -> list[str]:
        t = self.tables
        fits, need, room = self._fits(torch.device(device))
        states = "complex" if t.phased else "real"
        out = f"{t.samples} samples" + (
            f" projected on {self.rows} coefficients" if self.basis is not None else ""
        )
        line = (
            f"{self!r}  [compiled EPG: {t.pulse_ints.shape[0]} pulses, {t.states} "
            f"orders, {states} states, {out}"
            + (", played to its steady state]" if self.sequence.settles else "]")
        )
        how = (
            f"kept, {need / 2**20:.1f} MiB: one matrix per voxel, fuses with "
            "the encoding"
            if fits
            else f"simulated per application: {need / 2**20:.1f} MiB would not fit in "
            f"{room / 2**20:.1f} MiB"
        )
        return [
            line,
            f"  derivative by {', '.join((*self.unknown, 'amplitude'))}: {how}",
        ]

    def __repr__(self) -> str:
        return f"{type(self.sequence).__name__}({self.ishape} -> {self.oshape})"


def _softplus_inverse(v: torch.Tensor) -> torch.Tensor:
    return v + torch.log(-torch.expm1(-v))


class FSE(EPGSequence):
    """Fast spin echo: an excitation and refocusing pulses between crushers,
    one sample per echo.  The arguments are those of BlochSim's ``FSEModel``:
    ``flip`` (degrees, one per echo), ``ESP`` and ``TR`` in ms, ``phases`` of
    the refocusing pulses.  The last of ``repetitions`` trains is recorded, or
    the steady state with ``"auto"``.
    ``exc_shape`` and ``shape`` are the envelopes of the excitation and the
    refocusing pulses (``mr.PulseShape``)."""

    def __init__(
        self,
        flip,
        ESP: float,
        phases=0.0,
        exc_flip: float = 90.0,
        exc_phase: float = 90.0,
        TR: float = 1e6,
        *,
        states: int | str = 10,
        repetitions: int | str = 2,
        inflow: bool = True,
        crusher_dephasing_rad: float = 0.0,
        voxel_size_m: float | None = None,
        exc_shape: PulseShape | None = None,
        shape: PulseShape | None = None,
        slice_samples: int = 1,
        slice_extent: float = 2.0,
    ) -> None:
        self.shape = shape
        self.exc_shape = exc_shape
        flips = _numbers(flip)
        self.flip, self.phases = flips, _per_pulse(phases, len(flips), "phases")
        self.ESP, self.TR = _number(ESP), _number(TR)
        self.exc_flip, self.exc_phase = _number(exc_flip), _number(exc_phase)
        super().__init__(
            states=states,
            crusher_dephasing_rad=crusher_dephasing_rad,
            voxel_size_m=voxel_size_m,
            slice_samples=slice_samples,
            slice_extent=slice_extent,
            repetitions=repetitions,
            inflow=inflow,
        )

    def train(self) -> Train:
        half = 0.5e-3 * self.ESP
        t = Train().pulse(
            _radians(self.exc_flip), _radians(self.exc_phase), self.exc_shape
        )
        for flip, phase in zip(self.flip, self.phases, strict=True):
            phase = _radians(phase)
            t.wait(half).dephase()
            t.pulse(_radians(flip), phase, self.shape)
            t.dephase().wait(half).sample(phase)
        t.wait(1e-3 * self.TR - 2 * half * len(self.flip))
        return t


class MRF(EPGSequence):
    """Fingerprinting with an unbalanced SSFP train after an inversion, one
    sample per pulse.  The arguments are those of BlochSim's ``MRFModel``:
    ``flip`` and ``phases`` in degrees, ``TR`` and ``TI`` in ms; ``shape`` is
    the envelope of the pulses (``mr.PulseShape``)."""

    receiver = 1j

    def __init__(
        self,
        flip,
        TR,
        TI: float = 0.0,
        phases=0.0,
        *,
        inv_efficiency: float = 1.0,
        states: int | str = 10,
        repetitions: int | str = 1,
        inflow: bool = True,
        crusher_dephasing_rad: float = 0.0,
        voxel_size_m: float | None = None,
        shape: PulseShape | None = None,
        slice_samples: int = 1,
        slice_extent: float = 2.0,
    ) -> None:
        self.shape = shape
        flips = _numbers(flip)
        self.flip, self.phases = flips, _per_pulse(phases, len(flips), "phases")
        self.TR, self.TI = _per_pulse(TR, len(flips), "TR"), _number(TI)
        self.inv_efficiency = _number(inv_efficiency)
        super().__init__(
            states=states,
            crusher_dephasing_rad=crusher_dephasing_rad,
            voxel_size_m=voxel_size_m,
            slice_samples=slice_samples,
            slice_extent=slice_extent,
            repetitions=repetitions,
            inflow=inflow,
        )

    def train(self) -> Train:
        t = Train().invert(self.inv_efficiency).wait(1e-3 * self.TI)
        for flip, phase, TR in zip(self.flip, self.phases, self.TR, strict=True):
            phase = _radians(phase)
            t.pulse(_radians(flip), phase, self.shape)
            t.sample(phase).dephase().wait(1e-3 * TR)
        return t
