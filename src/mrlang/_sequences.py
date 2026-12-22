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

from ._epg import PROPERTIES, Tables, Train, simulate, simulation_kind
from ._linop import LinearOperator, Mix, RealPart
from ._nlop import NonlinearOperator
from ._settling import PLAYINGS, carries_one_order, probes, steady
from ._stream import _SETTINGS, free_memory
from ._torchop import TorchOp
from ._transition import PulseShape, slice_positions

# Times enter the kernels as rates, and air is often exactly zero in a map: its
# infinite rate over an interval of zero would be NaN in every sample.  A
# clamped voxel has no signal after any real interval, and no derivative by the
# clamped time.  From BlochSim, ``sequence/_simulation.py``.
MINIMUM_RELAXATION_TIME_MS = 1e-6


def _per_pulse(value, count: int, what: str) -> list[float]:
    v = torch.as_tensor(value, dtype=torch.float64).reshape(-1).tolist()
    if len(v) == 1:
        v = v * count
    if len(v) != count:
        raise ValueError(f"{len(v)} values of {what} for {count} pulses")
    return v


def _tables_of(kind: str) -> dict[str, bool]:
    return dict(field=bool(kind), diffusion=kind == "diffusion", pools="pools" in kind)


def _repetitions(value: int | str) -> int | str:
    if value == "auto":
        return value
    if isinstance(value, str) or int(value) != value or value < 1:
        raise ValueError(f'repetitions is a positive number or "auto", not {value!r}')
    return int(value)


class EPGSequence:
    """A pulse sequence simulated with extended phase graphs.

    Subclass it and return a ``mr.Train`` from ``train``; or pass a train.
    ``states`` is the number of dephasing orders kept, order zero included:
    raise it until the signal stops changing, or give ``"auto"`` for all the
    train reaches (8 to 64).  Diffusion needs the geometry of
    the gradient that makes one order: ``crusher_dephasing_rad``, the phase it
    winds across a voxel of ``voxel_size_m``.

    ``repetitions="auto"`` gives the signal of the last of infinitely many
    playings of the train, from a few of them.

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
    ) -> None:
        self.repetitions = _repetitions(repetitions)
        self._train = train
        if states == "auto":  # BlochSim's rule: all that is reached
            wound = sum(e[1] for e in self.train().events if e[0] == "dephase")
            wound *= PLAYINGS[-1] if self.settles else self.repetitions
            states = max(8, min(64, 1 + wound))
        self.states = int(states)
        self.slice_samples, self.slice_extent = int(slice_samples), slice_extent
        self.crusher_dephasing_rad = float(crusher_dephasing_rad)
        self.voxel_size_m = voxel_size_m

    def train(self) -> Train:
        if self._train is None:
            raise NotImplementedError("a sequence returns its Train from train()")
        t = Train()
        t.events = list(self._train.events)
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
        return (train or self.played()).tables(
            self.states,
            self.receiver if receiver is None else receiver,
            positions=slice_positions(self.slice_samples, self.slice_extent),
            **kind,
        )

    def tables_for(self, kind: str) -> Tables:
        """The tables for tissue of a kind (see ``simulation_kind``)."""
        if not kind:
            return self.tables
        cache = self.__dict__.setdefault("_tables_for", {})
        if kind not in cache:
            cache[kind] = self._make_tables(**_tables_of(kind))
        return cache[kind]

    def playings_for(self, kind: str, times: int):
        """The tables of ``times`` recorded playings (see ``_settling``)."""
        cache = self.__dict__.setdefault("_playings_for", {})
        if (kind, times) not in cache:
            train = self.train()
            how = _tables_of(kind)
            if times:
                made = self._make_tables(train.play(times), **how)
            elif carries_one_order(train) and "pools" not in kind:
                made = [
                    tuple(self._make_tables(t, 1.0, **how) for t in pair)
                    for pair in probes(train)
                ]
            else:
                made = None
            cache[kind, times] = made
        return cache[kind, times]

    @property
    def damping_scale(self) -> float:
        """What a diffusion coefficient in um^2/ms is multiplied by to give
        the rate the first order is damped at, in 1/s: k0^2, in SI units."""
        if not self.crusher_dephasing_rad or self.voxel_size_m is None:
            raise ValueError(
                "diffusion needs the sequence's crusher_dephasing_rad and voxel_size_m"
            )
        return (self.crusher_dephasing_rad / self.voxel_size_m) ** 2 * 1e-9

    def __call__(self, T1, T2, B1=None, M0=1.0, **more) -> torch.Tensor:
        """The signal ``(samples, *voxels)`` of tissue given in ms; ``more``
        are other properties (see ``SequenceModel``)."""
        given = [
            v for v in (T1, T2, B1, M0, *more.values()) if isinstance(v, torch.Tensor)
        ]
        device = given[0].device if given else torch.device("cpu")
        shape = torch.broadcast_shapes(*[v.shape for v in given])
        M = self.operator(shape or (1,), known={"T1": T1, "T2": T2, "B1": B1, **more})
        x = torch.as_tensor(M0, device=device).to(torch.complex64)
        y = M(x.expand(shape or (1,))[None].contiguous())
        return y if shape else y[:, 0]

    def operator(
        self,
        shape: Sequence[int],
        *unknown: str,
        known: Mapping[str, object] | None = None,
        bounds: Mapping[str, tuple[float | None, float | None]] | None = None,
        scale: Mapping[str, float] | None = None,
        basis: torch.Tensor | None = None,
    ) -> SequenceModel:
        """The sequence as an operator from maps to images; see SequenceModel."""
        return SequenceModel(self, shape, unknown, known, bounds, scale, basis)


def jacobian_room(device: torch.device) -> int:
    """Bytes a kept Jacobian may take on ``device`` (see ``mr.memory``)."""
    settings = _SETTINGS.get()
    if settings.budget is not None:
        return settings.budget
    # Half of what may be planned with: the iterations on it need room too.
    return int(free_memory(device) * (1 - settings.headroom) / 2)


def _transposed(basis: torch.Tensor) -> torch.Tensor:
    """``basis.mT``, the same object every time (tables are cached by it)."""
    return basis.__dict__.setdefault("_mrlang_transposed", basis.mT)


class SequenceModel(NonlinearOperator):
    """``x (parameters, *shape) -> images (samples, *shape)``.

    ``x`` is complex.  Its first entries are the unknown properties, in the
    order given, of which only the real part counts; the last is the complex
    amplitude (proton density and receive phase).  A property with ``bounds``
    is solved for through a variable that cannot leave them (BlochSim's
    transforms), one without in units of its ``scale``; ``initial`` and
    ``split`` convert.

    ``known`` gives the other properties, as numbers or maps: T1 and T2 in
    ms, B1 relative, B0 in Hz, ``inv_efficiency`` (the fraction of a perfect
    inversion), T2prime in ms and the diffusion coefficient D in um^2/ms.
    One that is not named costs nothing.

    More pools of the voxel exchange with its free water when they are named,
    as in BlochSim: ``poolB_fraction``, ``_exchange`` (1/s), ``_T1``, ``_T2``
    and ``_shift`` (Hz), then ``poolC`` and so on, and a semisolid pool by
    ``bound_fraction``, ``bound_exchange``, ``bound_T1`` and ``bound_T2``.
    Pulses saturate that one, by the power their ``mr.PulseShape`` has.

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
    ) -> None:
        self.sequence, self.shape = sequence, tuple(shape)
        self.unknown = tuple(unknown)
        self.bounds, self.scale = dict(bounds or {}), dict(scale or {})
        known = {k: v for k, v in (known or {}).items() if v is not None}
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
        for name, (low, high) in self.bounds.items():
            if low is not None and high is not None and not low < high:
                raise ValueError(f"the bounds of {name} are not increasing")
        self.known = {
            k: torch.as_tensor(v, dtype=torch.float32).resolve_neg()
            for k, v in known.items()
        }
        self.kind = simulation_kind((*self.unknown, *known))
        if "D" in (*self.unknown, *known) and self.kind != "diffusion":
            raise NotImplementedError("diffusion with several pools")
        if self.kind == "diffusion":
            self._damping = sequence.damping_scale
        if (
            "T2prime" in (*self.unknown, *known)
            and not (
                sequence.playings_for(self.kind, 2) if sequence.settles else self.tables
            ).analytic
        ):
            raise ValueError(
                "T2prime damps each sample by how long it has gone unrefocused, "
                "which this sequence does not say: its orders and its time do "
                "not grow together"
            )
        samples = sequence.tables.samples
        if basis is not None:
            if basis.dim() != 2 or basis.shape[1] != samples:
                raise ValueError(
                    f"a basis of shape {tuple(basis.shape)} for {samples} samples"
                )
        self.basis = None if basis is None else _transposed(basis)
        self.rows = samples if basis is None else basis.shape[0]
        self.ishape = (len(self.unknown) + 1, *self.shape)
        self.oshape = (self.rows, *self.shape)
        self._on: dict = {}

    @property
    def tables(self) -> Tables:
        return self.sequence.tables_for(self.kind)

    # -- between variables and properties ---------------------------------------

    def _natural(self, name: str, x: torch.Tensor):
        """A property and its derivative by the variable that stands for it."""
        low, high = self.bounds.get(name, (None, None))
        scale = float(self.scale.get(name, 1.0))
        v = x * scale
        if low is not None and high is not None:
            s = torch.sigmoid(v)
            return low + (high - low) * s, (high - low) * scale * s * (1 - s)
        if low is not None:
            return low + torch.nn.functional.softplus(v), scale * torch.sigmoid(v)
        if high is not None:
            return high - torch.nn.functional.softplus(-v), scale * torch.sigmoid(-v)
        return v, torch.full_like(v, scale)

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
                v = torch.tensor(0.5 * (low + high), device=device)
            else:
                raise ValueError(f"{name} needs a starting value")
            if (low is not None and bool((v <= low).any())) or (
                high is not None and bool((v >= high).any())
            ):
                raise ValueError(f"{name} starts outside its bounds ({low}, {high})")
            if low is not None and high is not None:
                v = torch.logit((v - low) / (high - low))
            elif low is not None:
                v = _softplus_inverse(v - low)
            elif high is not None:
                v = -_softplus_inverse(high - v)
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
        return self._on[device]

    def _simulate(
        self,
        x: torch.Tensor,
        derivatives: bool,
        voxels: slice | None = None,
        sliced: bool = False,
    ) -> torch.Tensor:
        """The Jacobian ``(rows, parameters, V)`` of some voxels, whose last
        column is the signal of a unit amplitude; that column alone without
        ``derivatives``.  ``sliced``: ``x`` holds those voxels only."""
        voxels = slice(None) if voxels is None else voxels
        x = x.reshape(x.shape[0], -1)
        if not sliced:
            x = x[:, voxels]
        k, count = len(self.unknown), x.shape[1]
        tissue = {n: v[voxels] for n, v in self._known(x.device).items()}
        slopes = []
        for i, name in enumerate(self.unknown):
            tissue[name], slope = self._natural(name, x[i].real)
            slopes.append(slope)
        times = [n for n in PROPERTIES if n[-2:] in ("T1", "T2") or n == "T2prime"]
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
        columns = k + 1 if derivatives else 1
        J = torch.empty(
            (self.rows, columns, count), dtype=torch.complex64, device=x.device
        )
        more = {}
        if derivatives and k:
            more = dict(
                wrt=self.unknown,
                amplitude=x[-1].resolve_conj(),
                chain=torch.stack(slopes),
                jacobian=J[:, :k],
            )
        if self.sequence.settles:
            most = 2**28 if x.device.type == "cuda" else 2**25
            steady(
                functools.partial(self.sequence.playings_for, self.kind),
                self.sequence.receiver,
                tissue,
                J[:, -1],
                room=min(most, jacobian_room(x.device) // 4),
                basis=self.basis,
                **more,
            )
        else:
            simulate(self.tables, tissue, J[:, -1], basis=self.basis, **more)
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

    def _chunk(self, device: torch.device) -> int:
        """Voxels whose matrices fit at once."""
        voxels = math.prod(self.shape)
        each = 8 * self.rows * (len(self.unknown) + 1)
        return max(1, min(voxels, jacobian_room(device) // each))

    def _evaluate_and_linearize(self, x: torch.Tensor):
        x = x.detach().to(torch.complex64)
        fits, _, _ = self._fits(x.device)
        if not fits:
            return self._evaluate(x), self._per_application(x)
        J = self._simulate(x, True)
        y = (J[:, -1] * x[-1].reshape(-1)).reshape(self.oshape)
        return y, self._jacobian(J)

    def linearize(self, x: torch.Tensor) -> LinearOperator:
        self._check(x)
        x = x.detach().to(torch.complex64)
        fits, _, _ = self._fits(x.device)
        if not fits:
            return self._per_application(x)
        return self._jacobian(self._simulate(x, True))

    def _jacobian(self, J: torch.Tensor) -> LinearOperator:
        mix = Mix(J.reshape(self.rows, *self.ishape), self.ishape, axis=0)
        return mix @ RealPart(self.ishape, len(self.unknown))

    def _per_application(self, x: torch.Tensor) -> LinearOperator:
        """The Jacobian when it is too large to keep: each product simulates
        again, a chunk of voxels at a time."""
        voxels, k = math.prod(self.shape), len(self.unknown)
        step = self._chunk(x.device)
        chunks = [slice(v, min(v + step, voxels)) for v in range(0, voxels, step)]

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
        crusher_dephasing_rad: float = 0.0,
        voxel_size_m: float | None = None,
        exc_shape: PulseShape | None = None,
        shape: PulseShape | None = None,
        slice_samples: int = 1,
        slice_extent: float = 2.0,
    ) -> None:
        self.shape = shape
        self.exc_shape = exc_shape
        flips = torch.as_tensor(flip, dtype=torch.float64).reshape(-1).tolist()
        self.flip, self.phases = flips, _per_pulse(phases, len(flips), "phases")
        self.ESP, self.TR = float(ESP), float(TR)
        self.exc_flip, self.exc_phase = float(exc_flip), float(exc_phase)
        super().__init__(
            states=states,
            crusher_dephasing_rad=crusher_dephasing_rad,
            voxel_size_m=voxel_size_m,
            slice_samples=slice_samples,
            slice_extent=slice_extent,
            repetitions=repetitions,
        )

    def train(self) -> Train:
        half = 0.5e-3 * self.ESP
        t = Train().pulse(
            math.radians(self.exc_flip), math.radians(self.exc_phase), self.exc_shape
        )
        for flip, phase in zip(self.flip, self.phases, strict=True):
            t.wait(half).dephase()
            t.pulse(math.radians(flip), math.radians(phase), self.shape)
            t.dephase().wait(half).sample(math.radians(phase))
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
        crusher_dephasing_rad: float = 0.0,
        voxel_size_m: float | None = None,
        shape: PulseShape | None = None,
        slice_samples: int = 1,
        slice_extent: float = 2.0,
    ) -> None:
        self.shape = shape
        flips = torch.as_tensor(flip, dtype=torch.float64).reshape(-1).tolist()
        self.flip, self.phases = flips, _per_pulse(phases, len(flips), "phases")
        self.TR, self.TI = _per_pulse(TR, len(flips), "TR"), float(TI)
        self.inv_efficiency = float(inv_efficiency)
        super().__init__(
            states=states,
            crusher_dephasing_rad=crusher_dephasing_rad,
            voxel_size_m=voxel_size_m,
            slice_samples=slice_samples,
            slice_extent=slice_extent,
            repetitions=repetitions,
        )

    def train(self) -> Train:
        t = Train().invert(self.inv_efficiency).wait(1e-3 * self.TI)
        for flip, phase, TR in zip(self.flip, self.phases, self.TR, strict=True):
            t.pulse(math.radians(flip), math.radians(phase), self.shape)
            t.sample(math.radians(phase)).dephase().wait(1e-3 * TR)
        return t
