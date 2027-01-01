"""Extended-phase-graph simulation, compiled.

A pulse train is data.  ``Train`` collects its events, ``Train.tables`` turns
them into the tables the compiled kernel reads (``mri.epg``), and ``simulate``
runs the kernel over a set of voxels: the signal and its derivatives by the
tissue in one pass, on the samples or on a temporal basis.

Work is moved from the kernel's inner loop to these tables where it can be:

* everything between two pulses is one interval.  Dephasing and relaxation
  commute, so a pulse is one pass over the orders, whatever waits, gradients
  and samples lie before it, and a sample reads one number;
* exponentials and sines are flagged where they change;
* orders that no gradient has reached yet, or that cannot refocus before the
  last sample, are not computed;
* when all pulses share one axis the states are real, and half as many
  (BlochSim's ``_real_subspace.hpp``);
* where orders and time grow together, a field acts on the samples alone
  (BlochSim's ``sequence/_accelerators.py``, ``_analytic_dephasing``).
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import math
import os
from contextlib import nullcontext

import torch

from ._autograd import plain
from ._call import call, record_stream
from ._epg_profile import ARRAY, _borrow, _check_forward, _check_maps, _check_profile
from ._links import (
    BY_DELAY,
    BY_EFFICIENCY,
    BY_FLIP,
    BY_MOMENT,
    BY_PHASE,
    BY_SWAY,
    BY_TIME,
    BY_TURN,
    Links,
)
from ._pools import (
    POOL_PROPERTIES,
    carried,
    completed,
    entries_of,
    in_kernel,
    operators,
    pools_held,
    pools_kind,
    properties,
    saturated,
    uniform_t2,
)
from ._repeats import outputs, period_of, refresh, simulated
from ._runtime import kernel
from ._transition import BINS, FARTHEST, HARD, PulseShape, reach_of, transition_table

# Keep in step with compiler/lib/Dialect/MRI/LowerEPG.cpp.
NEW_INTERVAL, NEW_FLIP, FIXED, NEW_PHASE, SPOIL, INVERT = 1, 2, 4, 8, 16, 32
NEW_TIME, NEW_LAPSE = 1, 2
COEFFICIENTS = 8  # of a temporal basis, per launch on a card
MAX_SHIFT = 2  # orders of dephasing per table row
# Bytes, and at least voxels, of derivatives held beside those asked for.
WIDE, WIDE_VOXELS = 1 << 27, 1 << 14
# Bytes of the pools' operators at a time; on a CPU they are still in the cache
# when the simulation reads them.
POOLED = {"cuda": 1 << 26, "cpu": 1 << 23}
AVERAGED = 1 << 16  # voxels at a time, when averaging over the slice

#: Where the kernels take the mean over the slice themselves, all positions at
#: once: some thousand voxels alone do not keep a card busy.
AVERAGING = ("cuda",)

#: Whether the compiler's kernels take trains that repeat, and not
#: runtime/repeats.h.
REPEATED = bool(os.environ.get("MRLANG_REPEATS"))

FORMED = True  # the pools' operators inside the kernel where that is possible

#: How a card's kernels hold the orders: how many, and on how many threads of a
#: warp, 0 for one thread per voxel.  That one is the fastest while a voxel's
#: states fit in a thread's registers, REGISTERS numbers of them.  Those of
#: several pools never do beside the operators that act on them.  A balanced
#: train has one order.
LAYOUTS = ((1, 0), (12, 0), (16, 16), (24, 0), (32, 32), (64, 32))
REGISTERS = 144


def layouts(wrt: tuple[int, ...], phased: bool, kind: str) -> list[tuple[int, int]]:
    """The layouts a class of kernels is compiled for, by growing size."""
    pools, bound = 1, ("semisolid" in kind) + ("dipolar" in kind)
    if kind.startswith("pools"):
        pools = int(kind.split("+")[0].removeprefix("pools"))
    each = (1 + phased) * (1 + len(wrt)) * (3 * pools + bound)
    least = 2 if "flow" in kind or "diffusion" in kind else 1  # effects on orders
    alone = [
        orders
        for orders, threads in LAYOUTS
        if not threads
        and orders >= least
        and orders * each <= REGISTERS
        and "pools" not in kind
    ]
    # Sixteen threads only where one does not hold as many orders.
    return [
        (orders, threads)
        for orders, threads in LAYOUTS
        if (threads or orders in alone) and not (threads == 16 and 24 in alone)
    ]


PROPERTIES = ("T1", "T2", "B1", "B0", "inv_efficiency", "T2prime", "D")
PROPERTIES += (*POOL_PROPERTIES, "velocity")
#: The kernels' numbers for derivatives; 7 and 8 are of pools, see _launches.
CODES = {name: i for i, name in enumerate(PROPERTIES[:7])} | {"velocity": 9}
NAMES = {i: name for name, i in CODES.items()}
FIELD = ("B0", "inv_efficiency", "T2prime")

#: The value at which a property changes nothing.
IDENTITY = {"B1": 1.0, "B0": 0.0, "inv_efficiency": 1.0, "T2prime": math.inf, "D": 0.0}
IDENTITY["velocity"] = 0.0

#: Sets of derivatives that have a kernel, per class of kernels.  Others use
#: one with a derivative more, or several launches.
DERIVATIVES = {
    "": ((), (1,), (0, 1), (1, 2), (0, 1, 2)),
    "field": ((), (0, 1), (0, 1, 2), (0, 1, 3), (0, 1, 2, 3), (2, 3), (4, 5)),
    "diffusion": ((), (0, 1), (0, 1, 6), (2, 3), (4, 5)),
    "flow": ((), (0, 1), (0, 1, 9), (2, 3), (4, 5)),
    "flow+diffusion": ((), (0, 1), (6, 9), (2, 3), (4, 5)),
    "pools": ((), (7, 8), (2, 7, 8), (2, 3), (4, 5)),
    "pools+flow+diffusion+shims": ((), (7, 8), (2, 3), (4, 5), (6, 9)),
    "profile": ((), (0, 1), (0, 1, 2), (2, 3), (4, 5)),
    # Either effect or both: one class, as it is rare and slices are slow.
    "profile+flow+diffusion": ((), (0, 1), (6, 9), (2, 3), (4, 5)),
    "profile+flow+diffusion+shims": ((), (0, 1), (6, 9), (2, 3), (4, 5)),
}

#: The classes that have kernels for balanced trains, most of which is one period
#: many times.
PERIODIC = ("", "field", "profile")

#: The classes whose fits have kernels that add up the products of the signal,
#: its derivatives and the misfit while they simulate (``products``).
FITTED = ("", "field", "diffusion")

#: The pools that have kernels: how many precess, whether one more does not and
#: whether it has dipolar order (see ``_pools.pools_held``); without and with
#: effects on the orders.
POOL_KERNELS = {
    "": (
        *("pools2", "pools1+semisolid", "pools2+semisolid", "pools3+semisolid"),
        *("pools1+semisolid+dipolar", "pools2+semisolid+dipolar"),
    ),
    "+flow+diffusion+shims": (
        *(f"pools{m}+semisolid" for m in (1, 2, 3, 5)),
        "pools2+semisolid+dipolar",
    ),
}

#: What the shims of a transmit array do to every voxel, ``(V, 1 + shims)``: a
#: factor of the flip, and what the phase gains.  The first is no shim.
DRIVEN = ("drive", "drive_phase")
#: What pulses do whose channels play a waveform each, ``(V, 5 pulses)``: of each the
#: pair ``(a, b)`` as BlochSim's ``DynamicPairs`` and the root of its squared field's
#: integral.
PAIRS = "rotations"
PER_PULSE = (*DRIVEN, PAIRS)


@dataclasses.dataclass(frozen=True, eq=False)
class Waveforms:
    """What the channels of a transmit array play in one pulse (``array_pulse``)."""

    b1: torch.Tensor
    dt: object
    gradient: torch.Tensor | None
    scale: object

    def same(self, other: Waveforms) -> bool:
        mine, theirs = ((w.b1, w.dt, w.gradient, w.scale) for w in (self, other))
        return all(
            a is b or (isinstance(a, float) and isinstance(b, float) and a == b)
            for a, b in zip(mine, theirs, strict=True)
        )

    @property
    def seconds(self):
        dt = torch.as_tensor(self.dt)
        return dt.sum() if dt.numel() > 1 else dt.reshape(()) * self.b1.shape[-1]


class Train:
    """A pulse train as a list of events.  Angles are in radians, times in
    seconds.  Every method returns the train, so calls chain.

    Numbers may be tensors that require a gradient; the signal then has one by
    them.  Events end with their places in ``leaves``, None for a constant."""

    def __init__(self) -> None:
        self.events: list[tuple] = []
        self.leaves: list[torch.Tensor] = []
        self.shims: list[torch.Tensor] = []
        self.arrays: list[Waveforms] = []
        self._cuts: dict[tuple[int, int], tuple] = {}

    def _leaf(self, value) -> int | None:
        if not (isinstance(value, torch.Tensor) and value.requires_grad):
            return None
        for i, known in enumerate(self.leaves[-2:], max(len(self.leaves) - 2, 0)):
            if known is value:  # a phase, used again by its sample
                return i
        self.leaves.append(value)
        return len(self.leaves) - 1

    def _shim(self, weights) -> int | None:
        """The place of a shim in ``shims``."""
        if weights is None:
            return None
        weights = torch.as_tensor(weights)
        if weights.dim() != 1:
            raise ValueError("a shim is one complex weight per transmit channel")
        for i, known in enumerate(self.shims):
            if known is weights or not (
                known.requires_grad
                or weights.requires_grad
                or known.shape != weights.shape
                or bool((known.cpu() != weights.cpu()).any())
            ):
                return i
        self.shims.append(weights)
        return len(self.shims) - 1

    def _pieces(self, shape: PulseShape, parts: int) -> list:
        """``shape.pieces``, the same for every pulse of the train that plays them: each
        has a table.  A shape makes them anew where PyTorch does not tell of a change.
        """
        raw = torch.as_tensor(shape.waveform)
        key = (id(shape), parts)
        try:
            # detach() removes the tangent; inspect the original even in inference mode.
            with torch.inference_mode(False):
                dual = torch.autograd.forward_ad.unpack_dual(raw).tangent is not None
        except RuntimeError:
            dual = True
        if dual:
            self._cuts.pop(key, None)
            return shape.pieces(parts)
        w = raw.detach()
        mode = (
            torch.is_grad_enabled(),
            torch.is_inference_mode_enabled(),
            raw.requires_grad,
        )
        _, values, pieces, old_mode, stamps = self._cuts.get(
            key, (None, None, None, None, None)
        )
        if (
            values is None
            or old_mode != mode
            or not torch.equal(values, w)
            or not all(
                (
                    torch.equal(p.waveform, stamp)
                    if isinstance(stamp, torch.Tensor)
                    else p.waveform._version == stamp
                )
                for (_, _, p), stamp in zip(pieces, stamps, strict=True)
            )
        ):
            pieces = tuple(shape.pieces(parts))
            # The pieces are also exposed through events. Inference tensors
            # have no version counter, so retain values for those only.
            stamps = tuple(
                (
                    p.waveform._version
                    if type(p.waveform) is torch.Tensor
                    and not p.waveform.is_inference()
                    else p.waveform.detach().clone()
                )
                for _, _, p in pieces
            )
            self._cuts[key] = shape, w.clone(), pieces, mode, stamps
        return list(pieces)

    def pulse(
        self,
        flip: float,
        phase: float = 0.0,
        shape: PulseShape | None = None,
        shim=None,
        parts: int = 1,
    ) -> Train:
        """A rotation by ``flip`` (times B1) about the axis at ``phase``;
        with a ``shape``, what a pulse of that envelope does instead.

        ``shim`` holds the complex weights, one per channel, that a transmit
        array plays it with.  The channels' fields add up to what drives the
        voxel: see ``transmit`` of ``EPGSequence``.

        A pulse takes no time: wait for half its duration before and after.
        With ``parts`` the shape is played in so many pieces, with that wait
        between them and around them, so that the tissue relaxes and precesses
        while it is excited: do not wait for the pulse yourself then.  Six
        parts of a 1 ms sinc in a bSSFP train give the signal of BART's Bloch
        solver within 1e-4 where one gives it within 3e-3."""
        if parts > 1:
            if shape is None:
                raise ValueError("only a pulse with a shape is played in parts")
            for fraction, seconds, piece in self._pieces(shape, parts):
                self.wait(seconds / 2)
                self.pulse(fraction * flip, phase, piece, shim)
                self.wait(seconds / 2)
            return self
        if shape is not None and abs(flip) > FARTHEST:
            raise ValueError("a shaped pulse is tabulated up to four full turns")
        leaves = self._leaf(flip), self._leaf(phase), self._shim(shim)
        self.events.append(("pulse", plain(flip), plain(phase), shape, *leaves))
        return self

    def array_pulse(self, b1, dt, phase=0.0, *, gradient=None, scale=1.0) -> Train:
        """A pulse whose channels each play a waveform, such as kT points, spokes or
        any other of ``mr.design``, as ``mr.spinors`` takes it: ``b1 (channels,
        samples)`` in tesla, ``dt`` in seconds, one or a sample's each, and the
        ``gradient (samples, 3)`` in T/m played with it, rephasing included.  What
        each channel reaches is the ``transmit`` of ``EPGSequence``, and with a
        gradient the voxels need their ``positions``.

        Every voxel is turned about an axis of its own, which no flip angle and phase
        can say (BlochSim, ``dynamic_pair``): the pulse is integrated in each once,
        however often the train plays it with another ``phase``.  Another ``scale``,
        which multiplies ``b1``, is another pulse; to share one, pass the same tensors.

        It takes no time, as others: wait for half its duration before and after.  The
        field's precession is that of the waits; what it changes in the pulse is in."""
        b1 = torch.as_tensor(b1)
        if b1.dim() != 2:
            raise ValueError("b1 is (channels, samples)")
        if not isinstance(dt, torch.Tensor):
            dt = float(dt)
        if not isinstance(scale, torch.Tensor):
            scale = float(scale)
        if gradient is not None:
            gradient = torch.as_tensor(gradient)
        made = Waveforms(b1, dt, gradient, scale)
        at = next((i for i, w in enumerate(self.arrays) if w.same(made)), None)
        if at is None:
            at = len(self.arrays)
            self.arrays.append(made)
        event = "pulse", 1.0, plain(phase), None, None, self._leaf(phase), (at,)
        self.events.append(event)
        return self

    def invert(self, efficiency: float = 1.0) -> Train:
        """The longitudinal magnetization times ``-efficiency``, whatever B1."""
        self.events.append(("invert", plain(efficiency), self._leaf(efficiency)))
        return self

    def wait(self, seconds: float) -> Train:
        if seconds < 0:
            raise ValueError(f"a wait of {seconds} s: the events overlap")
        self.events.append(("wait", plain(seconds), self._leaf(seconds)))
        return self

    def dephase(self, orders: int = 1, moments=None, along=(0.0, 0.0, 1.0)) -> Train:
        """An unbalanced gradient: every transverse order moves up.

        It acts at once, unless ``moments`` say how it is played, which spins
        that flow can tell: its duration, and its first moment in rad s/m
        about its start.  They are a pair ``(first moment, seconds)``, or what
        ``mr.design.event_moments`` returns, read along the direction
        ``along``.  A balanced gradient, of zero orders, has a first moment
        too."""
        first, seconds = 0.0, 0.0
        if moments is not None and hasattr(moments, "moments"):
            seconds, whole = moments.duration, moments.moments
            way = torch.as_tensor(along, dtype=whole.dtype, device=whole.device)
            first = whole[1] @ (way / way.norm())
        elif moments is not None:
            first, seconds = moments
        self.events.append(("dephase", int(orders), plain(first), self._leaf(first)))
        return self.wait(seconds) if seconds else self

    def spoil(self) -> Train:
        """All transverse magnetization is lost."""
        self.events.append(("spoil",))
        return self

    def sample(self, phase: float = 0.0) -> Train:
        """Record the signal, demodulated by ``phase``."""
        self.events.append(("sample", plain(phase), self._leaf(phase)))
        return self

    def repeat(self, times: int) -> Train:
        """Play the train ``times`` times and record the last."""
        silent = [e for e in self.events if e[0] != "sample"]
        self.events = silent * (times - 1) + self.events
        return self

    def play(self, times: int, every: int = 1) -> Train:
        """Record ``times`` playings of the train, each the last of ``every``."""
        self.repeat(every).events *= times
        return self

    @property
    def duration(self) -> float:
        """In seconds."""
        return sum(e[1] for e in self.events if e[0] == "wait")

    def tables(
        self,
        states: int,
        receiver: complex = 1.0,
        *,
        field: bool = False,
        diffusion: bool = False,
        flow: float | None = None,
        washout: float = 0.0,
        positions: torch.Tensor | None = None,
        pools: bool = False,
        links: bool = False,
        shims: bool = False,
    ) -> Tables:
        """``field``: for tissue with a field; ``diffusion``: with diffusion,
        whose damping depends on the order, so that every change of it takes
        a row; ``flow``: for tissue with a velocity, what one order winds in
        rad/m; ``washout``: one over the length, in m, after which it has left
        the voxel; ``positions``: where across the slice shaped pulses are
        followed, in slice thicknesses (its centre by default); ``pools``: for
        tissue with several pools; ``shims``: pulses are driven by more than
        one shim; ``links``: to differentiate by the
        sequence, which keeps to one form of the simulation."""
        return _tables(
            self.events,
            states,
            receiver,
            field,
            diffusion,
            positions,
            pools,
            Links(self.leaves) if links else None,
            flow,
            washout,
            shims,
            1 + len(self.shims),
        )

    @property
    def shaped(self) -> bool:
        return any(e[0] == "pulse" and e[3] is not None for e in self.events)


@dataclasses.dataclass
class Tables:
    pulse_ints: torch.Tensor  # (pulses, 5) int32, 6 with shapes, 7 with shims
    pulse_values: torch.Tensor  # (pulses, 8), 1 more with shapes, 3 with flow
    sample_ints: torch.Tensor  # (samples, 3) int32
    sample_times: torch.Tensor  # (samples, 2), 5 with flow
    factors: torch.Tensor  # (samples,) complex128: what a sample is multiplied by
    phased: bool
    states: int
    analytic: bool  # orders and time grow together: a field acts on samples
    #: Rotations of the shaped pulses, (positions, shapes, knots, 8).
    profile: torch.Tensor | None = None
    #: With pools: the distinct intervals, in seconds.
    lengths: torch.Tensor | None = None
    #: To differentiate by the sequence: where each number of a row is from.
    links: Links | None = None
    #: With flow: what one order winds, in rad/m.
    winding: float = 0.0
    #: How far off resonance each shape is played, in Hz, and with what power.
    bands: tuple[tuple[tuple[float, float], ...], ...] = (((0.0, 1.0),),)
    #: With flow: one over what a voxel measures along it, in 1/m, or zero.
    washout: float = 0.0
    #: Equal parts of the train, each projected on a basis by itself; their
    #: coefficients are ``(coefficients * parts, V)``, a coefficient's together.
    parts: int = 1

    def __post_init__(self) -> None:
        self._on: dict = {}
        self._kept: list = []
        self._column_copies: list = []  # shared with _on across slice positions

    def across_slice(self) -> list[Tables]:
        """The same tables at each position across the slice."""
        refresh(self)
        if "_across" not in self.__dict__:
            period_of(self)  # looked for once
            self._across = []
            for p in range(self.profile.shape[0]):
                one = copy.copy(self)  # shares what is already on a device
                one.profile, one._profiles = self.profile[p : p + 1], {}
                # Share period discovery, never another position’s rotations.
                one._repeats = {"period": self._repeats["period"]}
                if "_inputs" in self.__dict__:
                    # Inference inputs have snapshots. Reuse their slices,
                    # including a single shared copy of the pulse columns.
                    schema, stamps = self._inputs
                    witness = stamps[-1][1]
                    if isinstance(witness, torch.Tensor):
                        witness = witness[p : p + 1]
                    one._inputs = schema, (*stamps[:-1], (one.profile, witness))
                one.__dict__.pop("_across", None)
                one.__dict__.pop("_copies", None)
                self._across.append(one)
        return self._across

    def profile_on(self, device: torch.device, whole: bool = False) -> torch.Tensor:
        """The rotations at the first position, ``(shapes, knots, 8)``, or at
        the ``whole`` of them, ``(positions, shapes, knots, 8)``."""
        refresh(self)
        if self.profile is None:
            raise ValueError("EPG launch needs an active profile")
        cache = self.__dict__.setdefault("_profiles", {})
        key = str(device), whole
        if key not in cache:
            if self.profile.ndim != 4 or not self.profile.shape[0]:
                raise ValueError("invalid EPG profile positions")
            some = self.profile if whole else self.profile[0]
            if not some.is_contiguous() or (
                some.device.type == "cpu" and device.type != "cpu"
            ):
                with torch.inference_mode(False), torch.no_grad():
                    materialized = some.contiguous().to(device)
                cache[key] = materialized
                self.__dict__.setdefault("_copies", []).append(
                    (materialized, materialized._version)
                )
            else:
                cache[key] = some.contiguous().to(device)
        return cache[key]

    @property
    def samples(self) -> int:
        return self.sample_ints.shape[0]

    def on(self, device: torch.device, basis: torch.Tensor | None):
        """The kernel's table arguments on a device; ``basis`` (samples,
        coefficients) makes it project on it."""
        refresh(self)
        # Inference tensors have no version counter. Identity does not establish
        # that their values are unchanged: rebuild their numerical projection.
        key = None
        if basis is None or not basis.is_inference():
            version = 0 if basis is None else basis._version
            key = (str(device), None if basis is None else id(basis), version)
            if key in self._on:
                return self._on[key]
        f, ints = self.factors, self.sample_ints
        if basis is not None:
            B = basis.detach().cpu().to(torch.complex128).conj()
            f = f[:, None] * B.repeat(self.parts, 1)
            ints, each = ints.clone(), basis.shape[0]
            # The pulse before which each part ends, in place of the rows.
            ends = torch.arange(1, self.parts + 1, dtype=ints.dtype) * each
            upto = self.pulse_ints[:, 2].contiguous()
            ints[: self.parts, 2] = (torch.searchsorted(upto, ends) + 1).to(ints)
        else:
            f = f[:, None]
        f = torch.view_as_real(f.to(torch.complex64).contiguous())
        source = self.pulse_ints, self.pulse_values, ints, self.sample_times, f
        if key is not None and device.type != "cpu" and "_inputs" in self.__dict__:
            # Profile checks read host rows. A cached target copy must still
            # represent those very rows. Track version counters without a
            # device readback, including when built in inference mode.
            with torch.inference_mode(False), torch.no_grad():
                given = tuple(t.to(device) for t in source)
            self._column_copies.extend((t, t._version) for t in given)
        else:
            given = tuple(t.to(device) for t in source)
        if key is not None:
            self._kept.append(basis)  # its id stays its own
            self._on[key] = given
        return given


NOT_ANALYTIC = (
    "T2prime damps each sample by how long it has gone unrefocused, which this "
    "sequence does not say: its orders and its time do not grow together"
)


def _windings_are_uniform(stretches: list[tuple[int, float]], span: float) -> bool:
    """Whether the order advances at one rate through the train, so that it
    also says how long a state has dephased.  From BlochSim,
    ``sequence/_accelerators.py``; ``stretches`` are the (orders, seconds)
    between pulses whose transverse states reach the next one.  Gradients that take
    no time are no such advance, unless no stretch takes any."""
    if not any(length > 0.0 for _, length in stretches):
        return True
    orders, duration = stretches[0]
    if orders < 1 or not duration > 0.0:
        return False
    tolerance = 1e-7 * max(span, duration)
    return all(
        count >= 1 and abs(length - count * duration / orders) <= tolerance
        for count, length in stretches
    )


def lapses(events: list[tuple], numbers: torch.Tensor) -> torch.Tensor:
    """The unrefocused times of ``_lapses`` in seconds, as a function of the
    train's ``numbers`` (``Links.values``)."""
    analytic, values, terms = _lapses(events)
    if not analytic:
        raise ValueError(NOT_ANALYTIC)
    by = torch.zeros((len(values), len(numbers)), dtype=torch.float64)
    for at, leaf, factor in terms:
        by[at, leaf] += factor
    return torch.tensor(values, dtype=torch.float64) + by @ (numbers - numbers.detach())


def _lapses(
    events: list[tuple],
) -> tuple[bool, list[float], list[tuple[int, int, float]]]:
    """Whether a field may be read off the samples, and the signed time each
    has gone unrefocused.  From BlochSim's ``_pack_events``.  Last, what each
    time depends on: (sample, number of the train, factor)."""
    now, turned_at, orders = 0.0, 0.0, 0
    turning, spoiled = False, False
    per_order = None
    stretches: list[tuple[int, float]] = []
    lapses: list[tuple[float, int]] = []
    terms: list[tuple[int, int, float]] = []
    waits: list[int] = []  # the numbers in the time since the last pulse
    first: list[int] = []  # and in the first stretch between two
    for e in events:
        if e[0] == "wait":
            now += e[1]
            waits += [] if e[2] is None else [e[2]]
        elif e[0] == "dephase":
            orders += e[1]
        elif e[0] == "spoil":
            spoiled = True
        elif e[0] == "sample":
            terms += [(len(lapses), leaf, 1.0) for leaf in waits]
            lapses.append((now - turned_at, orders))
        elif e[0] == "pulse":  # an inversion turns nothing transverse
            span = now - turned_at
            if turning and not spoiled and (span > 0.0 or orders):
                stretches.append((orders, span))
                if per_order is None and orders and span > 0.0:
                    per_order, first = span / orders, waits
                    per_leaf = 1 / orders
            waits = []
            turning, spoiled, orders, turned_at = True, False, 0, now
    values = []
    for at, (since, shifts) in enumerate(lapses):
        values.append(since - (shifts * per_order if per_order else 0.0))
        if per_order and shifts:
            terms += [(at, leaf, -shifts * per_leaf) for leaf in first]
    return _windings_are_uniform(stretches, now), values, terms


def _tables(
    events: list[tuple],
    states: int,
    receiver: complex,
    field: bool = False,
    diffusion: bool = False,
    positions: torch.Tensor | None = None,
    pools: bool = False,
    links: Links | None = None,
    flow: float | None = None,
    washout: float = 0.0,
    shims: bool = False,
    arrays: int = 1,  # where these start among the shims
) -> Tables:
    if states < 1:
        raise ValueError("at least one order is needed")
    # One axis for every pulse?  A pulse half a turn away is one with the
    # opposite sign.
    phases = [e[2] for e in events if e[0] == "pulse"]
    axis = phases[0] if phases else 0.0
    turns = [(p - axis) / math.pi for p in phases]
    phased = any(abs(t - round(t)) > 1e-6 for t in turns)
    analytic, lapses, _ = _lapses(events)
    if links is not None:
        analytic = False
        if any(e[5] is not None for e in events if e[0] == "pulse"):
            phased = True  # pulses may leave the common axis
    if flow is not None:
        analytic = False  # orders turn too, each by its own angle
    # Otherwise the states precess, off any common axis.
    precessing = field and not analytic
    # Shaped pulses are not about one axis either.  Their rows hold the phase
    # itself, not its change, and the states stay in one frame.
    shapes: list[PulseShape] = []
    shaped = pools or shims
    shaped |= any(e[0] == "pulse" and e[3] is not None for e in events)
    phased = phased or precessing or shaped
    if shaped:
        axis = 0.0
    # The kernels of shaped pulses with diffusion read flow's columns too.
    winds = flow is not None or shims or pools or (diffusion and shaped)

    pulses: list[dict] = []
    samples: list[dict] = []
    dt, shifts, spoiled = 0.0, 0, False
    moment = 0.0  # first moment of the row's gradients about its start
    frame = axis
    waits: list[int | None] = []  # the leaves in dt
    swayed: list[tuple[int | None, float]] = []  # those in the moment, and by how much
    framed: int | None = None  # the leaf of the frame's phase

    def link(to: list, leaf: int | None, at: int, column: int, factor: float) -> None:
        if links is not None and leaf is not None:
            to.append((leaf, at, column, factor))

    def push(**kw) -> None:
        nonlocal dt, shifts, spoiled, moment
        # Rows move at most MAX_SHIFT orders: more take rows that only move.
        while shifts > MAX_SHIFT:
            pulses.append(
                dict(dt=0.0, shifts=MAX_SHIFT, spoil=False, turn=0.0, **_IDLE)
            )
            shifts -= MAX_SHIFT
        kw.setdefault("turn", 0.0)
        pulses.append(dict(dt=dt, shifts=shifts, spoil=spoiled, moment=moment, **kw))
        for leaf in waits:
            link(links and links.rows, leaf, len(pulses) - 1, BY_TIME, 1.0)
        for leaf, by in swayed:
            link(links and links.rows, leaf, len(pulses) - 1, BY_MOMENT, by)
        waits.clear(), swayed.clear()
        dt, shifts, spoiled, moment = 0.0, 0, False, 0.0

    for e in events:
        if e[0] == "wait":
            dt += e[1]
            waits.append(e[2])
        elif e[0] == "dephase":
            if diffusion and dt > 0.0:
                push(**_IDLE)  # the interval at the order it was spent at
            if not spoiled:
                shifts += e[1]
            if flow is not None:
                moment += e[1] * flow * dt + e[2]
                swayed += [(leaf, e[1] * flow) for leaf in waits] + [(e[3], 1.0)]
        elif e[0] == "spoil":
            spoiled, shifts = True, 0
        elif e[0] == "invert":
            push(flip=0.0, fixed=True, invert=True, c=-e[1], s=0.0, sh=0.0)
            link(links and links.rows, e[2], len(pulses) - 1, BY_EFFICIENCY, 1.0)
        elif e[0] == "pulse":
            flip, phase = e[1], e[2]
            shape, array = 0, isinstance(e[6], tuple)
            if array:  # two places each, behind the shims
                shim = arrays + 2 * e[6][0]
            else:
                shim = 0 if e[6] is None or not shims else 1 + e[6]
            if shaped:
                if flip < 0:  # the table starts at zero
                    flip, phase = -flip, phase + math.pi
                played = HARD if e[3] is None else e[3]
                if played not in shapes:
                    shapes.append(played)
                turn, shape = phase + played.phase, shapes.index(played)
            elif phased:
                turn, frame = phase - frame, phase
            else:
                turn = 0.0
                flip *= -1.0 if round((phase - axis) / math.pi) % 2 else 1.0
            push(
                flip=flip,
                fixed=False,
                c=math.cos(flip),
                s=math.sin(flip),
                sh=0.5 * (1 - math.cos(flip)),
                turn=turn,
                shape=shape,
                shim=shim,
                array=array,
            )
            if links is not None:
                at = len(pulses) - 1
                link(links.rows, e[4], at, BY_FLIP, 1.0 if flip == e[1] else -1.0)
                link(links.rows, e[5], at, BY_PHASE, 1.0)
                if not shaped:  # otherwise the frame stands still
                    link(links.rows, framed, at, BY_PHASE, -1.0)
                    framed = e[5]
        elif e[0] == "sample":
            if not pulses or shifts > MAX_SHIFT:
                push(**_IDLE)
            if links is not None:
                at = len(samples)
                for leaf in waits:
                    link(links.samples, leaf, at, BY_DELAY, 1.0)
                for leaf, by in swayed:
                    link(links.samples, leaf, at, BY_SWAY, by)
                # The recorded phase is the frame's less the receiver's.
                link(links.samples, framed, at, BY_TURN, -1.0)
                link(links.samples, e[2], at, BY_TURN, 1.0)
            samples.append(
                dict(
                    pulse=len(pulses) - 1,
                    time=dt,
                    moment=moment,
                    lapse=dt if precessing else lapses[len(samples)],
                    unrefocused=lapses[len(samples)],
                    shifts=shifts,
                    # With one axis the states are i times what is held.
                    factor=(
                        0.0
                        if spoiled
                        else receiver
                        * complex(math.cos(frame - e[1]), math.sin(frame - e[1]))
                        * (1.0 if phased else 1j)
                    ),
                )
            )
    if not samples:
        raise ValueError("the train records no sample")
    pulses = pulses[: samples[-1]["pulse"] + 1]

    # Orders worth keeping after each pulse: those a gradient has reached and
    # that the gradients still to come can bring back to zero.
    ahead = 0
    for i in reversed(range(len(pulses))):
        here = [s["shifts"] for s in samples if s["pulse"] == i]
        ahead = max([ahead, *here])
        pulses[i]["ahead"] = ahead
        ahead += pulses[i]["shifts"]
    reached = 0
    ints, values = [], []
    reach = [
        reach_of(p["flip"] for p in pulses if p.get("shape") == i)
        for i in range(max(1, len(shapes)))
    ]

    def interval(row: dict) -> tuple[float, float]:
        return row["dt"], row.get("moment", 0.0)

    before = None
    first = 0
    for i, p in enumerate(pulses):
        reached += p["shifts"]
        end = first
        while end < len(samples) and samples[end]["pulse"] == i:
            end += 1
        rotation = _rotation(p)
        flags = (
            (NEW_INTERVAL if before is None or interval(p) != interval(before) else 0)
            | (NEW_FLIP if before is None or rotation != _rotation(before) else 0)
            | (FIXED if p["fixed"] else 0)
            | (
                NEW_PHASE
                if (p["turn"] != 0.0 and not shaped)
                or (precessing and any(interval(p)))
                else 0
            )
            | (INVERT if p.get("invert") else 0)
            | (ARRAY if p.get("array") else 0)
            | (SPOIL if p["spoil"] else 0)
        )
        keep = max(1, min(states, reached + 1, p["ahead"] + 1))
        ints.append([flags, p["shifts"], end, keep, first])
        values.append(
            [
                p["dt"],
                p["flip"],
                p["c"],
                p["s"],
                p["sh"],
                math.cos(p["turn"]),
                math.sin(p["turn"]),
                p["dt"] if precessing else 0.0,
            ]
        )
        if shaped:
            ints[-1].append(p.get("shape", 0))
            values[-1].append((BINS - 1) / reach[p.get("shape", 0)])
        if shaped and winds and not pools:  # those that kernels with shims read
            ints[-1].append(p.get("shim", 0))
        if pools:
            shape = p.get("shape")
            deposit = 0.0 if shape is None else shapes[shape].deposit
            values[-1].append(math.pi if p.get("array") else deposit)
        if winds:
            turns = (flow or 0.0) * p["dt"], p.get("moment", 0.0)
            values[-1] += [v / (2 * math.pi) for v in turns] + [washout * p["dt"]]
        first, before = end, p

    def lapse(sample: dict) -> tuple[float, ...]:
        if not winds:
            return (sample["lapse"],)
        moment, away = sample["moment"] / (2 * math.pi), washout * sample["time"]
        return sample["lapse"], moment, away, sample["unrefocused"]

    sample_ints = [
        [
            (NEW_TIME if j == 0 or s["time"] != samples[j - 1]["time"] else 0)
            | (NEW_LAPSE if j == 0 or lapse(s) != lapse(samples[j - 1]) else 0),
            s["shifts"],
            j,
        ]
        for j, s in enumerate(samples)
    ]
    profile = None
    if shaped:
        if positions is None:
            positions = torch.zeros(1, dtype=torch.float64)
        profile = torch.stack(
            [
                transition_table(s, positions, far)
                for s, far in zip(shapes or [HARD], reach, strict=True)
            ],
            1,
        )
    lengths = None
    if pools:  # the rows of the operators, after that of the state at rest
        lengths = sorted({p["dt"] for p in pulses} | {s["time"] for s in samples})
        row = {length: 1 + i for i, length in enumerate(lengths)}
        for line, p in zip(ints, pulses, strict=True):
            line += row[p["dt"]], p.get("shim", 0)
        for line, s in zip(sample_ints, samples, strict=True):
            line.append(row[s["time"]])
        lengths = torch.tensor(lengths, dtype=torch.float64)
    return Tables(
        torch.tensor(ints, dtype=torch.int32),
        torch.tensor(values, dtype=torch.float32),
        torch.tensor(sample_ints, dtype=torch.int32),
        torch.tensor([[s["time"], *lapse(s)] for s in samples], dtype=torch.float32),
        torch.tensor([s["factor"] for s in samples], dtype=torch.complex128),
        phased,
        states,
        analytic,
        profile,
        lengths,
        links,
        flow or 0.0,
        tuple(s.bands for s in shapes or [HARD]),
        washout,
    )


def _rotation(row: dict) -> tuple:
    turned = (row["turn"], row["shape"], row["shim"]) if "shape" in row else ()
    return row["flip"], row["fixed"], row["c"], row.get("invert", False), turned


#: A row that rotates nothing.
_IDLE = dict(flip=0.0, fixed=True, c=1.0, s=0.0, sh=0.0)


# --- the kernel ---------------------------------------------------------------


def averages(kind: str, capacity: int) -> bool:
    """Whether the kernels take all positions across the slice at once and add
    their mean to the outputs: those of a card, with one pool."""
    return kind.startswith("profile") and capacity > 0


@functools.cache
def epg_form(
    wrt: tuple[int, ...],
    b1: bool,
    phased: bool,
    projected: bool,
    capacity: int,
    kind: str = "",
    fit: bool = False,
    spread: int = 0,
    back: bool = False,
    repeated: bool = False,
) -> str:
    """The MLIR function of one class of simulations; ``fit``: one that keeps
    products of the signal, its derivatives and the misfit instead of them;
    ``back``: the adjoint of its derivative by the train and the tissue;
    ``spread``: one voxel on as many threads of a card; ``repeated``: a balanced
    train, most of which is one period many times."""

    def plain(rank: int, elem: str = "f32") -> str:
        return f"memref<{'?x' * rank}{elem}>"

    def strided(rank: int, last: str) -> str:
        strides = ", ".join(["?"] * (rank - 1) + [last])
        return f"memref<{'?x' * rank}f32, strided<[{strides}], offset: ?>>"

    args = [
        ("pi", plain(2, "i32")),
        ("pv", plain(2)),
        ("si", plain(2, "i32")),
        ("st", plain(2)),
        ("f", plain(3)),
        ("t1", strided(1, "?")),
        ("t2", strided(1, "?")),
    ]
    if b1:
        args.append(("b1", strided(1, "?")))
    maps = ("b0", "ef", "tp") if kind else ()
    args += [(n, strided(1, "?")) for n in maps + ("d",) * ("diffusion" in kind)]
    args += [("v", strided(1, "?"))] * ("flow" in kind)
    formed = kind.endswith("+formed")
    pools = kind.split("+")[0]
    several = pools.startswith("pools")
    if "profile" in kind or several:
        args.append(("pr", plain(4 if averages(kind, capacity) and not back else 3)))
    if "shims" in kind:
        args.append(("sh", plain(2)))
    if several:
        args += [("ex", plain(3)), ("ab", plain(2))]
    args += [("n", "index"), ("y", strided(2, "1"))]
    if fit:
        args += [("dr", strided(2, "?")), ("di", strided(2, "?"))]
        args += [("gr", strided(1, "?")), ("gi", strided(1, "?"))]
    elif wrt:
        args += [
            ("ar", strided(1, "?")),
            ("ai", strided(1, "?")),
            ("ch", strided(2, "?")),
            ("j", strided(3, "1")),
        ]
    if back:
        args += [("to", plain(2, "f64")), ("bt", plain(2)), ("ke", plain(2))]
        args += [("le", "index")]
        args += [("bs", plain(2))] * ("shims" in kind) + [("be", plain(3))] * several
    args += [(n, "index") for n in ("rs", "rp", "rn") if repeated]
    attrs = [f"wrt = array<i64{': ' if wrt else ''}{', '.join(map(str, wrt))}>"]
    attrs += ["phased"] * phased + ["projected"] * projected
    attrs += [f"capacity = {1 if repeated else capacity} : i64"]
    attrs += [f"spread = {spread} : i64"] * bool(spread)
    if several:
        attrs += [f"pools = {pools.removeprefix('pools')} : i64"]
        attrs += [x for x in ("semisolid", "dipolar") if x in kind]
        attrs += ["formed"] * formed
    return "\n".join(
        [
            f"func.func @mrlang_kernel({', '.join(f'%{n}: {t}' for n, t in args)}) {{",
            "  mri.epg pulses(%pi, %pv) samples(%si, %st, %f)"
            + f" tissue(%t1, %t2{', %b1' if b1 else ''})"
            + (" field(%b0, %ef, %tp)" if kind else "")
            + (" diffusion(%d)" if "diffusion" in kind else "")
            + (" flow(%v)" if "flow" in kind else "")
            + (" profile(%pr)" if "profile" in kind or several else "")
            + (" shims(%sh)" if "shims" in kind else "")
            + (" pools(%ex, %ab)" if several else "")
            + " states(%n) signal(%y)"
            + (" jacobian(%ar, %ai, %ch, %j)" if wrt and not fit else "")
            + (" fit(%dr, %di, %gr, %gi)" if fit else "")
            + (" back(%to, %bt, %ke, %le)" if back else "")
            + (" by_shims(%bs)" if back and "shims" in kind else "")
            + (" by_exchange(%be)" if back and several else "")
            + (" repeated(%rs, %rp, %rn)" if repeated else "")
            + f" {{{', '.join(attrs)}}} : {', '.join(t for _, t in args)}",
            "  return",
            "}",
            "",
        ]
    )


def kernel_wrt(wrt: tuple[int, ...], kind: str = "", sets=None) -> list[tuple]:
    """The kernels' derivative sets that cover ``wrt``: one launch each."""
    sets = sets or DERIVATIVES[kind]
    whole = [w for w in sets if set(wrt) <= set(w) and len(w) <= len(wrt) + 1]
    if whole:
        return [min(whole, key=len)]
    left, launches = set(wrt), []
    while left:
        launches.append(max(sets, key=lambda w: (len(left & set(w)), -len(w))))
        left -= set(launches[-1])
    return launches


def driven_rows(tissue: dict[str, torch.Tensor]) -> torch.Tensor:
    """What a kernel reads of the shims: for each its drive and the cos and
    sin of its phase, ``(3 shims, V)``, and behind them two shims' places for each
    of the ``PAIRS``."""
    size, phase = (tissue[name] for name in DRIVEN)
    rows = torch.stack([size, phase.cos(), phase.sin()], 2).flatten(1)
    if PAIRS in tissue:
        pairs = tissue[PAIRS].unflatten(1, (-1, 5))
        pairs = torch.nn.functional.pad(pairs, (0, 1)).flatten(1)
        rows = torch.cat([rows, pairs], 1)
    return rows.mT.to(torch.float32).contiguous()


def simulation_kind(names) -> str:
    """What tissue with these properties needs of the kernels and tables.  With
    several pools it says how many precess, and whether one more does not."""
    parts = []
    if set(names) & set(POOL_PROPERTIES):
        parts.append(pools_kind(*carried(names)))
    parts += ["shims"] * (DRIVEN[0] in names) + ["flow"] * ("velocity" in names)
    parts += ["diffusion"] * ("D" in names)
    return "+".join(parts or ["field"] * bool(set(names) & set(FIELD)))


def simulate(
    tables: Tables,
    tissue: dict[str, torch.Tensor],
    signal: torch.Tensor,
    *,
    basis: torch.Tensor | None = None,
    wrt: tuple[str, ...] = (),
    amplitude: torch.Tensor | None = None,
    chain: torch.Tensor | None = None,
    jacobian: torch.Tensor | None = None,
) -> None:
    """Run the kernel over ``V`` voxels, writing into the caller's tensors.

    ``tissue`` holds T1 and T2 (ms) and optionally other ``PROPERTIES``,
    each of ``(V,)`` (possibly expanded), with ``D`` as the rate ``k0^2 D`` in
    1/s; ``tables`` must be made for them.  ``signal`` is ``(rows, V)`` complex,
    contiguous along ``V``: rows are samples, or basis coefficients.  With ``wrt``,
    ``jacobian`` is ``(rows, len(wrt), V)`` and receives ``amplitude[v] *
    chain[k, v] * d signal / d wrt[k]``.
    """
    device = signal.device
    voxels = signal.shape[-1]
    if voxels == 0:
        return
    if basis is not None:
        # The projected kernel divides the output row count by the number
        # of coefficients and uses the quotient to index part boundaries.
        if (
            basis.ndim != 2
            or tables.parts < 1
            or not basis.shape[0]
            or basis.shape[0] * tables.parts != tables.samples
            or signal.shape != (basis.shape[1] * tables.parts, voxels)
        ):
            raise ValueError("invalid EPG projection basis, parts or output rows")
        if not basis.shape[1]:
            return
    args = (tables, tissue, signal, basis, wrt, amplitude, chain, jacobian)
    if device.type == "cpu" and tables.profile is not None:
        with _borrow(tables, tissue, (basis, amplitude, chain), (signal, jacobian)):
            return _simulate(*args)
    return _simulate(*args)


def _simulate(tables, tissue, signal, basis, wrt, amplitude, chain, jacobian):
    device, voxels = signal.device, signal.shape[-1]
    given = (basis, wrt, amplitude, chain, jacobian)
    checked = _check_forward(tables, tissue, signal, *given)
    if tables.profile is not None:
        if not REPEATED and simulated(tables, tissue, signal, *given, checked):
            return
    several = tables.profile is not None and tables.profile.shape[0] > 1
    # A card's kernels without pools take the mean themselves.
    if several and (device.type not in AVERAGING or tables.lengths is not None):
        _average(tables, tissue, signal, basis, wrt, amplitude, chain, jacobian)
        return
    if tables.lengths is not None:
        _with_pools(tables, tissue, signal, basis, wrt, amplitude, chain, jacobian)
        return
    order = tuple(CODES[name] for name in wrt)
    kind = simulation_kind(tissue)
    if tables.profile is not None:
        shims = DRIVEN[0] in tissue
        wide = shims or bool({"D", "velocity"} & set(tissue))
        kind = "profile" + "+flow+diffusion" * wide + "+shims" * shims
    launches = kernel_wrt(order, kind)
    if len(launches) > 1:
        done: set[int] = set()
        for launch in launches:
            some = [i for i, k in enumerate(order) if k in launch and k not in done]
            done |= {order[i] for i in some}
            side = slice(some[0], some[-1] + 1)
            beside = side.stop - side.start == len(some)
            part = jacobian[:, side] if beside else jacobian[:, some]
            simulate(
                tables,
                tissue,
                signal,
                basis=basis,
                wrt=tuple(wrt[i] for i in some),
                amplitude=amplitude,
                chain=chain[some],
                jacobian=part,
            )
            if not beside:
                jacobian[:, some] = part
        return
    kwrt = launches[0]
    if kwrt != order:
        # Through a kernel with more derivatives, or in another order, for a
        # bounded number of voxels at a time.
        rows, at = signal.shape[0], [kwrt.index(k) for k in order]
        step = max(WIDE_VOXELS, WIDE // (8 * rows * len(kwrt)) // 64 * 64)
        held = torch.empty(
            (rows, len(kwrt), min(step, voxels)), dtype=signal.dtype, device=device
        )
        tissue = _complete(tissue, kwrt, kind, device, voxels)
        for v in range(0, voxels, step):
            c = slice(v, min(v + step, voxels))
            wide = held[..., : c.stop - v]
            full = torch.zeros(
                (len(kwrt), c.stop - v), dtype=torch.float32, device=device
            )
            full[at] = chain[:, c].to(torch.float32)
            simulate(
                tables,
                {k: t[c] for k, t in tissue.items() if t is not None},
                signal[:, c],
                basis=basis,
                wrt=tuple(NAMES[k] for k in kwrt),
                amplitude=None if amplitude is None else amplitude[c],
                chain=full,
                jacobian=wide,
            )
            for i, k in enumerate(at):
                jacobian[:, i, c] = wide[:, k]
        return
    tissue = _complete(tissue, kwrt, kind, device, voxels)
    _launch(tables, tissue, signal, basis, kwrt, amplitude, chain, jacobian, kind)


def _launch(
    tables,
    tissue,
    signal,
    basis,
    kwrt,
    amplitude,
    chain,
    jacobian,
    kind,
    extra=(),
    fit=(),
) -> None:
    """One kernel over all voxels, with the tissue it reads complete."""
    device, voxels = signal.device, signal.shape[-1]
    period = None
    if REPEATED and not fit and kind in PERIODIC:
        period = period_of(tables)
    fixed, projected = tables.on(device, basis), basis is not None
    if period and projected:
        fixed, projected = outputs(fixed)
    if device.type == "cpu":
        capacity = spread = 0
    else:
        sizes = layouts(kwrt, tables.phased, kind)
        layout = next((c for c in sizes if c[0] >= tables.states), None)
        if layout is None:
            raise NotImplementedError(
                f"{tables.states} orders: the {device.type} kernels hold at most "
                f"{sizes[-1][0]}; run on the CPU or keep fewer"
            )
        capacity, spread = layout
        if projected and basis.shape[1] > COEFFICIENTS:
            for r in range(0, basis.shape[1], COEFFICIENTS):
                part = slice(r, r + COEFFICIENTS)
                out = slice(r * tables.parts, (r + COEFFICIENTS) * tables.parts)
                _launch(
                    tables,
                    tissue,
                    signal[out],
                    _columns(basis, part),
                    kwrt,
                    amplitude,
                    chain,
                    None if jacobian is None else jacobian[out],
                    kind,
                    extra,
                )
            return
    b1 = tissue.get("B1")
    text = epg_form(
        *(kwrt, b1 is not None, tables.phased, projected, capacity, kind),
        fit=bool(fit),
        spread=spread,
        repeated=period is not None,
    )
    fn = kernel(text, False, device.type)
    if fn is None:
        raise RuntimeError(
            f"no compiled {device.type} EPG kernel for this train; run "
            "tools/build_kernels.py --models"
        )
    keep = [tissue["T1"], tissue["T2"]] + ([b1] if b1 is not None else [])
    keep += [tissue[name] for name in (*PROPERTIES[3:7], "velocity") if name in tissue]
    _check_maps(keep, voxels, device)
    if tables.profile is not None:
        whole = averages(kind, capacity)
        profile = tables.profile_on(device, whole)
        keep.append(profile)
        if whole:  # the kernel adds to them
            signal.zero_()
            if jacobian is not None:
                jacobian.zero_()
    driven = None
    if "shims" in kind:
        driven = driven_rows(tissue)
        keep.append(driven)
    if tables.profile is not None:
        _check_profile(
            *(fixed, profile, b1, voxels, driven, tables.lengths is not None),
            whole=whole,
            device=device,
            rows=tables.pulse_ints,
        )
    keep += extra
    out = [torch.view_as_real(signal).flatten(-2)]
    if fit:
        out += [part for t in fit for part in torch.view_as_real(t).unbind(-1)]
    elif kwrt:
        one = torch.ones((), dtype=torch.float32, device=device).expand(voxels)
        zero = torch.zeros((), dtype=torch.float32, device=device).expand(voxels)
        if amplitude is not None:
            parts = torch.view_as_real(amplitude)
            one, zero = parts[..., 0], parts[..., 1]
        out += [one, zero, chain, torch.view_as_real(jacobian).flatten(-2)]
    out += period[:3] if period else ()
    where = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
    with where:
        if device.type == "cuda":
            record_stream(torch.cuda.current_stream(device), *fixed, *keep, *out)
        call(fn, *fixed, *keep, tables.states, *out, kind=device.type)


def fitted(tables: Tables, wrt: tuple[str, ...], kind: str) -> tuple | None:
    """The derivatives of the kernel ``products`` would run, None without one."""
    if tables.profile is not None or tables.lengths is not None or kind not in FITTED:
        return None
    launches = kernel_wrt(tuple(CODES[n] for n in wrt), kind)
    return launches[0] if len(launches) == 1 else None


def products(
    tables: Tables,
    tissue: dict[str, torch.Tensor],
    data: torch.Tensor,
    guess: torch.Tensor,
    *,
    wrt: tuple[str, ...] = (),
) -> torch.Tensor:
    """What a least-squares fit needs of the signal and nothing with a row per
    sample: ``(n, n, V)``, the products ``conj(v_a) v_b`` summed over the samples
    for ``a <= b``, of the columns ``v = [*(d signal / d wrt), signal, guess
    signal - data]``.  ``data`` is ``(samples, V)``, ``guess`` ``(V,)``."""
    packed, at = packed_products(tables, tissue, data, guess, wrt=wrt)
    shape = (len(at), len(at), data.shape[-1])
    out = torch.zeros(shape, dtype=packed.dtype, device=data.device)
    for b, kb in enumerate(at):
        for a, ka in enumerate(at[: b + 1]):
            low, high = min(ka, kb), max(ka, kb)
            entry = packed[high * (high + 1) // 2 + low]
            out[a, b] = entry if ka <= kb else entry.conj()
    return out


def packed_products(
    tables: Tables,
    tissue: dict[str, torch.Tensor],
    data: torch.Tensor,
    guess: torch.Tensor,
    *,
    wrt: tuple[str, ...] = (),
) -> tuple[torch.Tensor, list[int]]:
    """The ``products`` as the kernel leaves them, that of its columns ``i <= j`` in
    row ``j (j + 1) / 2 + i``, and which of its columns each of ``v`` is."""
    device, voxels, kind = data.device, data.shape[-1], simulation_kind(tissue)
    if (
        data.shape != (tables.samples, voxels)
        or guess.shape != (voxels,)
        or data.dtype != torch.complex64
        or guess.dtype != torch.complex64
        or guess.device != device
    ):
        raise ValueError("invalid EPG fit data or amplitude buffer")
    kwrt = fitted(tables, wrt, kind)
    if kwrt is None:
        raise NotImplementedError(f"no kernel for a fit of {', '.join(wrt)}")
    columns = len(kwrt) + 2
    packed = torch.empty(
        (columns * (columns + 1) // 2, voxels), dtype=torch.complex64, device=device
    )
    if voxels:
        tissue = _complete(tissue, kwrt, kind, device, voxels)
        fit = (data.resolve_conj().resolve_neg(), guess.resolve_conj().resolve_neg())
        _launch(tables, tissue, packed, None, kwrt, None, None, None, kind, fit=fit)
    # The kernel's columns: the signal, its derivatives, the misfit.
    return packed, [1 + kwrt.index(CODES[n]) for n in wrt] + [0, columns - 1]


def _launches(wrt: tuple[str, ...], kind: str, outside=((2, 3), (4, 5), (6, 9))):
    """How several pools' kernels cover ``wrt``: for each launch the kernel's
    derivatives and the property each is of, None where it is not asked for.
    Derivatives 7 and 8 are of the intervals' operators, by any property."""
    inside = [n for n in wrt if n in ("T1", "T2", *POOL_PROPERTIES)]
    rest = {n for n in wrt if n not in inside}
    out = []
    for i in range(0, len(inside), 2):
        pair = (*inside[i : i + 2], None)[:2]
        if "B1" in rest and "B0" not in rest and "flow" not in kind:
            out.append(((2, 7, 8), ("B1", *pair)))
            rest.discard("B1")
        else:
            out.append(((7, 8), pair))
    for kwrt in outside:
        names = tuple(NAMES[k] if NAMES[k] in rest else None for k in kwrt)
        if any(names):
            out.append((kwrt, names))
    return out or [((), ())]


def _with_pools(tables, tissue, signal, basis, wrt, amplitude, chain, jacobian):
    """``simulate`` for several pools: the operators of the intervals are made
    here, for a bounded number of voxels at a time."""
    if "bound_T2" in wrt:
        raise ValueError("bound_T2 sizes one lineshape for all voxels: no derivative")
    device = signal.device
    letters, bound = carried(tissue)
    t2 = uniform_t2(tissue.get("bound_T2")) if bound else None
    letters, semisolid, moves = pools_held(
        letters, bound, bool({"D", "velocity", DRIVEN[0]} & set(tissue))
    )
    formed = (
        FORMED and not moves and in_kernel(tissue, tables.lengths, letters, semisolid)
    )
    kind = pools_kind(letters, semisolid)
    kind += "+flow+diffusion+shims" * moves + "+formed" * formed
    entries = entries_of(letters, semisolid)
    bytes_each = 4 * 3 * entries * (1 + len(tables.lengths))
    step = max(64, POOLED[device.type] // bytes_each // 64 * 64)
    if formed:
        step = signal.shape[-1]
    if bound:
        b0 = tissue.get("B0")
        b0 = torch.zeros_like(tissue["T1"]) if b0 is None else b0
        lines = saturated(b0, tables.bands, t2, bound)[:2]
        lines = lines.transpose(0, 1).flatten(0, 2)
    else:
        lines = torch.zeros(
            (2 * len(tables.bands), signal.shape[-1]),
            dtype=torch.float32,
            device=device,
        )
    for v in range(0, signal.shape[-1], step):
        c = slice(v, min(v + step, signal.shape[-1]))
        some = {k: t[c] for k, t in tissue.items() if t is not None}
        count = some["T1"].shape[0]
        some = _complete(some, (), kind, device, count)
        some = completed(some, letters, semisolid)
        for kwrt, names in _launches(wrt, kind):
            by = names[-2:] if 7 in kwrt else ()
            make = properties if formed else operators
            made = make(some, tables.lengths, letters, semisolid, by)
            more = (None, None, None)
            if kwrt:
                full = torch.zeros(
                    (len(kwrt), count), dtype=torch.float32, device=device
                )
                wide = torch.empty(
                    (signal.shape[0], len(kwrt), count),
                    dtype=signal.dtype,
                    device=device,
                )
                for i, name in enumerate(names):
                    if name is not None:
                        full[i] = chain[wrt.index(name), c]
                more = (None if amplitude is None else amplitude[c], full, wide)
            _launch(
                tables,
                some,
                signal[:, c],
                basis,
                kwrt,
                *more,
                kind,
                (made, lines[:, c].contiguous()),
            )
            for i, name in enumerate(names):
                if name is not None:
                    jacobian[:, wrt.index(name), c] = more[2][:, i]


def _average(tables, tissue, signal, basis, wrt, amplitude, chain, jacobian):
    """The mean over the positions across the slice, as BlochSim's: one launch
    per position, a bounded number of voxels at a time."""
    across = tables.across_slice()
    step, voxels = min(AVERAGED, signal.shape[-1]), signal.shape[-1]
    signal.zero_()
    if wrt:
        jacobian.zero_()
    for v in range(0, voxels, step):
        part = slice(v, min(v + step, voxels))
        out = torch.empty_like(signal[..., part])
        more = {}
        if wrt:
            more = dict(
                wrt=wrt,
                amplitude=None if amplitude is None else amplitude[part],
                chain=chain[:, part],
                jacobian=torch.empty_like(jacobian[..., part]),
            )
        for one in across:
            some = {k: t[part] for k, t in tissue.items() if t is not None}
            simulate(one, some, out, basis=basis, **more)
            signal[..., part].add_(out, alpha=1 / len(across))
            if wrt:
                jacobian[..., part].add_(more["jacobian"], alpha=1 / len(across))


def _complete(tissue, kwrt, kind, device, voxels):
    """The tissue with every map its kernel reads, those not given at the
    value that changes nothing."""
    needed = ["B1"] if 2 in kwrt or kind else []
    needed += FIELD if kind else ()
    needed += ("D", "velocity") if "flow+diffusion+" in f"{kind}+" else ()
    missing = {
        name: torch.tensor(IDENTITY[name], dtype=torch.float32, device=device).expand(
            voxels
        )
        for name in needed
        if tissue.get(name) is None
    }
    if "shims" in kind and DRIVEN[0] not in tissue:
        still = torch.zeros((voxels, 1), dtype=torch.float32, device=device)
        missing |= {DRIVEN[0]: still + 1.0, DRIVEN[1]: still}
    return {**tissue, **missing} if missing else tissue


def beside(t: torch.Tensor) -> torch.Tensor:
    """``t`` as a tensor of its own on the same memory, of the same version.  A
    view made from it may be kept on ``t``: a view of ``t`` itself refers back
    to it, inside PyTorch where the collector cannot see, and neither is freed."""
    return t.detach()


def _columns(basis: torch.Tensor, part: slice) -> torch.Tensor:
    """A slice of a basis, the same object every time (tables are cached by it)."""
    cache = basis.__dict__.setdefault("_mrlang_columns", {})
    key = (part.start, part.stop)
    if key not in cache:
        cache[key] = beside(basis)[:, part]
    return cache[key]
