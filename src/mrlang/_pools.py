"""Pools of one voxel that exchange magnetization.

Ported from BlochSim: the operators of an interval from ``sequence/_pools.py``
(``generators``, ``tabulate``), the semisolid pool's absorption from
``sequence/_lineshape.py`` and a pulse's power from ``sequence/_description.py``
(``saturation``).  Over an interval the longitudinal states relax and exchange
by a matrix exponential, and so do the transverse ones.  The exponentials are
formed in double precision, once per distinct interval and voxel, with their
derivatives; the kernel multiplies by them.

C++ makes them (``runtime/pools.h``): by BlochSim's closed forms for up to one
exchanging pool and a semisolid one, and by a scaled series for more, where
BlochSim calls PyTorch's ``matrix_exp``.  That stays here for devices without
the C++ module, and as what it is tested against.
"""

from __future__ import annotations

import ctypes
import functools
import math

import torch

from ._call import record_stream
from ._runtime import pools_library

LETTERS = "BCDE"
BOUND = ("bound_fraction", "bound_exchange", "bound_T1", "bound_T2", "bound_T1D")
FREE = ("fraction", "exchange", "T1", "T2", "shift")
POOL_PROPERTIES = BOUND + tuple(f"pool{x}_{what}" for x in LETTERS for what in FREE)

#: T2 of the semisolid pool in ms, for white matter.
BOUND_T2 = 12e-3
VECTOR = 16  # voxels the tables are padded to


def carried(names) -> tuple[str, int]:
    """The letters of the exchanging pools, and how many orders the semisolid one
    has: none without one, its Zeeman order, or that and dipolar order."""
    letters = "".join(x for x in LETTERS if f"pool{x}_fraction" in names)
    if letters != LETTERS[: len(letters)]:
        raise ValueError("pools are named in order: poolB, then poolC, ...")
    bound = int("bound_fraction" in names)
    bound += bound and "bound_T1D" in names
    needed = [f"pool{x}_{what}" for x in letters for what in FREE[:4]]
    needed += BOUND[:3] if bound else ()
    known = [f"pool{x}_{what}" for x in letters for what in FREE]
    known += BOUND if bound else ()
    missing = [n for n in needed if n not in names]
    stray = [n for n in names if n in POOL_PROPERTIES and n not in known]
    if missing or stray:
        raise ValueError(
            f"a pool needs {', '.join(missing)} too"
            if missing
            else f"{', '.join(stray)} without the fraction of its pool"
        )
    return letters, bound


def pools_held(letters: str, bound: int, moves: bool) -> tuple[str, int, bool]:
    """The kernels that such a tissue runs in, by the pools they have and
    whether orders are damped and turn.  Tissue has pools to spare in some,
    which ``completed`` leaves empty: compiled kernels for every combination
    would be many, and an empty pool costs little beside the others."""
    if bound > 1:
        if len(letters) > 1:
            raise NotImplementedError(
                "a semisolid pool with bound_T1D beside more than one other pool"
            )
        return "B" if moves else letters, bound, moves
    if len(letters) > 1:
        moves |= len(letters) > 2
        letters, bound = LETTERS[: 2 if len(letters) == 2 else 4], 1
    return letters, int(bound or moves), moves


def pools_kind(letters: str, bound: int) -> str:
    """The name of the kernels for these pools."""
    kind = f"pools{1 + len(letters)}" + "+semisolid" * (bound > 0)
    return kind + "+dipolar" * (bound > 1)


def entries_of(letters: str, bound: int) -> int:
    """The numbers of an interval's operators, see ``mri.epg``."""
    m = 1 + len(letters)
    n = m + (bound > 0)
    return n * (n + 1) + 2 * m * m + (bound > 1)


EMPTY = dict(fraction=0.0, exchange=0.0, T1=1000.0, T2=100.0, shift=0.0)


def completed(tissue: dict[str, torch.Tensor], letters: str, bound: int):
    """The tissue with the pools ``letters`` and ``bound``, empty where it has
    none."""
    more = {f"pool{x}_{what}": v for x in letters for what, v in EMPTY.items()}
    if bound:
        more |= {name: EMPTY[name.removeprefix("bound_")] for name in BOUND[:3]}
    like = tissue["T1"]
    return tissue | {
        k: torch.full_like(like, v) for k, v in more.items() if k not in tissue
    }


def generators(tissue: dict[str, torch.Tensor], letters: str, bound: int):
    """Longitudinal ``(V, n, n)`` and transverse ``(V, m, m)`` rates in 1/s, and
    the magnetizations at rest ``(V, n)``."""
    zero = torch.zeros_like(tissue["T1"])
    fraction = [tissue[f"pool{x}_fraction"] for x in letters]
    exchange = [tissue[f"pool{x}_exchange"] for x in letters]
    r1 = [1000.0 / tissue[f"pool{x}_T1"] for x in letters]
    r2 = [1000.0 / tissue[f"pool{x}_T2"] for x in letters]
    shift = [tissue.get(f"pool{x}_shift", zero) for x in letters]
    semisolid = tissue["bound_fraction"] if bound else zero
    free = 1.0 - sum(fraction) - semisolid
    # A pool leaves the free water at its own share of the exchange rate and
    # returns at the free water's, which is what conserves the total.
    outward = [k * f for k, f in zip(exchange, fraction, strict=True)]
    inward = [k * free for k in exchange]
    m = 1 + len(letters)
    n = m + (bound > 0)
    A = [[zero] * n for _ in range(n)]
    A[0][0] = -sum(outward) - 1000.0 / tissue["T1"]
    C = [[torch.complex(zero, zero)] * m for _ in range(m)]
    loss = -sum(outward) - 1000.0 / tissue["T2"]
    C[0][0] = torch.complex(loss, zero)
    for i in range(1, m):
        out, back = outward[i - 1], inward[i - 1]
        A[0][i], A[i][0], A[i][i] = back, out, -back - r1[i - 1]
        C[0][i], C[i][0] = torch.complex(back, zero), torch.complex(out, zero)
        C[i][i] = torch.complex(-back - r2[i - 1], -2.0 * math.pi * shift[i - 1])
    if bound:  # no transverse magnetization of its own
        k = tissue["bound_exchange"]
        A[0][0] = A[0][0] - k * semisolid
        A[0][-1], A[-1][0] = k * free, k * semisolid
        A[-1][-1] = -k * free - 1000.0 / tissue["bound_T1"]
    rest = torch.stack([free, *fraction, *([semisolid] if bound else [])], -1)
    A, C = (torch.stack([torch.stack(row, -1) for row in x], -2) for x in (A, C))
    return A, C, rest


def _table(tissue, lengths, letters: str, bound: int) -> torch.Tensor:
    """``(1 + lengths, voxels, entries)``; see ``operators``."""
    tau = lengths.to(tissue["T1"].device, torch.float64)[:, None, None, None]
    return _intervals(tau, *generators(tissue, letters, bound), _decay(tissue, bound))


def _intervals(tau, A, C, rest, decay):
    E, F = torch.linalg.matrix_exp(A * tau), torch.linalg.matrix_exp(C * tau)
    grown = rest - (E @ rest[..., None])[..., 0]
    rows = [E.flatten(-2), grown, torch.view_as_real(F).flatten(-3)]
    rows = torch.cat(
        [*rows, torch.exp(decay * tau[..., 0]).expand(*grown.shape[:2], -1)], -1
    )
    still = torch.zeros_like(A), rest, torch.zeros_like(C), torch.zeros_like(decay)
    return torch.cat([_line(*still), rows])


def _decay(tissue, bound: int) -> torch.Tensor:
    """The rate of the dipolar order in 1/s, ``(V, 1)``, or none, ``(V, 0)``."""
    if bound > 1:
        return -1000.0 / tissue["bound_T1D"][:, None]
    return tissue["T1"].new_empty((tissue["T1"].shape[0], 0))


def _line(A, rest, C, decay):
    parts = A.flatten(-2), rest, torch.view_as_real(C).flatten(-2).flatten(-2), decay
    return torch.cat(parts, -1)[None]


#: The numbers of exchanging pools, and of the semisolid one's orders, in C++.
COMPILED = ((1, 0), (0, 1), (1, 1), (2, 1), (4, 1), (0, 2), (1, 2))


class _Problem(ctypes.Structure):
    """Mirrors ``Problem`` in runtime/pools.h."""

    _fields_ = [
        *((n, ctypes.c_void_p) for n in ("tissue", "along", "lengths", "grad", "out")),
        *((n, ctypes.c_int64) for n in ("voxels", "padded")),
        *(
            (n, ctypes.c_int32)
            for n in "intervals exchanging bound parts rates backward".split()
        ),
    ]


def _compiled(
    tissue,
    lengths,
    letters,
    bound,
    along=(),
    rates=False,
    grad=None,
    *,
    generated=False,
):
    """The operators as ``operators`` returns them, with their derivatives
    along the directions ``along``; given ``grad``, that by them, the gradient by
    the tissue ``(parts, properties, voxels)`` instead.  None where C++ has no
    such pools."""
    kind = tissue["T1"].device.type
    if not generated:
        lib = pools_library(kind) if (len(letters), bound) in COMPILED else None
        if lib is None:
            return None
    names = _properties(letters, bound)
    zero = torch.zeros_like(tissue["T1"])

    def stacked(maps):
        rows = [maps.get(k, zero) for k in names]
        return torch.stack([x.to(torch.float32) for x in rows])

    given = stacked(tissue)
    moved = torch.stack([stacked(maps) for maps in along]) if along else None
    voxels, parts = given.shape[-1], 1 + len(along)
    if (
        given.ndim != 2
        or (moved is not None and moved.shape[1:] != given.shape)
        or lengths.ndim != 1
    ):
        raise ValueError("invalid pool tissue or interval dimensions")
    times = lengths.to(given.device, torch.float64).resolve_neg().contiguous()
    entries = entries_of(letters, bound)
    if grad is None:
        padded = voxels + -voxels % VECTOR
        shape = (1 + len(times) + rates, parts * entries, padded)
    else:
        if (
            grad.ndim != 4
            or grad.shape[:3] != (parts, 1 + len(times) + rates, entries)
            or grad.shape[-1] < voxels
            or grad.device != given.device
            or grad.dtype != torch.float32
        ):
            raise ValueError("invalid pool gradient buffer")
        grad, padded = grad.resolve_neg().contiguous(), grad.shape[-1]
        shape = (parts, len(names), voxels)
    if generated and voxels:
        return _generated(given.mT, moved, times, letters, bound, rates, grad)
    out = torch.empty(shape, dtype=torch.float32, device=given.device)
    if not voxels:
        return out
    at = [None if x is None else x.data_ptr() for x in (given, moved, times, grad, out)]
    p = _Problem(*at, voxels, padded, len(times), len(letters), bound, parts, rates)
    p.backward = grad is not None
    fn = getattr(lib, f"mrlang_{kind}_pools")
    if kind == "cpu":
        failed = fn(ctypes.byref(p))
    else:
        with torch.cuda.device(given.device):
            stream = torch.cuda.current_stream()
            record_stream(stream, times, grad)
            failed = fn(ctypes.byref(p), stream.cuda_stream)
    if failed:
        raise RuntimeError("the pools' operators failed")
    return out


@torch.inference_mode(False)
def _generated(x, moved, times, letters, bound, rates, grad):
    """Compile the point-local rates and their derivatives. Keep dense
    exponentials and their Fréchet derivatives in the matrix library, in
    double precision. This is a private comparison route for formed tables.
    """
    from . import _formula

    names = _properties(letters, bound)
    voxels = len(x)
    m = 1 + len(letters)
    n = m + (bound > 0)

    def equation(point):
        tissue = dict(zip(names, point.unbind(-1), strict=True))
        a, c, rest = generators(tissue, letters, bound)
        fields = a.reshape(voxels, -1), c.reshape(voxels, -1), rest
        return (*fields, _decay(tissue, bound)) if bound > 1 else fields

    def intervals(z):
        a, c, rest, decay = z.split((n * n, m * m, n, int(bound > 1)), -1)
        a = a.real.reshape(voxels, n, n)
        c = c.reshape(voxels, m, m)
        rest, decay = rest.real, decay.real
        table = _intervals(times[:, None, None, None], a, c, rest, decay)
        if rates and grad is None:
            table = torch.cat((table, _line(a, torch.zeros_like(rest), c, decay)))
        return table

    if not _formula.serves(x):
        raise NotImplementedError("generated pool rates require the formula runtime")
    program = _formula._read(equation, x)
    z = program.signal(x).mT.cdouble().contiguous()
    ways = () if moved is None else moved.transpose(1, 2)
    if grad is None:
        parts = [intervals(z)]
        for d in ways:
            dz = program.product(x, d).mT.cdouble().contiguous()
            parts.append(torch.func.jvp(intervals, (z,), (dz,))[1])
        return _padded(torch.cat(parts, -1))

    # The optional final rate row is metadata for time derivatives, not a source
    # of tissue cotangents. Ignore any padding after the actual voxels.
    g = grad[:, : 1 + len(times), :, :voxels].movedim(-1, 2).double()
    with torch.enable_grad():
        z.requires_grad_()
        table = intervals(z)
        (v,) = torch.autograd.grad(table, z, g[0], create_graph=bool(len(ways)))
        by = v.detach().mT.cfloat()
        parts = [program.adjoint(x, by).mT]
        # d(J^H v) = (dJ)^H v + J^H dv. The second term includes
        # both movement through the exponential and the moving cotangent.
        for i, d in enumerate(ways):
            _, tangent = _formula.directional(equation, x, d, None)
            dz = tangent.signal(x).mT.cdouble().contiguous()
            (dv,) = torch.autograd.grad(
                (v, table), z, (dz, g[i + 1]), retain_graph=i + 1 < len(ways)
            )
            parts.append(
                (tangent.adjoint(x, by) + program.adjoint(x, dv.mT.cfloat())).mT
            )
    return torch.stack(parts)


def _properties(letters: str, bound: int) -> list[str]:
    """The properties the operators depend on, in runtime/pools.h's order."""
    exchanging = [f"pool{x}_{what}" for x in letters for what in FREE]
    own = BOUND[: 3 * (bound > 0)] + BOUND[4:] * (bound > 1)
    return ["T1", "T2", *exchanging, *own]


def _padded(table: torch.Tensor) -> torch.Tensor:
    """In single precision, voxels last and in whole vectors."""
    out = table.movedim(1, -1)
    pad = -out.shape[-1] % VECTOR
    if pad:
        out = torch.cat([out, out[..., -1:].expand(*out.shape[:-1], pad)], -1)
    return out.to(torch.float32).contiguous()


def _inside(tissue: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """What the operators depend on."""
    return {
        k: v.to(torch.float64)
        for k, v in tissue.items()
        if k in ("T1", "T2") or k in POOL_PROPERTIES and k != "bound_T2"
    }


def operators(
    tissue: dict[str, torch.Tensor],
    lengths: torch.Tensor,
    letters: str,
    bound: int,
    wrt: tuple[str | None, ...] = (),
) -> torch.Tensor:
    """What intervals of these lengths do, ``(1 + lengths, entries, voxels)``
    as ``mri.epg`` reads it, row 0 being the state at rest.  One more group of
    entries per property in ``wrt``, zero for None."""
    one = torch.ones_like(tissue["T1"])
    along = [{} if name is None else {name: one} for name in wrt]
    made = _compiled(tissue, lengths, letters, bound, along)
    if made is not None:
        return made
    tissue = _inside(tissue)

    def table(tissue):
        return _table(tissue, lengths, letters, bound)

    blocks = []
    for name in wrt:
        if name is None:
            continue
        one = torch.ones_like(tissue[name])
        value, slope = torch.func.jvp(
            lambda v, name=name: table({**tissue, name: v}), (tissue[name],), (one,)
        )
        blocks.append((name, slope))
    first = value if blocks else table(tissue)
    named = dict(blocks)
    parts = [first] + [
        torch.zeros_like(first) if name is None else named[name] for name in wrt
    ]
    return _padded(torch.cat(parts, -1))


SPREAD = 4.0


def in_kernel(tissue, lengths, letters: str, bound: int) -> bool:
    """Whether a kernel can form the operators itself, where an interval differs
    from the one before.  Two pools' closed form is short.  That of three is a
    series while the eigenvalues of every interval are close together, which one
    pass over the voxels tells: BlochSim's ``narrow_three_pool``."""
    if len(letters) + (bound > 0) < 2:
        return True
    if letters != "B":
        return False
    names = _properties(letters, bound)
    t = {k: tissue[k].to(torch.float64) for k in names if k in tissue}
    fb, fc = t["poolB_fraction"], t["bound_fraction"]
    kb, kc = t["poolB_exchange"], t["bound_exchange"]
    free = 1.0 - fb - fc
    a = -kb * fb - kc * fc - 1000.0 / t["T1"]
    b = -kb * free - 1000.0 / t["poolB_T1"]
    c = -kc * free - 1000.0 / t["bound_T1"]
    mean = (a + b + c) / 3.0
    a, b, c = a - mean, b - mean, c - mean
    minors = a * b + a * c + b * c - (kb**2 * fb + kc**2 * fc) * free
    rate = torch.sqrt((-2.0 * minors).clamp_min(0.0)).max()
    return bool(rate * float(lengths.max()) <= SPREAD)


def properties(tissue, lengths, letters: str, bound: int, wrt=()) -> torch.Tensor:
    """What a kernel forms the operators from, instead of ``operators``: ``(1 +
    wrt, properties, voxels)``, the tissue and the directions of derivatives."""
    names = _properties(letters, bound)
    count = tissue["T1"].shape[0]
    zero, one = tissue["T1"].new_zeros(count), tissue["T1"].new_ones(count)
    rows = [tissue.get(name, zero) for name in names]
    for by in wrt:
        rows += [one if name == by else zero for name in names]
    table = torch.stack(rows).unflatten(0, (1 + len(wrt), len(names)))
    return _padded(table.movedim(-1, 1))


def operators_and_rates(tissue, lengths, letters: str, bound: int, along=None):
    """The operators for a sweep back (``runtime/epg_adjoint_pools.h``), with a
    last row for the rates they are the exponentials of, and their derivative
    along the directions ``along``, or None."""
    ways = [] if along is None else [along]
    made = _compiled(tissue, lengths, letters, bound, ways, rates=True)
    if made is not None:
        parts = made.unflatten(1, (1 + len(ways), -1))
        return parts[:, 0].contiguous(), parts[:, 1].contiguous() if ways else None
    tissue = _inside(tissue)

    def table(tissue):
        A, C, rest = generators(tissue, letters, bound)
        whole = _table(tissue, lengths, letters, bound)
        last = _line(A, torch.zeros_like(rest), C, _decay(tissue, bound))
        return torch.cat([whole, last])

    moved = {k: v for k, v in _inside(along or {}).items() if k in tissue}
    if not moved:
        return _padded(table(tissue)), None
    value, slope = torch.func.jvp(
        lambda some: table({**tissue, **some}),
        ({k: tissue[k] for k in moved},),
        (moved,),
    )
    return _padded(value), _padded(slope)


def operators_with_rates(tissue, lengths, letters: str, bound: int, ways=()):
    """The operators for a sweep back (``mri.epg`` with ``back``): as ``operators``
    returns them, with a last row for the rates they are the exponentials of, and
    their derivatives along each of ``ways``."""
    made = _compiled(tissue, lengths, letters, bound, list(ways), rates=True)
    if made is not None:
        return made
    pairs = [
        operators_and_rates(tissue, lengths, letters, bound, w) for w in ways or [None]
    ]
    own = pairs[0][0]
    slopes = [torch.zeros_like(own) if d is None else d for _, d in pairs]
    return torch.cat([own, *slopes[: len(ways)]], 1)


def back_to_tissue(tissue, lengths, letters: str, bound: int, grad, along=None):
    """The gradient by the tissue from ``grad``, that by the operators,
    ``(parts, 2 + lengths, entries, voxels)``.  With two parts the second is the
    derivative of the first while the tissue moves ``along``, and so is what is
    returned."""
    ways = [] if along is None else [along]
    out = _compiled(tissue, lengths, letters, bound, ways, rates=True, grad=grad)
    if out is not None:
        names = _properties(letters, bound)
        return {k: g for k, g in zip(names, out[-1], strict=True) if k in tissue}
    held = {k: v.detach().requires_grad_() for k, v in _inside(tissue).items()}
    voxels = next(iter(held.values())).shape[0]
    grad = grad[:, :-1, :, :voxels].movedim(-1, 2).to(torch.float64)
    names, leaves = list(held), list(held.values())
    with torch.enable_grad():
        table = _table(held, lengths, letters, bound)
        if along is None:
            out = torch.autograd.grad(table, leaves, grad[0])
        else:
            moved = {k: v for k, v in _inside(along).items() if k in held}
            first = torch.autograd.grad(table, leaves, grad[0], create_graph=True)
            # The second derivative is symmetric: along, then by the leaves.
            total = (table * grad[1]).sum()
            for k, d in moved.items():
                total = total + (first[names.index(k)] * d).sum()
            out = torch.autograd.grad(total, leaves)
    return {k: g.to(torch.float32) for k, g in zip(names, out, strict=True)}


# --- the semisolid pool's absorption ----------------------------------------------

REACH_HZ, KNOTS, CUTOFF_HZ, QUADRATURE = 33e3, 128, 1e3, 20000
AT_ONCE = 1 << 18  # voxels whose place on the lineshape is worked out together


def _super_lorentzian(offset: torch.Tensor, t2: float):
    """``G(f) = int_0^1 sqrt(2/pi) T2 / |3u^2 - 1| exp(-2 (2 pi f T2 / (3u^2 -
    1))^2) du`` and its derivative; its pole is a limit of zero."""
    u = torch.linspace(0.0, 1.0, QUADRATURE, dtype=torch.float64)
    bottom = 3.0 * u * u - 1.0
    open_ = bottom.abs() > 1e-12
    bottom = torch.where(open_, bottom, 1.0)
    rate = 2.0 * math.pi * t2 / bottom
    scaled = offset[:, None] * rate
    weighted = math.sqrt(2.0 / math.pi) * t2 / bottom.abs() * torch.exp(-2 * scaled**2)
    weighted = torch.where(open_, weighted, 0.0) / (QUADRATURE - 1)
    return weighted.sum(-1), (weighted * (-4.0 * scaled * rate)).sum(-1)


def _through(x: torch.Tensor, y: torch.Tensor, at: torch.Tensor):
    """The cubic spline through points (not-a-knot) and its derivative."""
    knots = x[2:-2]

    def terms(t):
        above = (t[:, None] - knots).clamp_min(0.0)
        powers = [t[:, None] ** p for p in range(4)]
        slopes = [p * t[:, None] ** max(p - 1, 0) for p in range(4)]
        return torch.cat([*powers, above**3], 1), torch.cat([*slopes, 3 * above**2], 1)

    weights = torch.linalg.solve(terms(x)[0], y)
    value, slope = terms(at)
    return value @ weights, slope @ weights


@functools.lru_cache(maxsize=8)
def _lineshape(t2: float, blocks: int) -> tuple[torch.Tensor, float]:
    """``(knots, 2)``: the lineshape and its slope over ``|f|``."""
    reach, count = blocks * REACH_HZ, blocks * (KNOTS - 1) + 1
    f = torch.linspace(0.0, reach, count, dtype=torch.float64)
    step = reach / (count - 1)
    value, slope = _super_lorentzian(f, t2)
    # Near resonance the integral diverges, which is the model's artefact:
    # it is filled by an even spline through the knots further out.
    edge = max(1, round(CUTOFF_HZ / step))
    band = f[(f >= f[edge]) & (f < 2.0 * f[edge])]
    y = _super_lorentzian(band, t2)[0]
    unit = 1e3  # Hz, for the spline's conditioning
    filled, tilt = _through(
        torch.cat([-band.flip(0), band]) / unit,
        torch.cat([y.flip(0), y]),
        f[:edge] / unit,
    )
    value[:edge], slope[:edge] = filled, tilt / unit
    return torch.stack([value, slope], -1), step


def absorption(b0: torch.Tensor, t2_ms: float) -> torch.Tensor:
    """``(3, voxels)``: the lineshape where a voxel meets the pulse, played on
    the carrier, and its first and second derivatives by B0."""
    far = b0.abs().to(torch.float64)
    most = float(far.detach().max()) if far.numel() else 0.0
    table, step = _lineshape(1e-3 * t2_ms, max(1, math.ceil(most / REACH_HZ)))
    table = table.to(b0.device)
    at = far / step
    low = at.floor().clamp_max(table.shape[0] - 2.0)
    u, i = at - low, low.to(torch.int64)
    (y0, d0), (y1, d1) = table[i].unbind(-1), table[i + 1].unbind(-1)
    value = (
        (2 * u**3 - 3 * u**2 + 1) * y0
        + (u**3 - 2 * u**2 + u) * step * d0
        + (3 * u**2 - 2 * u**3) * y1
        + (u**3 - u**2) * step * d1
    )
    slope = (
        (6 * u**2 - 6 * u) * (y0 - y1) / step
        + (3 * u**2 - 4 * u + 1) * d0
        + (3 * u**2 - 2 * u) * d1
    )
    bend = (12 * u - 6) * (y0 - y1) / step + (6 * u - 4) * d0 + (6 * u - 2) * d1
    out = [value, slope * torch.sign(b0), bend / step]
    return torch.stack(out).to(torch.float32)


def saturated(b0: torch.Tensor, bands, t2_ms: float, bound: int) -> torch.Tensor:
    """``(3, pulses, entries, voxels)``: what each pulse takes from the semisolid
    pool per unit that it deposits, and the first and second derivatives by B0.
    A pulse has its bands, ``(Hz, power)`` each.

    For Zeeman order alone there is one entry, the lineshape ``G`` at the bands.
    With dipolar order a band takes ``G`` times ``[[1, -a], [-a, a^2]]`` from the
    two (Provotorov's theory; Varma et al., J Magn Reson 260, 2015): ``a`` is how
    far it is from resonance over the local field, ``1 / (sqrt(15) T2)`` for a
    super-Lorentzian, in which the dipolar order is measured as well."""
    if b0.shape[0] > AT_ONCE:  # which takes twenty times its result on the way
        entries = 3 if bound > 1 else 1
        out = torch.empty(
            (3, len(bands), entries, b0.shape[0]), dtype=torch.float32, device=b0.device
        )
        for v in range(0, b0.shape[0], AT_ONCE):
            some = slice(v, v + AT_ONCE)
            out[..., some] = saturated(b0[some], bands, t2_ms, bound)
        return out
    read = {f: absorption(b0 - f, t2_ms) for f in {f for own in bands for f, _ in own}}
    if bound > 1:
        c = 2 * math.pi * math.sqrt(15.0) * 1e-3 * t2_ms
        for f, line in read.items():
            a = c * (b0 - f)
            g, d, e = line[0], line[1] / c, line[2] / c**2  # by a
            across = -a * g, -(g + a * d), -(2 * d + a * e)
            twice = a * a * g, 2 * a * g + a * a * d, 2 * g + 4 * a * d + a * a * e
            scale = line.new_tensor([1.0, c, c * c])[:, None, None]
            rows = [torch.stack(x, 1) for x in ((g, d, e), across, twice)]
            read[f] = torch.stack([r.mT for r in rows], 1) * scale
    else:
        read = {f: line[:, None] for f, line in read.items()}
    return torch.stack([sum(p * read[f] for f, p in own) for own in bands], 1)


def uniform_t2(t2) -> float:
    """The semisolid pool's T2 in ms: one value, which sizes its lineshape."""
    values = torch.as_tensor(BOUND_T2 if t2 is None else t2).reshape(-1)
    if values.numel() and bool((values != values[0]).any()):
        raise ValueError("bound_T2 takes one value for all voxels")
    if not values.numel() or not float(values[0]) > 0:
        raise ValueError("bound_T2 must be positive")
    return float(values[0])
