"""What the EPG kernels with a slice profile are given, for the generated and the
handwritten ones.  Shapes, types, places and devices are looked at on every device; the
numbers in an array on a processor only, as a card would have to be waited for.  Rows of
pulses and samples are in host memory too, and are read there for a card."""

from contextlib import contextmanager
from threading import Lock, get_ident

import torch

from ._autograd import plain_tensor

ARRAY = 64  # Pulse flag in LowerEPG.cpp and epg_adjoint.h.
CPU = torch.device("cpu")


def _elsewhere(t, device):
    """Whether ``t`` is not on ``device``: a card's number counts, a processor's not."""
    return t.device.type != device.type or (device.type != "cpu" and t.device != device)


def _profile_input(t, rank, dtype, name, *, strided=False, device=CPU):
    """Check the actual memref backing the profile calculation before reading it."""
    t = plain_tensor(t).detach()
    if (
        _elsewhere(t, device)
        or t.layout != torch.strided
        or t.ndim != rank
        or t.dtype != dtype
        or t.is_neg()
        or not t.numel()
        or not (strided or t.is_contiguous())
    ):
        raise ValueError(f"invalid EPG {name} descriptor")
    # The ABI passes data_ptr as the base, including any view offset. Maps
    # may be strided, including a broadcast with a single stored element.
    span = 1 + (t.numel() - 1) * t.stride(0) if strided else t.numel()
    if (
        4 * span > 2**63
        or 4 * (t.storage_offset() + span) > t.untyped_storage().nbytes()
        or t.data_ptr() % 4
    ):
        raise ValueError(f"invalid EPG {name} storage or alignment")
    return t


def _span(t):
    if t.is_contiguous():
        return t.numel()
    return 1 + sum((n - 1) * st for n, st in zip(t.shape, t.stride(), strict=True))


def _separate(outputs, inputs, device=CPU):
    """Check all caller-owned reads before any accumulation can zero them."""
    for tensor in inputs:
        if tensor is None or _elsewhere(tensor, device) or not tensor.numel():
            continue
        t = plain_tensor(tensor)
        width = t.element_size()
        size = _span(t) * width
        if (
            size > 2**63
            or t.storage_offset() * width + size > t.untyped_storage().nbytes()
        ):
            raise ValueError("invalid EPG input storage")
        lo = t.data_ptr()
        size = size if lo else 0  # on ``meta`` there is no memory to share
        if any(start < lo + size and lo < end for start, end, _ in outputs):
            raise ValueError("overlapping EPG output and input")


def _check_forward(tables, tissue, signal, basis, wrt, amplitude, chain, jacobian):
    """Shared EPG descriptors, before shortcuts or zeroing an average."""
    device = signal.device
    rows = tables.samples if basis is None else basis.shape[1] * tables.parts
    voxels, columns = signal.shape[-1], len(wrt)
    if not rows or not voxels:
        raise ValueError("invalid empty EPG profile launch")

    def descriptor(t, name, shape, dtype, *, output=False):
        if t is not None:
            t = plain_tensor(t).detach()
        if (
            t is None
            or _elsewhere(t, device)
            or t.layout != torch.strided
            or t.shape != shape
            or t.dtype != dtype
            or t.is_neg()
            or t.is_conj()
            or t.data_ptr() % 4
        ):
            raise ValueError(f"invalid EPG {name} descriptor")
        # Inputs can broadcast. Outputs use consecutive voxel pairs and
        # may be offset views of a common padded signal/Jacobian tensor.
        if output:
            span = voxels
            if voxels > 1 and t.stride(-1) != 1:
                raise ValueError(f"invalid EPG {name} voxel stride")
            for stride, size in sorted(zip(t.stride()[:-1], shape[:-1], strict=True)):
                if size > 1 and stride < span:
                    raise ValueError(f"overlapping EPG {name} rows")
                span += (size - 1) * stride
        else:
            span = _span(t)
        if (
            span * t.element_size() > 2**63
            or (t.storage_offset() + span) * t.element_size()
            > t.untyped_storage().nbytes()
        ):
            raise ValueError(f"invalid EPG {name} storage")

        # Absolute byte ranges include view offsets and also detect storage
        # shared through two different wrappers around the same allocation.
        start = t.data_ptr()
        width = t.element_size()
        end = start + span * width if start else 0  # nothing to share on ``meta``
        return start, end, t.stride(0) * width

    sig = descriptor(signal, "signal", (rows, voxels), torch.complex64, output=True)
    outputs = (sig,)
    if columns:
        jac = descriptor(
            jacobian, "Jacobian", (rows, columns, voxels), torch.complex64, output=True
        )
        inputs = [descriptor(chain, "chain", (columns, voxels), torch.float32)]
        if amplitude is not None:
            inputs.append(
                descriptor(amplitude, "amplitude", (voxels,), torch.complex64)
            )
        outputs = (sig, jac)
        for start, end, _ in outputs:
            for lo, hi, _ in inputs:
                if start < hi and lo < end:
                    raise ValueError("overlapping EPG output and derivative input")
        _check_columns(sig, jac, rows)

    # A caller may also hold the cached representation returned by Tables.on
    # or profile_on, including a separately allocated projection or profile.
    cached = ()
    if basis is None or not basis.is_inference():
        key = (
            str(device),
            None if basis is None else id(basis),
            0 if basis is None else basis._version,
        )
        fixed = tables._on.get(key)
        if fixed is not None:
            # Target copies may have different storage from the host
            # columns, including a separate compact sample projection.
            cached = fixed
            compact = fixed[4].__dict__.get("_mrlang_outputs")
            if compact is not None:
                cached = (*fixed, compact[0][2], compact[0][4])
    profiles = tables.__dict__.get("_profiles", {})
    _separate(
        outputs,
        (
            *cached,
            profiles.get((str(device), False)),
            profiles.get((str(device), True)),
            tables.pulse_ints,
            tables.pulse_values,
            tables.sample_ints,
            tables.sample_times,
            tables.factors,
            tables.profile,
            tables.lengths,
            basis,
            *tissue.values(),
        ),
        device,
    )
    return outputs


def _check_columns(sig, jac, rows):
    (a, end_a, pitch), (b, end_b, other) = sorted((sig, jac))
    if end_a <= b:
        return
    # J[:, :k] and J[:, -1] may share a padded allocation. Each row of
    # the earlier view must end before the later one starts and vice
    # versa across adjacent rows. See MriVerification.ProfileAlias.
    tail = (rows - 1) * pitch
    if pitch != other or end_a - tail > b or end_b - tail > a + pitch:
        raise ValueError("overlapping EPG signal and Jacobian")


def _check_maps(maps, voxels, device=CPU):
    """Each map has one real entry per voxel."""
    for t in maps:
        if t is not None:
            t = _profile_input(
                t, 1, torch.float32, "tissue", strided=True, device=device
            )
            if t.numel() != voxels:
                raise ValueError("EPG tissue size must match voxel count")


def _check_cotangent(t, samples, voxels, columns=None, device=CPU):
    """The native adjoint reads one complex pair per sample and voxel."""
    t = plain_tensor(t)
    shape = (samples, voxels) if columns is None else (samples, columns, voxels)
    if (
        _elsewhere(t, device)
        or t.dtype != torch.complex64
        or t.layout != torch.strided
        or not voxels
        or t.shape != shape
        or t.data_ptr() % 4
        or 8 * t.numel() > 2**63
        or 8 * (t.storage_offset() + _span(t)) > t.untyped_storage().nbytes()
    ):
        raise ValueError("invalid EPG cotangent descriptor")


def _check_rows(tables):
    """Validate the source table once per tracked revision, before projection."""
    pulses, _ = _profile_pulses((tables.pulse_ints, tables.pulse_values))
    ids = _profile_input(tables.sample_ints, 2, torch.int32, "sample indices")
    times = _profile_input(tables.sample_times, 2, torch.float32, "sample times")
    n = len(ids)
    if (
        ids.shape[1] != 3 + int(tables.lengths is not None)
        or not 2 <= times.shape[1] < 2**31
        or len(times) != n
        or tables.factors.shape != (n,)
        or not 0 < tables.states < 2**31
    ):
        raise ValueError("invalid EPG sample table dimensions")
    # The counts form a partition. Replay must never advance j beyond n.
    start, end = pulses[:, 4], pulses[:, 2]
    if (
        int(start[0]) != 0
        or int(end[-1]) != n
        or not torch.equal(start[1:], end[:-1])
        or bool((end < start).any())
    ):
        raise ValueError("invalid EPG sample partition")
    if (
        bool((ids[:, 1] < 0).any())
        or bool((pulses[:, 1] < 0).any())
        or bool((pulses[:, 3] < 1).any())
        or bool((pulses[:, 3] > tables.states).any())
    ):
        raise ValueError("invalid EPG state index")
    if not torch.equal(ids[:, 2], torch.arange(n, dtype=torch.int32, device="cpu")):
        raise ValueError("invalid EPG sample destination")


def _profile_pulses(fixed, device=CPU):
    ids = _profile_input(fixed[0], 2, torch.int32, "pulse indices", device=device)
    values = _profile_input(fixed[1], 2, torch.float32, "pulse values", device=device)
    if ids.shape[1] < 6 or values.shape[1] < 9 or ids.shape[0] != values.shape[0]:
        raise ValueError("invalid EPG profile pulse columns or rows")
    return ids, values


def _check_profile(
    fixed,
    profile,
    b1,
    voxels,
    driven,
    pools,
    *,
    whole=False,
    native=False,
    repeat_check=None,
    device=CPU,
    rows=None,
):
    """Runtime premises of IndirectAccess.profileByte in the launch paths.  ``rows``:
    the pulses' indices in host memory, for a card, whose own are not read back."""
    profile = _profile_input(
        profile, 4 if whole else 3, torch.float32, "profile", device=device
    )
    shapes, bins, width = profile.shape[-3:]
    if whole and (profile.shape[0] >= 2**31 or profile.shape[0] * voxels >= 2**63):
        raise ValueError("invalid EPG profile position count")
    if width != 8 or not 2 <= bins <= 2**28:
        raise ValueError("EPG profiles need 2 to 2**28 knots with eight fields")
    ids, values = _profile_pulses(fixed, device)
    if native:
        # Row widths are signed 32-bit counts at the C++ boundary.
        if max(ids.shape[1], values.shape[1]) >= 2**31:
            raise ValueError("EPG pulse row too wide")
    if not native or b1 is not None:  # C++ takes a null B1 as one.
        b1 = _profile_input(
            b1, 1, torch.float32, "B1", strided=not native, device=device
        )
        if b1.numel() != voxels:
            raise ValueError("EPG B1 size must match voxel count")

    if repeat_check is not None:
        # New CPU repeat modules fuse the column checks. Previously installed
        # modules use the tensor reductions below.
        error = repeat_check(
            ids.data_ptr(),
            values.data_ptr(),
            None if b1 is None else b1.data_ptr(),
            ids.shape[0],
            ids.shape[1],
            values.shape[1],
            shapes,
            voxels,
        )
        if error == 1:
            raise ValueError("EPG array pulse requires a transmit table")
        if error == 2:
            raise ValueError("EPG pulse shape index outside profile")
        if error:
            raise ValueError("invalid EPG profile knot input")
        return
    if driven is not None:
        driven = _profile_input(driven, 2, torch.float32, "transmit", device=device)
        column = 7 if pools else 6
        if ids.shape[1] <= column or driven.shape[1] != voxels or driven.shape[0] % 3:
            raise ValueError("invalid EPG transmit dimensions")
        if native and driven.shape[0] >= 2**31:
            raise ValueError("EPG transmit offsets exceed signed i32")
    if device.type != "cpu":
        rows = _profile_input(rows, 2, torch.int32, "pulse indices")
        if rows.shape != ids.shape:
            raise ValueError("EPG pulse rows do not match those on the device")
        ids = rows
    if native and driven is None and bool((ids[:, 0] & ARRAY).any()):
        raise ValueError("EPG array pulse requires a transmit table")
    first, last = torch.aminmax(ids[:, 5])
    if int(first) < 0 or int(last) >= shapes:
        raise ValueError("EPG pulse shape index outside profile")
    if driven is not None:
        shim = ids[:, column].long()
        # Each shim occupies three rows, each array two triples (a pair
        # of complex rotations and the power used for semisolid pools).
        end = shim + 1 + ((ids[:, 0] & ARRAY) != 0)
        if int(shim.min()) < 0 or int(end.max()) > driven.shape[0] // 3:
            raise ValueError("EPG transmit index outside drive table")
    if device.type != "cpu":  # its kernels clamp a knot, and nan to the first
        return

    # Reject invalid products even when the kernel clamps NaN to knot zero.
    # Bound every partial product, leaving room for f32 rounding. Reduce
    # each input once, never a voxel-by-pulse array or a cached verdict.
    def magnitude(x):
        low, high = torch.aminmax(x)
        return max(abs(float(low)), abs(float(high)), 1.0)

    low, high = torch.aminmax(values[:, 8])
    if not float(low) > 0:
        raise ValueError("EPG profile knots per radian must be positive")
    bound = max(float(high), 1.0) * magnitude(values[:, 1])
    if b1 is not None:
        bound *= magnitude(b1 if b1.stride(0) else b1[:1])
    if driven is not None:
        bound *= magnitude(driven[::3])
    if not bound <= 2**127:
        raise ValueError("nonfinite or excessive EPG profile knot input")


_active = {}
_lock = Lock()


def _ranges(tensors):
    for t in tensors:
        if (
            isinstance(t, torch.Tensor)
            and t.device.type == "cpu"
            and t.numel()
            and t.layout == torch.strided
        ):
            t = plain_tensor(t)
            lo = t.data_ptr()
            yield lo, lo + t.element_size() * _span(t)


@contextmanager
def _borrow(tables, tissue, reads, writes=()):
    """Reserve public CPU profile operands for a synchronous call.

    Recursion through partitions and derivative batches is synchronous.
    Tables have mutable lazily populated caches, even on a read-only call.
    """
    sources = (
        tables.pulse_ints,
        tables.pulse_values,
        tables.sample_ints,
        tables.sample_times,
        tables.factors,
        tables.profile,
        tables.lengths,
        *tissue.values(),
        *reads,
    )
    inputs = tuple(_ranges(sources))
    outputs = tuple(_ranges(writes))

    def conflict(left, right):
        return any(a < d and c < b for a, b in left for c, d in right)

    key = object()
    owner = get_ident()
    with _lock:
        for thread, table, old, new in _active.values():
            if thread != owner and (
                table is tables
                or conflict(new, inputs)
                or conflict(outputs, old)
                or conflict(outputs, new)
            ):
                raise RuntimeError("concurrent CPU EPG profile buffer or table use")
        _active[key] = (owner, tables, inputs, outputs)
    try:
        yield
    finally:
        with _lock:
            del _active[key]
