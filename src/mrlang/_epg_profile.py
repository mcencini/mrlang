"""Profile gather inputs shared by generated and handwritten CPU EPG paths."""

import torch

from ._autograd import plain_tensor

ARRAY = 64  # Pulse flag in LowerEPG.cpp and epg_adjoint.h.


def _profile_input(t, rank, dtype, name, *, strided=False):
    """Check the actual memref backing the profile calculation before reading it."""
    t = plain_tensor(t).detach()
    if (
        t.device.type != "cpu"
        or t.layout != torch.strided
        or t.ndim != rank
        or t.dtype != dtype
        or t.is_neg()
        or not t.numel()
        or not (strided or t.is_contiguous())
    ):
        raise ValueError(f"invalid EPG {name} descriptor")
    # The ABI passes data_ptr as the base, including any view offset. Only
    # B1 may be strided, including a broadcast with a single stored element.
    span = 1 + (t.numel() - 1) * t.stride(0) if strided else t.numel()
    if (
        4 * span > 2**63
        or 4 * (t.storage_offset() + span) > t.untyped_storage().nbytes()
        or t.data_ptr() % 4
    ):
        raise ValueError(f"invalid EPG {name} storage or alignment")
    return t


def _check_derivatives(signal, jacobian, chain, amplitude, rows, columns, voxels):
    """CPU profile derivative descriptors, before either dispatch path."""

    def descriptor(t, name, shape, dtype, *, output=False):
        if t is not None:
            t = plain_tensor(t).detach()
        if (
            t is None
            or t.device.type != "cpu"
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
            span = 1 + sum(
                (n - 1) * st for n, st in zip(shape, t.stride(), strict=True)
            )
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
        return start, start + span * width, t.stride(0) * width

    sig = descriptor(signal, "signal", (rows, voxels), torch.complex64, output=True)
    jac = descriptor(
        jacobian, "Jacobian", (rows, columns, voxels), torch.complex64, output=True
    )
    inputs = [descriptor(chain, "chain", (columns, voxels), torch.float32)]
    if amplitude is not None:
        inputs.append(descriptor(amplitude, "amplitude", (voxels,), torch.complex64))
    if not rows:
        return

    for start, end, _ in (sig, jac):
        for lo, hi, _ in inputs:
            if start < hi and lo < end:
                raise ValueError("overlapping EPG output and derivative input")

    (a, end_a, pitch), (b, end_b, other) = sorted((sig, jac))
    if end_a <= b:
        return
    # J[:, :k] and J[:, -1] may share a padded allocation. Each row of
    # the earlier view must end before the later one starts and vice
    # versa across adjacent rows. See MriVerification.ProfileAlias.
    tail = (rows - 1) * pitch
    if pitch != other or end_a - tail > b or end_b - tail > a + pitch:
        raise ValueError("overlapping EPG signal and Jacobian")


def _profile_pulses(fixed):
    ids = _profile_input(fixed[0], 2, torch.int32, "pulse indices")
    values = _profile_input(fixed[1], 2, torch.float32, "pulse values")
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
):
    """Runtime premises of IndirectAccess.profileByte in the CPU launch paths."""
    profile = _profile_input(profile, 4 if whole else 3, torch.float32, "profile")
    shapes, bins, width = profile.shape[-3:]
    if whole and (profile.shape[0] >= 2**31 or profile.shape[0] * voxels >= 2**63):
        raise ValueError("invalid EPG profile position count")
    if width != 8 or not 2 <= bins <= 2**28:
        raise ValueError("EPG profiles need 2 to 2**28 knots with eight fields")
    ids, values = _profile_pulses(fixed)
    if native:
        # Row widths are signed 32-bit counts at the C++ boundary.
        if max(ids.shape[1], values.shape[1]) >= 2**31:
            raise ValueError("EPG pulse row too wide")
    if not native or b1 is not None:  # C++ takes a null B1 as one.
        b1 = _profile_input(b1, 1, torch.float32, "B1", strided=not native)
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
    if native and driven is None and bool((ids[:, 0] & ARRAY).any()):
        raise ValueError("EPG array pulse requires a transmit table")
    first, last = torch.aminmax(ids[:, 5])
    if int(first) < 0 or int(last) >= shapes:
        raise ValueError("EPG pulse shape index outside profile")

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
        driven = _profile_input(driven, 2, torch.float32, "transmit")
        column = 7 if pools else 6
        if ids.shape[1] <= column or driven.shape[1] != voxels or driven.shape[0] % 3:
            raise ValueError("invalid EPG transmit dimensions")
        shim = ids[:, column].long()
        # Each shim occupies three rows, each array two triples (a pair
        # of complex rotations and the power used for semisolid pools).
        end = shim + 1 + ((ids[:, 0] & ARRAY) != 0)
        if int(shim.min()) < 0 or int(end.max()) > driven.shape[0] // 3:
            raise ValueError("EPG transmit index outside drive table")
        if native and driven.shape[0] >= 2**31:
            raise ValueError("EPG transmit offsets exceed signed i32")
        bound *= magnitude(driven[::3])
    if not bound <= 2**127:
        raise ValueError("nonfinite or excessive EPG profile knot input")
