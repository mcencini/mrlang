"""The eight composition operators of #412 v2, with factorwise references.

The manifest can be built without torch or a native library. Each reference
works one coil at a time in complex128 and converts the final answer to the
input dtype. It is for correctness, outside both timing and memory readings.
"""

import math


def streams(row):
    family, second = row["family"], row["variant"]
    if family == "motion":
        keys = ["maps", "angles", "shifts"]
        keys.extend(f"lines-{i}" for i in range(row["shots"]))
        keys.append("phase")
        if second:
            keys.append("slice_phase")
    elif family == "basis":
        keys = ["kernels" if second else "maps", "basis", "mask"]
    elif family == "field":
        keys = ["maps", "field", "mask"]
    elif family == "slab":
        keys = ["maps", "lines"]
    else:
        raise ValueError(f"unknown composition family {family}")
    return keys + ["x"]


def _fft(x, back, dims=(-3, -2, -1)):
    import torch.fft as fft

    transform = fft.ifftn if back else fft.fftn
    y = transform(fft.ifftshift(x, dim=dims), dim=dims, norm="ortho")
    return fft.fftshift(y, dim=dims)


def _coordinates(at, n):
    import torch

    return torch.stack((at // n, at % n), dim=-1)


def _scatter(y, at, shape):
    """Accumulate every visit, including the second read of a repeated line."""
    out = y.new_zeros(shape)
    out.flatten(0, 1).index_add_(0, at, y)
    return out


def _per_coil(op, way, pair):
    def reference(x):
        import torch

        if way == "A":
            y = x.new_empty(op.oshape)
            for coil in range(len(y)):
                y[coil] = pair(coil, x.cdouble(), False)
            return y
        out = x.new_zeros(op.ishape, dtype=torch.complex128)
        for coil in range(op.oshape[0]):
            y = x[coil].cdouble() if way == "AH" else pair(coil, x.cdouble(), False)
            out.add_(pair(coil, y, True))
        return out.to(x)

    return reference


def _basis(row, on, data, grid):
    import mrlang as mr
    import torch

    n, rank, frames = row["size"], row["rank"], row["frames"]
    kernels = bool(row["variant"])
    size = (row["support"],) * 3 if kernels else grid
    maps = on(data.randn("kernels" if kernels else "maps", (row["coils"], *size)))
    raw = data.randn("basis", (frames, rank))
    q, _ = torch.linalg.qr(raw.cdouble(), mode="reduced")
    basis = on(data.record("temporal", q.T.cfloat().contiguous()))
    shape = (frames, grid[0], n, 1) if kernels else (frames, 1, n, n)
    mask = (data.rand("mask", shape) < data.recipe["fraction"]).float()
    count = int(mask.expand(frames, *grid).sum(dtype=torch.int64))
    mask = on(data.record("frame_mask", mask))
    op = mr.Sense(maps, (rank, *grid), mask=mask, basis=basis, kernels=kernels)

    def pair(coil, x, back):
        values = maps[coil].cdouble()
        if kernels:
            # Independent of the library's per-axis synthesis matrices.
            padded = values.new_zeros(grid)
            into = tuple(
                slice(m // 2 - k // 2, m // 2 - k // 2 + k)
                for m, k in zip(grid, size, strict=True)
            )
            padded[into] = values
            values = _fft(padded, True)
        b = basis.cdouble()
        if back:
            freq = torch.einsum("rf,fzyx->rzyx", b.conj(), mask * x)
            return values.conj() * _fft(freq, True)
        freq = _fft(values * x, False)
        return mask * torch.einsum("rf,rzyx->fzyx", b, freq)

    return op, _per_coil(op, row["way"], pair), {"mask_count": count}, None


def _field(row, on, data, grid):
    import mrlang as mr
    import torch

    n, count, last = row["size"], row["segments"], row["variant"]
    maps = on(data.randn("maps", (row["coils"], *grid)))
    field = data.rand("field", grid).double() * 200 - 100
    times = torch.linspace(0, 0.004, count, dtype=torch.float64)
    phase = (2j * math.pi * times[:, None, None, None] * field).exp()
    phase = on(data.record("spatial", phase.cfloat()))
    centers = torch.arange(count, dtype=torch.float64)
    read = torch.linspace(0, count - 1, n, dtype=torch.float64)
    coeff = (1 - (centers[:, None] - read).abs()).clamp_min(0)
    width = (count, 1, 1, n) if last else (count, 1, n, 1)
    coeff = on(data.record("interpolation", coeff.float().reshape(width)))
    shape = (grid[0], n, 1) if last else (grid[0], 1, n)
    share = data.recipe["sparse" if last else "dense"]
    mask = (data.rand("mask", shape) < share).float()
    acquired = int(mask.sum())
    mask = on(data.record("line_mask", mask))
    op = mr.Segmented(mr.Sense(maps, mask=mask), coeff, phase, form="basis")

    def pair(coil, x, back):
        out = x.new_zeros(grid)
        for j in range(count):
            image = maps[coil].cdouble() * phase[j]
            weight = coeff[j] * mask
            if back:
                out.add_(image.conj() * _fft(weight * x, True))
            else:
                out.add_(weight * _fft(image * x, False))
        return out

    return op, _per_coil(op, row["way"], pair), {"line_count": acquired}, None


def _slab(row, on, data, grid):
    import mrlang as mr
    import torch

    n, coils, second = row["size"], row["coils"], row["variant"]
    step = 3 if second else 2
    maps = data.randn("maps", (coils, *grid))
    bank = maps.new_zeros((step * coils, *grid))
    bank[::step].copy_(maps)
    view = on(bank)[::step]
    available = grid[0] * n
    share = data.recipe["sparse" if second else "dense"]
    count = math.floor(share * available)
    drawn = data.sample("lines", available, count)
    if second:
        drawn = sorted(drawn, key=lambda a: a % n)
        for j in range(4, count, 5):
            drawn[j] = drawn[j - 1]
    at = torch.tensor(drawn, dtype=torch.int64)
    positions = on(data.record("positions", _coordinates(at, n)))
    at = on(at)
    op = mr.Sense(view, positions=positions)
    stored = op._factors()[-1].weights
    info = {
        "line_count": count,
        "duplicates": count - len(set(drawn)),
        "map_stride": list(view.stride()),
        "backing_bytes": bank.numel() * bank.element_size(),
        "stored_stride": list(stored.stride()),
        "map_copied": stored.data_ptr() != view.data_ptr(),
    }

    def pair(coil, x, back):
        values = view[coil].cdouble()
        if back:
            return values.conj() * _fft(_scatter(x, at, grid), True)
        return _fft(values * x, False).flatten(0, 1)[at]

    return op, _per_coil(op, row["way"], pair), info, None


def _rotations(angles):
    """Euler rotations about z alone or about x, y and z in that order."""
    import torch

    eye = torch.eye(3, dtype=torch.float64).repeat(len(angles), 1, 1)
    rotation = eye
    for axis, theta in zip(range(3 - angles.shape[1], 3), angles.T, strict=True):
        i, j = (axis + 1) % 3, (axis + 2) % 3
        step = eye.clone()
        step[:, i, i] = step[:, j, j] = theta.cos()
        step[:, i, j], step[:, j, i] = -theta.sin(), theta.sin()
        rotation = step @ rotation
    return rotation


def _checked_shears(turns, shifts, grid):
    """Share the discrete shear decomposition only, verifying the affine map."""
    import torch
    from mrlang._rigid import shear_passes

    passes = shear_passes(turns, shifts, grid, (1, 1, 1))
    eye = torch.eye(4, dtype=torch.float64).repeat(len(turns), 1, 1)
    affine = eye
    for j, axis in enumerate((0, 1, 2, 1, 0)):
        step = eye.clone()
        step[:, axis, [k for k in range(4) if k != axis]] = passes[:, j]
        affine = step @ affine
    torch.testing.assert_close(affine[:, :3, :3], turns, rtol=0, atol=1e-10)
    torch.testing.assert_close(affine[:, :3, 3], shifts, rtol=0, atol=1e-10)
    return passes


def _pose(x, shears, back):
    """Apply the line shifts by diagonal Fourier multiplication."""
    import torch

    grid = x.shape
    coord = {"dtype": torch.float64, "device": x.device}
    for j in reversed(range(5)) if back else range(5):
        axis = (2, 1, 0, 1, 2)[j]
        apart = [k for k in (2, 1, 0) if k != axis]
        move = shears[j, 2]
        for k, slope in zip(apart, shears[j, :2], strict=True):
            places = torch.arange(grid[k], **coord) - grid[k] // 2
            move = move + slope * places.view(-1, *([1] * (2 - k)))
        freq = torch.fft.fftfreq(grid[axis], **coord).view(-1, *([1] * (2 - axis)))
        phase = ((2j if back else -2j) * math.pi * freq * move).exp()
        x = torch.fft.ifft(torch.fft.fft(x, dim=axis) * phase, dim=axis)
    return x


def _motion(row, on, data, grid):
    import mrlang as mr
    import torch

    n, shots, slab = row["size"], row["shots"], row["variant"]
    maps = on(data.randn("maps", (row["coils"], *grid)))
    angles = (data.rand("angles", (shots, 3 if slab else 1)).double() - 0.5) * 0.06
    turns = data.record("rotations", _rotations(angles))
    shifts = data.record("moves", data.rand("shifts", (shots, 3)).double() - 0.5)
    rows = grid[0] - 2 if slab else grid[0]
    fraction = data.recipe["sparse" if slab else "dense"]
    count = max(2, math.floor(fraction * (rows * n) / shots))
    at = torch.tensor(
        [data.sample(f"lines-{j}", rows * n, count) for j in range(shots)],
        dtype=torch.int64,
    )
    at[::2, -1] = at[::2, 0].clone()
    positions = data.record("positions", _coordinates(at, n))
    phase = data.rand("phase", (shots, count))
    weight = data.record("weights", (2j * math.pi * phase.double()).exp().cfloat())
    across = None
    if slab:
        angle = data.rand("slice_phase", (grid[0], rows)).double()
        across = data.record("across", (2j * math.pi * angle).exp().cfloat())
    scan = mr.ShotSense(maps, positions=positions, weights=weight, slice_phase=across)
    op = scan.posed(turns, shifts)
    passes = data.record("shears", _checked_shears(turns, shifts, grid))
    at, weight = on(at), on(weight)
    if slab:
        across = on(across)

    def reference(x):
        way = row["way"]
        if way == "A":
            out = x.new_empty(op.oshape)
        else:
            out = x.new_zeros(grid, dtype=torch.complex128)
        for j in range(shots):
            numbers = passes[j].to(x.device)
            if way != "AH":
                moved = _pose(x.cdouble(), numbers, False)
            if way != "A":
                back = torch.zeros_like(out)
            for coil in range(len(maps)):
                values = maps[coil].cdouble()
                w = weight[j, :, None].cdouble()
                if way == "AH":
                    y = x[coil, j].cdouble()
                else:
                    image = moved * values
                    if slab:
                        planes = _fft(image, False, (-2, -1))
                        freq = torch.einsum("zp,zyx->pyx", across.cdouble(), planes)
                    else:
                        freq = _fft(image, False)
                    y = w * freq.flatten(0, 1)[at[j]]
                if way == "A":
                    out[coil, j] = y
                else:
                    freq = _scatter(y * w.conj(), at[j], (rows, n, n))
                    if slab:
                        matrix = across.cdouble().conj()
                        planes = torch.einsum("zp,pyx->zyx", matrix, freq)
                        image = _fft(planes, True, (-2, -1))
                    else:
                        image = _fft(freq, True)
                    back.add_(image * values.conj())
            if way != "A":
                out.add_(_pose(back, numbers, True))
        return out.to(x)

    info = {"lines_per_shot": count, "duplicates": (shots + 1) // 2}
    return op, reference, info, scan


def make(row, on, data):
    """Build fresh tensors and operators. The runner disables passes for H."""
    family, n, way = row["family"], row["size"], row["way"]
    move = on if callable(on) else lambda t: t.to(on)
    depth = n if family == "motion" and not row["variant"] else row["depth"]
    builders = {"basis": _basis, "field": _field, "slab": _slab, "motion": _motion}
    op, reference, info, scan = builders[family](row, move, data, (depth, n, n))
    if way == "AH":
        op = op.H
    elif way == "N":
        op = op.N
    elif way != "A":
        raise ValueError(f"unknown direction {way}")
    result = {
        "op": op,
        "product": op,
        "by_hand": op,
        "by_hand_is": "unfused reference",
        "reference": reference,
        "x": move(data.randn("x", op.ishape)),
        "hashes": data.hashes,
        "realized": info,
    }
    if scan is not None:
        result["shot_sense"] = scan
    return result
