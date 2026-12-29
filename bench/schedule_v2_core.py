"""The 56 directions of #412, in the order fixed by issue comment 8189082809.

Construct just the requested operator. Iterating through the earlier groups would
allocate unrelated maps and could prime dispatch caches before the ordinary call.
Only make() needs torch and the runtime.
"""

_NORMAL = ("N",)
_ALL = ("N", "A", "AH")
_LINES = ("A", "AH")
_SHOT = ("A", "AH", "N")
_GROUPS = {
    "fourier": (
        ("a plane", _ALL),
        ("a volume", _ALL),
        ("a volume, field map", _NORMAL),
        ("slices, basis of 4", _NORMAL),
    ),
    "folds": (
        ("regular 2 x 2", _ALL),
        ("regular 2 x 2 shifted", _ALL),
        ("regular 3 x 2", _ALL),
        ("regular 2 x 2, partial Fourier", _ALL),
    ),
    "alike": (
        ("alike, readout first", _NORMAL),
        ("alike, readout middle", _NORMAL),
        ("alike, readout last", _NORMAL),
        ("alike, last, basis of 4", _NORMAL),
    ),
    "lines": (
        ("acquired lines, a volume, dense", _LINES),
        ("acquired lines, a volume, sparse", _LINES),
        ("acquired lines, a slab of 32, dense", _LINES),
        ("acquired lines, a slab of 32, sparse", _LINES),
        ("a shot, a volume, dense", _SHOT),
        ("a shot, a volume, sparse", _SHOT),
        ("a shot, a slab of 32, dense, matrix", _SHOT),
        ("a shot, a slab of 32, sparse, matrix", _SHOT),
    ),
    "made": (
        ("maps from kernels", _ALL),
        ("maps from kernels, alike, last", _NORMAL),
        ("maps from kernels, basis of 4", _NORMAL),
    ),
    "grid": (
        ("off the grid, a plane", _SHOT),
        ("off the grid, a volume", _SHOT),
    ),
    "real": (("a filter of a real volume", ("A",)),),
}


def descriptions() -> list[dict]:
    return [
        dict(group=group, ordinal=i, way=way, name=name)
        for group, recipes in _GROUPS.items()
        for i, (name, ways) in enumerate(recipes)
        for way in ways
    ]


def streams(row) -> list[str]:
    """Names of the independent draws, shared between directions by the caller."""
    group, i = row["group"], row["ordinal"]
    keys = [] if group == "real" else ["maps"]
    if group in ("fourier", "alike", "made"):
        keys.append("mask")
        if group == "fourier" and i == 2:
            keys.extend(("temporal", "spatial"))
        if i == 3 or (group == "made" and i == 2):
            keys.append("basis")
    elif group == "lines":
        keys.append("positions")
        if i >= 6:
            keys.append("matrix")
        if i >= 4:
            keys.append("weights")
    elif group == "grid" and i == 1:
        keys.append("trajectory")
    return [*keys, "x"]


def _direction(a, way, *, shot=False):
    if way == "A":
        return a
    if way == "AH":
        return a.H
    if way == "N":
        return a.H @ a if shot else a.N
    raise ValueError(way)


def make(row, on, data) -> dict:
    import mrlang as mr
    import torch

    if __package__:
        from . import groups
    else:
        import groups

    group, i, way = row["group"], row["ordinal"], row["way"]
    n, coils = row["size"], row["coils"]
    vol = (n, n, n)
    if way not in _GROUPS[group][i][1]:
        raise ValueError((group, i, way))
    realized = {}

    def move(t):
        return on(t) if callable(on) else t.to(on)

    def derived(name, t):
        return move(data.record("derived/" + name, t.contiguous()))

    def maps(*shape):
        return move(data.randn("maps", (coils, *shape)))

    def mask(*shape):
        values = data.rand("mask", shape) < data.recipe["fraction"]
        realized.update(selected=int(values.sum()), available=values.numel())
        return derived("mask", values.float())

    def basis():
        draws = data.randn("basis", (16, 4), dtype=torch.float32)
        return derived("basis", torch.linalg.qr(draws)[0].T)

    product = hand = None
    if group == "fourier":
        if i == 0:
            plane = (2 * n, 2 * n)
            a = mr.Sense(maps(*plane), mask=mask(*plane))
        elif i == 1:
            a = mr.Sense(maps(*vol), mask=mask(*vol))
        elif i == 2:
            base = mr.Sense(maps(*vol), mask=mask(1, n, n))
            b = move(data.randn("temporal", (4, 1, 1, n)))
            c = move(data.randn("spatial", (4, *vol)))
            a = mr.Segmented(base, b, c, form="basis")
        else:
            a = mr.Sense(maps(n // 8, n, n), mask=mask(16, 1, n, n), basis=basis())
    elif group == "folds":
        y = n - n % 12 if i == 2 else n
        pattern = groups._lattice_of(
            y, n, 3 if i == 2 else 2, 2, int(i == 1), n * 3 // 8 if i == 3 else 0
        )
        realized.update(selected=int(pattern.sum()), available=pattern.numel())
        a = mr.Sense(maps(n, y, n), mask=derived("lattice", pattern[None]))
    elif group == "alike":
        if i < 3:
            shape = list(vol)
            shape[i] = 1
            a = mr.Sense(maps(*vol), mask=mask(*shape))
        else:
            a = mr.Sense(maps(*vol), mask=mask(16, n, n, 1), basis=basis())
    elif group == "lines":
        z = 32 if i % 4 >= 2 else n
        rows = 30 if i >= 6 else z
        fraction = data.recipe["sparse" if i % 2 else "dense"]
        selected = data.rand("positions", (rows, n)) < fraction
        realized.update(selected=int(selected.sum()), available=selected.numel())
        if i < 4:
            at = derived("positions", selected.nonzero())
            a = mr.Sense(maps(z, n, n), positions=at)
        else:
            from mrlang import _rigid

            c = mr.Coils(maps(z, n, n), (z, n, n))
            at = derived("positions", selected.flatten().nonzero()[:, 0].int())
            matrix = move(data.randn("matrix", (rows, z))) if i >= 6 else None
            weights = move(data.randn("weights", (len(at),)))
            args = c, None, at, weights, matrix
            a = _rigid._line_product(*args)
            product = _direction(_rigid._line_passes(*args), way, shot=True)
    elif group == "made":
        kernels = maps(24, 24, 24)
        if i == 2:
            a = mr.Sense(
                kernels, (4, *vol), mask=mask(16, 1, n, n), basis=basis(), kernels=True
            )
        else:
            pattern = mask(*vol) if i == 0 else mask(n, n, 1)
            a = mr.Sense(kernels, vol, mask=pattern, kernels=True)
    elif group == "grid":
        along = torch.linspace(-0.5, 0.5, 2 * n)[None, :, None]
        if i == 0:
            turns = torch.arange(n) * 2.39996
            ends = torch.stack([turns.cos(), turns.sin()], -1)
        else:
            vec = data.randn("trajectory", (16 * n, 3), dtype=torch.float32)
            ends = torch.nn.functional.normalize(vec, dim=-1)
        traj = derived("trajectory", along * ends[:, None] * n)
        a = mr.Sense(maps(*vol) if i else maps(n, n), traj=traj)
    elif group == "real":
        from mrlang import _real_filter
        from mrlang._linop import RealPairs

        axes = torch.meshgrid(*[torch.fft.fftfreq(n)] * 3, indexing="ij")
        h = derived("filter", sum(v**2 for v in axes).float())
        f = mr.FFT(vol, (0, 1, 2), centred=False)
        r = RealPairs(vol)
        normal = f.H @ mr.Diagonal(h, f.oshape) @ f
        a = r.H @ normal @ r
        hand = _real_filter.of(normal, r, h.device)
    else:
        raise ValueError(group)

    op = _direction(a, way, shot=product is not None)
    if product is not None:
        # Match _ShotLines._taken. A forced Sampled product cannot stand in for
        # the ordinary Lines call. This still measures only one shot's lines.
        op._given, op._in_lines, op._whole = product, True, True
        op._spends = way == "N"
        hand = groups._shot_by_hand(op)
    else:
        product = op
    return dict(
        op=op,
        product=product,
        by_hand=op if hand is None else hand,
        by_hand_is="monolithic" if hand is not None else "unfused reference",
        reference=None,
        x=move(data.randn("x", op.ishape)),
        hashes=data.hashes,
        realized=realized,
    )
