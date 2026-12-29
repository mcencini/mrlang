"""Schedule v2, issue 412. Generate manifests with CPython 3.12.

python bench/schedule_v2.py development > dev.json
python bench/schedule_v2.py hashes dev.json --id c00-01
Only after explicit freeze and seed publication:
python bench/schedule_v2.py final freeze.json PUBLISHED_SEED_HEX > final.json
"""

import argparse
import hashlib
import itertools
import json
import os
import random
import sys
from pathlib import Path

if __package__:
    from . import schedule_v2_composition as composition
    from . import schedule_v2_core as core
else:
    import schedule_v2_composition as composition
    import schedule_v2_core as core

USED = {120, 168, 192, 216, 240, 256}
LAPTOP = set(
    (1, 2, 3, 4, 7, 8, 9, 12, 15, 18, 21, 22, 23, 24)
    + (29, 30, 31, 32, 39, 40, 41, 43, 45, 46, 47, 49, 50, 52)
)
DEPTHS = (16, 24, 40)
FAMILIES = ("motion", "basis", "field", "slab")


def graph_options(family, v, n, coils):
    axes = {"depth": DEPTHS}
    if family == "motion":
        axes = {"shots": (3, 5, 7), "depth": DEPTHS if v else (n,)}
    if family == "basis":
        axes.update(rank=(2, 3, 5), frames=(7, 9, 12))
        if v:
            axes["support"] = (8, 12, 16)
    if family == "field":
        axes["segments"] = (3, 5, 6)
    for values in itertools.product(*axes.values()):
        params = dict(zip(axes, values, strict=True))
        key = [family, v, n, coils, *values]
        yield dict(family=family, variant=v, graph=key, **params)


def _design(rng, frozen):
    if frozen is None:
        return [192, 256], [4, 8]
    if frozen.get("acknowledged") is not True:
        raise ValueError("the freeze has not been acknowledged")
    allowed = set(frozen["supported_sizes"]) - set(frozen["used_sizes"]) - USED
    sizes = []
    for lo, hi in ((96, 160), (176, 232)):
        domain = sorted(n for n in allowed if lo <= n <= hi and n % 8 == 0)
        if not domain:
            raise ValueError("empty size stratum")
        sizes.append(rng.choice(domain))
    return sizes, [rng.choice([3, 4, 5]), rng.choice([7, 9, 10])]


def _rows(rng, sizes, coils, excluded):
    templates = core.descriptions()
    if len(templates) != 56:
        raise ValueError("wrong v1 catalogue")
    for i, n in enumerate(sizes):
        for j, c in enumerate(coils):
            cell = f"c{i}{j}"
            for idx, info in enumerate(templates, 1):
                yield dict(
                    **info,
                    id=f"{cell}-{idx:02}",
                    index=idx,
                    suite="core",
                    cell=cell,
                    size=n,
                    coils=c,
                    legacy=idx <= 44 or idx == 52,
                )
    index = 0
    for family in FAMILIES:
        for v in range(2):
            n, c = sizes[v], coils[v]
            choices = [
                p
                for p in graph_options(family, v, n, c)
                if p["graph"] not in excluded
            ]
            if not choices:
                raise ValueError(f"empty graph stratum {family} {v}")
            info = rng.choice(choices)
            for way in ("A", "AH", "N"):
                index += 1
                yield dict(
                    **info,
                    id=f"x-{index:02}",
                    index=index,
                    suite="composition",
                    cell=f"c{v}{v}",
                    size=n,
                    coils=c,
                    legacy=False,
                    group=family,
                    ordinal=v,
                    name=f"{family} {v}",
                    way=way,
                )


def _stream(row, key):
    suffix = "x-adjoint" if key == "x" and row["way"] == "AH" else key
    return f"{row['size']}/{row['group']}/{row['ordinal']}/{suffix}"


def manifest(freeze=None, seed=None):
    """freeze is the exact file bytes. Never generate a secret seed here."""
    if (freeze is None) != (seed is None):
        raise ValueError("provide both freeze and seed, or neither for development")
    if freeze is not None:
        if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
            raise ValueError("v2 specifies CPython 3.12")
        if len(seed) != 64 or len(bytes.fromhex(seed)) != 32:
            raise ValueError("expected 256 bits")
    frozen = None if freeze is None else json.loads(freeze)
    rng = random.Random(412 if frozen is None else int(seed, 16))
    sizes, coils = _design(rng, frozen)
    recipe = dict(
        fraction=rng.choice([0.30, 0.35, 0.45, 0.50]),
        dense=rng.choice([0.20, 0.25, 0.30]),
        sparse=rng.choice([0.03, 0.05, 0.08]),
    )
    used = [] if frozen is None else frozen["used_graphs"]
    rows = list(_rows(rng, sizes, coils, used))
    streams = {}
    for row in rows:
        impl = core if row["suite"] == "core" else composition
        for key in impl.streams(row):
            label = _stream(row, key)
            if label not in streams:
                streams[label] = rng.getrandbits(63)
    paired = [
        r
        for r in rows
        if r["cell"] == "c00"
        and (r["suite"] == "composition" or r["index"] in LAPTOP)
    ]
    devices, orders = {}, {}
    for device, subset in (("A40", rows), ("RTX4060", paired)):
        ids = [r["id"] for r in subset]
        devices[device] = [rng.sample(ids, len(ids)) for _ in range(3)]
        orders[device] = [
            {key: rng.getrandbits(63) for key in block} for block in devices[device]
        ]
    return dict(
        version=2,
        mode="development" if frozen is None else "final",
        seed=412 if frozen is None else seed,
        freeze_sha256=hashlib.sha256(freeze or b"development").hexdigest(),
        sizes=sizes,
        coils=coils,
        recipe=recipe,
        cases=rows,
        streams=streams,
        devices=devices,
        order_seeds=orders,
    )


def cases(manifest):
    return manifest["cases"]


class Data:
    def __init__(self, manifest, row):
        self.row = row
        self.recipe = manifest["recipe"]
        self.bank = max(manifest["coils"])
        self.streams = manifest["streams"]
        self.hashes = {}

    def generator(self, key):
        import torch

        return torch.Generator(device="cpu").manual_seed(
            self.streams[_stream(self.row, key)]
        )

    def record(self, key, value):
        tensor = value.detach().resolve_conj().resolve_neg().cpu().contiguous()
        h = hashlib.sha256(f"{tensor.dtype}|{tuple(tensor.shape)}|".encode())
        h.update(memoryview(tensor.numpy()).cast("B"))
        digest = h.hexdigest()
        if self.hashes.setdefault(key, digest) != digest:
            raise ValueError(f"two different tensors for {key}")
        return value

    def randn(self, key, shape, dtype=None):
        import torch

        count = self.row["coils"]
        prefix = key in ("maps", "kernels") or (
            key == "x" and self.row["way"] == "AH" and shape[0] == count
        )
        if prefix and shape[0] != count:
            raise ValueError(f"expected a coil axis for {key}")
        dims = (self.bank, *shape[1:]) if prefix else tuple(shape)
        value = torch.randn(
            dims,
            generator=self.generator(key),
            dtype=dtype or torch.complex64,
            device="cpu",
        )
        return self.record(key, value[:count] if prefix else value)

    def rand(self, key, shape):
        import torch

        value = torch.rand(
            shape, generator=self.generator(key), device="cpu", dtype=torch.float32
        )
        return self.record(key, value)

    def sample(self, key, n, k):
        import torch

        order = torch.randperm(n, generator=self.generator(key), device="cpu")
        return self.record(key, order[:k]).tolist()


def make(manifest, id, on):
    row = next(r for r in cases(manifest) if r["id"] == id)
    data = Data(manifest, row)
    impl = core if row["suite"] == "core" else composition
    result = impl.make(row, on, data)
    hand = result["by_hand"]

    def without_passes(x):
        saved = os.environ.get("MRLANG_COMPOSED")
        os.environ["MRLANG_COMPOSED"] = "0"
        try:
            return hand(x)
        finally:
            if saved is None:
                del os.environ["MRLANG_COMPOSED"]
            else:
                os.environ["MRLANG_COMPOSED"] = saved

    result["by_hand"] = without_passes
    result["hashes"] = data.hashes
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("development")
    final = commands.add_parser("final")
    final.add_argument("freeze", type=Path)
    final.add_argument("seed")
    check = commands.add_parser("hashes")
    check.add_argument("manifest", type=Path)
    check.add_argument("--id", action="append")
    args = parser.parse_args()
    if args.command == "hashes":
        import gc

        import torch

        torch.set_num_threads(1)
        doc = json.loads(args.manifest.read_bytes())
        for key in args.id or [r["id"] for r in cases(doc)]:
            hashes = make(doc, key, "cpu")["hashes"]
            print(json.dumps(dict(id=key, hashes=hashes), sort_keys=True), flush=True)
            gc.collect()
        return
    if args.command == "development":
        doc = manifest()
    else:
        doc = manifest(args.freeze.read_bytes(), args.seed)
    output = json.dumps(doc, separators=(",", ":"), sort_keys=True)
    sys.stdout.buffer.write(output.encode() + b"\n")


if __name__ == "__main__":
    main()
