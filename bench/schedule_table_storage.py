"""Measure distinct persistent sample tables in development line products on CPU.

Run as a standalone process with #448 sources on PYTHONPATH. No kernels are
launched by the passes library. The probe temporarily enables CPU table creation.
"""

import argparse
import json
import math
from unittest.mock import patch


def summarize(forms):
    """Deduplicate shared allocations within a form and across the decision."""
    sizes = {}
    totals = {}
    for name, entries in forms.items():
        seen = set()
        for address, allocated, required in entries:
            if not address or required <= 0 or allocated < required:
                raise ValueError("invalid table storage")
            if sizes.setdefault(address, (allocated, required)) != (
                allocated,
                required,
            ):
                raise ValueError("inconsistent table alias")
            seen.add(address)
        totals[name] = dict(
            references=len(entries),
            tables=len(seen),
            bytes=sum(sizes[p][0] for p in seen),
        )
    return dict(
        forms=totals,
        distinct=len(sizes),
        allocated_bytes=sum(a for a, _ in sizes.values()),
        grid_bytes=sum(r for _, r in sizes.values()),
    )


def inspect_forms(forms, device):
    import torch
    from mrlang import _composed as c
    from mrlang._sampled import Sampled

    if not hasattr(c, "_begins"):
        raise RuntimeError("requires #448 table support")
    original = c._begins
    entries = {}
    held = []

    def observe(reached, start, f, device, held, places, behind):
        address = original(reached, start, f, device, held, places, behind)
        if address:
            table = held[-1]
            grid = math.prod(f.spatial[: f.d]) if isinstance(f, Sampled) else places
            # The sentinel after the last grid place ends the final list.
            indices = reached.long()
            if (
                address != table.data_ptr()
                or table.dtype != torch.int32
                or table.numel() <= grid
                or table[grid] != start[-1]
                or not torch.equal(table[indices], start[:-1])
                or not torch.equal(table[indices + 1], start[1:])
            ):
                raise ValueError("inconsistent sample offsets")
            storage = table.untyped_storage()
            entries[name].append((storage.data_ptr(), storage.nbytes(), 4 * (grid + 1)))
        return address

    with patch.object(c, "BESIDE", {"cpu"}), patch.object(c, "_begins", observe):
        for name, op in forms.items():
            entries[name] = []
            for factor in reversed(op._factors()):
                if c._records(factor, device, held) is None:
                    raise ValueError(f"unrepresentable factor in {name}")
    return summarize(entries)


def lines(n, coils):
    import torch
    from mrlang import _lattice

    from bench import groups

    device = torch.device("cpu")
    for case, a, directions in groups.lines(n, coils, lambda t: t):
        for way in directions:
            if hasattr(a, "by_passes"):
                forms = {"given": a.by_passes[way]}
            else:
                op = a if way == "A" else a.H
                short = _lattice.stand_in(op, device)
                forms = {"given": op}
                if short is not op:
                    forms["short"] = short
            yield dict(
                size=n, coils=coils, case=case, way=way, **inspect_forms(forms, device)
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", type=int, choices=(128, 192, 256))
    for row in lines(parser.parse_args().size, 8):
        print(json.dumps(row), flush=True)
