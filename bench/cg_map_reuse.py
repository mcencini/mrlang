"""Audit identical SENSE choices with one less reserved coil of map storage."""

import json

import torch

from bench.cg_map_choice import study


def compare(seed, rate, shift):
    reference = study(seed, rate, shift, prune=True)
    borrowed = study(seed, rate, shift, prune=True, reuse=True)
    for old, new in zip(reference, borrowed, strict=True):
        if old.get("image_error") != new.get("image_error"):
            raise AssertionError("dense audit changed")
        for a, b in zip(old["history"], new["history"], strict=True):
            for key in ("reason", "storage", "bound", "floor", "products"):
                if a.get(key) != b.get(key):
                    raise AssertionError(f"changed {key}")
        yield dict(**new, baseline_budget=old["budget"])


def main():
    torch.set_num_threads(1)
    list(compare(254, 0.5, 0.1))
    for seed in range(254, 260):
        for rate in (0.2, 0.5):
            for shift in (0.001, 0.1):
                for record in compare(seed, rate, shift):
                    print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
