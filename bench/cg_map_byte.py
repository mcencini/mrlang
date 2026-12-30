"""Scaled 16-bit integer maps with peak or fitted byte scales."""

import json

import torch

from bench.cg_map_choice import study


def run(seed, rate, shift):
    for block in ("peakbyte16x16", "byte16x16"):
        for record in study(
            seed,
            rate,
            shift,
            prune=True,
            reuse=True,
            extra=("int16", block),
            budgets=[(4516, 0.01)],
        ):
            yield dict(**record, block=block)


def main():
    torch.set_num_threads(1)
    list(run(254, 0.5, 0.1))
    for seed in range(254, 260):
        for rate in (0.2, 0.5):
            for shift in (0.001, 0.1):
                for record in run(seed, rate, shift):
                    print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
