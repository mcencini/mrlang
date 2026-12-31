"""Re-run the CPU SENSE selector with E8M15 as the largest map format."""

import json

import torch

from bench.cg_map_choice import study


def main():
    torch.set_num_threads(1)
    list(study(254, 0.5, 0.1, prune=True, reuse=True, three=True))
    for seed in range(254, 260):
        for rate in (0.2, 0.5):
            for shift in (0.001, 0.1):
                for record in study(
                    seed, rate, shift, prune=True, reuse=True, three=True
                ):
                    print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
