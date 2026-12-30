"""Replay ordered compact, exhaustive compact and ordinary SENSE fits."""

import json

import torch

from bench.dictionary_cpu_lanes import measure

if __name__ == "__main__":
    torch.set_num_threads(1)
    for count in (1025, 4096):
        for seed in (254, 255):
            for complex_rows in (False, True):
                row = measure(seed, complex_rows, 40, count=count, ordered=True)
                print(json.dumps(dict(count=count, **row), allow_nan=False), flush=True)
