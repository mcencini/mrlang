"""When setup costs more than the iterations it saves, on one CPU worker."""

import json

import torch
from bench_auto_cg import cases, measure, proposal, screened

if __name__ == "__main__":
    torch.manual_seed(259)
    torch.set_num_threads(1)
    for name, encoding, b, top in cases():
        for i, ratio in enumerate((0.0001, 0.001, 0.01, 0.1, 1, 10)):
            policies = [screened, proposal] if i % 2 else [proposal, screened]
            runs = {
                f.__name__: measure(encoding, b, top * ratio, policy=f)
                for f in policies
            }
            row = dict(name=name, ratio=ratio, runs=runs)
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)
