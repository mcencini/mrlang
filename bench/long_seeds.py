"""The gradients of long solves on a card, without and with a budget.

    python bench/long_seeds.py [SEED|FIRST-LAST ...]   # else the wavelets that were wrong
"""

import sys
import time

import mrlang as mr
import torch
from test_random_solves import long_gap

given = [range(int(a.split("-")[0]), int(a.split("-")[-1]) + 1) for a in sys.argv[1:]]
seeds = [s for r in given for s in r] or [
    *(615006, 720006, 720144, 740070, 740100, 740118),
    *(740124, 740178, 740244, 740256, 740322),
]
bad = 0
for budget in (None, "4MiB"):
    for seed in seeds:
        with mr.memory(budget=budget):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            begun = time.perf_counter()
            try:
                far, limit, how = long_gap(seed, 2, sides=(64, 80, 96), device="cuda")
                said = f"{'ok' if far < limit else 'WRONG'} {far:.3g} of {limit:.3g} {how}"
            except Exception as e:  # noqa: BLE001
                said = f"WRONG {type(e).__name__}: {str(e)[:200]}"
            bad += said.startswith("WRONG")
            torch.cuda.synchronize()
            most = torch.cuda.max_memory_allocated() / 2**20
            print(f"{seed} {budget}: {said}, {time.perf_counter() - begun:.1f} s, {most:.0f} MiB with the reference", flush=True)
print(f"{bad} of {2 * len(seeds)} wrong")
