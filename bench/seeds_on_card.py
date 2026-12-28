"""The small random cases of the test files, on a card: seeds_on_card.py encodings|solves FIRST LAST"""

import sys

import test_random_encodings as encodings
import test_random_solves as solves
import torch
from on_card import DEVICE


def moved(v):
    if isinstance(v, torch.Tensor):
        return v.to(DEVICE)
    return type(v)(moved(w) for w in v) if isinstance(v, (tuple, list)) else v


def draw(seed):
    at, a = encodings.draw(seed)
    return at, {k: moved(v) for k, v in a.items()}


what, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
judge = {"encodings": encodings.differences, "solves": solves.gap}[what]
done = wrong = errors = 0
for seed in range(first, last):
    done += 1
    try:
        off, allowed = judge(seed, draw=draw)
        if not max(off.values()) < allowed:
            wrong += 1
            print("wrong", seed, {k: float(f"{v:.3g}") for k, v in off.items()}, allowed, flush=True)
    except Exception as e:  # noqa: BLE001
        errors += 1
        print("error", seed, type(e).__name__, str(e)[:300], flush=True)
print(f"{what} {first} to {last - 1}: {done} done, {wrong} wrong, {errors} errors")
