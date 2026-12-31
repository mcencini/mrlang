"""Standalone #257/#953 lifetime control; not an installed MRLang test.

Source: 3e591b7fd0854d32f98a5112ec2a4d344371ee57, src/mrlang/_stream.py.
Choice.host owns a list of sliced host tensors; choose stores (weakref.ref(split), c).
The cache-key shape and identity lookup are preserved below. Host tensors are
ordinary CPU tensors: the host-to-device route itself is not executed.
"""
from dataclasses import dataclass, field
import weakref

import torch


@dataclass
class Split:
    weights: list


@dataclass
class Choice:
    host: list


@dataclass
class Solve:
    choices: dict = field(default_factory=dict)


def remember(solve, split, c, cleanup=False):
    key = (id(split), torch.device("cpu"), None, True)
    of, previous = solve.choices.get(key, (None, None))
    if of is not None and of() is split:
        return previous
    if cleanup:
        owner = weakref.ref(solve)

        def expire(ref):
            current = owner()
            if current is not None:
                entry = current.choices.get(key)
                if entry is not None and entry[0] is ref:
                    del current.choices[key]

        solve.choices[key] = weakref.ref(split, expire), c
    else:
        solve.choices[key] = weakref.ref(split), c
    return c


def check(count, host, cleanup):
    solve = Solve()
    splits = [Split([torch.empty(1024, dtype=torch.float32)]) for _ in range(count)]
    refs = [(weakref.ref(s), weakref.ref(s.weights[0])) for s in splits]
    for s in splits:
        c = remember(solve, s, Choice(list(s.weights) if host else []), cleanup)
        assert remember(solve, s, Choice([]), cleanup) is c
    del s, c
    splits.clear()
    assert all(s() is None for s, _ in refs)
    retained = sum(w() is not None for _, w in refs)
    assert retained == (count if host and not cleanup else 0)
    assert len(solve.choices) == (0 if cleanup else count)
    solve.choices.clear()
    assert all(w() is None for _, w in refs)
    return retained * 1024 * 4


if __name__ == "__main__":
    for n in (1, 4, 16, 64):
        for host in (False, True):
            for cleanup in (False, True):
                b = check(n, host, cleanup)
                print(f"count={n} host={host} cleanup={cleanup} retained={b}")
