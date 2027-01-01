"""Fixed protocol isolation, error gates and peak comparisons for #151."""

import pytest
import torch

from bench import encoding_replay as replay


def test_replay_independent_of_previous_protocols():
    x = torch.ones(64, 64, dtype=torch.complex64)
    with torch.random.fork_rng(devices=[]):
        a = replay.protocol(2)[1]
        replay.protocol(5)
        b = replay.protocol(2)[1]
        for left, right in zip(a._factors(), b._factors(), strict=True):
            if hasattr(left, "weights"):
                torch.testing.assert_close(left.weights, right.weights, rtol=0, atol=0)
    y, stats = replay.measure(lambda v: 2 * v, x, 3)
    assert len(stats["warm_ns"]) == 3 and torch.equal(y, 2 * x)


def test_comparison_detects_mismatches_and_includes_first_peak():
    key = dict(direction="N", tol=1e-4)
    x = torch.tensor([1 + 2j])
    stats = dict(
        cold_ns=100,
        median_ns=50,
        allocated=[60, 30],
        reserved=[100, 90],
        rss_kib=1000,
        sha="before",
        plan="base",
        composed=None,
    )
    base = dict(key=key, stats=stats, output=x)
    now = dict(stats, allocated=[50, 40], reserved=[110, 110], median_ns=75)
    replay.compare(key, x, now, base)
    assert now["allocated_delta"] == -10 and now["reserved_delta"] == 10
    assert now["warm_ratio"] == 1.5
    with pytest.raises(ValueError, match="protocol"):
        replay.compare(dict(key, direction="H"), x, now, base)
    for wrong in (x * 2, x.real, x.reshape(1, 1), x * float("nan")):
        with pytest.raises(ValueError):
            replay.compare(key, wrong, now, base)
