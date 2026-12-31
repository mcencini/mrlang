"""Settings kept with PyTorch's own, which reach its backward passes."""

import sys

import mrlang as mr
from mrlang._carried import Carried


def test_what_is_kept_stays_with_its_owners():
    """PyTorch 2.10 lets go of an object once more than it took it: after some uses of
    ``mr.memory`` the settings were freed and the program crashed."""
    first, second = object(), object()
    kept = Carried("test_carried", default=first)
    before = sys.getrefcount(first), sys.getrefcount(second)
    for _ in range(50):
        old = kept.set(second)
        assert kept.get() is second
        kept.reset(old)
        del old
    kept.set(None)
    assert abs(sys.getrefcount(first) - before[0]) <= 1
    assert abs(sys.getrefcount(second) - before[1]) <= 1


def test_a_budget_set_many_times():
    for n in range(1, 50):
        with mr.memory(slab=n) as settings:
            assert settings.slab == n
