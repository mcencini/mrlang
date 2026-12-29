from types import SimpleNamespace as NS

import pytest

from bench.schedule_peak_run import event_from, prepare


def prepared(work=16, ordinal=0, label="original", previous="p"):
    event = dict(
        case=dict(group="alike", size=256, coils=8, way="N", ordinal=ordinal),
        first=dict(previous="p"),
        second=dict(previous=previous),
        name="t",
        label=label,
        work=128,
    )
    op = NS(ishape=(4,))
    groups = NS(
        alike=lambda *args: iter([("original", NS(N=op), ("N",))]),
        _cplx=lambda *shape, seed: NS(to=lambda device: (shape, seed, device)),
        _by_hand=lambda op: lambda x: x[1],
    )
    lattice = NS(stand_in=lambda op, device: object())

    def ways(forms, device):
        assert forms["given"] is op
        return NS(made={"p": object(), "t": NS(work=work)})

    return prepare(event, groups, "cpu", lattice, ways)


def test_matching_input():
    made, x, y = prepared()
    assert set(made) == {"t", "p"}
    assert x == ((4,), 3, "cpu")
    assert y == 3


@pytest.mark.parametrize(
    "changes",
    [dict(work=15), dict(ordinal=1), dict(previous="q"), dict(label="another")],
)
def test_fail_on_drift(changes):
    with pytest.raises(ValueError):
        prepared(**changes)


def test_require_pinned_archives():
    with pytest.raises(ValueError):
        event_from(b"", b"")
