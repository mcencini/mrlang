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


def test_slices_peer_and_predecessor(monkeypatch):
    import json

    from bench import schedule_peak_run as runner
    from bench.schedule_peak_report import report

    identity = json.dumps(
        [
            dict(size=256, coils=8, way="N", group="fourier", ordinal=0),
            {},
            "slices, basis of 4",
        ]
    )
    target = "given / plan / images"
    peer = "given / plan / launches 1"
    new = {
        (identity, target, 64 << 20): dict(build="test", peak=370 << 20, previous="p"),
        (identity, peer, 64 << 20): dict(build="test", peak=130 << 20, previous=None),
    }
    monkeypatch.setattr(runner, "plans", lambda data, expected: data)
    event = runner.slices_from({}, new)
    assert "first" not in event and event["peer"]["name"] == peer
    assert runner.predecessor(event) == "p"
    op = NS(ishape=(4,))
    groups = NS(
        fourier=lambda *args: iter([(event["label"], NS(N=op), ("N",))]),
        _cplx=lambda *args, **kw: NS(to=lambda device: 3),
        _by_hand=lambda op: lambda x: x,
    )

    def ways(forms, device):
        assert forms == {"given": op}
        return NS(made={"p": object(), target: NS(work=8 << 20)})

    runner.prepare(event, groups, "cpu", NS(stand_in=lambda op, d: op), ways)
    rows = [
        dict(
            round=0,
            index=i,
            name=name,
            order=order,
            off=0,
            reading=dict(peak_bytes=130 << 20),
        )
        for order in [("p", target), (target, "p"), (target, target)]
        for i, name in enumerate(order)
    ]
    result = report(event, rows)
    assert result["archive_delta"] == 240 << 20
    assert result["rounds"][0]["after_previous"] == 0
    with pytest.raises(ValueError):
        runner.slices_from(new, new)
