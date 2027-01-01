"""Frame and place policies in arrange.h, including unmeasured card paths
checked with descriptors alone. No device or operator compilation required."""

import itertools
import math

import pytest
from mrlang._call import extension


def test_frame_family_and_direct_parts():
    native = extension()
    for enabled, flat, plain, card in itertools.product((False, True), repeat=4):
        layout = "flat" if flat else None
        fallback = native.bind_family(
            enabled, layout, plain, card, lambda: None, lambda: 1
        )
        trial = enabled and (not flat or (plain and not card))
        assert fallback == (layout, 1 if trial else None)
        summed = native.bind_family(
            enabled, layout, plain, card, lambda: "sum", lambda: 1
        )
        if not flat and card:
            assert summed == ("sum", None)
        else:
            assert summed == fallback

    for frames, wide, nested, card, admm, flat in itertools.product(
        (False, True), repeat=6
    ):

        _check_direct(frames, wide, nested, card, admm, flat)


def _check_direct(frames, wide, nested, card, admm, flat):
    native = extension()

    def probe():
        assert frames and not wide and not nested
        return flat

    reorderable = frames and not wide and not nested and flat
    direct = not reorderable or (card and not admm)
    assert native.direct_parts(frames, 1 + wide, nested, card, admm, probe) == direct


def test_frame_binding():
    # Axis 3 is read by a prior. Axis 1 cannot be lowered, leaving
    # axis 2 as the largest feasible independent axis.
    for count, plain, card, asked, sure, summed, reject in itertools.product(
        (-1, 3, 5),
        (False, True),
        (False, True),
        (-1, 1),
        (False, True),
        (False, True),
        (False, True),
    ):
        _check_binding(count, plain, card, asked, sure, summed, reject)


def _check_binding(count, plain, card, asked, sure, summed, reject):
    probes, bindings = [], []

    def probe(order, certain):
        probes.append((order[0], certain))
        if order[0] == 2:
            return order
        return None

    def bind(order, vectors):
        bindings.append((order, vectors))
        if reject and order is not None:
            return None
        return len(bindings)

    existing = count >= 0
    result = extension().bind_frames(
        (3 if count < 0 else count, 7, 5, 13),
        (3,),
        (0,) if existing else (),
        count,
        card,
        asked,
        sure,
        4.5,
        lambda: plain,
        lambda: summed,
        probe,
        bind,
    )
    trial = (not existing and asked > 0) if card else (not existing or plain)
    certain = sure or existing or summed
    axes = [1, 0, 2] if count == 5 else [1, 2]
    assert probes == ([(a, certain) for a in axes] if trial else [])
    expected = []
    if trial and count < 5:
        expected.append(((2, 0, 1, 3), math.inf if summed else 4.5))
    if existing and (not expected or reject):
        expected.append((None, 4.5))
    assert bindings == expected
    assert result == (len(expected) if expected and (existing or not reject) else None)


@pytest.mark.parametrize("index", range(4))
def test_frame_exceptions_stop_fallback(index):
    def fail(*args):
        raise RuntimeError("operator binding failed")

    def bind(cut, most):
        pytest.fail("unwanted fallback")

    callbacks = [lambda: True, lambda: False, lambda order, sure: order, bind]
    callbacks[index] = fail
    with pytest.raises(RuntimeError, match="operator binding failed"):
        extension().bind_frames((2, 9), (), (0,), 2, False, -1, False, 2.0, *callbacks)


def test_budgeted_axis_probes_and_queued_launch_cost():
    ext = extension()
    for primary, card, several, room in itertools.product(
        range(3), (False, True), (False, True), (0, 1599, 1600)
    ):
        observed = []

        def axis(a, observed=observed):
            observed.append(a)
            return None if a == 1 else a

        solve = card, 2, 8, 2.0, room
        layouts = ext.place_candidates(
            "base", "straight", primary, several, 100, solve, axis
        )
        extra = card and not several and room == 1599
        expected = [a for a in (2, 1, 0) if a != primary and extra]
        assert observed == expected
        assert layouts == (
            *(["straight"] if card else []),
            "base",
            *(a for a in expected if a != 1),
        )

    for size in range(1, 32):
        assert (
            ext.queued_product(31, size, 2.0, 0.5)
            == 2.0 + (math.ceil(31 / size) - 1) * 0.5
        )
    with pytest.raises(RuntimeError, match="width"):
        ext.queued_product(3, 0, 1.0, 2.0)

    def fail(axis):
        raise ValueError(f"probe {axis}")

    with pytest.raises(ValueError, match="probe 2"):
        ext.place_candidates(0, None, 1, False, 100, (True, 1, 8, 2.0, 1), fail)


def test_unit_axes_preserve_each_transform_and_coil_offsets():
    native = extension()
    for rank in range(1, 6):
        for shape in itertools.product((1, 7), repeat=rank):
            for second in range(1, rank + 1):
                axes = (tuple(range(1, rank + 1)), (second,))
                for end in (shape, (*shape[:-1], 3)):
                    edges = (shape, (5, *shape), (5, *end))
                    expected = tuple(
                        rank - i for i in range(rank) if shape[i] == end[i] == 1
                    )
                    if any(set(a) <= set(expected) for a in axes):
                        expected = ()
                    assert native.unit_axes(edges, axes) == expected
    assert native.unit_axes(((1, 1, 9),), ()) == ()
    assert native.unit_axes((), ((1,),)) == ()
