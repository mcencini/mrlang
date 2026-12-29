"""Numerical reuse of shaped-pulse pieces when building new trains."""

import weakref

import mrlang as mr
import pytest
import torch


def _check_pieces(parts, wanted):
    assert [f for f, _, _ in parts] == pytest.approx([f for f, _, _ in wanted])
    assert [t for _, t, _ in parts] == pytest.approx([t for _, t, _ in wanted])
    for (_, _, got), (_, _, want) in zip(parts, wanted, strict=True):
        torch.testing.assert_close(got.waveform, want.waveform)
        assert got.dwell_s == want.dwell_s
        assert got.bands == want.bands


def test_pulse_pieces_are_rebound_after_an_edit_to_the_base():
    base = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 0.0])
    shape = mr.PulseShape(base[1:-1], 1e-4).off_resonance(1234.0)
    old = shape.pieces(2)
    other = shape.pieces(3)
    assert [f for f, _, _ in old] == pytest.approx([3 / 10, 7 / 10])
    # Unchanged pieces keep their identities for shared transition tables.
    assert all(a[2] is b[2] for a, b in zip(old, shape.pieces(2), strict=True))
    base[1:3].mul_(3)
    new = shape.pieces(2)
    assert [f for f, _, _ in new] == pytest.approx([9 / 16, 7 / 16])
    assert all(a[2] is not b[2] for a, b in zip(old, new, strict=True))
    cold = mr.PulseShape(base[1:-1].clone(), 1e-4).off_resonance(1234.0)
    _check_pieces(new, cold.pieces(2))
    _check_pieces(shape.pieces(3), cold.pieces(3))
    assert shape.pieces(3)[0][2] is not other[0][2]
    # The previously constructed pieces are still valid snapshots.
    torch.testing.assert_close(old[0][2].waveform, torch.tensor([1.0, 2.0, 0.0, 0.0]))


def test_new_train_uses_the_edited_pulse_not_the_previous_train():
    w = torch.tensor([1.0, 2.0, 3.0, 4.0])
    shape = mr.PulseShape(w, 1e-4)

    def pulses(s):
        train = mr.Train().pulse(1.0, shape=s, parts=2)
        return [(e[1], e[3]) for e in train.events if e[0] == "pulse"]

    old = pulses(shape)
    w[:2].mul_(3)
    updated = pulses(shape)
    cold = pulses(mr.PulseShape(w.clone(), shape.dwell_s))
    assert [f for f, _ in updated] == pytest.approx([9 / 16, 7 / 16])
    assert [f for f, _ in cold] == pytest.approx([f for f, _ in updated])
    assert [f for f, _ in old] == pytest.approx([3 / 10, 7 / 10])
    for (_, got), (_, want) in zip(updated, cold, strict=True):
        torch.testing.assert_close(got.waveform, want.waveform)


def test_pulse_piece_cache_cannot_be_corrupted_by_its_result():
    shape = mr.PulseShape(torch.tensor([1.0, 2.0, 3.0, 4.0]), 1e-4)
    parts = shape.pieces(2)
    kept = shape.pieces(3)
    first = parts[0][2]
    parts.clear()
    assert shape.pieces(2)[0][2] is first
    first.waveform.add_(1)
    new = shape.pieces(2)
    assert new[0][2] is not first
    _check_pieces(new, mr.PulseShape(shape.waveform.clone(), 1e-4).pieces(2))
    assert shape.pieces(3)[0][2] is kept[0][2]


def test_an_unversioned_pulse_waveform_is_not_reused():
    with torch.inference_mode():
        base = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0])
        shape = mr.PulseShape(base[1:], 1e-4)
        old = shape.pieces(2)
        assert old[0][2] is not shape.pieces(2)[0][2]
        base[1:3].mul_(3)
        new = shape.pieces(2)
        assert [f for f, _, _ in new] == pytest.approx([9 / 16, 7 / 16])
        assert "_pieces" not in shape.__dict__
        torch.testing.assert_close(
            old[0][2].waveform, torch.tensor([1.0, 2.0, 0.0, 0.0])
        )


def test_pulse_pieces_do_not_reuse_live_gradient_graphs():
    w = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    shape = mr.PulseShape(w, 1e-4)
    parts = []
    for _ in range(2):
        part = shape.pieces(2)[0][2].waveform
        parts.append(part)
        assert part.requires_grad
        part.sum().backward()
    assert parts[0] is not parts[1]
    torch.testing.assert_close(w.grad, torch.tensor([2.0, 2.0, 0.0, 0.0]))
    assert "_pieces" not in shape.__dict__


def test_superseded_pulse_pieces_are_not_retained():
    w = torch.tensor([1.0, 2.0, 3.0, 4.0])
    shape = mr.PulseShape(w, 1e-4)
    seen = weakref.ref(shape.pieces(3)[0][2])
    assert seen() is not None
    w[:2].mul_(3)
    shape.pieces(2)
    assert seen() is None


def test_unversioned_piece_results_are_not_retained():
    shape = mr.PulseShape(torch.tensor([1.0, 2.0, 3.0, 4.0]), 1e-4)
    with torch.inference_mode():
        old = shape.pieces(2)
        assert old[0][2].waveform.is_inference()
        old[0][2].waveform.add_(1)
        new = shape.pieces(2)
        assert new[0][2] is not old[0][2]
        _check_pieces(new, mr.PulseShape(shape.waveform.clone(), 1e-4).pieces(2))


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128]
)
@pytest.mark.parametrize("count", [1, 2, 3, 4])
@pytest.mark.parametrize("edit", ["source", "result", "inference"])
def test_pulse_piece_cache_does_not_reuse_forward_tangents(dtype, count, edit):
    from torch.autograd.forward_ad import dual_level, make_dual, unpack_dual

    with dual_level():
        primal = torch.arange(1.0, 5.0).to(dtype)
        tangent = torch.ones_like(primal)
        shape = mr.PulseShape(make_dual(primal, tangent), 1e-4)
        old = shape.pieces(count)
        if edit == "source":
            tangent.mul_(3)
        elif edit == "result":
            unpack_dual(old[0][2].waveform).tangent.add_(1)
        if edit == "inference":
            with torch.inference_mode():
                got = shape.pieces(count)
                want = shape._cut(count)
        else:
            got = shape.pieces(count)
            want = shape._cut(count)
        assert "_pieces" not in shape.__dict__
        for (_, _, a), (_, _, b) in zip(got, want, strict=True):
            actual, expected = unpack_dual(a.waveform), unpack_dual(b.waveform)
            torch.testing.assert_close(actual.primal, expected.primal)
            if expected.tangent is None:
                assert actual.tangent is None
            else:
                torch.testing.assert_close(actual.tangent, expected.tangent)


@pytest.mark.parametrize("held", ["constant", "live", "inference", "numpy"])
def test_a_train_plays_the_same_pieces_in_all_its_pulses(held):
    w = torch.hann_window(64)
    if held == "inference":
        with torch.inference_mode():
            w = w.clone()
    given = {"live": lambda: w.requires_grad_(), "numpy": w.numpy}.get(
        held, lambda: w
    )()
    shape, train = mr.PulseShape(given, 1e-5), mr.Train()
    for k in range(5):
        train.pulse(0.5 + k, shape=shape, parts=4)

    def tables():
        return len({id(e[3]) for e in train.events if e[0] == "pulse"})

    assert tables() == 4
    with torch.inference_mode():  # an inference tensor is written only here
        given[:8] = 0.5
    train.pulse(0.5, shape=shape, parts=4)
    assert tables() == 8


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128]
)
@pytest.mark.parametrize("count", [2, 3, 4])
@pytest.mark.parametrize("edit", ["source", "result", "inference"])
def test_train_pieces_do_not_reuse_forward_tangents(dtype, count, edit):
    from torch.autograd.forward_ad import dual_level, make_dual, unpack_dual

    with dual_level():
        primal = torch.arange(1.0, 9.0).to(dtype)
        tangent = torch.ones_like(primal)
        shape = mr.PulseShape(make_dual(primal, tangent), 1e-4)
        train = mr.Train()
        old = train._pieces(shape, count)
        if edit == "source":
            tangent.mul_(3)
        elif edit == "result":
            unpack_dual(old[0][2].waveform).tangent.add_(1)
        if edit == "inference":
            with torch.inference_mode():
                got = train._pieces(shape, count)
                want = shape._cut(count)
        else:
            got = train._pieces(shape, count)
            want = shape._cut(count)
        _check_pieces(got, want)
        for (_, _, a), (_, _, b) in zip(got, want, strict=True):
            actual, expected = unpack_dual(a.waveform), unpack_dual(b.waveform)
            if expected.tangent is None:
                assert actual.tangent is None
            else:
                torch.testing.assert_close(actual.tangent, expected.tangent)


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128]
)
@pytest.mark.parametrize("count", [2, 3, 4])
@pytest.mark.parametrize("first", [True, False])
def test_train_pieces_follow_reverse_ad_mode(dtype, count, first):
    w = torch.arange(1.0, 9.0).to(dtype).requires_grad_()
    shape = mr.PulseShape(w, 1e-4)
    train = mr.Train()
    with torch.set_grad_enabled(first):
        train._pieces(shape, count)
    with torch.set_grad_enabled(not first):
        got = train._pieces(shape, count)
        want = shape._cut(count)
    _check_pieces(got, want)
    for (_, _, a), (_, _, b) in zip(got, want, strict=True):
        assert a.waveform.requires_grad == b.waveform.requires_grad


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128]
)
@pytest.mark.parametrize("count", [2, 3, 4])
@pytest.mark.parametrize(
    "held", ["plain", "live", "inference_input", "inference_output", "numpy"]
)
def test_train_pieces_recheck_exposed_events(dtype, count, held):
    w = torch.arange(1.0, 9.0).to(dtype)
    if held == "live":
        w.requires_grad_()
    elif held == "inference_input":
        with torch.inference_mode():
            w = w.clone()
    elif held == "numpy":
        w = w.numpy()

    def pulses(train):
        return [e[3] for e in train.events if e[0] == "pulse"]

    with torch.inference_mode(held == "inference_output"):
        shape, train = mr.PulseShape(w, 1e-4), mr.Train()
        train.pulse(1.0, shape=shape, parts=count)
        old = pulses(train)
        train.pulse(1.0, shape=shape, parts=count)
        assert all(
            a is b for a, b in zip(old, pulses(train)[count:], strict=True)
        )
        with torch.no_grad():
            old[0].waveform.add_(1)
        train.pulse(1.0, shape=shape, parts=count)
        new = pulses(train)[2 * count :]
        want = shape._cut(count)
        assert new[0] is not old[0]
        for got, (_, _, expected) in zip(new, want, strict=True):
            torch.testing.assert_close(got.waveform, expected.waveform)

        # A caller rearranging a returned list must not damage the store.
        train._pieces(shape, count).clear()
        assert len(train._pieces(shape, count)) == count
