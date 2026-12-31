"""Calls into kernels without ctypes (runtime/python/call.cpp) against the
same calls through ctypes, and when the short way must not be taken."""

import copy
import ctypes
import gc
import pathlib
import pickle
import re
import sys
import threading
import time
import types
import weakref

import mrlang as mr
import pytest
import torch
import torch.autograd.forward_ad as fwAD
from mrlang import _apply, _call, _composed, _runtime, _stream
from test_algebra import DEVICES, cplx


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


@pytest.fixture(autouse=True)
def _built():
    if _call.extension() is None:
        pytest.skip("the module is not built: tools/build_modules.py")


def operators(device, shape=(12, 10)):
    maps = cplx(3, *shape, seed=1).to(device)
    mask = (cplx(*shape, seed=2).real > -0.3).to(device)
    A = mr.Sense(maps, mask=mask)
    return {
        "forward": A,
        "adjoint": A.H,
        "normal": A.N,
        "several kernels": A.N
        @ mr.Diagonal(cplx(*shape, seed=4).to(device), shape)
        @ A.N,
        "gradient": mr.Gradient(shape),
    }


NAMES = list(operators("cpu"))


def launch_of(op, x):
    op(x)
    return op._kept["ready"][0]


@pytest.mark.parametrize("passes", ["0", "1"])
@pytest.mark.parametrize("name", NAMES)
def test_the_same_bits_as_through_ctypes(name, passes, device, monkeypatch):
    monkeypatch.setenv("MRLANG_COMPOSED", passes)
    x = cplx(*operators("cpu")[name].ishape, seed=3).to(device)
    op = operators(device)[name]
    if name == "several kernels" and passes == "1" and device == "cuda":
        op(x)
        assert "ready" not in op._kept  # a card starts the passes of each part alone
        return
    launch = launch_of(op, x)
    assert type(launch) is _call.extension().Launch
    got = [op(x), launch.attempt(x), launch.run(x, None, False, False)]
    out = torch.empty_like(got[0])
    assert launch.run(x, out, False, False) is out
    monkeypatch.setattr(_call, "extension", lambda: None)
    other = operators(device)[name]
    want = other(x)
    if passes == "0":  # which run by themselves without the extension
        assert type(launch_of(other, x)) is _call.Launch
    for y in (*got, out):
        assert torch.equal(y, want) and y.dtype == want.dtype


@pytest.mark.parametrize("at_once", [False, True])
@pytest.mark.parametrize("card", [False, True])
def test_only_plain_tensors_go_the_short_way(device, card, at_once, monkeypatch):
    if card:  # whose passes are no plain function
        monkeypatch.setattr(_composed.Composed, "called", None)
    op = operators(device)["normal"]
    x = cplx(*op.ishape, seed=3).to(device)
    launch = launch_of(op, x)
    assert op._kept["ready"][3] is not None  # all of it in the extension
    attempt = op._kept["ready"][3] if at_once else launch.attempt
    want = op(x)
    assert torch.equal(attempt(x), want)
    recorded = x.clone().requires_grad_()
    others = {
        "conjugated": x.conj(),
        "negated": x.conj().imag,
        "strided": torch.stack([x, x], -1)[..., 0],
        "double": x.to(torch.complex128),
        "shape": x[:3],
        "recorded": recorded,
        "subclass": torch.nn.Parameter(x),
    }
    for name, other in others.items():
        assert attempt(other) is None, name
    with torch.no_grad():
        assert torch.equal(attempt(recorded), want)
    with fwAD.dual_level():
        assert attempt(x) is None
        y = op(fwAD.make_dual(x, x))
        assert torch.equal(fwAD.unpack_dual(y).tangent, want)
    with pytest.raises(TypeError):
        attempt(x, x)
    with pytest.raises(ValueError, match="shape"):
        op(x[:3])


@pytest.mark.parametrize("fast", [False, True])
def test_answers_do_not_depend_on_what_ran_before(device, fast):
    op = operators(device)["normal"]
    x = cplx(*op.ishape, seed=3).to(device)
    want = op(x)
    if fast:
        op(x)
    strided = torch.stack([x, x], -1)[..., 1]
    assert torch.equal(op(strided), want)
    assert torch.equal(op(x.conj().resolve_conj().conj()), want)
    g = x.clone().requires_grad_()
    op(g).backward(x)
    assert torch.allclose(g.grad, want)  # it is its own adjoint


@pytest.mark.parametrize("summed", [False, True])
def test_terms_run_again_without_being_looked_at(device, summed, monkeypatch):
    """Those of a sum and of a series, each time into the same array."""
    maps = cplx(3, 12, 10, seed=1).to(device)
    masks = [(cplx(12, 10, seed=s).real > -0.3).to(device) for s in range(4)]
    terms = [mr.Sense(maps, mask=m).N for m in masks]
    op = sum(terms[1:], terms[0]) if summed else mr.stack(terms)
    x, other = (cplx(12, 10, seed=s).to(device) for s in (7, 8))
    each = [torch.stack([t(v) for t in terms]) for v in (x, other)]
    want = [e.sum(0) if summed else e for e in each]
    first = op(x)
    asked = []
    look = _apply._lattice.stand_in
    monkeypatch.setattr(
        _apply._lattice, "stand_in", lambda *a, **k: asked.append(1) or look(*a, **k)
    )
    again = [op(v) for v in (x, other, x)]
    assert len(asked) <= 3 * len(again)  # of the whole, not of its terms
    for got, wanted in zip((first, *again), (want[0], *want, want[0]), strict=True):
        assert torch.allclose(got, wanted, rtol=1e-5, atol=1e-5)
    with mr.memory(slab=1):  # a term in slabs is no longer run whole
        assert torch.allclose(op(x), want[0], rtol=1e-5, atol=1e-5)


def test_streaming_is_still_asked_for():
    op = operators("cpu")["normal"]
    x = cplx(*op.ishape, seed=3)
    want = op(x)
    assert op._kept["ready"][1]  # it can be split
    with mr.memory(slab=1):
        calls = []
        kept = _apply._run
        try:
            _apply._run = lambda *a, **k: calls.append(1) or kept(*a, **k)
            got = op(x)
        finally:
            _apply._run = kept
    assert calls and torch.allclose(got, want)


def test_slabs_and_a_budget_by_hand_hold_for_passes_too():
    """A product that goes as passes goes in slabs where the user asks for them, and
    with a budget that its passes do not keep to."""
    from mrlang import _stream

    op = operators("cpu")["normal"]
    x = cplx(*op.ishape, seed=3)
    want = op(x)
    (kept,) = op._kept["ready"][1]
    if type(kept) is not _stream.Passes:
        pytest.skip("no passes")
    cpu = x.device
    assert kept.whole(cpu)
    with mr.memory(slab=1):
        assert not kept.whole(cpu)
        for _ in range(2):
            assert torch.allclose(op(x), want)
    kept.work, kept.least = 1000, 10
    with mr.memory(budget=999):
        assert not kept.whole(cpu)
    with mr.memory(budget=1000):
        assert kept.whole(cpu)
    with mr.memory(device="meta"):
        assert not kept.whole(cpu)


def test_weights_with_a_gradient_never_take_it():
    maps = cplx(3, 12, 10, seed=1).requires_grad_()
    A = mr.Sense(maps)
    x = cplx(12, 10, seed=3)
    with torch.no_grad():
        A(x), A(x)
    assert "ready" not in A._kept
    A(x).abs().square().sum().backward()
    assert maps.grad is not None


def test_no_reference_is_lost_or_kept():
    op = operators("cpu")["several kernels"]
    x = cplx(*op.ishape, seed=3)
    launch = launch_of(op, x)
    watched = [x, tuple(op.oshape), torch.complex64, torch.empty, None, True]
    launch.attempt(x)
    before = [sys.getrefcount(o) for o in watched]
    for _ in range(1000):
        launch.attempt(x)
        launch.run(x, None, False, False)
        launch.attempt(x[:3])
    after = [sys.getrefcount(o) for o in watched]
    # None and True are counted before Python 3.12 only.
    change = [a - b for a, b in zip(after, before, strict=True)]
    assert max(map(abs, change)) < 50, change
    y = launch.run(x, None, False, False)
    z = torch.empty(1)
    assert sys.getrefcount(y) == sys.getrefcount(z)


def test_threads_share_a_plan():
    op = operators("cpu", (64, 64))["normal"]
    images = [cplx(64, 64, seed=s) for s in range(4)]
    want = [op(x) for x in images]
    wrong = []

    def work(i):
        for _ in range(200):
            if not torch.equal(op(images[i]), want[i]):
                wrong.append(i)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not wrong


@pytest.mark.parametrize("name", NAMES)
def test_an_operator_that_has_run_can_be_copied(name):
    op = operators("cpu")[name]
    x = cplx(*op.ishape, seed=3)
    want = op(x)
    op.N(x)
    copies = [copy.copy(op), copy.deepcopy(op), pickle.loads(pickle.dumps(op))]
    for other in copies:
        assert "plans" not in other._kept
        assert torch.equal(other(x), want)


def test_a_function_of_a_library_by_its_signature():
    from mrlang._runtime import solver_library

    library = solver_library("cpu")
    if library is None:
        pytest.skip("the solvers are not built")
    fast = _call.function("cpu_adam", library.mrlang_cpu_adam)
    numbers = (5, 0, 0.9, 0.999, 0.1, 1e-8, 1, 1)
    runs = []
    for call in (fast, library.mrlang_cpu_adam):
        x, m, v = torch.ones(5), torch.zeros(5), torch.zeros(5)
        g = torch.arange(5.0)
        arrays = [x, m, v, g, g]
        if call is not fast:
            arrays = [a.data_ptr() for a in arrays]
        assert call(*arrays, *numbers) is None
        runs.append((x, m, v))
    assert all(torch.equal(a, b) for a, b in zip(*runs, strict=True))
    # Nothing runs unless every argument can be read.
    x, m, v = runs[0]
    kept = x.clone()
    for wrong, error in (
        ((x, m, v, g), TypeError),
        ((x, m, v, g, "g", *numbers), AttributeError),
        ((x, m, v, g, g, 5.5, *numbers[1:]), TypeError),
        ((x, m, v, g, g, 5, 2**40, *numbers[2:]), OverflowError),
        ((x, m, v, g, g, 5, 0, "b", *numbers[3:]), TypeError),
    ):
        with pytest.raises(error):
            fast(*wrong)
    assert torch.equal(x, kept)
    with pytest.raises(KeyError):
        _call.extension().function("no such", 0)


@pytest.mark.parametrize("own", [False, True])
@pytest.mark.parametrize("answers", [[0], [2, 0], [2, 2], [3]])
def test_passes_of_a_card_are_told_all_they_need(answers, own, monkeypatch):
    """The stream, what a solver asks for beside the product, and a second try once
    idle memory was given back: with functions that only write down what they are told.
    """
    told, left = [], list(answers)
    pointer, number = ctypes.c_void_p, ctypes.c_int

    def start(at, src, dst, adds):
        told.append(("run", at, src, dst, adds))
        return left.pop(0)

    kept = [
        ctypes.CFUNCTYPE(number, pointer, pointer, pointer, number)(start),
        ctypes.CFUNCTYPE(None, pointer)(lambda at: told.append(("stream", at))),
        ctypes.CFUNCTYPE(None, pointer)(lambda at: told.append(("ends", at))),
    ]
    run, stream, ends = (ctypes.cast(f, pointer).value for f in kept)
    x, out = torch.ones(4, dtype=torch.complex64), torch.zeros(4, dtype=torch.complex64)
    given = (
        *(run, 77, object(), stream, ends),
        lambda: (0 if own else 5, 0, 1),
        lambda: 1234,
        lambda: told.append("room"),
    )
    step = (run, (0, 0, 0, 0), 2, (4,), 0, False, 0)
    launch = _call.extension().Launch(
        (step,), (4,), x.dtype, -1, {"dtype": x.dtype}, 0, 0, None, given
    )
    for asked in (None, 4321):
        told.clear()
        left[:] = answers
        monkeypatch.setattr(_runtime._ENDS_AT, "value", asked or 0)
        before = _runtime.LINE_CALLS["fused"]
        one = [("ends", asked)] * bool(asked)
        one += [("run", 77, x.data_ptr(), out.data_ptr(), 1)]
        want = [("stream", None if own else 1234), *one]
        want += ["room", *one] * (len(answers) - 1)
        if answers[-1]:
            with pytest.raises(RuntimeError, match=rf"did not run \({answers[-1]}\)"):
                launch.run(x, out, False, True)
        else:
            assert launch.run(x, out, False, True) is out
        assert told == want
        ran = bool(asked) and not answers[-1]
        assert _runtime.LINE_CALLS["fused"] == before + ran
    left[:] = [0]
    monkeypatch.setattr(_runtime._ENDS_AT, "value", 0)
    y = launch.attempt(x)  # into an array of its own
    assert y.shape == (4,) and told[-1] == ("run", 77, x.data_ptr(), y.data_ptr(), 0)


class _Card:
    """Two libraries of a card with one line kernel each, that write down what they are
    told and add 1, or multiply by 10 as the kernel that stands in for them."""

    LENGTH, ROOM, BROKEN = 1, 2, 5

    def __init__(self, can_add: bool = False, over: bool = False) -> None:
        self.told, self.left, self.can_add, self.over = [], [], can_add, over
        self.set = [dict.fromkeys(range(10), 0) for _ in range(2)]
        number, word, pointer = ctypes.c_int, ctypes.c_int64, ctypes.c_void_p
        tell = ctypes.CFUNCTYPE(None, pointer)
        ways = (_runtime._Way * 2)()
        self.keeps = []

        def keep(kind, f):
            self.keeps.append(kind(f))
            return ctypes.cast(self.keeps[-1], pointer).value

        for i, way in enumerate(ways):
            way.fn = keep(ctypes.CFUNCTYPE(number, *[word] * 8), self.kernel(i))
            way.stream = keep(tell, lambda at: self.told.append(("stream", at)))
            way.ends = keep(tell, lambda at: self.told.append(("ends", at)))
            way.tune = keep(ctypes.CFUNCTYPE(number, number, number), self.tune(i))
        forget = (pointer * 1)(
            keep(ctypes.CFUNCTYPE(None), lambda: self.told.append("forget"))
        )
        plain = keep(ctypes.CFUNCTYPE(None, *[word] * 8), self.plain)
        give = _runtime._GIVE(lambda: self.told.append("room") or 0)
        self.ran, self.adds = (word * 2)(), word(0)
        self.lines = _runtime._Lines(
            *(ways, 2, forget, 1, plain, None, None, 0, give),
            _runtime._HEARD(lambda *_: None),
            self.ran,
        )

    def tune(self, i):
        def tune(what, value):
            was, self.set[i][what] = self.set[i][what], value
            return was

        return tune

    def kernel(self, i):
        def kernel(*a):
            if self.set[i][9]:
                return 16 | self.over
            if (answer := self.left.pop(0) if self.left else 0) == 0:
                self.set[i][7] |= self.can_add
                add = self.can_add and self.set[i][6]
                self.told.append(("run", i, a[0] == a[4], bool(add)))
                source, target = (self.array(at) for at in (a[1], a[5]))
                target.copy_(source + 1 + (target if add else 0))
            return answer

        return kernel

    def plain(self, *a):
        self.told.append("plain")
        self.array(a[5]).copy_(10 * self.array(a[1]))

    @staticmethod
    def array(at):
        there = (ctypes.c_float * 8).from_address(at)
        return torch.frombuffer(there, dtype=torch.complex64)

    def launch(self, steps: int = 1):
        made = ctypes.addressof(self.lines), ctypes.addressof(self.adds), True
        made += (lambda: (5, 0, 1)), (lambda: 1234), self
        step = (0, (0,) * 8, 4, (4,), 0, False, 0, made)
        dtype = torch.complex64
        given = (step,) * steps, (4,), dtype, -1, {"dtype": dtype}, 0, 0, None, None
        return _call.extension().Launch(*given)


def test_a_line_kernel_of_a_card_runs_without_python(monkeypatch):
    x = torch.arange(4).to(torch.complex64)
    card = _Card()
    launch = card.launch()
    assert torch.equal(launch.attempt(x), x + 1)
    run = [("stream", 1234), ("run", 0, False, False), "forget"]
    assert card.told == run and list(card.ran) == [1, 0]
    out = torch.zeros_like(x)
    monkeypatch.setattr(_runtime._ENDS_AT, "value", 4321)
    card.told.clear()
    assert launch.run(x, out, False, False) is out and torch.equal(out, x + 1)
    assert card.told == [run[0], ("ends", 4321), *run[1:]]
    monkeypatch.setattr(_runtime._ENDS_AT, "value", 0)
    # The next library, idle memory given back, the kernel that takes everything.
    card.told.clear()
    card.left[:] = [card.LENGTH, card.ROOM]
    assert torch.equal(launch.attempt(x), x + 1)
    assert card.told == [run[0]] * 2 + [
        "room",
        run[0],
        ("run", 1, False, False),
        run[2],
    ]
    card.told.clear()
    card.left[:] = [card.LENGTH] * 2
    assert torch.equal(launch.attempt(x), 10 * x)
    assert card.told[-2:] == ["forget", "plain"] and card.ran[1] == 1
    card.left[:] = [card.BROKEN]
    with pytest.raises(RuntimeError, match="failed with code 5"):
        launch.attempt(x)


@pytest.mark.parametrize("can_add", [False, True])
def test_a_line_kernel_of_a_card_adds_once_it_said_that_it_can(can_add):
    card = _Card(can_add)
    launch = card.launch()
    x, out = torch.arange(4).to(torch.complex64), torch.full((4,), 5 + 0j)
    first = launch.run(x, out, False, True)  # not known yet: into another array
    assert torch.equal(first, x + 1) and torch.equal(out, torch.full((4,), 5 + 0j))
    assert card.adds.value == can_add
    again = launch.run(x, out, False, True)
    if can_add:
        assert again is out and torch.equal(out, x + 6)
        card.left[:] = [card.LENGTH] * 2  # not these sizes: nothing stands in
        assert torch.equal(launch.run(x, out, False, True), x + 1)
        assert torch.equal(out, x + 6) and card.ran[1] == 0
    else:
        assert again is not out and torch.equal(again, x + 1)
    assert all(settings[6] == 0 for settings in card.set)


@pytest.mark.parametrize("over", [False, True])
def test_a_line_kernel_of_a_card_writes_over_what_nobody_needs(over):
    card = _Card(over=over)
    x = torch.arange(4).to(torch.complex64)
    want = x + 2
    y = card.launch(2).attempt(x)
    assert torch.equal(y, want) and torch.equal(x + 2, want)
    assert [told[2] for told in card.told if told[0] == "run"] == [False, over]
    y = card.launch().run(x, None, True, False)
    assert (y.data_ptr() == x.data_ptr()) == over and torch.equal(y, want - 1)


def test_settings_are_asked_once_and_heeded():
    maps = cplx(3, 12, 10, seed=1)
    op = mr.Sense(maps, mask=cplx(12, 10, seed=2).real > -0.3).N
    x = cplx(12, 10, seed=3)
    want = op(x)
    op(x)
    launch, splits, counts, *_ = op._kept["ready"]
    asked = []

    def whole():
        asked.append(1)
        return _stream.stands(splits, x.device)

    given = _stream._SETTINGS, _stream._SOLVE
    attempt = _call.ready(launch, counts, whole, *given)
    for _ in range(3):
        assert torch.equal(attempt(x), want)
    assert splits and len(asked) == 1
    with mr.memory(slab=1):
        assert attempt(x) is None and attempt(x) is None
        assert torch.allclose(op(x), want)
    with mr.memory(headroom=0.3):  # others that let it run
        assert torch.equal(attempt(x), want)
    assert torch.equal(attempt(x), want)
    maps.mul_(2)
    assert attempt(x) is None
    assert torch.allclose(op(x), 4 * want)


def test_free_memory_is_looked_at_again(monkeypatch):
    """By separate kernels, which may go in slabs once memory is short: not at each
    call, but every ``RECHECK`` seconds, and at each call within a solve."""
    monkeypatch.setenv("MRLANG_COMPOSED", "0")
    now = [100.0]
    clock = types.SimpleNamespace(
        monotonic=lambda: now[0], perf_counter=time.perf_counter
    )
    monkeypatch.setattr(_stream, "time", clock)
    op = mr.Sense(cplx(3, 12, 10, seed=1), mask=cplx(12, 10, seed=2).real > -0.3).N
    x = cplx(12, 10, seed=3)
    want = op(x)
    op(x)
    _, splits, _, attempt, _ = op._kept["ready"]
    (split,) = splits
    assert type(split) is not _stream.Passes and attempt is not None
    now[0] += 1
    assert _stream.stands(splits, x.device) == _stream.RECHECK
    now[0] += 0.1
    left = _stream.stands(splits, x.device)
    assert left == pytest.approx(_stream.RECHECK - 0.1)
    with mr.memory(slab=1):
        assert _stream.stands(splits, x.device) is None
        assert attempt(x) is None
    asked, true = [], _stream.stands
    monkeypatch.setattr(_stream, "stands", lambda *a: asked.append(1) or true(*a))
    for times in (1, 2):
        end = time.perf_counter() + 1.2 * _stream.RECHECK
        while time.perf_counter() < end:
            pass
        now[0] += 1
        for _ in range(20):
            assert torch.equal(attempt(x), want)
        assert len(asked) == times
    token = _stream._SOLVE.set(_stream._Solve(x.device, 1 << 40, 0, 0, {}))
    try:
        assert torch.equal(attempt(x), want) and torch.equal(attempt(x), want)
        assert len(asked) == 4
    finally:
        _stream._SOLVE.reset(token)


@pytest.mark.parametrize("passes", ["0", "1"])
def test_what_runs_at_once_goes_with_its_operator(passes, device, monkeypatch):
    monkeypatch.setenv("MRLANG_COMPOSED", passes)
    maps = cplx(3, 12, 10, seed=1).to(device)
    op = mr.Sense(maps).N
    for _ in range(3):
        op(cplx(12, 10, seed=3).to(device))
    assert op._kept["ready"][3] is not None
    gone = weakref.ref(op), weakref.ref(maps)
    del op, maps
    gc.collect()
    assert [ref() for ref in gone] == [None, None]


@pytest.mark.parametrize("passes", ["0", "1"])
def test_a_transform_of_functions_goes_the_long_way(passes, device, monkeypatch):
    monkeypatch.setenv("MRLANG_COMPOSED", passes)
    op = operators(device)["normal"]
    x = torch.stack([cplx(12, 10, seed=s).to(device) for s in (3, 4)])
    want = torch.stack([op(v) for v in x])
    attempt, seen = op._kept["ready"][3], []

    def f(v):
        seen.append(attempt(v))
        return op(v)

    assert torch.allclose(torch.func.vmap(f)(x), want)
    assert seen and all(y is None for y in seen)


def test_a_launch_is_made_of_what_it_can_use():
    make = _call.extension().Launch
    words, dtype = (0, 0, 0, 4, 1) * 2, torch.complex64
    rest = ((4,), dtype, -1, {}, 0, 0, None, None)
    make(((0, words, 5, (4,), 0, False, 0),), *rest)
    for stages, error in (
        ((), ValueError),
        (((0, words, 9, (4,), 0, False, 0),), ValueError),
        (((0, words, 5),), IndexError),
        (((0, list(words), 5, (4,), 0, False, 0),), TypeError),
        (((0, (*words[:-1], "1"), 5, (4,), 0, False, 0),), TypeError),
        ([], TypeError),
    ):
        with pytest.raises(error):
            make(stages, *rest)
    with pytest.raises(TypeError):
        make()


def test_a_kernel_called_once(device, monkeypatch):
    """The simulation's kernels, whose tables and maps differ by call."""
    T1 = torch.linspace(300, 1500, 5, device=device)
    s = mr.MRF([10.0, 40.0, 20.0], 12.0, TI=20.0)

    def run():
        return s.derivatives("T1", "B1", T1=T1, T2=0.1 * T1, B1=0.001 * T1)

    want = run()
    assert run().equal(want)
    monkeypatch.setattr(_call, "extension", lambda: None)
    assert run().equal(want)


def test_kernels_with_arguments_that_do_not_fit():
    kernel = _call.extension().kernel
    with pytest.raises(TypeError):
        kernel(0)
    with pytest.raises(ValueError, match="more than 192"):
        kernel(0, 0, 0, *range(193))
    with pytest.raises(AttributeError):
        kernel(0, 0, 0, 1.5)


def test_windows_knows_every_python_function_the_calls_use():
    """What is not in python3.def is a link error there, and only there."""
    root = pathlib.Path(mr.__file__).parents[2]
    listed = root / "runtime" / "python" / "python3.def"
    library = root / "src" / "mrlang" / "_kernels" / "call_cpu_x86-64.so"
    if not (listed.is_file() and library.is_file()):
        pytest.skip("needs the sources and the library for Linux")
    names = {line.split()[0] for line in listed.read_text().splitlines() if line}
    # Not the two letters alone, which stand in the machine's code by chance.
    used = re.findall(rb"\0(_?Py[A-Z_]\w+)(?=\0)", library.read_bytes())
    used = {name.decode() for name in used} - {"PyInit_mrlang_call"}
    assert "PyObject_Call" in used and used <= names
