"""The blocks of the line kernels, found on the card while they work
(``_choices.hear``, runtime/cuda/lines/climb.h and support.cu): the card's own
code, a thread for a thread, on the CPU."""

import ctypes
import json
import subprocess
import types

import card_on_host
import pytest
import torch
from mrlang import _choices, _runtime, _wisdom

pytestmark = [
    pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++"),
    pytest.mark.skipif(not card_on_host.RUNTIME.is_dir(), reason="no C++ sources"),
]
STRIDED, INNER, MIXED = range(3)
CARD = torch.device("cpu")  # where its memory is here

DRIVER = """
#include "lines.cuh"
using namespace mrlang_lines;

struct Weighted {
  const float *w;
  MRLANG_DEVICE cplx mid(size_t g, cplx v) const { return cscale(v, w[g]); }
  template <unsigned R>
  MRLANG_DEVICE void mixed(size_t g, cplx *v) const {
    cplx sum = czero();
    for (unsigned c = 0; c < 3; c++) sum = cadd(sum, v[c]);
    for (unsigned c = 0; c < 3; c++) v[c] = cadd(cscale(v[c], w[g]), sum);
  }
};

extern "C" MRLANG_SHARED int drive(int kind, cplx *v, const float *w, size_t rows,
                                  unsigned P, int fwd) {
  Length l;
  if (!length_of(P, &l)) return 1;
  Outer outer = {};
  outer.l[0] = outer.l[1] = l;
  if (kind == PASS_STRIDED) {
    Geom m = {rows, rows, P * rows, rows, P * rows, P, P, 0, 0, 0};
    return pass(m, l, Plain{v, v}, stream(), 1, fwd != 0) ? 0 : 4;
  }
  const Weighted op = {w};
  const bool ok = kind == PASS_INNER
                      ? pass_inner(v, rows, P, l, outer, op, stream())
                      : pass_mixed(v, rows, P, 3, rows * P, l, outer, op, stream());
  return ok ? 0 : 4;
}
"""


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("lines")
    (out / "driver.cu").write_text(DRIVER)
    return _runtime._lines_entries(card_on_host.lines(out, out / "driver.cu"))


@pytest.fixture
def card(built, monkeypatch, tmp_path):
    built.mrlang_lines_blocks_forget()
    built.card_is(2)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: Stream)
    monkeypatch.setenv("MRLANG_WISDOM", str(tmp_path / "wisdom.json"))
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    monkeypatch.setattr(_choices, "FIND_BLOCKS", True)
    yield built
    built.mrlang_lines_blocks_forget()


class Stream:
    cuda_stream = 0


def ran(card):
    what = (ctypes.c_int * 3)()
    card.card_ran(what)
    return tuple(what)


def drive(card, kind, rows, length, x, w, forward=True):
    v = x.clone()
    where = (ctypes.c_void_p(t.data_ptr()) for t in (v, w))
    size = ctypes.c_size_t(rows)
    assert 0 == card.drive(kind, *where, size, length, int(forward))
    return v


def news(card, heard=None):
    launch, found = ctypes.c_ulonglong(), []
    what, us = (ctypes.c_int * 8)(), (ctypes.c_double * 2)()
    while said := card.mrlang_lines_news(ctypes.byref(launch), what, us):
        found.append((said, launch.value, *what))
        if heard is not None:
            heard(card, CARD, said, launch.value, what[:], us[:])
    return found


def noted(card):
    """The one launch that is new."""
    ((said, launch, *_),) = news(card)
    assert said == 1
    return launch


@pytest.mark.parametrize("length", [32, 40])
@pytest.mark.parametrize("kind", [STRIDED, INNER, MIXED])
def test_blocks_do_not_change_the_answer(kind, length, card):
    """To the last bit: the same arithmetic, shared out differently."""
    rows = 11
    many = rows * (3 if kind == MIXED else 1)
    x = torch.randn(many * length, dtype=torch.complex64)
    w = torch.rand(many * length)
    by_rule = drive(card, kind, rows, length, x, w)
    if kind == STRIDED:
        want = torch.fft.fft(x.view(length, rows), dim=0)
        # In the transform's own order.
        got = by_rule.view(length, rows)
        near = (got[:, None] - want[None]).abs().amax(-1).amin(1)
        assert near.max() < 1e-4
    ((said, launch, *what),) = news(card)
    assert said == 1 and what[:4] == [kind, length, many // rows, many]
    for threads, lines in [(32, 1), (64, 4), (96, 2), (128, 8), (256, 16)]:
        side = 3 if kind == MIXED else lines
        assert 0 == card.mrlang_lines_blocks(launch, threads, side)
        assert torch.equal(drive(card, kind, rows, length, x, w), by_rule)
        # The table's free places have room beside sixteen lines only where it is added.
        free = length // 16 if side == 16 else 0
        # A solver's sums need a double a thread, more than so few short lines hold.
        places = max(length * (side + 2) + free, threads)
        assert ran(card)[:2] == (threads, 8 * places)
    assert news(card) == []


def test_blocks_that_do_not_fit_the_launch_are_not_used(card):
    """More rows than places, more threads than the kernel takes, lines that shared
    memory has no room for."""
    for kind, length, threads, lines in [
        (INNER, 8, 64, 16),
        (INNER, 32, 512, 2),  # 384 in cuda_lines.h
        (STRIDED, 512, 128, 16),  # 72 KiB
        (MIXED, 32, 64, 4),
    ]:
        x = torch.randn(3 * 8 * length, dtype=torch.complex64)
        w = torch.rand(3 * 8 * length)
        by_rule, rule = drive(card, kind, 8, length, x, w), ran(card)
        assert 0 == card.mrlang_lines_blocks(noted(card), threads, lines)
        assert torch.equal(drive(card, kind, 8, length, x, w), by_rule)
        assert ran(card) == rule
    assert card.mrlang_lines_blocks(1, 100, 4) == 1
    assert card.mrlang_lines_blocks(1, 128, 17) == 1
    assert card.mrlang_lines_blocks(1, 128, 0) == 1


COSTS = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_int, ctypes.c_int)


@pytest.fixture
def solve(card):
    """Launches of one kind, one after another as in a solve, on a card that takes
    ``us(threads, lines, n)`` for the n-th.  Lines so long that they, not the
    threads, say how much shared memory a block has."""

    def run(us, times=100, rows=40, behind=0, length=128):
        made = []

        def cost(threads, shared):
            made.append((threads, shared // (8 * length) - 2))
            return us(*made[-1], len(made) - 1)

        kept = COSTS(cost)
        card.card_takes(kept)
        x, w = torch.randn(rows * length, dtype=torch.complex64), torch.ones(
            rows * length
        )
        first = drive(card, STRIDED, rows, length, x, w)
        news(card, _choices.hear)
        for n in range(times):
            card.card_is_behind(int(n < behind))
            assert torch.equal(drive(card, STRIDED, rows, length, x, w), first)
            news(card, _choices.hear)
        card.card_takes(COSTS())
        return made

    yield run
    card.card_takes(COSTS())
    card.card_is_behind(0)


def far(best):
    """Slower, the further from the blocks ``best``."""
    return lambda threads, lines, _: (
        100.0 * (1 + abs(threads - best[0]) / 64) * (1 + abs(lines - best[1]) / 4)
    )


@pytest.mark.parametrize("best", [(256, 4), (64, 8), (384, 4)])
def test_the_fastest_blocks_are_found_and_remembered(best, card, solve, tmp_path):
    made = solve(far(best))
    assert made[-1] == best
    assert card.card_has_events() == 0
    kept = json.loads((tmp_path / "wisdom.json").read_text())["winners"]
    assert [e["blocks"] for e in kept.values()] == [list(best)]
    # In a new process: read, not timed again.
    card.mrlang_lines_blocks_forget()
    again = solve(far((128, 8)), times=20)
    assert again[1:] == [best] * 20


def test_nothing_waits_for_the_times(card, solve):
    """While the card is behind, the best so far runs, and is not timed."""
    made = solve(far((256, 4)), behind=30)
    rule = made[0]
    assert made[9:31] == [rule] * 22
    assert made[-1] == (256, 4)


def test_the_rule_stays_where_nothing_is_clearly_faster(card, solve, tmp_path):
    rules = []

    def us(threads, lines, n):
        rules.append((threads, lines))
        return 100.0 if rules[0] == (threads, lines) else 98.0

    made = solve(us)
    assert made[-1] == made[0]
    (kept,) = json.loads((tmp_path / "wisdom.json").read_text())["winners"].values()
    assert kept["blocks"] == [0, 0]


def test_what_changes_beside_the_blocks_does_not_choose(solve):
    """A clock that rises, a neighbour now and then, launches dear by turns."""
    for beside in (
        lambda n: 1.0 / (1 + n / 100),
        lambda n: 3.0 if n % 5 == 0 else 1.0,
        lambda n: 1.5 if n % 2 else 1.0,
        lambda n: 1.0 if n % 2 else 1.5,
    ):
        made = solve(lambda *of, beside=beside: 100.0 * beside(of[-1]))
        assert made[-1] == made[0]


def test_a_lucky_time_does_not_replace_the_rule(solve):
    """One comparison of many goes to blocks that are no faster."""
    lucky = {}

    def us(threads, lines, n):
        rule = lucky.setdefault("rule", (threads, lines))
        if (threads, lines) != rule and "once" not in lucky:
            lucky["once"] = threads, lines
            return 90.0
        return 100.0

    made = solve(us)
    assert made[-1] == made[0]
    assert made.count(lucky["once"]) > 4  # the best for a while


def test_launches_too_short_to_time_keep_the_rule(solve):
    made = solve(lambda threads, *_: 5.0 if threads < 200 else 2.0)
    assert made[-1] == made[0] and len(set(made[12:])) == 1


def test_nothing_is_tried_unless_asked_for(card, solve, monkeypatch):
    monkeypatch.setattr(_choices, "FIND_BLOCKS", False)
    assert len(set(solve(far((256, 4)), times=20))) == 1


def test_nothing_is_tried_without_wisdom_or_by_hand(card, solve, monkeypatch):
    monkeypatch.setenv("MRLANG_WISDOM", "0")
    assert len(set(solve(far((256, 4)), times=20))) == 1
    card.mrlang_lines_blocks_forget()
    monkeypatch.setenv("MRLANG_WISDOM", "1")
    card.mrlang_lines_tune(0, 96)
    try:
        assert {threads for threads, _ in solve(far((256, 4)), times=5)} == {96}
    finally:
        card.mrlang_lines_tune(0, 0)
    assert news(card) == []


# --- how a kernel is started (runtime/common/lines.h) ------------------------------

STARTED = """
#include <cstdint>
#include <vector>
static std::vector<int64_t> log_;
static int answers[2], news_left;
#define SHARED extern "C" __attribute__((visibility("default")))
SHARED void set(int first, int again, int news) {
  answers[0] = first; answers[1] = again; news_left = news; log_.clear();
}
SHARED int64_t seen(int i) { return i < (int)log_.size() ? log_[i] : -1; }
SHARED int form(int64_t *x, int64_t a, int64_t b) {
  log_.push_back(1); log_.push_back(a + b);
  const int now = answers[0];
  answers[0] = answers[1];
  if (now == 0) *x = a * b;
  return now;
}
SHARED void mrlang_lines_stream(void *s) {
  log_.push_back(2); log_.push_back((int64_t)s);
}
SHARED void mrlang_lines_ends(void *) { log_.push_back(3); }
SHARED void mrlang_lines_forget() { log_.push_back(4); }
SHARED int mrlang_lines_tune(int, int) { return 0; }
SHARED int mrlang_lines_news(unsigned long long *launch, int *what, double *us) {
  if (!news_left) return 0;
  *launch = (1ull << 63) + news_left--;
  what[0] = 5; us[1] = 2.5;
  return 1;
}
"""


@pytest.fixture(scope="module")
def three(tmp_path_factory):
    """Three libraries with a kernel that answers what it is told to."""
    out = tmp_path_factory.mktemp("started")
    (out / "started.cpp").write_text(STARTED)
    libs = []
    for i in range(3):
        to = out / f"started{i}.so"
        flags = ["-shared", "-fPIC", "-fvisibility=hidden", "-o", str(to)]
        flags += card_on_host.LOADABLE
        built = [card_on_host.COMPILER, str(out / "started.cpp"), *flags]
        subprocess.run(built, check=True)
        libs.append(ctypes.CDLL(str(to)))
        libs[-1].seen.restype = ctypes.c_int64
    return libs


@pytest.fixture
def started(three, monkeypatch):
    """``run(answers)`` starts the kernel that is in the first two, ``plain`` standing
    in: what came of it, by whom, and what each library was asked."""
    if _runtime.solver_library("cpu") is None:
        pytest.skip("the solvers are not built")
    monkeypatch.setattr(_runtime, "symbol", lambda *_: "form")
    monkeypatch.setattr(_runtime, "line_libraries", lambda: three)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: Stream)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    gave, told = [], []
    monkeypatch.setattr(_runtime, "release_scratch", lambda: gave.append(1))
    monkeypatch.setattr(_choices, "hear", lambda *a: told.append(a))

    @ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)
    def plain(x, a, b):
        ctypes.c_int64.from_address(x).value = -a * b

    def run(first, second=(0, 0), news=0, stand_in=plain, **how):
        three[0].set(*first, news)
        three[1].set(*second, news)
        three[2].set(0, 0, news)
        gave.clear(), told.clear()
        fn, x = _runtime._line_kernel("", stand_in, three[:2]), ctypes.c_int64(0)
        before = dict(_runtime.LINE_CALLS)
        given = ctypes.c_void_p(ctypes.addressof(x)), ctypes.c_int64(6), 7
        took = fn(*given, **how)
        ran = {k: n - before[k] for k, n in _runtime.LINE_CALLS.items()}
        logs = [[n for i in range(20) if (n := lib.seen(i)) >= 0] for lib in three]
        return took, x.value, ran, logs, len(gave), list(told)

    run.plain = plain
    return run


STREAM = [2, 0]
KERNEL = [1, 13]


@pytest.mark.parametrize("refused", [1, 4])
def test_the_kernels_are_tried_in_order(refused, started):
    ask, forget = STREAM + KERNEL, [4]
    fused, plain = {"fused": 1, "plain": 0}, {"fused": 0, "plain": 1}
    assert started((0, 0))[:4] == (True, 42, fused, [ask + forget, forget, forget])
    both = [ask + forget, ask + forget, forget]
    assert started((refused, 0))[:4] == (True, 42, fused, both)
    assert started((refused, 0), (refused, 0))[:4] == (True, -42, plain, both)
    # Asked for this kernel or none (a sum into what the output holds).
    none = {"fused": 0, "plain": 0}
    got = started((refused, 0), (refused, 0), instead=False)
    assert got[:4] == (False, 0, none, both)


def test_a_kernel_without_room_runs_again(started):
    took, x, _, logs, gave, _ = started((2, 0))
    assert took and x == 42 and gave == 1
    assert logs[0] == 2 * (STREAM + KERNEL) + [4]
    with pytest.raises(RuntimeError, match="code 2"):
        started((2, 2))
    with pytest.raises(RuntimeError, match="code 3"):
        started((3, 0))
    with pytest.raises(RuntimeError, match="code 1"):
        started((1, 0), (1, 0), stand_in=None)


def test_what_a_kernel_is_asked_besides_goes_to_each_that_is_tried(started):
    from mrlang import _native

    ends = _native.Ends(parts=1)
    with _runtime.lines_ends(ends):
        logs = started((2, 1))[3]
    asked = STREAM + [3] + KERNEL
    assert logs == [2 * asked + [4], asked + [4], [4]]


def test_the_library_that_ran_is_the_one_heard(three, started):
    """Not the last of all the libraries that are told to forget an event."""
    for first, lib in ((0, three[0]), (1, three[1])):
        told = started((first, 0), news=2)[5]
        assert [t[0] for t in told] == [lib, lib]
        assert [t[3] for t in told] == [(1 << 63) + 2, (1 << 63) + 1]
        assert told[0][2] == 1 and told[0][4][0] == 5 and told[0][5][1] == 2.5
    assert started((1, 0), (1, 0), news=2)[5] == []


def test_one_line_kernel_stands_in_for_another(three, started):
    """The transform inside cuFFT, then the generated ones, then the plain kernel."""
    set_ = three[2].set
    behind = _runtime._line_kernel("", started.plain, three[2:])
    three[2].set = lambda *_: None
    try:
        set_(1, 1, 0)
        took, x, ran, logs, *_ = started((1, 0), (1, 0), stand_in=behind)
        assert took and x == -42 and ran == {"fused": 0, "plain": 2}
        set_(0, 0, 0)
        took, x, ran, logs, *_ = started((1, 0), (1, 0), stand_in=behind)
        assert took and x == 42 and ran == {"fused": 1, "plain": 1}
        assert logs[2] == [4] + STREAM + KERNEL + [4]
    finally:
        three[2].set = set_


def test_a_solvers_loop_starts_them_itself(three, monkeypatch):
    """Without Python, with the same iterates, whoever stands in."""
    import mrlang as mr
    from mrlang import _apply, _native

    if _runtime.solver_library("cpu") is None:
        pytest.skip("the solvers are not built")
    monkeypatch.setenv("MRLANG_COMPOSED", "0")  # listed kernels, not passes
    monkeypatch.setattr(_runtime, "line_libraries", lambda: three)
    g = torch.Generator().manual_seed(3)
    maps = torch.randn(3, 12, 10, dtype=torch.complex64, generator=g)
    mask = (torch.rand(12, 10, generator=g) < 0.5).float()

    def normal():
        return mr.Sense(maps.clone(), mask=mask.clone()).N

    b = torch.randn(12, 10, dtype=torch.complex64, generator=g)
    want = mr.cg(normal(), b, lam=0.1, iters=6, tol=0.0)
    kernel, taken, seen = _apply.kernel, [], []

    def as_on_a_card(text, *args, **how):
        fn = kernel(text, *args, **how)
        plain = getattr(fn, "plain", None) or fn
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(_runtime, "symbol", lambda *_: "form")
            taken.append(_runtime._line_kernel(text, plain, three[:2]))
        return taken[-1]

    class Seen(_native.Program):
        def struct(self):
            seen.append([s.kind for s in self.steps])
            assert self.native
            return super().struct()

    for lib in three:
        lib.set(1, 1, 0)
    monkeypatch.setattr(_apply, "kernel", as_on_a_card)
    monkeypatch.setattr(_native, "Program", Seen)
    before = _runtime.LINE_CALLS["plain"]
    got = mr.cg(normal(), b, lam=0.1, iters=6, tol=0.0)
    assert taken and seen == [[_native.LINES]]
    assert _runtime.LINE_CALLS["plain"] - before == 6
    assert three[1].seen(0) == 2 and three[2].seen(0) == 4
    assert (got - want).norm() <= 1e-6 * want.norm()


def test_machine_code_is_used_on_the_cards_it_is_for(monkeypatch):
    """cuFFTDx's kernels are compiled for named cards.  On another one they are
    left out before anything is launched, and the generated kernels, which the
    driver compiles for any card, take over."""
    here = {}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: here["is"])
    lib = types.SimpleNamespace(mrlang_lines_archs=lambda: b"86_89")
    monkeypatch.setattr(_runtime, "_fast_lines", lambda: lib)
    cards = {
        (7, 5): False,  # T4
        (8, 0): False,  # A100: an earlier member of the generation
        (8, 6): True,  # A40, RTX 3090
        (8, 9): True,  # RTX 4060
        (9, 0): False,  # H100
        (12, 0): False,  # RTX 5090
    }
    for card_is, runs in cards.items():
        here["is"] = card_is
        assert (_runtime.fast_lines() is lib) == runs
    here["is"] = (12, 1)
    assert _runtime.runs_on_card("75 80 120") and not _runtime.runs_on_card("90 100")
    # Without a card, plans for one are made as before.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _runtime.runs_on_card("86 89")
