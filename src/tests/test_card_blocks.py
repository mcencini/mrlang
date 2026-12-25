"""The blocks of the line kernels, chosen on the card (``_choices.blocks``,
runtime/cuda/lines/support.cu): the card's own code, a thread for a thread, on
the CPU."""

import ctypes
import json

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


def wants(card):
    what, found = (ctypes.c_int * 4)(), []
    while card.mrlang_lines_wants(what):
        found.append(tuple(what))
    return found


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
    (launch,) = wants(card)
    assert launch[:2] == (kind, length)
    for threads, lines in [(32, 1), (64, 4), (96, 2), (128, 8), (256, 16)]:
        given = 0 if kind == MIXED else lines
        assert 0 == card.mrlang_lines_blocks(*launch, threads, given)
        assert torch.equal(drive(card, kind, rows, length, x, w), by_rule)
        side = 3 if kind == MIXED else lines
        # The table's free places have room beside sixteen lines only where it is added.
        free = length // 16 if side == 16 else 0
        assert ran(card)[:2] == (threads, 8 * (length * (side + 2) + free))
    assert wants(card) == []


def test_found_rows_are_no_more_than_places(card):
    """A row keeps where it starts beside the place of its number."""
    x, w = torch.randn(40 * 8, dtype=torch.complex64), torch.rand(40 * 8)
    by_rule = drive(card, INNER, 40, 8, x, w)
    (launch,) = wants(card)
    assert 0 == card.mrlang_lines_blocks(*launch, 64, 16)
    assert torch.equal(drive(card, INNER, 40, 8, x, w), by_rule)
    assert ran(card)[1] == 8 * 8 * (8 + 2)


def test_a_block_has_no_more_threads_than_its_kernel_takes(card):
    x = torch.zeros(4 * 32, dtype=torch.complex64)
    drive(card, INNER, 4, 32, x, torch.ones(4 * 32))
    (launch,) = wants(card)
    assert 0 == card.mrlang_lines_blocks(*launch, 512, 2)
    drive(card, INNER, 4, 32, x, torch.ones(4 * 32))
    assert ran(card)[0] == 384  # cuda_lines.h


def test_what_no_card_takes_is_refused(card):
    launch = STRIDED, 512, 1, 0
    assert card.mrlang_lines_blocks(*launch, 100, 4) == 1
    assert card.mrlang_lines_blocks(*launch, 128, 3) == 1
    assert card.mrlang_lines_blocks(*launch, 128, 16) == 1  # 72 KiB
    assert card.mrlang_lines_blocks(*launch, 128, 8) == 0


def test_launches_are_alike_where_every_processor_has_enough(card):
    card.card_is(1)
    x, w = torch.zeros(300 * 32, dtype=torch.complex64), torch.ones(300 * 32)
    for rows in (3, 2, 70, 300):
        drive(card, STRIDED, rows, 32, x, w)
    assert wants(card) == [(STRIDED, 32, 1, few) for few in (3, 2, 0)]


@pytest.mark.parametrize("kind", [STRIDED, INNER, MIXED])
def test_a_trial_is_of_its_own_launch(kind, card):
    """It asks for no other."""
    count = 3 if kind == MIXED else 1
    for processors, few in [(1, 0), (2, 33), (5, 21)]:
        card.mrlang_lines_blocks_forget()
        card.card_is(processors)
        launch = kind, 32, count, few
        assert 0 == card.mrlang_lines_blocks(*launch, 64, 0 if count > 1 else 2)
        assert 0 == card.mrlang_lines_try(*launch)
        assert ran(card)[0] == 64
        assert wants(card) == []


def choose(card, monkeypatch, best):
    """``_choices.blocks`` where the blocks ``best`` are twice as fast."""
    tried = []

    def seconds(run, device, least=0.0, times=3):
        run()
        threads, shared, _ = ran(card)
        tried.append((threads, shared // (8 * 32) - 2))
        return 1.0 / (1 + sum(a == b for a, b in zip(tried[-1], best, strict=True)))

    monkeypatch.setattr(_choices, "_best", seconds)
    x, w = torch.zeros(40 * 32, dtype=torch.complex64), torch.ones(40 * 32)
    drive(card, STRIDED, 40, 32, x, w)
    _choices.blocks(card, CARD)
    drive(card, STRIDED, 40, 32, x, w)
    return tried, ran(card)


def test_the_fastest_blocks_are_found_and_remembered(card, monkeypatch, tmp_path):
    tried, (threads, shared, _) = choose(card, monkeypatch, (192, 4))
    assert (threads, shared) == (192, 8 * 32 * 6)
    assert len(tried) == 4 + 8  # the rule and 4, 8, 16 lines; then the threads
    kept = json.loads((tmp_path / "wisdom.json").read_text())["winners"]
    assert sorted(e["pick"] for e in kept.values()) == ["0x4", "192x4"]
    # In a new process: read, not tried again.
    card.mrlang_lines_blocks_forget()
    again, (threads, *_) = choose(card, monkeypatch, (64, 8))
    assert again == [] and threads == 192


@pytest.mark.parametrize("takes", ["first", "second"])
def test_the_library_that_ran_is_the_one_tried(takes, monkeypatch):
    """Not the last of all the libraries that are told to forget an event."""

    class Library:
        chooses = True

        def __init__(self, code):
            self.form = lambda *_: code

        def __getattr__(self, name):
            return lambda *_: 0

    first, second = Library(0 if takes == "first" else 1), Library(0)
    callbacks = Library(0)
    callbacks.chooses = False
    monkeypatch.setattr(_runtime, "symbol", lambda *_: "form")
    monkeypatch.setattr(_runtime, "line_libraries", lambda: [first, second, callbacks])
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: Stream)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    asked = []
    monkeypatch.setattr(_choices, "blocks", lambda lib, _: asked.append(lib))
    _runtime._line_kernel("", None, [first, second])()
    assert asked == [first if takes == "first" else second]


def test_the_rule_stays_where_nothing_is_clearly_faster(card, monkeypatch):
    monkeypatch.setattr(_choices, "_best", lambda run, *_, **__: run() or 1.0)
    x, w = torch.zeros(40 * 32, dtype=torch.complex64), torch.ones(40 * 32)
    drive(card, STRIDED, 40, 32, x, w)
    rule = ran(card)
    took = iter([1.0, *[0.98] * 30])
    monkeypatch.setattr(_choices, "_best", lambda run, *_, **__: run() or next(took))
    _choices.blocks(card, CARD)
    drive(card, STRIDED, 40, 32, x, w)
    assert ran(card) == rule


def test_nothing_is_tried_without_wisdom_or_by_hand(card, monkeypatch):
    monkeypatch.setattr(_choices, "_best", None)  # not called
    monkeypatch.setenv("MRLANG_WISDOM", "0")
    x, w = torch.zeros(40 * 32, dtype=torch.complex64), torch.ones(40 * 32)
    drive(card, STRIDED, 40, 32, x, w)
    _choices.blocks(card, CARD)
    assert wants(card) == []
    card.mrlang_lines_blocks_forget()
    card.mrlang_lines_tune(0, 96)
    drive(card, STRIDED, 40, 32, x, w)
    card.mrlang_lines_tune(0, 0)
    assert ran(card)[0] == 96 and wants(card) == []


def test_machine_code_is_used_on_the_cards_it_is_for(monkeypatch):
    """cuFFTDx's kernels are compiled for named cards.  On another one they are
    left out before anything is launched, and the generated kernels, which the
    driver compiles for any card, take over."""
    here = {}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: here["is"])
    lib = type("Library", (), {})()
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
