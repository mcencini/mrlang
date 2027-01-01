"""Every way through a product that runtime/common/compose.h knows: names,
reasons, and one of them taken by its name."""

import ctypes
import re
import subprocess
import types

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang._linop import FFT, Multiply, Pad
from test_composed import _checked, drawn

UNIT = """
#include "common/compose.h"
using namespace mrlang::compose;
static std::vector<Factor> given;
static std::vector<Candidate> found;
static Limits limits;
static bool short_ones(int64_t n, int) { return n <= 64; }
static bool few(int64_t n, int64_t images, int) { return n * images <= 512; }
extern "C" {
// A processor's limits, a card's, or those of a machine with fewer kernels.
void of(int which) {
  if (which == 0) limits = {64, 4, short_ones, few, nullptr, true, true};
  if (which == 0) limits.made = true;
  if (which == 1) limits = {64, 4, short_ones, few, any_cut, false, false, true};
  if (which == 1) limits.made = limits.halves = limits.groups = limits.orders = true;
  if (which == 2) limits = {4, 1, short_ones, nullptr, nullptr};
}
void *mrlang_lines_any(const Factor *f, int64_t count, int64_t *, const char **why) {
  given.assign(f, f + count);
  found = plans(f, count, limits);
  *why = "looked at";
  return nullptr;
}
int mrlang_lines_any_run() { return 1; }
void mrlang_lines_any_given() {}
void mrlang_lines_any_images() {}
void mrlang_lines_any_apart() {}
void mrlang_lines_any_drop(void *) {}
int many() { return int(found.size()); }
int state(int k) { return found[size_t(k)].state; }
int chosen(int k) { return found[size_t(k)].chosen; }
const char *name(int k) { return found[size_t(k)].name.c_str(); }
const char *reason(int k) { return found[size_t(k)].plan.why; }
int64_t bytes(int k) { return moved(found[size_t(k)].plan); }
// 1: the k-th is the plan made by the rules, 2: it is the one its name gives.
int which(int k) {
  const Candidate &c = found[size_t(k)];
  const int64_t count = int64_t(given.size());
  const Plan a = plan(given.data(), count, limits),
             b = plan(given.data(), count, limits, c.name);
  return (a.good && detail::same(c.plan, a) ? 1 : 0) +
         (b.good && detail::same(c.plan, b) ? 2 : 0);
}
const char *asked(const char *name) {
  static Plan p;
  p = plan(given.data(), int64_t(given.size()), limits, std::string(name));
  return p.good ? "" : p.why;
}
// Transforms by themselves, each from one image to one of the output, that others may
// have written to: 100 for each part of a group and 1 for each time (`beside`).
void joined(const int64_t *from, const int64_t *by, const int64_t *to, int count,
            int *sizes) {
  Plan some;
  some.outputs = count;
  for (int i = 0; i < count; ++i) {
    Pass p;
    p.kind = Pass::LINE, p.axis = 1, p.length = 4;
    p.load.array = Place::INPUT, p.store.array = Place::OUTPUT;
    p.load.image = from[i], p.store.image = to[i];
    const auto *at = reinterpret_cast<const char *>(8 * (by[i] + 1));
    p.load.weights.push_back({at, {0, 0, 1}});
    p.store.adds = std::count(to, to + i, to[i]) > 0;
    some.parts.emplace_back();
    some.parts.back().passes = {p};
  }
  for (const Group &g : beside(some, groups(some, count), count))
    *sizes++ = int(100 * g.items + g.times);
}
}
"""
ELIGIBLE, NOT_REPRESENTABLE, NOT_COMPILED = range(3)

pytestmark = pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++")


@pytest.fixture(scope="module")
def planner(tmp_path_factory):
    out = tmp_path_factory.mktemp("plans")
    (out / "plans.cpp").write_text(UNIT)
    how = ["-O1", "-std=c++17", "-fPIC", "-shared", f"-I{card_on_host.RUNTIME}"]
    how += card_on_host.LOADABLE
    built = out / "plans.so"
    subprocess.run(
        [card_on_host.COMPILER, *how, out / "plans.cpp", "-o", built], check=True
    )
    lib = ctypes.CDLL(str(built))
    lib.name.restype = lib.reason.restype = lib.asked.restype = ctypes.c_char_p
    lib.bytes.restype = ctypes.c_int64
    return lib


@pytest.mark.parametrize(
    "read, weights, written, sizes",
    [
        ((0, 1, 2, 3), (0, 1, 2, 3), (0, 0, 1, 1), [202]),
        ((0, 1, 0, 1), (0, 1, 2, 3), (0, 0, 1, 1), [202]),
        # Other steps within the second group, of the images and of the weights.
        ((0, 1, 2, 4), (0, 1, 2, 3), (0, 0, 1, 1), [201, 201]),
        ((0, 1, 2, 3), (0, 1, 2, 4), (0, 0, 1, 1), [201, 201]),
        ((0, 1, 2, 3, 5, 6), (0,) * 6, (0, 0, 1, 1, 2, 2), [202, 201]),
        ((0, 1, 2, 3), (0, 1, 2, 3), (0, 0, 0, 0), [401]),
        ((0, 1, 2, 3), (0, 1, 2, 3), (0, 1, 2, 3), [401]),
        # All with images of their own, and one of two groups.
        ((0, 1, 0, 1), (0, 1, 2, 3), (0, 1, 2, 3), [202]),
        ((0, 1, 0, 1), (0, 1, 2, 3), (0, 1, 1, 2), [201, 201]),
    ],
)
def test_groups_are_one_launch_where_all_steps_are_even(
    planner, read, weights, written, sizes
):
    many = len(read)
    got = (ctypes.c_int * many)()
    given = ((ctypes.c_int64 * many)(*v) for v in (read, weights, written))
    planner.joined(*given, many, got)
    assert [n for n in got if n] == sizes


def _plans(lib, monkeypatch, which, factors=None, seed=0):
    """What is listed for a product, by ``of``'s limits."""
    lib.of(which)
    why = _checked(seed, lib, monkeypatch, factors=factors)
    if why != "looked at":
        return []
    return [
        types.SimpleNamespace(
            at=k,
            state=lib.state(k),
            chosen=bool(lib.chosen(k)),
            name=lib.name(k).decode(),
            why=lib.reason(k).decode(),
            bytes=lib.bytes(k),
        )
        for k in range(lib.many())
    ]


def _normal(coils=2, n=(8, 12, 10)):
    """C^H F^H M F C, in the order of application."""
    whole = (coils, *n)
    C = mr.Coils(torch.randn(whole, dtype=torch.complex64), n)
    F = FFT(whole, (1, 2, 3))
    M = Multiply(torch.rand(*n).to(torch.complex64), whole)
    return [C, F, M, F.H, C.H]


@pytest.mark.parametrize("which", [0, 1, 2])
def test_the_plan_by_the_rules_leads_the_list_and_every_name_gives_its_plan(
    planner, monkeypatch, which
):
    several = 0
    for seed in range(120):
        found = _plans(planner, monkeypatch, which, drawn(seed, 12), seed)
        if not found:
            continue
        run = [c for c in found if c.state == ELIGIBLE]
        chosen = [c.at for c in found if c.chosen]
        assert chosen == ([0] if run else []), seed
        assert not run or planner.which(0) == 3, seed
        assert len({c.name for c in run}) == len(run), (seed, run)
        for c in run:
            assert planner.asked(c.name.encode()) == b"", (seed, c)
            assert planner.which(c.at) & 2, (seed, c)
            assert not c.why
        taken = {c.name for c in run}
        for c in found:
            if c.state != ELIGIBLE:
                assert c.why and c.name not in taken, (seed, c)
            assert bool(c.name) == (c.state != NOT_REPRESENTABLE)
        several += len(run) > 1
    assert several > 20


def test_ways_through_a_volume_of_coils(planner, monkeypatch):
    """Three trips, or five passes: with a card's kernels both can run, and a
    processor is told that the three trips lack a kernel, by the same name."""
    card = _plans(planner, monkeypatch, 1, _normal())
    three = next(c for c in card if "turn" in c.name)
    five = next(c for c in card if "inner" in c.name)
    assert three.chosen and three.state == five.state == ELIGIBLE
    assert three.bytes < five.bytes
    processor = _plans(planner, monkeypatch, 0, _normal())
    assert "inner" in processor[0].name
    lacks = next(c for c in processor if c.name == three.name)
    assert (lacks.state, lacks.why) == (NOT_COMPILED, "three trips through a volume")
    assert planner.asked(three.name.encode()) == b"three trips through a volume"
    assert planner.asked(five.name.encode()) == b""


def test_the_transforms_along_the_outer_axes_go_in_either_order(planner, monkeypatch):
    """So that the pass with the maps can go along rows, not planes, of a volume: one
    way with either order beside each other, with as many bytes, and only on a card."""
    n, whole = (8, 12, 10), (2, 8, 12, 10)
    C = mr.Coils(torch.randn(whole, dtype=torch.complex64), n)
    outer = FFT(whole, (1, 2))
    w = Multiply(torch.rand(*n).to(torch.complex64), whole)
    line = r"line([01])\(1\|0\) line([01])\(0\|1\)"
    for which, orders in (0, [("0", "1")]), (1, [("0", "1"), ("1", "0")]):
        found = _plans(planner, monkeypatch, which, [C, outer, w])
        run = [c for c in found if c.state == ELIGIBLE and c.name.startswith("3d")]
        got = {m.groups(): c for c in run if (m := re.search(line, c.name))}
        assert sorted(got) == orders and got["0", "1"].chosen
        assert len({c.bytes for c in got.values()}) == 1
    # There and back, both ways round alike: they still meet in one pass.
    found = _plans(planner, monkeypatch, 1, [C, outer, w, outer.H, C.H])
    names = [c.name for c in found if c.state == ELIGIBLE]
    for a, b in ((0, 1), (1, 0)):
        assert any(f"line{a}(1|0) round{b} line{a}(0|1)" in name for name in names)
    # A weight between the two keeps them where they are.
    v = Multiply(torch.rand(*n).to(torch.complex64), whole)
    apart = [C, FFT(whole, (1,)), v, FFT(whole, (2,))]
    names = [c.name for c in _plans(planner, monkeypatch, 1, apart)]
    assert names and not any(re.search("line1.*line0", name) for name in names)


def test_the_transform_along_the_last_axis_goes_beside_the_image_too(
    planner, monkeypatch
):
    """Its pass then has the maps, whichever way the outer two go: with as many bytes,
    not by the rules, and not where a weight keeps the transforms apart."""
    n, whole = (8, 12, 10), (2, 8, 12, 10)
    C = mr.Coils(torch.randn(whole, dtype=torch.complex64), n)
    F = FFT(whole, (1, 2, 3))
    w = Multiply(torch.rand(*n).to(torch.complex64), whole)
    line = r"line(\d)(?:\(\d\|\d\))?"

    def orders(which, *factors):
        found = _plans(planner, monkeypatch, which, factors)
        run = [c for c in found if c.state == ELIGIBLE and c.name.startswith("3d")]
        got = {}
        for c in run:
            if len(axes := re.findall(line, c.name)) == 3 and "inner" not in c.name:
                got.setdefault("".join(axes), c)
        return got

    for factors, rules, more in (
        ([C, F, w], "012", {"102", "201", "210"}),
        ([w, F.H, C.H], "210", {"201", "102", "012"}),
    ):
        assert set(orders(0, *factors)) == {rules}
        got = orders(1, *factors)
        assert set(got) == {rules} | more and got[rules].chosen
        assert len({c.bytes for c in got.values()}) == 1
    v = Multiply(torch.rand(*n).to(torch.complex64), whole)
    apart = orders(1, C, FFT(whole, (1, 2)), v, FFT(whole, (3,)))
    assert apart and all(axes.endswith("2") for axes in apart)


def test_no_plan_has_a_part_for_every_row(planner, monkeypatch):
    """Maps alone keep nothing between passes: more parts are only more launches."""
    maps = [mr.Coils(torch.ones(2, 6, 8, 4, dtype=torch.complex64), (6, 8, 4))]
    for which, most in (0, "2d 12*["), (1, "3d 2*["):
        found = [c.name for c in _plans(planner, monkeypatch, which, maps) if c.name]
        assert found[0].startswith("3d 2*[")
        assert any(name.startswith(most) for name in found)
        assert not any(name.startswith("1d") for name in found)
    assert not any(name.startswith("2d") for name in found)
    # Where a sum over slices is kept between the passes, planes may be parts too.
    w = Multiply(torch.ones(3, 1, 6, 1, dtype=torch.complex64), (2, 6, 4))
    found = [c.name for c in _plans(planner, monkeypatch, 1, [w.H, w]) if c.name]
    assert found and not any(name.startswith("1d") for name in found)


def test_a_length_without_a_kernel_is_told_from_a_product_without_a_plan(
    planner, monkeypatch
):
    found = _plans(planner, monkeypatch, 0, _normal(n=(8, 12, 80)))
    assert found
    assert {c.state for c in found} == {NOT_COMPILED}
    assert {c.why for c in found} == {"a length that the transform does not take"}
    assert not any(c.chosen for c in found)
    # No kernel would help zeros around an image that then goes round.
    fill = Pad((2, 6, 4), (2, 8, 4))
    (none,) = _plans(planner, monkeypatch, 0, [fill, mr.Roll((2, 8, 4), 1, 1)])
    assert (none.state, none.why) == (
        NOT_REPRESENTABLE,
        "a part of an image that goes round",
    )
    assert planner.asked(b"1d [line2]") == b"no plan of that name"
