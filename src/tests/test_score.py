"""What runtime/common/score.h counts for the plans of a product, and the time it
gives them on a card."""

import ctypes
import subprocess

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang._linop import FFT, Multiply
from test_composed import _checked, drawn

UNIT = """
#include "common/machines.h"
#include "common/score.h"
using namespace mrlang;
static std::vector<compose::Candidate> found;
static bool any_length(int64_t n, int) { return n < 4096; }
static bool any_group(int64_t, int64_t, int) { return true; }
static int64_t eight(int64_t, int) { return 8; }
static std::vector<counts::Pass> passes;
extern "C" {
void *mrlang_lines_any(const compose::Factor *f, int64_t n, int64_t *,
                       const char **why) {
  found.clear();
  const compose::Limits limits{16,      4,     any_length, any_group,
                               nullptr, false, false,      true};
  for (auto &c : compose::plans(f, n, limits))
    if (c.state == compose::Candidate::ELIGIBLE)
      found.push_back(c);
  *why = "looked at";
  return nullptr;
}
int mrlang_lines_any_run() { return 1; }
void mrlang_lines_any_given() {}
void mrlang_lines_any_images() {}
void mrlang_lines_any_apart() {}
void mrlang_lines_any_drop(void *) {}
const char *name(int k) { return found[size_t(k)].name.c_str(); }
int many() { return int(found.size()); }
double images(int k) { return double(compose::moved(found[size_t(k)].plan)); }
// How many passes a plan has, with up to `items` parts a launch or planes in one: 1, or
// the columns of a block.
int count(int k, int items, int in_planes, double processors) {
  const auto &plan = found[size_t(k)].plan;
  const score::Room room{processors, 1024, eight};
  if (in_planes) {
    const size_t columns = in_planes > 1 ? size_t(in_planes) : 0;
    const auto all = score::in_planes(plan, compose::planes(plan), room, columns);
    if (!all)
      return -1;
    passes = *all;
  } else {
    passes = score::launches(plan, compose::groups(plan, items), room);
  }
  return int(passes.size());
}
double fill_on(int shared, int optin, int reserved, int blocks) {
  score::Room room{16, double(reserved), eight};
  room.capacity = {shared, optin, blocks};
  return score::filled(16, 32 * 1024, room);
}
int planes_on(int k, int shared, int optin, int blocks) {
  const auto &plan = found[size_t(k)].plan;
  score::Room room{84, 1024, eight};
  room.capacity = {shared, optin, blocks};
  auto all = score::in_planes(plan, compose::planes(plan), room, 16);
  if (!all) return -1;
  passes = *all;
  return int(passes.size());
}
double total(int what) {
  double all = 0;
  for (const auto &p : passes)
    all += what == 0 ? p.moved
           : what == 1 ? p.again
           : what == 2 ? p.work : p.fill;
  return all;
}
double seconds() {
  const auto m = machines::scaled(machines::CARDS[0].raw, machines::CARD_REACHED);
  return card::seconds(passes, m);
}
}
"""

pytestmark = pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++")
MOVED, AGAIN, WORK, FILL = range(4)


@pytest.fixture(scope="module")
def score(tmp_path_factory):
    out = tmp_path_factory.mktemp("score")
    (out / "score.cpp").write_text(UNIT)
    how = ["-O1", "-std=c++17", "-fPIC", "-shared", f"-I{card_on_host.RUNTIME}"]
    how += card_on_host.LOADABLE
    built = out / "score.so"
    subprocess.run(
        [card_on_host.COMPILER, *how, out / "score.cpp", "-o", built], check=True
    )
    lib = ctypes.CDLL(str(built))
    lib.images.restype = lib.total.restype = lib.seconds.restype = ctypes.c_double
    lib.fill_on.restype = ctypes.c_double
    lib.name.restype = ctypes.c_char_p
    lib.count.argtypes = [ctypes.c_int] * 3 + [ctypes.c_double]
    return lib


def _look(lib, monkeypatch, factors, seed=0):
    return _checked(seed, lib, monkeypatch, factors=factors) == "looked at"


def _alike(coils, n):
    """C^H F^H M F C with a transform along the last two axes."""
    whole = (coils, *n)
    C = mr.Coils(torch.randn(whole, dtype=torch.complex64), n)
    F = FFT(whole, (2, 3))
    M = Multiply(torch.rand(*n).to(torch.complex64), whole)
    return [C, F, M, F.H, C.H]


def _whole(lib) -> int:
    """The plan whose parts are whole coil images, with one trip along the rows."""
    names = [lib.name(k).decode() for k in range(lib.many())]
    return next(k for k, s in enumerate(names) if s[:2] == "3d" and " inner " in s)


def test_every_plan_has_a_time_and_counts_at_least_its_images(score, monkeypatch):
    looked = 0
    for seed in range(150):
        if not _look(score, monkeypatch, drawn(seed, 12), seed):
            continue
        for k in range(score.many()):
            looked += 1
            assert score.count(k, 1, 0, 0) > 0
            # Weights come on top, but a table names some places alone, and a matrix may
            # read all that it takes from one image.
            if not any(
                some in score.name(k).decode()
                for some in ("pick", "fold", "matrix", "<", ">")
            ):
                assert score.total(MOVED) >= score.images(k)
            # A part alone finds nothing in the cache.
            assert score.total(AGAIN) == 0
            assert 0 < score.seconds() < 1
    assert looked > 100


def test_coils_of_a_launch_bring_the_image_once(score, monkeypatch):
    n = (4, 32, 48)
    assert _look(score, monkeypatch, _alike(8, n))
    k = _whole(score)
    score.count(k, 1, 0, 0)
    alone, work = score.total(MOVED), score.total(WORK)
    score.count(k, 64, 0, 0)
    assert score.total(WORK) == work  # as many transforms
    assert score.total(MOVED) + score.total(AGAIN) <= alone
    # The image for seven coils, and their sum, read and written: 3 x 7 images.
    image = 8 * n[0] * n[1] * n[2]
    assert alone - score.total(MOVED) >= 3 * 7 * image


def test_planes_in_one_launch_move_less(score, monkeypatch):
    assert _look(score, monkeypatch, _alike(4, (64, 64, 64)))
    k = _whole(score)
    n = score.count(k, 64, 0, 84)
    launches = score.total(MOVED)
    assert n == 3
    assert score.count(k, 64, 1, 4) == 1
    assert score.total(MOVED) < 0.5 * launches


def test_a_block_waits_alone_as_beside_another(score, monkeypatch):
    """Sixteen columns of 192 leave a processor no shared memory for a second block, and
    what it could do meanwhile is lost: the same slices at once take twice the work."""
    assert _look(score, monkeypatch, _alike(8, (12, 192, 192)))
    k = _whole(score)
    work, seconds = {}, {}
    for columns in (16, 8):
        assert score.count(k, 1, columns, 84) == 1
        work[columns], seconds[columns] = score.total(WORK), score.seconds()
    assert work[16] == pytest.approx(2 * work[8], rel=0.1)
    assert seconds[16] > 1.3 * seconds[8]


def test_what_is_not_known_is_no_number(score, monkeypatch):
    """Without the number of processors there is no time for planes that share them,
    and a launch is taken to fill the card."""
    assert _look(score, monkeypatch, _alike(4, (4, 32, 32)))
    assert score.count(0, 64, 1, 0) == -1
    n = score.count(0, 1, 0, 0)
    assert score.total(FILL) == n
    full = score.seconds()
    assert score.count(0, 1, 0, 1000) == n
    assert score.total(FILL) < n
    assert score.seconds() > full  # a small launch on a large card


def test_target_capacity_changes_fill_and_plane_work(score, monkeypatch):
    assert score.fill_on(64 << 10, 48 << 10, 0, 16) == 0.5
    assert score.fill_on(64 << 10, 48 << 10, 1024, 16) == 1
    assert score.fill_on(164 << 10, 96 << 10, 1024, 16) == 0.25
    assert score.fill_on(228 << 10, 96 << 10, 0, 2) == 0.5
    assert _look(score, monkeypatch, _alike(8, (12, 192, 192)))
    k = _whole(score)
    assert score.planes_on(k, 164 << 10, 48 << 10, 16) == -1
    assert score.planes_on(k, 100 << 10, 99 << 10, 16) == 1
    one = score.total(WORK)
    assert score.planes_on(k, 164 << 10, 99 << 10, 16) == 1
    assert score.total(WORK) < 0.75 * one
    assert score.planes_on(k, 164 << 10, 99 << 10, 1) == 1
    assert score.total(WORK) == one
