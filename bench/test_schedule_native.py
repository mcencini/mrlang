"""Replay native convolution and general pass candidates through the offline search.

The score of a prefix here is the minimum over its known completions. This is
an oracle check of enumeration and pruning, not a practical cost estimate.
The cap tests held bytes alone, not the solver policy in schedules::best.
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from bench.schedule_search import retention, search

SOURCE = r"""
#include <iomanip>
#include <iostream>
#include "machines.h"
#include "schedules.h"

int main() {
  using namespace mrlang;
  const auto m = machines::scaled(machines::CARDS.at(0).raw, machines::CARD_REACHED);
  schedules::Case c;
  c.coils = 4;
  c.rank = 4;
  c.spatial = {192, 192, 192};
  c.longer = {384, 384, 384};
  c.whole = {false, false, false};
  c.fast = {1, 0, 1, 0};
  c.storage = 2;
  for (const auto& s : schedules::found(c, m))
    std::cout << int(s.way) << ' ' << s.splits << ' ' << s.slots << ' '
              << s.held << ' ' << std::setprecision(17) << s.seconds << '\n';
}
"""


def _read(table):
    rows = {}
    for line in table.splitlines():
        way, splits, slots, held, seconds = line.split()
        key = (int(way), int(splits), int(slots))
        if key in rows:
            raise ValueError("schedule identity needs more fields")
        rows[key] = (int(held), float(seconds))
    return rows


def _replay(rows, cap, width=None):
    axes = {
        name: sorted({key[i] for key in rows})
        for i, name in enumerate(("way", "splits", "slots"))
    }
    bound = {}
    for key, (held, seconds) in rows.items():
        if held <= cap:
            for length in range(1, len(key) + 1):
                prefix = key[:length]
                bound[prefix] = min(seconds, bound.get(prefix, seconds))
    plans = search(
        axes,
        lambda s: bound[tuple(s.values())],
        legal=lambda s: tuple(s.values()) in bound,
        width=width,
    )
    return [tuple(plan.values()) for plan in plans]


def _probe(unit):
    compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    compiler = compiler or shutil.which("clang++") or shutil.which("cl")
    if not compiler:
        raise unittest.SkipTest("requires a C++17 compiler")
    headers = Path(__file__).resolve().parents[1] / "runtime" / "common"
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "probe.cpp"
        source.write_text(unit, encoding="utf-8")
        exe = source.with_suffix(".exe" if os.name == "nt" else "")
        if Path(compiler).stem.lower() in ("cl", "clang-cl"):
            flags = ["/std:c++17", "/EHsc", f"/I{headers}", source, f"/Fe{exe}"]
        else:
            flags = ["-std=c++17", "-I", headers, source, "-o", exe]
        subprocess.run([compiler, *flags], check=True, cwd=tmp)
        return subprocess.check_output([exe], text=True)


class NativeSchedules(unittest.TestCase):
    def test_sparse_table(self):
        rows = _read("16 0 0 32 1.0\n16 2 1 8 1.5\n2 0 0 16 1.2")
        self.assertEqual(_replay(rows, 7), [])
        self.assertEqual(_replay(rows, 16), [(2, 0, 0), (16, 2, 1)])
        self.assertEqual(_replay(rows, 32, width=1), [(16, 0, 0)])

    def test_native_convolution(self):
        rows = _read(_probe(SOURCE))

        self.assertGreater(len(rows), 3)
        for cap in {h + d for h, _ in rows.values() for d in (-1, 0)}:
            eligible = {key: t for key, (h, t) in rows.items() if h <= cap}
            self.assertCountEqual(_replay(rows, cap), eligible.keys())
            winner = _replay(rows, cap, width=1)
            if eligible:
                self.assertEqual(eligible[winner[0]], min(eligible.values()))
            else:
                self.assertEqual(winner, [])


# Enumerate small F^H W F products under permissive synthetic limits.
# Axis bits describe transforms and zero weight strides respectively.
PRODUCTS = r"""
#include "compose.h"
#include <iterator>
#include <numeric>
#include <iostream>
using namespace mrlang::compose;

int main() {
  Limits limits{64, 4, nullptr, nullptr, any_cut, true, true, true};
  static float weights[8 * 12 * 10];
  std::iota(std::begin(weights), std::end(weights), 1.0f);
  for (int axes = 1; axes <= 7; ++axes) {
    Factor f{};
    f.in_rank = f.out_rank = 3;
    Triple grid{8, 12, 10};
    for (int k = 0; k < 3; ++k) {
      f.in[k] = f.out[k] = grid[k];
      f.axes[k] = (axes >> k) & 1;
    }
    Factor w = f;
    f.kind = Factor::TRANSFORM;
    w.kind = Factor::WEIGHTS;
    w.type = REALS;
    w.data = reinterpret_cast<const char *>(weights);
    Factor b = f;
    b.adjoint = 1;
    for (int mask = 0; mask < 8; ++mask) {
      w.strides[0] = mask & 1 ? 0 : 120;
      w.strides[1] = mask & 2 ? 0 : 10;
      w.strides[2] = mask & 4 ? 0 : 1;
      Factor product[] = {f, w, b};
      for (const auto& c : plans(product, 3, limits)) {
        if (c.state != Candidate::ELIGIBLE)
          continue;
        const Plan& p = c.plan;
        std::cout << axes << '-' << mask << '\t' << c.chosen << '\t'
                  << moved(p) << '\t' << p.work * 8 << '\t' << c.name
                  << "\taxes=" << p.axes;
        for (const auto& part : p.parts)
          for (const auto& pass : part.passes)
            std::cout << ' ' << pass.kind << '/' << pass.axis;
        std::cout << '\n';
      }
    }
  }
}
"""


def _products():
    cases = {}
    for line in _probe(PRODUCTS).splitlines():
        case, chosen, moved, work, name, features = line.split("\t")
        cases.setdefault(case, []).append(
            dict(
                name=name,
                state="eligible",
                chosen=bool(int(chosen)),
                moved_bytes=int(moved),
                work_bytes=int(work),
                features=features.split(),
            )
        )
    return cases


def _study(rows, width):
    return {
        policy: retention(
            rows,
            fallback=rows[0]["name"],
            width=width,
            policy=policy,
            score=lambda r: r["moved_bytes"],
            structure=lambda r: r["features"],
            pressure={"work_bytes": [0]},
        )
        for policy in ("rank", "greedy", "exact")
    }


class NativeProducts(unittest.TestCase):
    def test_retention(self):
        cases = _products()
        self.assertEqual(len(cases), 56)
        improved = 0
        for rows in cases.values():
            self.assertTrue(rows[0]["chosen"])
            names = {r["name"] for r in rows}
            for width in range(1, len(rows) + 1):
                study = _study(rows, width)
                for result in study.values():
                    kept = result["retained"]
                    self.assertEqual(len(set(kept)), width)
                    self.assertEqual(kept[0], rows[0]["name"])
                    self.assertLessEqual(set(kept), names)
                    self.assertLessEqual(result["covered"], study["exact"]["covered"])
                improved += study["greedy"]["covered"] > study["rank"]["covered"]
            self.assertEqual(study["greedy"]["covered"], study["greedy"]["available"])
        self.assertGreater(improved, 0)
