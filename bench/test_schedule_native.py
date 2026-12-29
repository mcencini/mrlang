"""Replay the actual convolution candidate table through the offline search.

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

from bench.schedule_search import search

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


class NativeSchedules(unittest.TestCase):
    def test_sparse_table(self):
        rows = _read("16 0 0 32 1.0\n16 2 1 8 1.5\n2 0 0 16 1.2")
        self.assertEqual(_replay(rows, 7), [])
        self.assertEqual(_replay(rows, 16), [(2, 0, 0), (16, 2, 1)])
        self.assertEqual(_replay(rows, 32, width=1), [(16, 0, 0)])

    def test_native_convolution(self):
        compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
        compiler = compiler or shutil.which("clang++") or shutil.which("cl")
        if not compiler:
            self.skipTest("requires a C++17 compiler")
        headers = Path(__file__).resolve().parents[1] / "runtime" / "common"
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "probe.cpp"
            source.write_text(SOURCE, encoding="utf-8")
            exe = source.with_suffix(".exe" if os.name == "nt" else "")
            if Path(compiler).stem.lower() in ("cl", "clang-cl"):
                flags = ["/std:c++17", "/EHsc", f"/I{headers}", source, f"/Fe{exe}"]
            else:
                flags = ["-std=c++17", "-I", headers, source, "-o", exe]
            subprocess.run([compiler, *flags], check=True, cwd=tmp)
            rows = _read(subprocess.check_output([exe], text=True))

        self.assertGreater(len(rows), 3)
        for cap in {h + d for h, _ in rows.values() for d in (-1, 0)}:
            eligible = {key: t for key, (h, t) in rows.items() if h <= cap}
            self.assertCountEqual(_replay(rows, cap), eligible.keys())
            winner = _replay(rows, cap, width=1)
            if eligible:
                self.assertEqual(eligible[winner[0]], min(eligible.values()))
            else:
                self.assertEqual(winner, [])
