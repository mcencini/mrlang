"""Compare fresh builds and CPU planning on two commits of compose.h.

Run python -m bench.schedule_budget 347547b8 HEAD > report.json
Add --enumerate to ask the second commit for all plans. Measures a standalone
probe executable, not the size or build time of a shipped runtime library.
Use a quiet host, a direct GNU-compatible C++ compiler and trusted commits.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

PRODUCTS = r"""
#include "compose.h"
#include <iterator>
#include <numeric>
#include <iostream>
using namespace mrlang::compose;

template <class Visit> void products(Visit visit) {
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
      visit(axes, mask, product);
    }
  }
}
"""

PROBE = (
    PRODUCTS
    + r"""
#include <chrono>
#include <cstdlib>

int main() {
  Limits limits{};
  products([&](int axes, int mask, const Factor *product) {
    auto run = [&]() {
#ifdef LIST_PLANS
      const auto all = plans(product, 3, limits);
      if (all.empty() || !all.front().chosen)
        std::abort();
      return all.size();
#else
      const auto p = plan(product, 3, limits);
      if (!p.good)
        std::abort();
      return p.parts.size();
#endif
    };
    volatile size_t result = run();
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    for (int i = 0; i < 10; ++i)
      result = run();
    const auto elapsed = Clock::now() - start;
    std::cout << axes << '-' << mask << ' '
              << std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()
              << '\n';
  });
}
"""
)

ROOT = Path(__file__).resolve().parents[1]
FLAGS = ["-O2", "-DNDEBUG", "-std=c++17"]


def summarize(before, after):
    """Report median paired ratios, with spread across build rounds."""
    if not before or len(before) != len(after):
        raise ValueError("need paired rounds")

    def metrics(record):
        if record["plan_ns"].keys() != before[0]["plan_ns"].keys():
            raise ValueError("unmatched workloads")
        values = sorted(record["plan_ns"].values())
        return dict(
            bytes=record["bytes"],
            build_s=record["build_s"],
            median_ns=statistics.median(values),
            p95_ns=values[math.ceil(0.95 * len(values)) - 1],
        )

    left = list(map(metrics, before))
    right = list(map(metrics, after))
    report = {}
    for key in left[0]:
        ratios = [b[key] / a[key] for a, b in zip(left, right, strict=True)]
        report[key] = dict(
            before=statistics.median(r[key] for r in left),
            after=statistics.median(r[key] for r in right),
            ratio=statistics.median(ratios),
            minimum_ratio=min(ratios),
            maximum_ratio=max(ratios),
        )
    return report


def _build(compiler, variant):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "compose.h").write_bytes(variant["header"])
        (path / "probe.cpp").write_text(PROBE, encoding="utf-8")
        cmd = [compiler, *variant["flags"], "probe.cpp", "-o", "probe"]
        start = time.perf_counter()
        subprocess.run(
            cmd, cwd=path, check=True, env={**os.environ, "CCACHE_DISABLE": "1"}
        )
        seconds = time.perf_counter() - start
        exe = path / "probe"
        output = subprocess.check_output([exe], text=True)
        rows = [line.split() for line in output.splitlines()]
        samples = {case: int(total) / 10 for case, total in rows}
        if len(samples) != 56 or min(samples.values()) <= 0:
            raise ValueError("incomplete or invalid timing")
        return dict(
            bytes=exe.stat().st_size,
            sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
            build_s=seconds,
            plan_ns=samples,
        )


def _variant(ref, listing=False):
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", ref + "^{commit}"],
        cwd=ROOT,
        text=True,
    ).strip()
    header = subprocess.check_output(
        ["git", "show", revision + ":runtime/common/compose.h"],
        cwd=ROOT,
    )
    return dict(
        revision=revision,
        header=header,
        header_sha256=hashlib.sha256(header).hexdigest(),
        flags=FLAGS + (["-DLIST_PLANS"] if listing else []),
        rounds=[],
    )


def measure(before, after, *, pairs, listing):
    compiler = shutil.which(os.environ.get("CXX") or "c++")
    if not compiler or pairs < 2:
        raise ValueError("need a C++17 compiler and at least two pairs")
    variants = [_variant(before), _variant(after, listing)]
    for i in range(pairs):
        for v in reversed(variants) if i % 2 else variants:
            v["rounds"].append(_build(compiler, v))
    for v in variants:
        del v["header"]
    return dict(
        platform=platform.platform(),
        affinity=(
            sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None
        ),
        compiler=compiler,
        version=subprocess.check_output([compiler, "--version"], text=True),
        source_sha256=hashlib.sha256(PROBE.encode()).hexdigest(),
        variants=variants,
        summary=summarize(*(v["rounds"] for v in variants)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--enumerate", action="store_true")
    parser.add_argument("--pairs", type=int, default=3)
    args = parser.parse_args()
    print(
        json.dumps(
            measure(args.before, args.after, pairs=args.pairs, listing=args.enumerate),
            indent=2,
        )
    )
