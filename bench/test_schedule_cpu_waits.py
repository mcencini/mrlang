"""Accounting and controls for the CPU wait experiment."""

import json
from copy import deepcopy

import pytest

from bench.schedule_cpu_waits import DATA, OWNERS, report, validate
from bench.schedule_cpu_waits_build import ROOT, instrument


@pytest.fixture(scope="module")
def rows():
    return [
        json.loads(line) for line in (DATA / "cpu-waits.jsonl").read_text().splitlines()
    ]


def test_insertions():
    header = (ROOT / "runtime/cuda/lines/lines.cuh").read_text()
    edited = instrument(header)
    assert edited.count("cpu_waits::Span") == 2
    assert edited.count("observed.blocked()") == 1
    with pytest.raises(ValueError):
        instrument(header.replace("run.f((size_t)begin, (size_t)end);", ""))
    with pytest.raises(ValueError):
        instrument(header + header)


def test_archive(rows):
    observed = report(rows)
    assert len(observed) == 4
    for result in observed.values():
        assert result["pairs"] == 16
        assert result["passes"]["wait_share"] == 0
        assert result["passes"]["fft_bytes"] == 2 * result["coils"]["fft_bytes"]
        assert result["coils"]["regions"] == 1
        for owner in OWNERS:
            assert 0 < result[owner]["busy_share"] <= 1
    for bad in (
        rows[:-1],
        [rows[1], *rows[1:]],
        [dict(rows[0], runtime="other"), *rows[1:]],
    ):
        with pytest.raises(ValueError):
            report(bad)


@pytest.mark.parametrize(
    "changes",
    [
        dict(ns=True),
        dict(busy_ns=0),
        dict(region_ns=0),
        dict(wait_ns=10**14),
        dict(checks=0),
        dict(stalls=10**14),
        dict(fft_bytes=0),
        dict(transforms=0),
        dict(scratch_requested=0),
        dict(callbacks=0),
    ],
)
def test_bad_counter(rows, changes):
    row = deepcopy(next(r for r in rows if r["probe"]))
    row["runs"]["coils"][0].update(changes)
    with pytest.raises(ValueError):
        validate(row)


def test_require_matching_controls(rows):
    for key in ("errors", "runs", "plans"):
        row = deepcopy(rows[0])
        del row[key]["passes"]
        with pytest.raises(ValueError):
            validate(row)
    row = deepcopy(rows[0])
    for arm in OWNERS:
        row["plans"][arm]["moved_bytes"] += 1
    with pytest.raises(ValueError, match="different control graph"):
        report([row, *rows[1:]])
    altered = [dict(r, library=rows[0]["library"]) for r in rows]
    with pytest.raises(ValueError):
        report(altered)


def test_nested_worker_scope_and_counter_reset(tmp_path):
    import shutil
    import subprocess
    import sys

    cxx = shutil.which("c++")
    if not cxx or not sys.platform.startswith("linux"):
        pytest.skip("needs Linux C++17 and ELF linker wrapping")
    probe = tmp_path / "probe.cpp"
    probe.write_text(
        r"""
#include "schedule_cpu_waits.h"
#include <cassert>
extern "C" int cpu_waits_read(uint64_t *, unsigned);
extern "C" void mrlang_cpu_fft_strided_f32(
    void *, int64_t, const int64_t *, const int64_t *,
    int64_t, int64_t, double, int64_t) {}
extern "C" void *mrlang_take(uint64_t) { return nullptr; }
extern "C" void *__wrap_mrlang_take(uint64_t);
extern "C" void __wrap_mrlang_cpu_fft_strided_f32(
    void *, int64_t, const int64_t *, const int64_t *,
    int64_t, int64_t, double, int64_t);
int main() {
  using namespace cpu_waits;
  uint64_t out[keys];
  assert(cpu_waits_read(out, keys - 1) != 0);
  {
    Span team(false), outer(true), nested(false), inner(true);
    int64_t shape[] = {7, 3};
    __wrap_mrlang_cpu_fft_strided_f32(nullptr, 2, shape, nullptr, 3, 0, 1., 1);
    __wrap_mrlang_take(128);
    Wait fast;
  }
  assert(cpu_waits_read(out, keys) == 0);
  assert(out[regions] == 1 && out[callbacks] == 1);
  assert(out[checks] == 1 && !out[stalls] && !out[wait_ns]);
  assert(out[fft_bytes] == 7 * 3 * 16 && out[transforms] == 1);
  assert(out[scratch_requested] == 128);
  assert(cpu_waits_read(out, keys) == 0);
  for (auto v : out) assert(v == 0);
}
"""
    )
    exe = tmp_path / "probe"
    subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-I",
            ROOT / "bench",
            probe,
            ROOT / "bench/schedule_cpu_waits.cpp",
            "-Wl,--wrap=mrlang_cpu_fft_strided_f32",
            "-Wl,--wrap=mrlang_take",
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], check=True)
