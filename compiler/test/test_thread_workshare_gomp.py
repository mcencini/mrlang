"""Exercise the shared queue on an actual GNU OpenMP team (CPU only)."""

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
LOOP = r"""
#include <cstdint>
extern "C" void count_items(uint64_t n, unsigned *counts) {
#pragma omp parallel for schedule(static)
  for (uint64_t i = 0; i < n; ++i) {
#pragma omp atomic update
    ++counts[i];
  }
}
"""
HARNESS = r"""
#include "mrlang_runtime.h"
#include <omp.h>
#include <algorithm>
#include <cstdio>
#include <vector>
extern "C" void GOMP_parallel(void (*)(void *), void *, unsigned, unsigned);
extern "C" void count_items(uint64_t, unsigned *);
int main() {
  omp_set_dynamic(0);
  mrlang_set_thread_backend((void*)GOMP_parallel, (void*)omp_get_thread_num,
                            (void*)omp_get_num_threads);
  mrlang_set_max_threads((void*)omp_get_max_threads);
  int fail = 0, total = 0;
  for (int repeat = 0; repeat < 8; ++repeat)
    for (int nthreads : {1, 2, 3, 4, 8}) {
      omp_set_num_threads(nthreads);
      int actual = 0;
#pragma omp parallel
      {
#pragma omp single
        actual = omp_get_num_threads();
      }
      if (actual != nthreads) return 2;
      for (uint64_t n : {0, 1, 2, 3, 7, 8, 9, 16, 17, 31, 32, 63, 128, 1001}) {
        std::vector<unsigned> counts(n + 2, 0);
        count_items(n, counts.data() + 1);
        auto bad = std::count_if(counts.begin() + 1, counts.end() - 1,
                                 [](auto x) { return x != 1; });
        ++total;
        if (bad || counts.front() || counts.back()) {
          ++fail;
          if (fail < 5) std::printf("threads=%d n=%llu bad=%td first=%u guards=%u,%u\n",
                                    nthreads, (unsigned long long)n, bad,
                                    counts[1], counts.front(), counts.back());
        }
      }
    }
  std::printf("%d/%d failed\n", fail, total);
  return fail ? 1 : 0;
}
"""


def run(work):
    clang = shutil.which("clang++-18") or shutil.which("clang++")
    gcc = shutil.which("g++")
    loop, ir = work / "loop.cpp", work / "loop.ll"
    obj, harness = work / "loop.o", work / "harness.cpp"
    binary = work / "workshare_gomp"
    loop.write_text(LOOP)
    harness.write_text(HARNESS)
    subprocess.run(
        [clang, "-O1", "-fopenmp", "-S", "-emit-llvm", str(loop), "-o", str(ir)],
        check=True,
    )
    text = ir.read_text()
    assert "@__kmpc_for_static_init_8u" in text
    assert "atomicrmw add" in text  # even the broken mutant is race-free
    ir.write_text(text.replace("@__kmpc_", "@mrlang_kmpc_"))
    subprocess.run([clang, "-c", str(ir), "-o", str(obj)], check=True)
    subprocess.run(
        [
            gcc,
            "-std=c++17",
            "-O1",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            "-fopenmp",
            "-I",
            str(ROOT / "runtime"),
            str(ROOT / "runtime/cpu/threads.cpp"),
            str(harness),
            str(obj),
            "-o",
            str(binary),
        ],
        check=True,
    )
    result = subprocess.run(
        [str(binary)],
        env=os.environ | {"OMP_THREAD_LIMIT": "8", "OMP_DYNAMIC": "FALSE"},
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "0/560 failed"
    return result.stdout.strip()


def test_thread_workshare_gomp(tmp_path):
    if (
        sys.platform != "linux"
        or not shutil.which("g++")
        or not (shutil.which("clang++-18") or shutil.which("clang++"))
    ):
        import pytest

        pytest.skip("needs Linux, GNU OpenMP/UBSan and Clang OpenMP lowering")
    run(tmp_path)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        print(run(pathlib.Path(work)))
