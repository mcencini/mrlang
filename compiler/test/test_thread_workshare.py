"""Exercise the CPU work-sharing ABI with a real unsigned Clang OpenMP loop."""

import pathlib
import shutil
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
LOOP = r"""
#include <cstdint>
extern "C" void count_items(uint64_t n, unsigned *counts) {
#pragma omp parallel for schedule(static)
    for (uint64_t i=0; i<n; ++i) {
      ++counts[i];
    }
}
"""
HARNESS = r"""
#include "mrlang_runtime.h"
#include <cstdio>
#include <vector>
#include <algorithm>
extern "C" void count_items(uint64_t, unsigned *);
static int thread_id=0, team_size=1, requested=1;
static int tid(){return thread_id;}
static int size(){return team_size;}
static int max_threads(){return requested;}
// Deliberately serialize the team: the first worker steals every remaining
// chunk, and every exhausted worker must see an empty unsigned interval.
static void serial_pool(void(*fn)(void*),void* data,unsigned,unsigned){
  team_size=requested;
  for(thread_id=0;thread_id<team_size;++thread_id) fn(data);
  thread_id=0;team_size=1;
}
int main(){
  mrlang_set_thread_backend((void*)serial_pool,(void*)tid,(void*)size);
  mrlang_set_max_threads((void*)max_threads);
  int fail=0, total=0;
  for(int nthreads: {1,2,3,4,8})
    for(uint64_t n: {0,1,2,3,7,8,9,16,17,31,32,63,128,1001}){
      requested=nthreads;
      std::vector<unsigned> counts(n+2,0);
      count_items(n, counts.data()+1);
      auto bad=std::count_if(counts.begin()+1,counts.end()-1,
                             [](auto x){return x!=1;});
      ++total;
      if(bad||counts.front()||counts.back()){
        ++fail;
        if(fail<5) std::printf("threads=%d n=%llu bad=%td first=%u guards=%u,%u\n",
                              nthreads,(unsigned long long)n,bad,counts[1],
                              counts.front(),counts.back());
      }
    }
  std::printf("%d/%d failed\n",fail,total);
  return fail?1:0;
}
"""


def run(tmp_path):
    loop = tmp_path / "loop.cpp"
    ir = tmp_path / "loop.ll"
    obj = tmp_path / "loop.o"
    harness = tmp_path / "harness.cpp"
    binary = tmp_path / "workshare"
    loop.write_text(LOOP)
    harness.write_text(HARNESS)
    subprocess.run(
        ["clang++", "-O1", "-fopenmp", "-S", "-emit-llvm", str(loop), "-o", str(ir)],
        check=True,
    )
    text = ir.read_text()
    assert "@__kmpc_for_static_init_8u" in text
    ir.write_text(text.replace("@__kmpc_", "@mrlang_kmpc_"))
    subprocess.run(["clang++", "-c", str(ir), "-o", str(obj)], check=True)
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O1",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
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
    result = subprocess.run([str(binary)], text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "0/70 failed"
    return result.stdout.strip()


def test_thread_workshare(tmp_path):
    if not shutil.which("g++") or not shutil.which("clang++"):
        import pytest

        pytest.skip("needs g++, UBSan and Clang OpenMP lowering")
    run(tmp_path)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        print(run(pathlib.Path(work)))
