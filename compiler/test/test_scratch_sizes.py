"""Checked scratch allocator byte sizes, without making enormous allocations.

Compile the actual CPU runtime, with test-only Linux linker wrappers for the
two system allocation entry points. Invalid requests must return nullptr before
either entry point is called and without evicting valid cached blocks.
"""

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]

CHECK = r"""
#include "mrlang_runtime.h"
#include <cassert>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

static bool deny_allocations = false;
static unsigned attempts = 0;

// The wrappers let ordinary allocations run. During boundary checks they
// refuse allocation and count requests: no large or wrapped buffer is written.
extern "C" void *__real_malloc(size_t size);
extern "C" int __real_posix_memalign(void **p, size_t align, size_t size);

extern "C" void *__wrap_malloc(size_t size) {
  ++attempts;
  return deny_allocations ? nullptr : __real_malloc(size);
}

extern "C" int __wrap_posix_memalign(void **p, size_t align, size_t size) {
  ++attempts;
  return deny_allocations ? ENOMEM : __real_posix_memalign(p, align, size);
}

int main() {
  // What the block says of itself, and the way to the border of a cache line.
  constexpr uint64_t header = 64 + 64;
  constexpr uint64_t limit = std::numeric_limits<size_t>::max();
  constexpr uint64_t big = 256 * 1024;
  mrlang_give_back();
  const uint64_t old_budget = mrlang_keep_at_most(0);

  // The documented C ABI still permits zero, normal small blocks, blocks
  // around the cache threshold, and the large-block allocation path.
  const uint64_t ordinary[] = {
      0, 1, 16, 63, 64, 65, 4096,
      big - header - 1, big - header, big - header + 1,
      4 * 1024 * 1024
  };
  for (uint64_t bytes : ordinary) {
    void *p = mrlang_take(bytes);
    assert(p != nullptr);
    if (bytes != 0) {
      auto *data = static_cast<volatile unsigned char *>(p);
      data[0] = 1;
      data[bytes - 1] = 2;
    }
    mrlang_give(p);
    assert(mrlang_give_back() == 0);
  }
  mrlang_give(nullptr);

  mrlang_keep_at_most(1024 * 1024);
  void *cached = mrlang_take(big);
  assert(cached != nullptr);
  mrlang_give(cached);
  unsigned rejected = 0;
  auto reject = [&](uint64_t bytes) {
    const unsigned before = attempts;
    deny_allocations = true;
    void *result = mrlang_take(bytes);
    deny_allocations = false;
    assert(result == nullptr);
    if (attempts != before) {
      std::fprintf(stderr, "invalid request reached system allocation\n");
      std::exit(1);
    }
    ++rejected;
  };

  // Exactly the last 'header' payload sizes of size_t cannot hold the extra
  // header. On narrower hosts uint64_t itself may also exceed size_t.
  for (uint64_t tail = 0; tail < header; ++tail)
    reject(limit - tail);
  if (limit < std::numeric_limits<uint64_t>::max()) {
    reject(limit + 1);
    reject(std::numeric_limits<uint64_t>::max());
  }

  // Rejected descriptors must not consume or evict cached memory.
  const unsigned before_reuse = attempts;
  void *reused = mrlang_take(big);
  assert(reused == cached && attempts == before_reuse);
  mrlang_give(reused);
  assert(mrlang_give_back() == big + header);

  // The largest *representable* request should follow normal failure
  // handling, not be rejected by an unnecessarily strict guard. The system
  // allocator is simulated as out of memory and the host allocates nothing.
  const unsigned before_failure = attempts;
  deny_allocations = true;
  void *too_large = mrlang_take(limit - header);
  deny_allocations = false;
  assert(too_large == nullptr && attempts > before_failure);
  assert(mrlang_give_back() == 0);
  mrlang_keep_at_most(old_budget);
  std::printf("%u invalid payloads rejected before allocation; ordinary sizes "
              "and cache preserved\n", rejected);
}
"""


def run(tmp_path):
    source = tmp_path / "scratch_sizes.cpp"
    binary = tmp_path / "scratch_sizes"
    source.write_text(CHECK)
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O1",
            "-g",
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
            "-fno-omit-frame-pointer",
            "-fno-pie",
            "-no-pie",
            "-I",
            str(ROOT / "runtime"),
            str(ROOT / "runtime/cpu/scratch.cpp"),
            str(source),
            "-Wl,--wrap=malloc,--wrap=posix_memalign",
            "-o",
            str(binary),
        ],
        check=True,
    )
    result = subprocess.run(
        [str(binary)],
        env=os.environ.copy(),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_scratch_sizes(tmp_path):
    if sys.platform != "linux" or not shutil.which("g++"):
        import pytest

        pytest.skip("needs Linux g++ and ASan/UBSan")
    run(tmp_path)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        print(run(pathlib.Path(work)))
