"""Cross-check CPU source descriptors without generating random samples."""

import ctypes
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mrlang import uncertainty as u  # noqa: E402


@pytest.fixture(scope="module")
def bridge(tmp_path_factory):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("needs C++17")
    declarations = [
        "#include <cstddef>",
        '#include "runtime/moments.h"',
        "using namespace mrlang_moments;",
    ]
    for native, py in [("Draw", u._Draw), ("Sums", u._Sums)]:
        declarations.append(f"static_assert(sizeof({native})=={ctypes.sizeof(py)});")
        declarations.append(
            f"static_assert(alignof({native})=={ctypes.alignment(py)});"
        )
        for field, kind in py._fields_:
            offset = getattr(py, field).offset
            declarations.append(f"static_assert(offsetof({native},{field})=={offset});")
            declarations.append(
                f"static_assert(sizeof({native}::{field})=={ctypes.sizeof(kind)});"
            )
    declarations.append(
        """
extern "C" int write_scales(const Draw *d) {
  for (int64_t place=0; place<d->places(); ++place)
    for (int c=d->first; c<d->first+d->channels; ++c) {
      auto *p=d->at(place,c);
      const auto i=place/d->inner, j=place%d->inner;
      if (p-d->out != ((i*d->channels+c-d->first)*d->inner+j)*d->parts)
        return 1;
      p[0]=d->sigma(place,c);
      if (d->parts==2) p[1]=-p[0];
    }
  return 0;
}
"""
    )
    lib = tmp_path_factory.mktemp("moments") / "layout.so"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            "-I.",
            "-x",
            "c++",
            "-",
            "-o",
            lib,
        ],
        text=True,
        input="\n".join(declarations),
        cwd=ROOT,
        check=True,
    )
    fn = ctypes.CDLL(str(lib)).write_scales
    fn.argtypes = [ctypes.POINTER(u._Draw)]
    fn.restype = ctypes.c_int
    return fn


@pytest.mark.parametrize("axis", [None, 0, 1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_source_partition(bridge, monkeypatch, axis, dtype):
    shape = (4, 3, 5, 2)
    data = torch.zeros(shape, dtype=dtype)
    opts = {} if axis is None else dict(axis=axis, coils=torch.eye(shape[axis]))

    def launch(entry, device, problem, how):
        assert (entry, device.type, how) == ("draws", "cpu", 0)
        assert problem.outer * problem.inner * problem.channels == count * math.prod(
            shape[1:]
        )
        assert problem.source == u.REPLICAS + 7 and problem.number == u.DRAWS - 1
        if axis == 0:
            assert problem.first == first and problem.channels == count
            assert getattr(problem, "from") == 0
        else:
            assert problem.first == 0 and problem.channels == problem.C
            assert getattr(problem, "from") == first * math.prod(shape[1:]) // problem.C
        assert bridge(ctypes.byref(problem)) == 0

    monkeypatch.setattr(u, "_launch", launch)
    for mask in range(16):
        dims = tuple(n if mask & (1 << i) else 1 for i, n in enumerate(shape))
        scale = torch.arange(1, math.prod(dims) + 1, dtype=torch.float32).reshape(dims)
        source = u.Noisy(data, scale, **opts)
        expected = scale.expand(shape)
        if data.is_complex():
            expected = torch.complex(expected, -expected)
        for first in range(4):
            for count in range(1, 5 - first):
                piece = data[first : first + count].clone()
                source._run(piece, 0, u.REPLICAS + 7, u.DRAWS - 1, False, first)
                torch.testing.assert_close(
                    piece, expected[first : first + count], rtol=0, atol=0
                )
