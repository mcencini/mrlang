"""Which lengths and matrices a library of line kernels takes
(runtime/cuda/lines/fits.h): one it refuses must be refused before the kernel takes
its scratch volumes, which stay on the card beside those of the next library."""

import os
import pathlib
import shutil
import subprocess

import pytest

LINES = pathlib.Path(__file__).resolve().parents[2] / "runtime" / "cuda" / "lines"
ASK = """
#include <cstdio>
#include <initializer_list>
#include "fits.h"
int main() {
  using namespace mrlang_lines;
  for (unsigned P : {192u, 320u, 384u, 1536u})
    printf("%d%d ", 0 != tile_of(P), 0 != row_tile_of(P));
  for (size_t count : {1, 3, 4, 8, 17})
    printf("%d", rows_fit(192, count));
#ifndef MRLANG_LINES_DX
  for (unsigned P = 1; P < 64; ++P) // a line keeps its start beside a place
    if (row_tile_of(P) > P)
      printf(" %u lines of %u", row_tile_of(P), P);
#endif
}
"""
COEFFICIENTS = """
#include <cstdio>
#include "fits.h"
int main() {
  using namespace mrlang_lines;
  for (unsigned P : {256u, 384u, 512u, 640u}) {
    unsigned flat = 1, volume = 1;
    while (flat < 8 && series_strip(P, flat + 1).T) ++flat;
    while (volume < 8 && columned_places(P, volume + 1)) ++volume;
    printf("%u %u ", flat, volume);
  }
}
"""


def _said(tmp_path, source: str, flags=()) -> str:
    cxx = shutil.which(os.environ.get("CXX", "g++"))
    if cxx is None or not LINES.is_dir():
        pytest.skip("needs a compiler and the sources")
    (tmp_path / "ask.cpp").write_text(source)
    built = [cxx, "-std=c++17", "-I", str(LINES), *flags, "ask.cpp", "-o", "ask"]
    subprocess.run(built, check=True, cwd=tmp_path)
    out = subprocess.run([str(tmp_path / "ask")], capture_output=True, text=True)
    return out.stdout


def test_the_most_coefficients_a_block_holds(tmp_path):
    """Of flat images (series.cuh) and of volumes (columns.cuh): ``_layout`` asks before
    it chooses these kernels, as no other takes their form."""
    assert _said(tmp_path, COEFFICIENTS) == "8 8 8 7 8 5 5 3 "


@pytest.mark.parametrize(
    "flags, takes",
    [
        ([], "11 11 11 01 11110"),
        # cuFFTDx: these lengths alone, and a matrix of four.
        (
            ["-DMRLANG_LINES_DX=1536"]
            + ["-DMRLANG_LINES_DX_SIZES(X)=X(192) X(384) X(1536)"],
            "11 00 11 01 00100",
        ),
    ],
    ids=["own transform", "cuFFTDx"],
)
def test_what_is_not_compiled_is_refused_at_once(tmp_path, flags, takes):
    assert _said(tmp_path, ASK, flags) == takes
