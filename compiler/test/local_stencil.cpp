// Exercise the compiler analysis without requiring a linked MLIR build.
#include "mrlang/Dialect/MRI/LocalStencil.h"

#include <cassert>
#include <iostream>

using namespace mrlang::mri::stencil;

static void checkRegions() {
  // Read D^H D across the periodic seam by composing channel regions.
  Stencil s{1, 1, 2, {9}, {Boundary::Periodic}, {{0, 0, 0, {0}}, {0, 0, 1, {1}}}};
  Region tile{0, {{{0, 2}}}};
  auto first = reads(s, tile, Direction::Adjoint);
  assert(first && first->size() == 2);
  auto &split = first->at(1).source;
  assert(split.axes[0].size() == 2 && split.axes[0][0].first == 0 &&
         split.axes[0][0].last == 1 && split.axes[0][1].first == 8 &&
         split.axes[0][1].last == 8);
  auto second = reads(s, split, Direction::Forward);
  assert(second && second->size() == 2);
  auto &joined = second->at(1).source.axes[0];
  assert(joined.size() == 1 && joined[0].first == 0 && joined[0].last == 2);

  s.shape = {INT64_MAX};
  s.terms = {{0, 0, 0, {INT64_MIN}}};
  auto wrapped = reads(s, tile, Direction::Forward);
  assert(wrapped && wrapped->at(0).source.axes[0][1].first == INT64_MAX - 1);
  s.boundary = {Boundary::Clamp};
  auto inverse = reads(s, tile, Direction::Adjoint);
  assert(inverse && inverse->at(0).source.axes[0][0].last == INT64_MAX - 1);
  s.boundary = {Boundary::Zero};
  auto empty = reads(s, tile, Direction::Adjoint);
  assert(empty && empty->empty());

  assert(!reads(s, Region{1, tile.axes}, Direction::Forward));
  assert(!reads(s, Region{0, {{{2, 1}}}}, Direction::Forward));
  s.terms[0].slot = 2;
  assert(!reads(s, tile, Direction::Forward));
  s.terms.clear();
  s.shape = {0};
  assert(!reads(s, tile, Direction::Forward));
}

// Compare exact per-axis unions with independent sample enumeration,
// including inverse queries across a periodic seam and repeated endpoints.
static void checkDecimation() {
  for (auto mode : {Boundary::Zero, Boundary::Periodic, Boundary::Clamp})
    for (int64_t n : {1, 2, 5, 6})
      for (int64_t stride : {2, 3, 7})
        for (int64_t d : {-9, -2, 0, 1, 8}) {
          Stencil s{1, 1, 1, {n}, {mode}, {{0, 0, 0, {d}}}, {stride}};
          int64_t m = 1 + (n - 1) / stride;
          for (bool back : {false, true}) {
            auto dir = back ? Direction::Adjoint : Direction::Forward;
            for (int64_t lo = 0; lo < (back ? n : m); ++lo)
              for (int64_t hi = lo; hi < (back ? n : m); ++hi) {
                std::vector<bool> want(back ? m : n), actual(want);
                for (int64_t p = 0; p < m; ++p) {
                  int64_t q = stride * p + d;
                  if (mode == Boundary::Periodic)
                    q = (q % n + n) % n;
                  else if (mode == Boundary::Clamp)
                    q = std::clamp<int64_t>(q, 0, n - 1);
                  else if (q < 0 || q >= n)
                    continue;
                  int64_t here = back ? q : p;
                  if (lo <= here && here <= hi)
                    want[back ? p : q] = true;
                }
                auto result = reads(s, Region{0, {{{lo, hi}}}}, dir);
                assert(result);
                for (auto &read : *result)
                  for (auto [a, b] : read.source.axes[0])
                    for (int64_t j = a; j <= b; ++j) {
                      assert(!actual.at(j));
                      actual[j] = true;
                    }
                assert(want == actual);
              }
          }
        }
  Stencil s{1, 1, 1, {INT64_MAX}, {Boundary::Clamp},
            {{0, 0, 0, {INT64_MIN}}}, {INT64_MAX}};
  Region point{0, {{{0, 0}}}};
  auto inverse = reads(s, point, Direction::Adjoint);
  assert(inverse && inverse->at(0).source.axes[0][0].last == 0);
  assert(!reads(s, Region{0, {{{1, 1}}}}, Direction::Forward));
  s.strides = {0};
  assert(!reads(s, point, Direction::Adjoint));
  s.strides = {1, 2};
  assert(!reads(s, point, Direction::Forward));
}

int main() {
  checkRegions();
  checkDecimation();
  Stencil s;
  std::size_t rank, count;
  while (std::cin >> rank >> s.inputs >> s.outputs >> s.slots >> count) {
    s.shape.resize(rank);
    s.boundary.resize(rank);
    for (auto &extent : s.shape)
      std::cin >> extent;
    for (auto &mode : s.boundary) {
      int value;
      std::cin >> value;
      mode = static_cast<Boundary>(value);
    }
    s.terms.resize(count);
    for (auto &term : s.terms) {
      std::cin >> term.output >> term.input >> term.slot;
      term.offset.resize(rank);
      for (auto &delta : term.offset)
        std::cin >> delta;
    }
    Region tile;
    int adjoint;
    std::cin >> adjoint >> tile.channel;
    tile.axes.assign(rank, Axis(1));
    for (auto &axis : tile.axes)
      std::cin >> axis.front().first >> axis.front().last;
    auto result = reads(s, tile, adjoint ? Direction::Adjoint : Direction::Forward);
    assert(std::cin && result);
    for (const auto &read : *result) {
      std::cout << read.term << ' ' << read.source.channel << ' ';
      for (const auto &axis : read.source.axes) {
        std::cout << axis.size() << ' ';
        for (auto span : axis)
          std::cout << span.first << ' ' << span.last << ' ';
      }
    }
    std::cout << '\n';
  }
}
