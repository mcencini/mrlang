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

int main() {
  checkRegions();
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
