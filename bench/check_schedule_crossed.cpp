// CPU differential check of the IMAGES address schedule, not a CUDA kernel run.
// c++ -std=c++17 -O0 -I. bench/check_schedule_crossed.cpp -o check_crossed
// Use --project-first-width to also test the fallback assumption in 0dafc3b5.
#include "runtime/common/compose.h"
#include <iostream>
#include <stdexcept>

namespace {
using namespace mrlang::compose;
constexpr int bytes = 8 * 8 * 8;
alignas(8) char maps[40 * bytes]{};

void require(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}

enum Layout { SAME, SKEW, BENT };

struct Case {
  bool across;
  int parts, width, step;
  Layout layout;

  // Every column is affine across parts. SKEW changes the step within
  // each row. BENT changes only its last plane, e.g. [0,1,2], [3,4,6].
  int plane(int i, int j) const {
    const int delta = layout == SKEW ? j : layout == BENT && j == width - 1;
    return (step < 0 ? width - 1 : 0) + i * (width * std::abs(step) + delta) + j * step;
  }

  // Each term is an outer transform followed by a dense weight. Either
  // sum within each part before a final FFT, or FFT each input first
  // and add the parts across a stack of outputs.
  Plan make() const {
    std::vector<Factor> fs;
    const auto push = [&](int kind, int in, int out) -> Factor & {
      fs.emplace_back();
      auto &f = fs.back();
      f.kind = kind;
      f.in_rank = f.out_rank = 3;
      f.in[0] = in;
      f.out[0] = out;
      f.in[1] = f.in[2] = f.out[1] = f.out[2] = 8;
      return f;
    };
    if (across)
      push(Factor::TRANSFORM, parts, parts).axes[2] = 1;
    auto &outer = push(Factor::TERMS, across ? parts : parts * width, across ? width : parts);
    outer.type = parts;
    outer.axis = 0;
    outer.axes[0] = across ? -1 : 0;
    for (int i = 0; i < parts; ++i) {
      auto &inner = push(Factor::TERMS, across ? 1 : width, across ? width : 1);
      inner.type = width;
      inner.axis = across ? -1 : 0;
      inner.axes[0] = across ? 0 : -1;
      for (int j = 0; j < width; ++j) {
        push(Factor::TRANSFORM, 1, 1).axes[1] = 1;
        auto &w = push(Factor::WEIGHTS, 1, 1);
        w.type = COMPLEX;
        w.strides[1] = 8;
        w.strides[2] = 1;
        require(plane(i, j) >= 0 && plane(i, j) < 40, "map outside fixture");
        w.data = maps + bytes * plane(i, j);
        push(Factor::END, 1, 1);
      }
      push(Factor::END, 1, 1);
    }
    if (!across)
      push(Factor::TRANSFORM, parts, parts).axes[2] = 1;
    return plan(fs.data(), int64_t(fs.size()), Limits{});
  }
};

struct Counts {
  int cases = 0, part = 0, across = 0, apart = 0, joined_errors = 0, apart_errors = 0;
};

void check(const Case &c, Counts &counts, bool project) {
  const Plan p = c.make();
  require(p.good, p.why);
  require(int(p.parts.size()) == c.parts && p.work == 64, "expected one scratch plane per part");
  const int k = c.across ? 1 : 0;
  // Explicit ungrouped reference, in physical plane indices. Each part
  // has private scratch. Repeated reads and weight addresses are legal.
  using Lane = std::array<int64_t, 4>; // load, store, weight, add
  const auto lane = [&](int i, int j) -> Lane {
    const Pass &a = p.parts.at(i).passes.at(k + j);
    require(a.kind == Pass::LINE && a.axis == 1 && a.store.weights.size() == 1, "expected weighted LINE");
    const auto offset = a.store.weights.front().data - maps;
    require(offset % bytes == 0, "weight alignment");
    require(a.load.array == (c.across ? 0 : Place::INPUT) &&
            a.store.array == (c.across ? Place::OUTPUT : 0), "unexpected buffers");
    return {a.load.image + (c.across ? i : 0), a.store.image + (c.across ? 0 : i),
            offset / bytes, a.store.adds};
  };
  for (int i = 0; i < c.parts; ++i)
    for (int j = 0; j < c.width; ++j)
      require(lane(i, j) == Lane{c.across ? i : i * c.width + j, c.across ? j : i,
                                 c.plane(i, j), (c.across ? i : j) != 0}, "unexpected ungrouped plan");

  const auto gs = groups(p, c.parts);
  const auto &g = gs.at(0);
  const auto n = alongside(p, p.parts[0], k, 1 << 15);
  // The IMAGES width must be available (any.cu, Any::way) to matter.
  const bool offered = g.items == c.parts && n == c.width && launches(p, gs, true) < launches(p, gs);
  ++counts.cases;
  if (!offered) {
    require(c.layout != SAME, "lost rectangular control");
    return;
  }
  const auto how = crossed(p, g, k, n);
  if (c.layout == SAME)
    require(how == (c.across ? Crossed::ACROSS : Crossed::PART), "wrong rectangular orientation");
  const bool apart = how == Crossed::APART;
  counts.apart += apart;
  counts.across += how == Crossed::ACROSS;
  counts.part += how == Crossed::PART;
  if (apart && !project)
    return; // the header refused this join. Only the caller chooses how to split it.

  // Projection of any.cu Any::run at 0dafc3b5 (2321-2346, 2808-2813).
  // APART reuses the first part's n for every row. Twice::item uses the
  // two steps out of the origin, Many::item just the row's first step.
  for (int i = 0; i < c.parts; ++i)
    for (int j = 0; j < c.width; ++j) {
      const auto expected = lane(i, j), a = lane(apart ? i : 0, 0);
      const auto b = lane(apart ? i : 0, 1), d = lane(1, 0);
      Lane got = a;
      for (int f = 0; f < 3; ++f)
        got[f] += j * (b[f] - a[f]) + (apart ? 0 : i * (d[f] - a[f]));
      if (how == Crossed::ACROSS)
        got[3] = i ? d[3] : j ? b[3] : a[3];
      else
        got[3] = j ? b[3] : !apart && i ? d[3] : a[3];
      if (got != expected) {
        int &errors = apart ? counts.apart_errors : counts.joined_errors;
        if (++errors == 1)
          std::cerr << "apart=" << apart << " across=" << c.across << " parts=" << c.parts
                    << " width=" << n << " step=" << c.step << " layout=" << c.layout
                    << " row=" << i << " col=" << j << " row_width=" << alongside(p, p.parts[i], k, n)
                    << " represented=" << got[2] << " expected=" << expected[2] << '\n';
        return;
      }
    }
}
} // namespace

int main(int argc, char **argv) {
  const bool project = argc == 2 && std::string(argv[1]) == "--project-first-width";
  if (argc != 1 && !project) {
    std::cerr << "usage: check_crossed [--project-first-width]\n";
    return 2;
  }
  Counts counts;
  for (bool across : {false, true})
    for (int parts : {2, 3})
      for (int width = parts + 1; width <= 5; ++width)
        for (int step : {1, 0, -1, 2})
          for (auto layout : {SAME, SKEW, BENT}) {
            try {
              check({across, parts, width, step, layout}, counts, project);
            } catch (const std::exception &e) {
              std::cerr << "invalid fixture across=" << across << " parts=" << parts << " width=" << width
                        << " step=" << step << " layout=" << layout << " " << e.what() << '\n';
              return 2;
            }
          }
  std::cout << "cases=" << counts.cases << " PART=" << counts.part << " ACROSS=" << counts.across
            << " APART=" << counts.apart << " joined_errors=" << counts.joined_errors
            << " apart_projection_errors=" << (project ? std::to_string(counts.apart_errors) : "not-run")
            << " not_offered=" << counts.cases - counts.part - counts.across - counts.apart << '\n';
  return counts.joined_errors || counts.apart_errors ? 1 : 0;
}
