// Standalone C++17 regression for #412. No device, runtime library or bindings.
// c++ -std=c++17 -O0 -I. bench/check_schedule_stride.cpp -o check_stride
#include "runtime/common/compose.h"
#include <iostream>
#include <stdexcept>

namespace {
using namespace mrlang::compose;
constexpr int bytes = 8 * 8 * 8;
alignas(8) char maps[5 * bytes]{};

void require(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}

// Direct guard probe. The producer case below uses factors instead.
Plan images(int last) {
  Plan p;
  p.good = true;
  p.axes = 2;
  p.inputs = 5;
  p.outputs = 2;
  p.input = p.output = {1, 8, 8};
  p.reads = p.writes = 64;
  for (int i = 0; i < 4; ++i) {
    Pass line;
    line.kind = Pass::LINE;
    line.axis = 1;
    line.length = 8;
    line.in = line.out = p.input;
    line.load.image = i == 3 ? last : i;
    line.store.array = Place::OUTPUT;
    line.store.image = i / 2;
    line.store.adds = i % 2 != 0;
    p.parts.emplace_back();
    p.parts.back().passes.push_back(line);
  }
  return p;
}

Factor factor(int kind, int in, int out) {
  Factor f{};
  f.kind = kind;
  f.in_rank = f.out_rank = 3;
  f.in[0] = in;
  f.out[0] = out;
  f.in[1] = f.in[2] = f.out[1] = f.out[2] = 8;
  return f;
}

// Two independent sums of two weighted transforms. Only the map address
// of the fourth term changes. Each individual map occupies one dense plane.
Plan terms(int last) {
  std::vector<Factor> fs;
  auto block = factor(Factor::TERMS, 4, 2);
  block.type = 2;
  block.axis = block.axes[0] = 0;
  fs.push_back(block);
  for (int pair = 0; pair < 2; ++pair) {
    auto sum = factor(Factor::TERMS, 2, 1);
    sum.type = 2;
    sum.axis = 0;
    sum.axes[0] = -1;
    fs.push_back(sum);
    for (int j = 0; j < 2; ++j) {
      auto fft = factor(Factor::TRANSFORM, 1, 1);
      fft.axes[1] = 1;
      fs.push_back(fft);
      auto w = factor(Factor::WEIGHTS, 1, 1);
      w.type = COMPLEX;
      const int i = 2 * pair + j;
      w.data = maps + bytes * (i == 3 ? last : i);
      w.strides[1] = 8;
      w.strides[2] = 1;
      fs.push_back(w);
      fs.push_back(factor(Factor::END, 1, 1));
    }
    fs.push_back(factor(Factor::END, 1, 1));
  }
  return plan(fs.data(), int64_t(fs.size()), Limits{});
}

bool check(const Plan &p, bool weighted, int last) {
  require(p.good, p.why);
  require(p.parts.size() == 4, "expected four parts");
  int64_t actual[4]{};
  for (int i = 0; i < 4; ++i) {
    const auto &passes = p.parts[i].passes;
    require(passes.size() == 1, "expected one pass");
    const auto &a = passes.front();
    require(a.kind == Pass::LINE && a.axis == 1, "expected outer LINE");
    require(a.store.array == Place::OUTPUT && a.store.image == i / 2 &&
            a.store.adds == (i % 2 != 0), "unexpected output reduction");
    if (weighted) {
      require(a.store.weights.size() == 1, "missing store weight");
      require(a.load.image == i, "unexpected input image");
      const auto offset = a.store.weights[0].data - maps;
      require(offset % bytes == 0, "weight offset not in planes");
      actual[i] = offset / bytes;
    } else {
      actual[i] = a.load.image;
    }
    require(actual[i] == (i == 3 ? last : i), "unexpected address sequence");
  }
  const auto base = groups(p, 4);
  require(base.size() == 2 && base[0].first == 0 && base[1].first == 2 &&
          base[0].items == 2 && base[1].items == 2, "expected two pairs");
  require(beside(p, base, 2).size() == 2, "capacity control failed");
  const auto merged = beside(p, base, 4);
  const bool joined = merged.size() == 1 && merged[0].items == 2 && merged[0].times == 2;
  const bool split = merged.size() == 2 && merged[0].times == 1 && merged[1].times == 1;
  require(joined || split, "unexpected grouping");
  // Twice::item moves the base but keeps Many's inner stride. This is
  // address arithmetic, not execution of a CUDA kernel.
  const auto fourth = joined ? actual[2] + (actual[1] - actual[0]) : actual[3];
  std::cout << (weighted ? "factor weights" : "plan images")
            << " last=" << last << " joined=" << joined
            << " represented=" << fourth << " expected=" << actual[3] << '\n';
  return fourth == actual[3] && (last != 3 || joined);
}
} // namespace

int main() {
  int failed = 0, invalid = 0;
  for (bool weighted : {false, true})
    for (int last : {3, 4}) {
      try {
        failed += !check(weighted ? terms(last) : images(last), weighted, last);
      } catch (const std::exception &e) {
        ++invalid;
        std::cerr << "invalid fixture weighted=" << weighted << " last=" << last
                  << ": " << e.what() << '\n';
      }
    }
  return invalid ? 2 : failed ? 1 : 0;
}
