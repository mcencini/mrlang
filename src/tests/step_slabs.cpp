#include "common/step_slabs.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

using namespace mrlang::step_slabs;
using namespace mrlang::list;
using namespace mrlang_solvers;

namespace {

using Data = std::vector<std::vector<double>>;

struct Case {
  Step step;
  std::vector<Array> arrays;
  std::vector<Kernel> kernels;
  std::vector<int> physical;
  std::vector<bool> independent;
  Data initial;
  unsigned axis = 0;
  Bytes places = 0, lanes = 0;

  // Explicit axis provenance, including direction-first fields. The planner
  // receives the same length along a different dimension in different arrays.
  int array(std::mt19937 &rng, bool invariant = false, bool undisclosed = false) {
    const int dim = invariant ? shared : int(rng() % 2);
    Shape shape = invariant ? Shape{1}
                            : (dim ? Shape{int64_t(lanes), int64_t(places)}
                                   : Shape{int64_t(places), int64_t(lanes)});
    const int v = step.array(shape);
    physical.push_back(dim);
    arrays.push_back({undisclosed ? unknown : dim, (rng() % 2) ? 4u : 8u, false});
    initial.emplace_back(invariant ? 1 : places * lanes, 0.0);
    return v;
  }

  Bytes bytes(int v) const {
    return initial[v].size() * arrays[v].element_bytes;
  }

  Index subscript(int v, Bytes p, Bytes lane, Bytes width) const {
    if (physical[v] == shared)
      return 0;
    return physical[v] == 0 ? p * lanes + lane : lane * width + p;
  }
};

Case make(unsigned seed) {
  std::mt19937 rng(seed);
  Case c;
  c.axis = rng() % 32;
  c.places = 2 + rng() % 16;
  c.lanes = 1 + rng() % 9;
  for (int k = 0; k < 4; ++k)
    c.step.inputs.push_back(c.array(rng, k == 2, k == 3));
  c.step.constant = c.step.inputs[2];
  std::uniform_real_distribution<double> uniform(-1, 1);
  for (int v : c.step.inputs)
    for (double &x : c.initial[v])
      x = uniform(rng);
  std::vector<int> available{0, 1};
  const int count = 8 + rng() % 37;
  for (int i = 0; i < count; ++i) {
    Node n;
    n.kind = SUM;
    n.across = 0;
    n.source = {{{uniform(rng), {}}, available[rng() % available.size()]},
                {{uniform(rng), {}}, available[rng() % available.size()]}};
    if (rng() % 3 == 0)
      n.source.front().c.scalars.push_back(0);
    const int form = rng() % 12;
    bool independent = true;
    switch (form) {
    case 0:
      n.kind = RUN;
      n.across = uint32_t(1) << c.axis; // coupled neighbouring places
      independent = false;
      break;
    case 1:
      n.kind = STEP; // user callback, even when it happens to act pointwise
      independent = false;
      break;
    case 2:
      n.kind = DOT; // global scalar; its across == 0 is not pointwise
      n.learned = 0;
      independent = false;
      break;
    case 3:
      n.when = ONCE;
      independent = false;
      break;
    case 4:
      n.source.front().v = c.step.inputs[3]; // unknown logical binding
      independent = false;
      break;
    case 5:
      independent = false; // no restricted backend
      break;
    case 6:
      n.kind = CLAMP;
      break;
    case 7:
      n.kind = RUN;
      n.source.front().v = c.step.constant; // invariant scalar input
      break;
    case 8:
      // In-place update of an input or a previously produced value: it
      // must not be made tile-local if its first access is a read.
      n.out = available[rng() % available.size()];
      n.source.front().v = n.out;
      break;
    default:
      break;
    }
    if (n.kind != DOT && n.out == NONE) {
      n.out = c.array(rng);
      available.push_back(n.out);
      c.arrays[n.out].kept = rng() % 8 == 0;
    }
    c.step.nodes.push_back(n);
    c.independent.push_back(independent);
    c.kernels.push_back({form != 5, rng() % 256, rng() % 128});
  }
  c.step.outputs.push_back(available.back());
  c.step.outputs.push_back(available[rng() % available.size()]);
  return c;
}

bool external(const Case &c, int v) {
  const auto contains = [&](const std::vector<int> &ids) {
    return std::find(ids.begin(), ids.end(), v) != ids.end();
  };
  return c.arrays[v].kept || contains(c.step.inputs) || contains(c.step.outputs) ||
         v == c.step.constant;
}

// Independent, deliberately simple oracle: scan every node for every array
// and enumerate all feasible widths. The production implementation does
// neither an exhaustive width search nor nested lifetime scans.
void check_plan(const Case &c, const Plan &plan, Bytes cap, Bytes budget, Bytes other) {
  assert(plan.valid);
  Index i = 0, k = 0;
  for (; i < c.step.nodes.size();) {
    if (!c.independent[i]) {
      ++i;
      continue;
    }
    const Index start = i;
    while (i < c.step.nodes.size() && c.independent[i])
      ++i;
    const Span &s = plan.spans.at(k++);
    assert(s.first == start && s.end == i);
    Bytes resident = other, per = 0;
    std::vector<int> local;
    std::vector<std::pair<Index, Index>> lifetimes;
    for (int v = 0; v < int(c.arrays.size()); ++v) {
      bool initial_write = false;
      Index first = c.step.nodes.size(), last = 0;
      for (Index j = 0; j < c.step.nodes.size(); ++j) {
        const Node &n = c.step.nodes[j];
        const bool read = std::any_of(n.source.begin(), n.source.end(), [&](const Term &t) {
          return t.v == v;
        });
        if (read || n.out == v) {
          if (j < first) {
            first = j;
            initial_write = !read;
          }
          last = j;
        }
      }
      const bool intersects = first < i && last >= start;
      if (intersects && first >= start && last < i && initial_write && !external(c, v)) {
        local.push_back(v);
        per += c.bytes(v) / c.places;
        lifetimes.push_back({first, last});
      } else if (external(c, v) || intersects)
        resident += c.bytes(v);
    }
    assert(s.local == local && s.local_per_place == per && s.resident == resident);
    auto peak = [&](Bytes width) {
      Bytes bytes = 0;
      for (Index j = start; j < i; ++j)
        bytes = std::max(bytes, resident + per * width + c.kernels[j].fixed +
                                    c.kernels[j].per_place * width);
      return bytes;
    };
    Bytes largest = 0;
    for (Bytes width = 1; width <= c.places && (!cap || width <= cap); ++width)
      if (peak(width) <= budget)
        largest = width;
    assert(s.whole == peak(c.places));
    if (!largest) {
      assert(!s.width && !s.parts && !s.allocated);
      continue;
    }
    Bytes parts = 1;
    while (parts * largest < c.places)
      ++parts;
    Bytes width = 1;
    while (width * parts < c.places)
      ++width;
    assert(s.parts == parts && s.width == width && s.allocated == peak(width));
    assert(s.allocated <= budget);
    Bytes expected_live = 0;
    for (Index j = start; j < i; ++j) {
      Bytes held = resident + c.kernels[j].fixed + c.kernels[j].per_place * width;
      for (Index q = 0; q < local.size(); ++q)
        if (lifetimes[q].first <= j && j <= lifetimes[q].second)
          held += c.bytes(local[q]) / c.places * width;
      expected_live = std::max(expected_live, held);
    }
    assert(s.live == expected_live && s.live <= s.allocated);
    std::vector<int> covered(c.places);
    for (Bytes p = 0; p < s.parts; ++p) {
      Tile t;
      assert(tile(c.places, width, p, t));
      assert(t.first + width <= c.places && t.skip + t.count == width);
      for (Bytes x = t.first + t.skip; x < t.first + width; ++x)
        ++covered.at(x);
    }
    assert(std::all_of(covered.begin(), covered.end(), [](int n) { return n == 1; }));
  }
  assert(k == plan.spans.size());
}

template <class Read, class Write>
void entry(const Case &c, const Node &n, Bytes place, Read read, Write write, double scalar) {
  if (n.when == ONCE)
    return; // evaluate a non-first iteration; such nodes must remain unsliced
  for (Bytes lane = 0; lane < c.lanes; ++lane) {
    double sum = 0;
    const Bytes source_place = (n.across & (uint32_t(1) << c.axis))
                                   ? (place + 1) % c.places
                                   : place;
    for (const Term &t : n.source) {
      const double scale = t.c.scalars.empty() ? t.c.factor : t.c.factor * scalar;
      sum += scale * read(t.v, source_place, lane);
    }
    write(n.out, place, lane, n.kind == CLAMP ? std::max(0.0, sum) : sum);
  }
}

// Reference full-list execution vs the admitted span/tile schedule, including
// a scalar reduction that later nodes read. This is a small independent
// interpreter, not a claim that the real solver/backend has been rewired.
Data execute(const Case &c, const Plan *plan) {
  Data all = c.initial;
  double scalar = 0.75;
  auto full_read = [&](int v, Bytes x, Bytes lane) {
    return all[v].at(c.subscript(v, x, lane, c.places));
  };
  auto full_write = [&](int v, Bytes x, Bytes lane, double value) {
    all[v].at(c.subscript(v, x, lane, c.places)) = value;
  };
  Index i = 0, k = 0;
  while (i < c.step.nodes.size()) {
    const Span *s = plan && k < plan->spans.size() && plan->spans[k].first == i
                        ? &plan->spans[k++]
                        : nullptr;
    if (s && s->width) {
      for (Bytes p = 0; p < s->parts; ++p) {
        Tile t;
        assert(tile(c.places, s->width, p, t));
        Data local(all.size());
        for (int v : s->local)
          local[v].resize(s->width * c.lanes, std::numeric_limits<double>::quiet_NaN());
        auto read = [&](int v, Bytes x, Bytes lane) {
          const double value = local[v].empty()
                                   ? full_read(v, x, lane)
                                   : local[v].at(c.subscript(v, x - t.first, lane, s->width));
          assert(std::isfinite(value));
          return value;
        };
        auto write = [&](int v, Bytes x, Bytes lane, double value) {
          if (local[v].empty())
            full_write(v, x, lane, value);
          else
            local[v].at(c.subscript(v, x - t.first, lane, s->width)) = value;
        };
        for (Index j = s->first; j < s->end; ++j)
          for (Bytes x = t.first + t.skip; x < t.first + s->width; ++x)
            entry(c, c.step.nodes[j], x, read, write, scalar);
      }
      i = s->end;
      continue;
    }
    const Node &n = c.step.nodes[i++];
    if (n.kind == DOT) {
      scalar = 0;
      for (Bytes p = 0; p < c.places; ++p)
        for (Bytes lane = 0; lane < c.lanes; ++lane)
          scalar += full_read(n.source[0].v, p, lane) * full_read(n.source[1].v, p, lane);
    } else {
      for (Bytes p = 0; p < c.places; ++p)
        entry(c, n, p, full_read, full_write, scalar);
    }
  }
  return all;
}

Bytes split_spans = 0, admitted_spans = 0;

void one(unsigned seed) {
  const Case c = make(seed);
  std::mt19937 rng(seed ^ 0x9e3779b9);
  Bytes bytes = 0;
  for (int v = 0; v < int(c.arrays.size()); ++v)
    bytes += c.bytes(v);
  const Bytes cap = rng() % (c.places + 1), other = rng() % 1024;
  const Bytes budget = other + rng() % (bytes + 8192);
  const auto plan = analyze(c.step, c.axis, c.places, c.arrays, c.kernels, budget, other, cap);
  const auto roomy = analyze(c.step, c.axis, c.places, c.arrays, c.kernels, unlimited, other, cap);
  check_plan(c, plan, cap, budget, other);
  check_plan(c, roomy, cap, unlimited, other);
  const Data expected = execute(c, nullptr);
  for (const Plan *p : {&plan, &roomy}) {
    const Data actual = execute(c, p);
    for (int v = 0; v < int(c.arrays.size()); ++v)
      if (external(c, v))
        assert(actual[v] == expected[v]);
    for (const Span &s : p->spans) {
      admitted_spans += s.width > 0;
      split_spans += s.parts > 1;
    }
  }
}

void guards() {
  Step step;
  step.shapes = {{9, 2}, {2, 9}, {9, 2}, {9, 2}};
  step.inputs = {0};
  step.outputs = {3};
  step.nodes = {sum(1, {{{}, 0}}), sum(2, {{{}, 1}}), sum(3, {{{}, 2}})};
  for (Node &n : step.nodes)
    n.across = 0;
  std::vector<Array> a{{0, 8}, {1, 8}, {0, 8}, {0, 8}};
  std::vector<Kernel> b(3, {true, 20, 3});
  const auto ok = analyze(step, 31, 9, a, b, 422, 10, 4);
  assert(ok.valid && ok.spans.size() == 1);
  const Span &s = ok.spans[0];
  assert(s.local == std::vector<int>({1, 2}) && s.resident == 298);
  assert(s.width == 2 && s.allocated == 388 && s.whole == 633 && s.parts == 5);
  assert(analyze(step, 31, 9, a, b, 317, 10).spans.at(0).width == 0);
  assert(!analyze(step, 32, 9, a, b, 422, 10).valid);
  assert(!analyze(step, 0, 0, a, b, 422, 10).valid);
  assert(!analyze(step, 0, 8, a, b, 422, 10).valid);
  assert(!analyze(step, 0, 9, a, b, unlimited, unlimited).valid);
  auto bad = a;
  bad[1].dimension = 3;
  assert(!analyze(step, 0, 9, bad, b, 422, 10).valid);
  bad = a;
  bad[0].element_bytes = unlimited;
  assert(!analyze(step, 0, 9, bad, b, unlimited, 0).valid);
  bad = a;
  bad[1].kept = true;
  const auto kept = analyze(step, 0, 9, bad, b, unlimited, 0);
  assert(kept.valid && kept.spans[0].local == std::vector<int>({2}));
  bad = a;
  bad[1].dimension = shared;
  const auto shared_write = analyze(step, 0, 9, bad, b, unlimited, 0);
  assert(shared_write.valid && shared_write.spans[0].first == 1);
  bad = a;
  bad[1].dimension = unknown;
  const auto unknown_read = analyze(step, 0, 9, bad, b, unlimited, 0);
  assert(unknown_read.valid && unknown_read.spans[0].first == 2);
  // Reductions, a linear solve and opaque priors have global/schedule effects.
  // Even an asserted restriction and across=0 cannot admit them.
  for (int kind : std::array<int, 7>{DOT, SQUARE, NORM, SOLVE, STEP, BACK, PROX}) {
    step.nodes[0].kind = kind;
    auto stopped = analyze(step, 0, 9, a, b, unlimited, 0);
    assert(stopped.valid && stopped.spans.at(0).first == 1);
  }
  step.nodes[0].kind = SUM;
  step.nodes[0].point = 2; // an extra read must be counted, not just Terms
  auto before_write = analyze(step, 0, 9, a, b, unlimited, 0);
  assert(before_write.valid && before_write.spans[0].local == std::vector<int>({1}));
  step.nodes[0].point = NONE;
  step.nodes[0].room[0] = 2; // an additional write is part of the node's lifetime
  auto room = analyze(step, 0, 9, a, b, unlimited, 0);
  assert(room.valid && room.spans[0].local == std::vector<int>({1, 2}));
  step.nodes[0].room[0] = NONE;
  b[0].per_place = unlimited;
  assert(!analyze(step, 0, 9, a, b, unlimited, 0).valid);
  b[0].per_place = 3;
  step.nodes[0].source[0].v = 50;
  assert(!analyze(step, 0, 9, a, b, 422, 10).valid);

  // The maximum extent/tail calculation must not wrap or repeat commits.
  Tile t;
  assert(!tile(9, 0, 0, t) && !tile(9, 10, 0, t) && !tile(9, 4, 3, t));
  assert(tile(unlimited, unlimited - 1, 1, t));
  assert(t.first == 1 && t.skip == unlimited - 2 && t.count == 1);
}

} // namespace

int main() {
  guards();
  for (unsigned seed = 932000; seed < 932512; ++seed)
    one(seed);
  assert(admitted_spans > 0 && split_spans > 0);
  std::cout << "512 fresh native Step slab/liveness/schedule cases, "
            << admitted_spans << " admitted spans (" << split_spans
            << " split), and guards passed\n";
}
