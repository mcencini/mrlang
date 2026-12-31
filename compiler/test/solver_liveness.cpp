// A test of the actual native list planner, not of its CUDA/CPU kernels.
// SUM and opaque RUN nodes form acyclic, shape-checked lists. The references
// below keep logical arrays in separate memory, then exercise the emitted
// slot numbers with in-place sums and mock (non-aliasing) RUN operations.
#include "runtime/common/list.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace mrlang::list;
using Array = std::vector<double>;
using Arrays = std::vector<Array>;

// Deliberately include different shapes of the same cardinality.
const std::vector<Shape> shapes{{2}, {1, 2}, {2, 1}, {3, 2}, {2, 3}};
// Of the step's one scalar, as the factors of an extrapolation change.
const std::vector<double> scalars{2};
struct Coverage {
  int end_aliases = 0, reused = 0, shortened = 0, saved = 0, unread = 0, pairs = 0;
};

void require(bool condition, const char *why) {
  if (!condition)
    throw std::runtime_error(why);
}

int choose(std::mt19937_64 &rng, int count) {
  return int(rng() % uint64_t(count));
}

// An opaque operator's explicit test semantics, chosen to depend on several
// elements when dimensions change. It may read across an array; it is not an
// in-place operation. It is not a replacement for a real RUN implementation.
double mock(const Array &a, int what, int j) {
  const auto k = (std::size_t(j) + std::size_t(what)) % a.size();
  return (j + what) % 2 ? a[k] : -a[k];
}

// Independent reference evaluation by logical identifiers, no cell reuse.
void evaluate(const Node &n, const std::vector<Shape> &sizes, Arrays &values) {
  Array out(entries(sizes[n.out]));
  if (n.kind == RUN) {
    for (int j = 0; j < int(out.size()); ++j)
      out[j] = mock(values[n.source[0].v], n.what, j);
  } else {
    require(n.kind == SUM, "unexpected node kind in reference");
    for (auto &t : n.source) {
      const Array &a = values[t.v];
      require(a.size() == out.size(), "reference source shape");
      for (int j = 0; j < int(out.size()); ++j)
        out[j] += t.c.value(scalars) * a[j];
    }
  }
  // A sum with a second result, of the old arrays.
  if (n.kind == SUM && n.dual != NONE) {
    Array ahead(out.size());
    for (auto &t : n.second)
      for (int j = 0; j < int(out.size()); ++j)
        ahead[j] += t.c.value(scalars) * values[t.v][j];
    values[n.dual] = std::move(ahead);
  }
  values[n.out] = std::move(out);
}

// Every term that a node reads, for either result.
Terms read_by(const Node &n) {
  Terms all = n.source;
  all.insert(all.end(), n.second.begin(), n.second.end());
  return all;
}

// The factor of cell k in a sum, whose terms may name an array several times.
double factor(const Terms &terms, const std::vector<int> &cell, int k) {
  double c = 0;
  for (auto &t : terms)
    c += cell[t.v] == k ? t.c.value(scalars) : 0;
  return c;
}

int64_t room(const Compiled &plan) {
  int64_t n = 0;
  for (auto &s : plan.cells)
    n += entries(s);
  return n;
}

std::vector<int> results(const Node &n) {
  return n.kind == SUM && n.dual != NONE ? std::vector<int>{n.out, n.dual}
                                         : std::vector<int>{n.out};
}

void one(std::mt19937_64 &rng, Coverage &coverage) {
  Step step;
  const int inputs = 2 + choose(rng, 6);
  for (int i = 0; i < inputs; ++i)
    step.array(shapes[choose(rng, int(shapes.size()))]);
  // Coefficients and list lengths keep all test values exactly representable.
  const int count = 5 + choose(rng, 11);
  for (int i = 0; i < count; ++i) {
    const int v = choose(rng, int(step.shapes.size()));
    const bool run = choose(rng, 4) == 0;
    const int out = step.array(run ? shapes[choose(rng, int(shapes.size()))]
                             : Shape(step.shapes[v]));
    if (run) {
      Node n;
      n.kind = RUN;
      n.out = out;
      n.source = {{{}, v}};
      n.what = int(step.whats.size());
      What w;
      w.image = step.shapes[v];
      w.result = step.shapes[out];
      step.whats.push_back(std::move(w));
      step.nodes.push_back(std::move(n));
    } else {
      std::vector<int> same;
      for (int j = 0; j < out; ++j)
        if (step.shapes[j] == step.shapes[out])
          same.push_back(j);
      Terms terms;
      // Longer sums force the actual compiler to introduce temporaries.
      const int terms_count = choose(rng, 9);
      for (int j = 0; j < terms_count; ++j) {
        double factor = choose(rng, 2) ? 1 : -1;
        terms.push_back({{factor, {}}, same[choose(rng, int(same.size()))]});
      }
      const int old = terms.empty() ? NONE : terms[choose(rng, int(terms.size()))].v;
      step.nodes.push_back(sum(out, std::move(terms)));
      // What moves on from there, as the extrapolation of an image does.
      if (old != NONE && !choose(rng, 3)) {
        const int ahead = step.array(Shape(step.shapes[out]));
        step.nodes.push_back(sum(ahead, {{{1, {0}}, out}, {{-1, {}}, old}}));
      }
    }
  }

  // Keep the final result plus arbitrary intermediates (including inputs).
  std::vector<int> outputs;
  outputs.push_back(int(step.shapes.size()) - 1);
  const int other_outputs = choose(rng, 5);
  for (int i = 0; i < other_outputs; ++i)
    outputs.push_back(choose(rng, int(step.shapes.size())));
  const std::vector<int> outputs_before = outputs;
  step.finish(outputs, {}, NONE, true);
  require(int(step.inputs.size()) == inputs, "test graph input count");
  Flags lent(inputs);
  for (auto &flag : lent)
    flag = char(choose(rng, 2));
  // Some outputs nobody reads: the step returns the others alone.
  Flags reads(outputs.size());
  std::vector<int> read;
  for (std::size_t i = 0; i < outputs.size(); ++i)
    if ((reads[i] = char(!i || choose(rng, 4))))
      read.push_back(outputs[i]);
    else
      ++coverage.unread;
  outputs = read;
  std::vector<Kept> saved;
  if (choose(rng, 2)) {
    const int v = choose(rng, int(step.shapes.size()));
    saved.push_back({v, {}});
    outputs.push_back(v);
    ++coverage.saved;
  }
  std::unique_ptr<Compiled> plan(step.forward(saved, lent, reads));
  plan->set(scalars);
  // Two results of one pass take no more memory than two passes.
  step.finish(outputs_before, {}, NONE, false);
  const std::unique_ptr<Compiled> apart(step.forward(saved, lent, reads));
  require(room(*plan) <= room(*apart), "sums made together take more memory");
  const auto &lower = plan->steps;
  const int end = int(lower.size()), values = int(plan->shapes.size());
  require(plan->outputs == outputs, "unexpected output remapping");
  require(plan->solve == NONE, "unexpected solver in acyclic test");
  for (const auto &over : plan->over)
    require(!over.count, "unexpected physical overlay");
  if (plan->shapes.size() > step.shapes.size())
    ++coverage.shortened;

  // Independently derive birth and last demand from the final logical nodes.
  // This deliberately does not call Node::reads/writes or use plan first/last.
  std::vector<int> birth(values, NONE), death(values, NONE);
  std::vector<char> seen(values), keeps(values);
  for (int v : step.inputs)
    seen[v] = 1;
  for (int i = 0; i < end; ++i) {
    const Node &n = lower[i];
    require(n.kind == SUM || n.kind == RUN, "unexpected lowered node kind");
    for (auto &t : read_by(n)) {
      require(t.v >= 0 && t.v < values && seen[t.v], "read before definition");
      death[t.v] = i;
    }
    if (n.kind == SUM && n.dual != NONE) {
      ++coverage.pairs;
    }
    for (int v : results(n)) {
      require(v >= 0 && v < values && !seen[v], "non-SSA result");
      seen[v] = 1;
      birth[v] = death[v] = i;
    }
  }
  for (int v : outputs) {
    require(seen[v], "undefined output");
    keeps[v] = 1;
  }
  for (int i = 0; i < inputs; ++i)
    if (!lent[i])
      keeps[step.inputs[i]] = 1;
  for (int v = 0; v < values; ++v)
    if (keeps[v])
      death[v] = end;
  require(plan->first == birth && plan->last == death, "first/last-use mismatch");

  const int cells = int(plan->cells.size());
  for (int v = 0; v < values; ++v) {
    const int cell = plan->cell[v];
    if (!seen[v]) {
      require(cell == NONE, "elided array has a cell");
      continue;
    }
    require(cell >= 0 && cell < cells, "missing cell for live value");
    require(plan->cells[cell] == plan->shapes[v], "cell shape mismatch");
    require(!plan->spent[v] || !keeps[v], "kept input was lent");
  }

  // Every boundary has one owner per live cell. A handoff at a node's own
  // execution is permitted only for an elementwise sum consuming the old
  // value for the last time. Verified against independently computed demands.
  for (int i = 0; i < end; ++i) {
    const Node &n = lower[i];
    std::vector<int> before(cells, NONE), after(cells, NONE);
    for (int v = 0; v < values; ++v) {
      if (!seen[v])
        continue;
      const int cell = plan->cell[v];
      if (birth[v] < i && death[v] >= i) {
        require(before[cell] == NONE, "live cell aliases before operation");
        before[cell] = v;
      }
      if (birth[v] <= i && death[v] > i) {
        require(after[cell] == NONE, "live cell aliases after operation");
        after[cell] = v;
      }
    }
    for (int made : results(n)) {
      const int v = before[plan->cell[made]];
      if (v == NONE)
        continue;
      require(n.kind == SUM && death[v] == i, "overwrite of still-live value");
      const Terms all = read_by(n);
      require(std::any_of(all.begin(), all.end(),
                          [&](const Term &t) { return t.v == v; }),
              "illegal same-operation handoff");
      ++coverage.end_aliases;
    }
    for (int cell : plan->unused(i)) {
      require(cell >= 0 && cell < cells, "invalid unused cell");
      for (int made : results(n))
        require(cell != plan->cell[made], "planner offered a result as unused scratch");
      require(before[cell] == NONE && after[cell] == NONE,
              "planner offered a live cell as unused scratch");
    }
  }
  if (std::count(seen.begin(), seen.end(), 1) > cells)
    ++coverage.reused;

  // Simulate the emitted slot numbers without invoking any production kernels.
  // The actual sum contract is pointwise and permits output/input aliasing.
  Arrays original(step.shapes.size()), lowered(values), physical(cells);
  for (int c = 0; c < cells; ++c)
    physical[c].assign(entries(plan->cells[c]), std::numeric_limits<double>::quiet_NaN());
  for (int v : step.inputs) {
    original[v].resize(entries(step.shapes[v]));
    for (int j = 0; j < int(original[v].size()); ++j)
      original[v][j] = v * 3 + j + 1;
    lowered[v] = physical[plan->cell[v]] = original[v];
  }
  for (const Node &n : step.nodes)
    evaluate(n, step.shapes, original);
  for (int i = 0; i < end; ++i) {
    const Node &n = lower[i];
    const auto &op = plan->ops[i];
    require(op.kind == n.kind && op.out == plan->cell[n.out], "emitted output slot");
    std::vector<int> cells_read;
    for (auto &t : read_by(n))
      if (std::count(cells_read.begin(), cells_read.end(), plan->cell[t.v]) == 0)
        cells_read.push_back(plan->cell[t.v]);
    require(op.terms == int(cells_read.size()) && op.terms <= TERMS, "emitted term count");
    for (int k = 0; k < op.terms; ++k)
      require(op.in[k] == cells_read[k] &&
                  op.c[k] == (n.kind == SUM ? factor(n.source, plan->cell, cells_read[k]) : 1),
              "emitted input slot or coefficient");
    const bool two = op.kind == SUM && n.dual != NONE;
    if (two)
      require(op.dual == plan->cell[n.dual] && op.dual != op.out, "emitted second result");
    for (int k = 0; k < op.terms; ++k)
      require(op.d[k] == factor(n.second, plan->cell, op.in[k]), "emitted second factors");
    Array &out = physical[op.out];
    require(op.size == int64_t(out.size()), "emitted cardinality");
    for (int j = 0; j < int(out.size()); ++j) {
      if (op.kind == RUN) {
        require(op.in[0] != op.out, "opaque RUN got aliased buffers");
        out[j] = mock(physical[op.in[0]], n.what, j);
      } else {
        double y = 0, z = 0;
        for (int k = 0; k < op.terms; ++k) {
          y += op.c[k] * physical[op.in[k]][j];
          z += op.d[k] * physical[op.in[k]][j];
        }
        out[j] = y;
        if (two)
          physical[op.dual][j] = z;
      }
    }
    evaluate(n, plan->shapes, lowered);
    for (int v : results(n))
      require(physical[plan->cell[v]] == lowered[v],
              "allocated evaluation differs from separate arrays");
    for (int v = 0; v < values; ++v)
      if (seen[v] && birth[v] <= i && death[v] > i)
        require(physical[plan->cell[v]] == lowered[v], "live value changed during handoff");
  }
  for (int v : outputs)
    require(physical[plan->cell[v]] == original[v], "output differs from original list");
  for (int v : step.inputs)
    if (keeps[v])
      require(physical[plan->cell[v]] == original[v], "retained input changed");
}

// Exercise Compiled::below with a solve between opaque transforms.
// Check simultaneous liveness directly, independently of the bit masks
// and of first/last in the planner. The solver kernels are never run.
void checkOverlays() {
  int before = 0, after = 0, one = 0, two = 0, rejected = 0;
  for (int lead : {0, 1, 2, 4})
    for (int tail : {0, 1, 2, 4})
      for (int width : {4, 8, 12, 16})
        for (bool keep : {false, true}) {
          Step step;
          int v = step.array({8});
          auto add = [&](int kind, int size) {
            Node n;
            n.kind = kind;
            n.source = {{{}, v}};
            n.what = int(step.whats.size());
            n.out = step.array({size});
            What w;
            w.image = step.shapes[v];
            w.result = step.shapes[n.out];
            w.iters = 5;
            step.whats.push_back(std::move(w));
            step.nodes.push_back(n);
            v = n.out;
          };
          for (int i = 0; i < lead; ++i)
            add(RUN, width);
          const int saved = v;
          if (lead)
            add(RUN, 8);
          add(SOLVE, 8);
          for (int i = 0; i < tail; ++i)
            add(RUN, width);
          if (tail)
            add(RUN, 8);
          std::vector<int> outputs{v};
          if (keep)
            outputs.push_back(saved);
          step.finish(outputs, {}, NONE, true);
          std::unique_ptr<Compiled> p(step.forward({}, {0}, Flags(outputs.size(), 1)));
          require(p->solve != NONE, "missing solve");
          int end = int(p->steps.size());
          std::vector<int> lo(p->cell.size(), end + 1), hi(p->cell.size(), -2);
          auto touch = [&](int a, int i) {
            lo[a] = std::min(lo[a], i);
            hi[a] = std::max(hi[a], i);
          };
          for (int a : p->inputs) {
            touch(a, -1);
            touch(a, end);
          }
          for (int i = 0; i < end; ++i) {
            auto visit = [&](int a) { touch(a, i); };
            p->steps[i].reads(visit);
            p->steps[i].writes(visit);
          }
          for (int a : p->outputs)
            touch(a, end);
          Flags taken(p->cells.size());
          for (auto group : p->over)
            for (int k = 0; k < group.count; ++k) {
              const int c = group.first + k;
              require(!taken.at(c) && p->lent.at(c), "missing or duplicate loan");
              taken[c] = 1;
            }
          bool any = false;
          for (int a = 0; a < int(p->cell.size()); ++a) {
            if (lo[a] > hi[a])
              continue;
            const auto group = p->over.at(p->cell[a]);
            if (!group.count)
              continue;
            any = true;
            one += group.count == 1;
            two += group.count == 2;
            before += hi[a] < p->solve;
            after += lo[a] > p->solve;
            require(hi[a] < p->solve || p->solve < lo[a], "borrower live during solve");
            for (int b = 0; b < int(p->cell.size()); ++b)
              if (group.first <= p->cell[b] && p->cell[b] < group.first + group.count)
                require(hi[a] < lo[b] || hi[b] < lo[a], "simultaneous use of loaned storage");
          }
          rejected += !any;
        }
  std::cout << before << " before solve, " << after << " after, " << one << " single, "
            << two << " double, " << rejected << " plans without overlays\n";
  require(before && after && one && two && rejected, "missing overlay coverage");
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  const uint64_t seed = std::stoull(argv[1]);
  const int cases = std::stoi(argv[2]);
  std::mt19937_64 rng(seed);
  checkOverlays();
  Coverage coverage;
  for (int i = 0; i < cases; ++i) {
    try {
      one(rng, coverage);
    } catch (const std::exception &e) {
      std::cerr << "seed " << seed << ", case " << i << ": " << e.what() << '\n';
      return 1;
    }
  }
  require(coverage.end_aliases > 0 && coverage.reused > 0 && coverage.shortened > 0 &&
              coverage.saved > 0 && coverage.unread > 0 && coverage.pairs > 0,
          "random sample missed important planner paths");
  std::cout << cases << " lists; " << coverage.end_aliases << " same-op handoffs; "
            << coverage.reused << " lists with reuse; " << coverage.shortened
            << " lists with extra temporaries; " << coverage.saved << " with saved values; "
            << coverage.unread << " outputs nobody reads; " << coverage.pairs
            << " sums with two results\n";
}
