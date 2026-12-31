// Bind an optimised CPU solver exactly as a one-turn list, with known allocations.
// The marker bytes delimit each launch and its nested operator calls in Lackey.
#include "common/list.h"
#include "solvers.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <vector>

extern "C" int64_t mrlang_cpu_layer(mrlang_solvers::Layer *, int);

namespace {
using namespace mrlang::list;
constexpr int slots = 16, stride = 512, pad = 32;
alignas(64) cx arena[slots][stride];
alignas(64) volatile unsigned char mark[64];

void check(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}

struct Call {
  int place;
  bool fail;
  std::vector<std::pair<int, int>> seen;
};

int observe(void *context, int index, int in, int out) {
  auto &call = *static_cast<Call *>(context);
  if (!index)
    call.seen.emplace_back(in, out);
  mark[call.place + (index != 0)] = 1;
  return call.fail && index == 0;
}

// A HOST step brackets the actual library SCALE step. It touches no image.
struct Scale {
  mrlang_solvers::Step steps[3]{};
  Call call;
  Program program;

  Scale(int marker, int n, void **buffers, double a, bool fail = false)
      : call{marker, fail, {}}, program{steps, buffers, observe, &call, 3, nullptr} {
    for (auto &step : steps) {
      step.kind = HOST;
      step.in = INPUT;
      step.out = OUTPUT;
    }
    steps[1].kind = SCALE;
    steps[1].size = n;
    steps[1].factor = a;
  }
};

void run(int id, int n, bool started, bool apart, bool donated, bool inverse, bool fail,
         bool segmented, bool reshape) {
  // b is solved under 2 I. Keep a bias untouched until after the solve.
  // Optional equal-size RUNs change the rank of the image and then restore it.
  const int initial = 0, rhs = 1, bias = 2, solution = 3, result = 4;
  std::vector<Shape> shapes(5, Shape{n});
  Node s;
  s.kind = SOLVE;
  s.source = {{{}, rhs}};
  s.start = started ? initial : NONE;
  s.out = solution;
  s.what = 0;
  s.t = {1, {0}};
  What system;
  system.iters = 1;
  system.identities = 1;
  Nodes nodes{s};
  int last = solution;
  if (reshape)
    for (int i = 0; i < 2; ++i) {
      Node r;
      r.kind = RUN;
      r.what = 0;
      r.source = {{{}, last}};
      last = r.out = int(shapes.size());
      shapes.push_back(i ? Shape{n} : Shape{1, n});
      nodes.push_back(r);
    }
  nodes.push_back(sum(result, {{{}, last}, {{}, bias}}));
  std::vector<int> given = {bias};
  if (started)
    given.push_back(initial);
  given.push_back(rhs);
  Flags loans(given.size(), donated);
  Compiled p(nodes, shapes, given, {result}, loans, {system}, 0);
  p.solves(0, 1, started, apart);
  p.layer.begin(&p, 0, 0, 0, 0);
  const int count = int(p.cells.size());
  check(count < slots && n + pad * 2 < stride, "arena capacity");
  check(p.solve == 2 && p.cell[solution] == CG_X, "solution slot");
  const auto &solve = p.steps[p.solve];
  for (int i = 0; i < 3; ++i)
    check(p.cell[solve.room[i]] == CG_R + i, "CG room slot");
  check((p.cell[rhs] == CG_R) == donated, "RHS donation");
  if (started)
    check((p.cell[initial] == CG_X) == donated, "start donation");
  check(p.idle == (donated ? std::vector<int>{bias} : std::vector<int>{}), "idle set");

  std::vector<void *> buffers(count);
  for (int i = 0; i < count; ++i) {
    check(entries(p.cells[i]) == n && p.over[i].count <= 1, "unexpected size");
    int owner = p.over[i].count ? p.over[i].first : i;
    check(0 <= owner && owner < count && !p.over[owner].count, "invalid owner");
    buffers[i] = &arena[owner][pad];
  }
  auto slot = [&](int v) {
    return static_cast<cx *>(buffers[p.cell[v]]);
  };
  auto index = [&](int v) {
    const auto c = p.cell[v];
    return p.over[c].count ? p.over[c].first : c;
  };
  p.layer.buffers = buffers.data();
  Scale normal(4, n, buffers.data(), 2., fail);
  Scale pre(6, n, buffers.data(), 0.5);
  Scale pass(8, n, buffers.data(), 1.);
  System K{};
  K.normal = &normal.program;
  if (inverse) {
    K.z = CG_Q;
    K.inverse = &pre.program;
  }
  p.ops[p.solve].system = &K;
  for (auto &op : p.ops)
    if (op.kind == RUN)
      op.program = &pass.program;

  // Independent logical events. SOLVE reads X and R after their initial
  // sums, writes all four cells and internally reads P and Q.
  std::vector<int> first(p.shapes.size(), -2), last_use(p.shapes.size(), NONE);
  auto touch = [&](int v, int i) {
    if (first[v] == -2)
      first[v] = i;
    last_use[v] = i;
  };
  for (int v : given)
    touch(v, -1);
  if (reshape) {
    const auto overlay = p.over[p.cell[p.steps[3].out]];
    check(overlay.count == 1 && overlay.first == CG_Q, "missing post-solve loan");
  }
  std::cout << "case " << id << ' ' << n << ' ' << started << ' ' << apart << ' '
            << donated << ' ' << inverse << ' ' << fail << ' ' << segmented << ' '
            << count << ' ' << p.steps.size() << '\n';
  for (int i = 0; i < int(p.steps.size()); ++i) {
    const Node &node = p.steps[i];
    check(node.kind == SUM || node.kind == SOLVE || node.kind == RUN, "unexpected node");
    check(node.dual == NONE && node.second.empty(), "unexpected second output");
    std::vector<int> reads, writes, named, defined{node.out};
    node.reads([&](int v) { reads.push_back(v); });
    node.writes([&](int v) { writes.push_back(v); });
    for (const auto &t : node.source)
      named.push_back(t.v);
    if (node.kind == SOLVE)
      defined.insert(defined.end(), node.room.begin(), node.room.end());
    check(reads == named && writes == defined, "missing or unexpected list operand");
    std::cout << "event";
    for (const auto &ids : {reads, writes})
      for (int v : ids)
        std::cout << ' ' << v;
    std::cout << '\n';
    touch(node.out, i);
    std::cout << "step " << i << ' '
              << (node.kind == SUM ? "sum" : node.kind == RUN ? "run" : "solve")
              << ' ' << index(node.out);
    if (node.kind == SOLVE) {
      for (int v : node.room)
        touch(v, i);
    } else {
      for (auto term : node.source) {
        touch(term.v, i);
        std::cout << ' ' << index(term.v);
      }
    }
    std::cout << '\n';
  }
  for (int v : given)
    if (!donated)
      last_use[v] = int(p.steps.size());
  last_use[result] = int(p.steps.size());
  for (int v = 0; v < int(first.size()); ++v) {
    if (first[v] == -2)
      continue;
    check(p.first[v] == first[v] && p.last[v] == last_use[v], "wrong lifetime");
    const bool retained = v == result || (first[v] == -1 && !donated);
    std::cout << "life " << v << ' ' << p.first[v] << ' ' << p.last[v] << ' '
              << p.cell[v] << ' ' << index(v) << ' ' << retained << '\n';
    for (int u = 0; u < v; ++u) {
      if (first[u] == -2 || index(u) != index(v))
        continue;
      const int lo = std::max(first[u], first[v]);
      const int hi = std::min(last_use[u], last_use[v]);
      check(lo > hi || (lo == hi && lo >= 0 && lo < int(p.steps.size()) &&
                       p.steps[lo].kind == SUM), "conflicting physical lifetimes");
    }
  }

  for (auto &row : arena)
    std::fill_n(row, stride, cx{-99, -99});
  for (int i = 0; i < n; ++i) {
    if (started)
      slot(initial)[i] = {1, 0};
    slot(rhs)[i] = {real(2 * i + 4), -2};
    slot(bias)[i] = {3, 5};
  }
  int64_t error = 0;
  mark[0] = 1;
  if (segmented) {
    for (int i = 0; i < int(p.steps.size()) && !error; ++i) {
      Layer one = p.layer;
      one.turns = 0;
      one.begin = nullptr;
      one.count = 1;
      one.ops = &p.ops[i];
      mark[16 + i] = 1;
      error = mrlang_cpu_layer(&one, 1);
    }
  } else {
    error = mrlang_cpu_layer(&p.layer, 1);
  }
  mark[1] = 1;
  check(error == (fail ? -1 : 0), "host failure propagation");
  const int warm = apart ? CG_P : CG_X;
  check(normal.call.seen.size() == (fail || !started ? 1 : 2), "operator count");
  for (int i = 0; i < int(normal.call.seen.size()); ++i)
    check(normal.call.seen[i] == std::make_pair(started && i == 0 ? warm : int(CG_P),
                                                int(CG_Q)), "operator touched staged storage");
  check(pre.call.seen.size() == (inverse && !fail ? 1 : 0), "inverse count");
  if (!pre.call.seen.empty())
    check(pre.call.seen[0] == std::make_pair(int(CG_R), int(CG_Q)), "inverse alias");
  for (int i = 0; i < n; ++i) {
    if (!fail)
      check(slot(result)[i].x == i + 5 && slot(result)[i].y == 4, "wrong final image");
    if (!donated) {
      check(slot(rhs)[i].x == 2 * i + 4 && slot(rhs)[i].y == -2, "borrowed rhs");
      check(slot(bias)[i].x == 3 && slot(bias)[i].y == 5, "borrowed bias");
      if (started)
        check(slot(initial)[i].x == 1 && slot(initial)[i].y == 0, "borrowed start");
    }
  }
  for (auto &row : arena)
    for (int i = 0; i < stride; ++i)
      if (i < pad || i >= pad + n)
        check(row[i].x == -99 && row[i].y == -99, "guard changed");
}
} // namespace

int main() {
  std::cout << "arena " << reinterpret_cast<uintptr_t>(arena) << ' ' << sizeof(arena)
            << ' ' << sizeof(arena[0]) << ' ' << pad * sizeof(cx) << ' ' << sizeof(cx)
            << ' ' << reinterpret_cast<uintptr_t>(mark) << '\n';
  int id = 0;
  for (bool segmented : {false, true})
    for (int mode = 0; mode < 6; ++mode)
      for (bool donated : {false, true})
        run(id++, donated ? 257 : 17, mode != 0, mode >= 2, donated, mode == 3,
            mode == 4, segmented, mode == 5);
}
