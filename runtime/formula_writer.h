// The host's part of formula.h: from the nodes of an equation to a program.

#ifndef MRLANG_FORMULA_WRITER_H
#define MRLANG_FORMULA_WRITER_H

#include "formula.h"

#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mrlang_formula {

struct Program {
  std::vector<Step> steps;
  std::vector<Port> ports;
  int registers = 0;
};

/// Nodes in the order they were made, each once, without operations that do nothing.
class Graph {
public:
  std::vector<Node> nodes;
  std::vector<std::vector<int>> lists; // what a ROWS is made of

  int rows(int table, int kind, const std::vector<int> &of) {
    const auto found = known.emplace(of, int(lists.size()));
    if (found.second)
      lists.push_back(of);
    return keep({ROWS, table, found.first->second, kind, 0});
  }
  int part(int rows, int number) { return keep({PART, rows, number, -1, 0}); }

  /// `then(a)` for all nodes that a node is made of; `chosen`: also what it chooses by.
  template <class F> void arguments(const Node &n, bool chosen, F then) const {
    if (n.op == CONST || n.op == LOAD)
      return;
    if (n.op == ROWS) {
      for (int a : lists[n.b])
        then(a);
      return;
    }
    then(n.a);
    if (n.op == PART)
      return;
    if (n.b >= 0)
      then(n.b);
    if (chosen && n.c >= 0)
      then(n.c);
  }

  int constant(double value) { return keep({CONST, -1, -1, -1, value}); }
  int load(int array, int item, int part) { return keep({LOAD, array, item, part, 0}); }

  int make(int op, int a, int b = -1, int c = -1) {
    const bool ka = is(a), kb = b >= 0 && is(b);
    if (op == SELECT) {
      if (is(c))
        return of(c) != 0 ? a : b;
      if (a == b)
        return a;
    } else if (ka && (b < 0 || kb)) {
      return constant(computed(op, of(a), kb ? of(b) : 0));
    }
    switch (op) {
    case ADD:
      if (ka)
        return make(ADD, b, a);
      if (kb && of(b) == 0)
        return a;
      if (kb && nodes[a].op == ADD && is(nodes[a].b))
        return make(ADD, nodes[a].a, constant(of(nodes[a].b) + of(b)));
      if (!kb && nodes[b].op == MUL && is(nodes[b].b) && of(nodes[b].b) == -1)
        return make(SUB, a, nodes[b].a);
      if (!kb && nodes[a].op == MUL && is(nodes[a].b) && of(nodes[a].b) == -1)
        return make(SUB, b, nodes[a].a);
      break;
    case SUB:
      if (kb)
        return make(ADD, a, constant(-of(b)));
      if (ka && of(a) == 0)
        return make(MUL, b, constant(-1));
      if (a == b)
        return constant(0);
      break;
    case MUL:
      if (ka)
        return make(MUL, b, a);
      if (kb && (of(b) == 0 || of(b) == 1))
        return of(b) == 0 ? b : a;
      if (kb && nodes[a].op == MUL && is(nodes[a].b))
        return make(MUL, nodes[a].a, constant(of(nodes[a].b) * of(b)));
      // A sign goes to the sum that a product is in, which subtracts it.
      for (int k = 0; k < 2 && !kb; ++k) {
        const int less = k ? b : a, other = k ? a : b;
        if (nodes[less].op == MUL && is(nodes[less].b) && of(nodes[less].b) == -1)
          return make(MUL, make(MUL, nodes[less].a, other), constant(-1));
      }
      break;
    case DIV:
      if (kb)
        return make(MUL, a, constant(1 / of(b)));
      if (ka && of(a) == 0)
        return a;
      break;
    case POW:
      if (kb && power(a, of(b)) >= 0)
        return power(a, of(b));
      break;
    default:
      break;
    }
    if ((op == ADD || op == MUL || op == MAX || op == MIN || op == EQUAL) && !kb && a > b)
      std::swap(a, b);
    return keep({op, a, b, c, 0});
  }

  int add(int a, int b) { return a < 0 ? b : b < 0 ? a : make(ADD, a, b); }
  int times(int a, double k) { return make(MUL, a, constant(k)); }

  /// What the node changes by with its first and second argument; -1 for nothing.
  std::pair<int, int> slopes(int i) {
    const Node n = nodes[i];
    switch (n.op) {
    case ADD:
      return {constant(1), constant(1)};
    case SUB:
      return {constant(1), constant(-1)};
    case MUL:
      return {n.b, n.a};
    case DIV: {
      const int over = make(DIV, constant(1), n.b);
      return {over, times(make(MUL, i, over), -1)};
    }
    case MAX: {
      const int first = make(LESS, n.b, n.a);
      return {first, make(SUB, constant(1), first)};
    }
    case MIN: {
      const int first = make(LESS, n.a, n.b);
      return {first, make(SUB, constant(1), first)};
    }
    case ATAN2: {
      const int size = make(ADD, make(MUL, n.a, n.a), make(MUL, n.b, n.b));
      return {make(DIV, n.b, size), times(make(DIV, n.a, size), -1)};
    }
    case POW: {
      const int less = make(POW, n.a, make(ADD, n.b, constant(-1)));
      return {make(MUL, less, n.b), is(n.b) ? -1 : make(MUL, i, make(LOG, n.a))};
    }
    case SELECT:
      return {make(SELECT, constant(1), constant(0), n.c),
              make(SELECT, constant(0), constant(1), n.c)};
    case EXP:
      return {i, -1};
    case LOG:
      return {make(DIV, constant(1), n.a), -1};
    case SQRT:
      return {make(DIV, constant(.5), i), -1};
    case SIN:
      return {make(COS, n.a), -1};
    case COS:
      return {times(make(SIN, n.a), -1), -1};
    case TANH:
      return {make(SUB, constant(1), make(MUL, i, i)), -1};
    case ERF:
      return {times(make(EXP, times(make(MUL, n.a, n.a), -1)), 1.1283791670955126), -1};
    case ABS:
      return {make(SELECT, constant(-1), constant(1), make(LESS, n.a, constant(0))), -1};
    default: // constants, maps, and what jumps
      return {-1, -1};
    }
  }

  bool is(int i) const { return nodes[i].op == CONST; }
  double of(int i) const { return nodes[i].value; }

private:
  struct Hash {
    size_t operator()(const Node &n) const {
      uint64_t bits, h = 1469598103934665603u;
      std::memcpy(&bits, &n.value, sizeof bits);
      for (uint64_t v : {uint64_t(n.op), uint64_t(n.a), uint64_t(n.b), uint64_t(n.c), bits})
        h = (h ^ v) * 1099511628211u, h ^= h >> 29;
      return h;
    }
  };
  struct Same {
    bool operator()(const Node &a, const Node &b) const {
      return a.op == b.op && a.a == b.a && a.b == b.b && a.c == b.c &&
             !std::memcmp(&a.value, &b.value, sizeof a.value);
    }
  };
  std::unordered_map<Node, int, Hash, Same> seen;
  std::map<std::vector<int>, int> known;

  int keep(Node n) {
    if (n.op == CONST && n.value == 0)
      n.value = 0; // not -0
    const auto found = seen.emplace(n, int(nodes.size()));
    if (found.second)
      nodes.push_back(n);
    return found.first->second;
  }

  int power(int a, double b) {
    if (b == 0)
      return constant(1);
    if (b == 1)
      return a;
    if (b == .5)
      return make(SQRT, a);
    if (b < 0 && b >= -4 && (b == std::floor(b) || b == -.5))
      return make(DIV, constant(1), power(a, -b));
    if (b == 2 || b == 3 || b == 4) {
      const int two = make(MUL, a, a);
      return b == 2 ? two : make(MUL, two, b == 3 ? a : two);
    }
    return -1;
  }

  static double computed(int op, double a, double b) {
    switch (op) {
    case ADD: return a + b;
    case SUB: return a - b;
    case MUL: return a * b;
    case DIV: return a / b;
    case MAX: return std::max(a, b);
    case MIN: return std::min(a, b);
    case ATAN2: return std::atan2(a, b);
    case POW: return std::pow(a, b);
    case LESS: return a < b;
    case EQUAL: return a == b;
    case EXP: return std::exp(a);
    case LOG: return std::log(a);
    case SQRT: return std::sqrt(a);
    case SIN: return std::sin(a);
    case COS: return std::cos(a);
    case TANH: return std::tanh(a);
    case ERF: return std::erf(a);
    case ABS: return std::fabs(a);
    default: return std::floor(a);
    }
  }
};

/// Writes an equation's nodes and their derivatives into a graph, a contrast at a time.
class Writer {
public:
  /// `outputs`: the real and the imaginary part of every contrast, -1 for none.
  /// `parts`: of an unknown, two where it is complex.  `sizes`: inputs, outputs, function
  /// and rows of each table, and `lists` what the nodes with one take.
  Writer(const Node *nodes, int count, const int32_t *outputs, int contrasts, int unknowns,
         int parts, const int32_t *sizes, const int32_t *lists)
      : from(nodes, nodes + count), outputs(outputs, outputs + 2 * contrasts),
        unknowns(unknowns), parts(parts), sizes(sizes), lists(lists), copies(count, -1) {}

  /// The contrasts [first, first + images) as items from 0; false where a program would
  /// be too long.
  bool write(int what, int first, int images, Program &out) {
    for (int t = 0; t < images; ++t)
      for (int part = 0; part < 2; ++part) {
        const int y = outputs[2 * (first + t) + part];
        if (y < 0)
          continue;
        const int made = copy(y);
        if (what & GIVES_SIGNAL)
          store(made, SIGNAL, t, part);
        if (what & GIVES_PRODUCT)
          store(or_zero(tangent(made)), SIGNAL, t, part);
      }
    if (what & (GIVES_ADJOINT | GIVES_MATRIX | GIVES_NORMAL))
      backwards(what, first, images);
    if (g.nodes.size() >= (size_t(1) << 24) || !scheduled(out, false))
      return false;
    Program other;
    if (!blocks.empty() && scheduled(other, true) && 10 * other.registers <= 9 * out.registers)
      out = std::move(other);
    return true;
  }

private:
  struct Store {
    int node;
    Port port; // or none, for what is only to be known by then
  };

  Graph g;
  const std::vector<Node> from;
  const std::vector<int32_t> outputs;
  const int unknowns, parts;
  const int32_t *const sizes, *const lists;
  std::vector<int> copies;
  std::unordered_map<int, int> tangents;
  std::vector<Store> stores;

  int inputs(const Node &n) const { return sizes[4 * n.a]; }
  int outputs_of(const Node &n) const { return sizes[4 * n.a + 1]; }
  /// Whether a node with a table has no derivative.
  bool jumps(const Node &n) const { return n.op == ROWS && sizes[4 * n.a + 2] >= TAKEN; }
  int or_zero(int i) { return i < 0 ? g.constant(0) : i; }
  void store(int node, int array, int item, int part) {
    stores.push_back({node, {array, item, part}});
  }

  /// Nodes in `g`, what they are made of first.
  int copy(int root) {
    std::vector<int> open{root};
    while (!open.empty()) {
      const int i = open.back();
      const Node &n = from[i];
      if (copies[i] >= 0) {
        open.pop_back();
        continue;
      }
      if (n.op == CONST || n.op == LOAD) {
        copies[i] = n.op == CONST ? g.constant(n.value) : g.load(n.a, n.b, n.c);
        open.pop_back();
        continue;
      }
      bool ready = true;
      const auto want = [&](int a) {
        if (a >= 0 && copies[a] < 0)
          open.push_back(a), ready = false;
      };
      if (n.op == ROWS || n.op == PART) {
        for (int d = 0; n.op == ROWS && d < inputs(n); ++d)
          want(lists[n.b + d]);
        if (n.op == PART)
          want(n.a);
        if (!ready)
          continue;
        std::vector<int> of;
        for (int d = 0; n.op == ROWS && d < inputs(n); ++d)
          of.push_back(copies[lists[n.b + d]]);
        copies[i] = n.op == ROWS ? g.rows(n.a, VALUES, of) : g.part(copies[n.a], n.b);
        open.pop_back();
        continue;
      }
      for (int a : {n.c, n.b, n.a})
        want(a);
      if (!ready)
        continue;
      copies[i] = g.make(n.op, copies[n.a], n.b < 0 ? -1 : copies[n.b], n.c < 0 ? -1 : copies[n.c]);
      open.pop_back();
    }
    return copies[root];
  }

  /// The change of a node with that of the unknowns, -1 for none.
  int tangent(int root) {
    std::vector<int> open{root};
    while (!open.empty()) {
      const int i = open.back();
      if (tangents.count(i)) {
        open.pop_back();
        continue;
      }
      const Node n = g.nodes[i];
      if (n.op == LOAD && n.a == UNKNOWNS) {
        tangents[i] = g.load(CHANGES, n.b, n.c);
        open.pop_back();
        continue;
      }
      bool ready = true;
      g.arguments(n, false, [&](int a) {
        if (!tangents.count(a))
          open.push_back(a), ready = false;
      });
      if (!ready)
        continue;
      open.pop_back();
      int sum = -1;
      if (n.op == ROWS) {
        std::vector<int> of = g.lists[n.b];
        bool any = false;
        for (size_t d = 0, count = of.size(); d < count; ++d) {
          any |= tangents[of[d]] >= 0;
          of.push_back(or_zero(tangents[of[d]]));
        }
        tangents[i] = any && !jumps(n) ? g.rows(n.a, FORTH, of) : -1;
        continue;
      }
      if (n.op == PART) {
        tangents[i] = tangents[n.a] < 0 ? -1 : g.part(tangents[n.a], n.b);
        continue;
      }
      const int of[2] = {n.a, n.b};
      if ((n.a >= 0 && n.op != CONST && n.op != LOAD && tangents[n.a] >= 0) ||
          (n.b >= 0 && n.op != CONST && n.op != LOAD && tangents[n.b] >= 0)) {
        const auto by = g.slopes(i);
        for (int k = 0; k < 2; ++k) {
          const int slope = k ? by.second : by.first;
          if (of[k] >= 0 && slope >= 0 && tangents[of[k]] >= 0)
            sum = g.add(sum, g.make(MUL, slope, tangents[of[k]]));
        }
      }
      tangents[i] = sum;
    }
    return tangents[root];
  }

  /// The nodes that `roots` are made of and that change with the unknowns, in order.
  std::vector<int> cone(std::vector<int> open) {
    std::vector<int> found;
    std::unordered_map<int, char> seen;
    for (; !open.empty();) {
      const int i = open.back();
      open.pop_back();
      if (i < 0 || !changes(i) || !seen.emplace(i, 1).second)
        continue;
      found.push_back(i);
      g.arguments(g.nodes[i], false, [&](int a) { open.push_back(a); });
    }
    std::sort(found.begin(), found.end());
    return found;
  }

  std::vector<signed char> moving;
  bool changes(int i) {
    for (int k = int(moving.size()); k <= i; ++k) {
      const Node &n = g.nodes[k];
      bool any = n.op == LOAD && n.a == UNKNOWNS;
      if (!jumps(n))
        g.arguments(n, false, [&](int a) { any |= moving[a] != 0; });
      moving.push_back(any);
    }
    return moving[i];
  }

  using Sums = std::unordered_map<int, int>;

  /// Hands what is known of `i` to its arguments: to `shared` what others use too.
  void pull(int i, int of_it, Sums &own, Sums &shared, const std::unordered_map<int, int> &users) {
    const Node n = g.nodes[i];
    if (n.op == CONST || n.op == LOAD)
      return;
    if (n.op == PART) { // kept until all of them are there, which are used after it
      Sums &to = users.at(n.a) > 1 ? shared : own;
      to[~i] = of_it;
      to.emplace(n.a, g.constant(0));
      return;
    }
    if (n.op == ROWS) {
      const std::vector<int> x = g.lists[n.b];
      std::vector<int> all = x;
      for (int p = 0; p < outputs_of(n); ++p) {
        const auto found = own.find(~g.part(i, p));
        all.push_back(found == own.end() ? g.constant(0) : found->second);
      }
      const int back = g.rows(n.a, BACK, all);
      for (size_t d = 0; d < x.size(); ++d)
        if (changes(x[d]))
          add(users.at(x[d]) > 1 ? shared : own, x[d], g.part(back, int(d)));
      return;
    }
    const int of[2] = {n.a, n.b};
    const auto by = g.slopes(i);
    for (int k = 0; k < 2; ++k) {
      const int slope = k ? by.second : by.first;
      if (of[k] < 0 || slope < 0 || !changes(of[k]))
        continue;
      add(users.at(of[k]) > 1 ? shared : own, of[k], g.make(MUL, slope, of_it));
    }
  }

  /// J^H v, J^H J d, or J itself.  Of a contrast, first what it alone needs; what several need is
  /// followed to the unknowns once, at the end.
  void backwards(int what, int first, int images) {
    const bool matrix = what & GIVES_MATRIX; // whose rows go to the unknowns one by one
    std::vector<std::vector<int>> cones;
    std::vector<std::pair<int, int>> rows; // a contrast's parts, or one of them
    std::vector<Port> of;
    for (int t = 0; t < images; ++t) {
      const int32_t *y = &outputs[2 * (first + t)];
      const int parts[2] = {y[0] < 0 ? -1 : copy(y[0]), y[1] < 0 ? -1 : copy(y[1])};
      if (!matrix)
        rows.push_back({parts[0], parts[1]}), of.push_back({0, t, 0});
      for (int p = 0; matrix && p < 2; ++p)
        if (parts[p] >= 0)
          rows.push_back({p ? -1 : parts[0], p ? parts[1] : -1}), of.push_back({0, t, p});
    }
    std::unordered_map<int, int> users;
    for (const auto &r : rows) {
      cones.push_back(cone({r.first, r.second}));
      for (int i : cones.back())
        users[i] = matrix ? 1 : users[i] + 1;
    }
    Sums shared;
    for (size_t r = 0; r < rows.size(); ++r) {
      Sums own;
      for (int p = 0; p < 2; ++p) {
        const int y = p ? rows[r].second : rows[r].first;
        if (y >= 0 && changes(y))
          add(users.at(y) > 1 ? shared : own, y,
              matrix                  ? g.constant(1)
              : (what & GIVES_NORMAL) ? or_zero(tangent(y))
                                      : g.load(IMAGES, of[r].item, p));
      }
      for (size_t k = cones[r].size(); k-- > 0;) {
        const auto found = own.find(cones[r][k]);
        if (found != own.end())
          pull(cones[r][k], found->second, own, shared, users);
      }
      for (int u = 0; u < unknowns * parts; ++u) {
        const int c = u / parts, x = g.load(UNKNOWNS, c, u % parts);
        const auto found = own.find(x);
        if (matrix)
          store(found == own.end() ? g.constant(0) : found->second, DERIVATIVE,
                of[r].item * unknowns + c, of[r].part);
        else if (found != own.end())
          add(shared, x, found->second);
      }
      // So much is done before the next contrast is looked at.
      for (int i : cones[r])
        if (const auto found = shared.find(i); found != shared.end())
          stores.push_back({found->second, {-1, 0, 0}});
    }
    if (matrix)
      return;
    std::vector<int> order;
    for (const auto &u : users)
      if (u.second > 1)
        order.push_back(u.first);
    std::sort(order.begin(), order.end());
    for (size_t k = order.size(); k-- > 0;) {
      const auto found = shared.find(order[k]);
      if (found != shared.end())
        pull(order[k], int(found->second), shared, shared, users);
    }
    for (int u = 0; u < unknowns * parts; ++u) {
      const auto found = shared.find(g.load(UNKNOWNS, u / parts, u % parts));
      store(found == shared.end() ? g.constant(0) : found->second, GRADIENT, u / parts, u % parts);
    }
  }

  void add(Sums &to, int i, int more) {
    const auto old = to.find(i);
    if (old == to.end())
      to.emplace(i, more);
    else
      old->second = g.make(ADD, old->second, more);
  }

  // --- from the graph to steps --------------------------------------------------------

  std::vector<int> uses;    // of a node by what is needed
  std::vector<char> done;   // its value is known
  std::vector<int> partner; // the cosine beside a sine, and the other way round
  std::vector<Step> *steps = nullptr;
  std::vector<int> names[4]; // to, a, b, c of every step, before they have registers
  int next = 0;
  /// Names whose registers follow each other, -1 for one that nobody reads.
  std::vector<std::vector<int>> blocks;
  std::vector<int> block_of; // a name's, or -1
  std::vector<int> now;      // the name that a node's value has, mostly its own number
  bool forgets = false;
  std::vector<char> waiting; // for the end, to be stored
  std::unordered_map<int, std::vector<int>> parts_of; // a ROWS' that are needed
  std::unordered_map<int, int> laid_at; // the first port of a block of inputs that is none
  bool alone = false;   // whether one step has a table
  bool written = false; // whether a store of a signal is among the steps

  void step(int op, int to, int a = -1, int b = -1, int c = -1, double k = 0) {
    steps->push_back({uint16_t(op), 0, 0, 0, 0, 0, float(k)});
    const int all[4] = {to, a, b, c};
    for (int i = 0; i < 4; ++i) {
      const bool node = op != ROWS && all[i] >= 0 && all[i] < int(now.size()) &&
                        !(op == LOAD && i == 1) && !(op == STORE && i == 2) && !(op == TAKE && i > 1);
      names[i].push_back(node ? now[all[i]] : all[i]);
    }
  }

  /// A product that is used once, in a sum: they are one step.
  bool joins(int i) const { return g.nodes[i].op == MUL && uses[i] == 1 && !done[i]; }
  /// The product in the sum `n`, 0 or 1, or -1.
  int product(const Node &n) const {
    if (n.op == SUB) // the second one
      return !g.is(n.a) && !g.is(n.b) && joins(n.b) ? 1 : -1;
    if (n.op != ADD || g.is(n.b))
      return -1;
    return joins(n.b) ? 1 : joins(n.a) ? 0 : -1;
  }

  /// The steps from what a node begins with to it, of the longest way.
  void raised(int root, std::vector<int> &height) const {
    std::vector<int> open{root}; // a node may be made of later ones (`joined`)
    while (!open.empty()) {
      const int i = open.back();
      int most = 0;
      bool ready = true;
      if (!height[i])
        g.arguments(g.nodes[i], true, [&](int a) {
          if (!height[a])
            open.push_back(a), ready = false;
          most = std::max(most, height[a]);
        });
      if (!ready)
        continue;
      open.pop_back();
      if (!height[i])
        height[i] = most + 1;
    }
  }

  /// The first input of a ROWS.
  int first_of(const Node &n) const { return g.lists[n.b].front(); }
  /// Whether a node is a number of a table's row, which is read where it lies.
  bool takes(const Node &n) const {
    return n.op == PART && g.nodes[n.a].op == ROWS && sizes[4 * g.nodes[n.a].a + 2] == TAKEN;
  }
  /// Whether a step's inputs are read from the images: where it alone has a table, looks for
  /// a row, which starts with a copy of them, and nothing is written yet.
  bool lies(const Node &n) const {
    const int shape = sizes[4 * n.a + 2];
    if (shape < NEAREST || inputs(n) > (shape == NEAREST ? 1 : 2) * WRITTEN)
      return false;
    const std::vector<int> &of = g.lists[n.b];
    return alone && !written &&
           std::all_of(of.begin(), of.end(), [&](int a) { return g.nodes[a].op == LOAD; });
  }

  /// What has to be known before a node is.
  void needs(int i, std::vector<int> &to) const {
    const Node &n = g.nodes[i];
    to.clear();
    const auto want = [&](int a) {
      if (a >= 0 && !g.is(a))
        to.push_back(a);
    };
    if (n.op == LOAD || n.op == CONST)
      return;
    if (takes(n))
      return want(first_of(g.nodes[n.a]));
    if (n.op == ROWS && lies(n))
      return;
    if (n.op == ROWS || n.op == PART)
      return g.arguments(n, true, want);
    const int at = product(n);
    if (at >= 0) {
      const Node &m = g.nodes[at ? n.b : n.a];
      want(m.a), want(m.b), want(at ? n.a : n.b);
    } else {
      want(n.a), want(n.b), want(n.c);
    }
  }

  /// The name that holds a node, a constant's made where it is used.
  int held(int i) {
    if (!g.is(i))
      return i;
    step(CONST, next, -1, -1, -1, g.of(i));
    block_of.push_back(-1);
    return next++;
  }

  void write_step(int i, std::vector<Port> &ports) {
    const Node n = g.nodes[i];
    const auto k = [&](int a) { return g.of(a); };
    done[i] = 1;
    if (n.op == LOAD) {
      ports.push_back({n.a, n.b, n.c});
      step(LOAD, i, int(ports.size()) - 1);
      return;
    }
    if (takes(n)) {
      const Node &row = g.nodes[n.a];
      step(TAKE, i, held(first_of(row)), row.a, n.b);
      return;
    }
    if (n.op == ROWS) {
      std::vector<int> in, out = parts_of[i];
      const std::vector<int> &of = g.lists[n.b];
      const bool laid = lies(n);
      if (laid) {
        laid_at[int(blocks.size())] = int(ports.size());
        for (int a : of)
          ports.push_back({g.nodes[a].a, g.nodes[a].b, g.nodes[a].c});
      }
      for (int a : laid ? std::vector<int>() : of) {
        // Worked out where it is read, unless it is so for others, or more than once.
        if (!g.is(a) && block_of[now[a]] < 0 && std::count(of.begin(), of.end(), a) == 1) {
          in.push_back(now[a]), block_of[now[a]] = int(blocks.size());
          continue;
        }
        in.push_back(next++);
        block_of.push_back(int(blocks.size()));
        if (g.is(a))
          step(CONST, in.back(), -1, -1, -1, k(a));
        else
          step(MULK, in.back(), a, -1, -1, 1);
      }
      for (int p : out)
        if (p >= 0)
          done[p] = 2, block_of[p] = int(blocks.size()) + 1;
      blocks.push_back(std::move(in)), blocks.push_back(std::move(out));
      step(ROWS, int(blocks.size()) - 1, int(blocks.size()) - 2, n.a, laid ? LAID : n.c);
      // Beside many rows, even all other steps so far cost nothing: what is needed later
      // may be worked out again then, and takes no registers during the rows.
      const double work = double(sizes[4 * n.a + 3]) * (inputs(n) + outputs_of(n));
      done[i] = 2;
      if (forgets && work > 64. * steps->size())
        for (int a = 0; a < int(done.size()); ++a)
          if (done[a] == 1 && !waiting[a])
            done[a] = 0, now[a] = next++, block_of.push_back(-1);
      return;
    }
    done[i] = 0;
    const int at = product(n);
    done[i] = 1;
    if (at >= 0) {
      const Node m = g.nodes[at ? n.b : n.a];
      const int other = at ? n.a : n.b;
      const bool less = n.op == SUB;
      if (g.is(m.b))
        step(FMAK, i, m.a, -1, other, less ? -k(m.b) : k(m.b));
      else
        step(less ? FNMA : FMA, i, m.a, m.b, other);
    } else if (n.op == ADD && g.is(n.b)) {
      step(ADDK, i, n.a, -1, -1, k(n.b));
    } else if (n.op == MUL && g.is(n.b)) {
      step(MULK, i, n.a, -1, -1, k(n.b));
    } else if ((n.op == SUB || n.op == DIV) && g.is(n.a)) {
      step(n.op == SUB ? KSUB : KDIV, i, n.b, -1, -1, k(n.a));
    } else if ((n.op == SIN || n.op == COS) && partner[i] >= 0) {
      const int other = partner[i];
      done[other] = 1;
      step(SINCOS, n.op == SIN ? i : other, n.a, -1, n.op == SIN ? other : i);
    } else {
      const int a = held(n.a), b = n.b < 0 ? -1 : held(n.b), c = n.c < 0 ? -1 : held(n.c);
      step(n.op, i, a, b, c);
    }
  }

  /// Whether a node is made of `one`, itself or on the way.
  bool made_of(int i, int one) const {
    std::vector<int> open{i};
    std::vector<char> seen(g.nodes.size(), 0);
    while (!open.empty()) {
      const int a = open.back();
      open.pop_back();
      if (a == one)
        return true;
      if (seen[a])
        continue;
      seen[a] = 1;
      g.arguments(g.nodes[a], true, [&](int b) { open.push_back(b); });
    }
    return false;
  }

  /// Sums over a table and their derivative at the same place in one step, where the
  /// derivative does not wait for them.
  void joined(const std::vector<char> &needed) {
    const int count = int(g.nodes.size());
    std::vector<int> all;
    for (int i = 0; i < count; ++i)
      if (needed[i] && g.nodes[i].op == ROWS)
        all.push_back(i);
    for (int one : all) {
      const Node v = g.nodes[one];
      if (v.c != VALUES)
        continue;
      const std::vector<int> x = g.lists[v.b];
      for (int other : all) {
        const Node o = g.nodes[other];
        const std::vector<int> &of = g.lists[o.b];
        if ((o.c != FORTH && o.c != BACK) || o.a != v.a || !std::equal(x.begin(), x.end(), of.begin()) ||
            made_of(other, one))
          continue;
        const int behind = o.c == BACK ? inputs(o) : outputs_of(o);
        g.nodes[other].c |= ALSO;
        for (Node &n : g.nodes)
          if (n.op == PART && n.a == one)
            n.a = other, n.b += behind;
        break;
      }
    }
  }

  /// The steps in the order in which the stores ask for them.
  /// `forget`: see write_step.
  bool scheduled(Program &out, bool forget) {
    forgets = forget;
    blocks.clear(), parts_of.clear(), laid_at.clear();
    for (auto &n : names)
      n.clear();
    const int count = int(g.nodes.size());
    std::vector<char> needed(count, 0);
    std::vector<int> open, of;
    const auto use = [&](int i) {
      if (i < 0)
        return;
      ++uses[i];
      if (!needed[i])
        needed[i] = 1, open.push_back(i);
    };
    const auto mark = [&] {
      needed.assign(count, 0), uses.assign(count, 0);
      for (const Store &s : stores)
        if (s.port.array >= 0)
          use(s.node);
      while (!open.empty()) {
        const Node n = g.nodes[open.back()];
        open.pop_back();
        g.arguments(n, true, use);
      }
    };
    mark();
    if (!g.lists.empty())
      joined(needed), mark();
    waiting.assign(count, 0);
    done.assign(count, 0), partner.assign(count, -1), block_of.assign(count, -1);
    for (int i = 0; i < count; ++i)
      if (needed[i] && g.nodes[i].op == PART && !takes(g.nodes[i])) {
        const Node &n = g.nodes[i], &r = g.nodes[n.a];
        auto &all = parts_of[n.a];
        const int own = (r.c & 3) == BACK ? inputs(r) : outputs_of(r);
        all.resize(own + (r.c & ALSO ? outputs_of(r) : 0), -1);
        all[n.b] = i;
      }
    alone = parts_of.size() == 1, written = false;
    std::unordered_map<int, int> sines;
    for (int i = 0; i < count; ++i)
      if (needed[i] && g.nodes[i].op == SIN)
        sines.emplace(g.nodes[i].a, i);
    for (int i = 0; i < count; ++i)
      if (needed[i] && g.nodes[i].op == COS)
        if (const auto s = sines.find(g.nodes[i].a); s != sines.end())
          partner[i] = s->second, partner[s->second] = i;

    std::vector<int> height(count, 0);
    for (int i = 0; i < count; ++i)
      raised(i, height);

    out = {};
    steps = &out.steps, next = count;
    now.resize(count);
    std::iota(now.begin(), now.end(), 0);
    // No image is read again once the signal is written, which may lie in the same place:
    // a few numbers of it wait until the end.
    std::vector<std::pair<int, Port>> last;
    const bool waits = forget && std::count_if(stores.begin(), stores.end(), [](const Store &s) {
                                   return s.port.array == SIGNAL;
                                 }) <= 8;
    const auto stored = [&](int from, const Port &port) {
      out.ports.push_back(port), written |= port.array == SIGNAL;
      step(STORE, -1, from, int(out.ports.size()) - 1);
    };
    for (const Store &s : stores) {
      if (!needed[s.node] || (s.port.array < 0 && joins(s.node)))
        continue;
      if (!g.is(s.node))
        open.push_back(s.node);
      while (!open.empty()) {
        const int i = open.back();
        if (done[i]) {
          open.pop_back();
          continue;
        }
        bool ready = true;
        needs(i, of);
        // First what takes the most steps to come to: a sum so far before the next
        // term's factors, which would all wait for it.
        std::stable_sort(of.begin(), of.end(),
                         [&](int a, int b) { return height[a] > height[b]; });
        for (int k = int(of.size()); k-- > 0;)
          if (!done[of[k]])
            open.push_back(of[k]), ready = false;
        if (ready)
          open.pop_back(), write_step(i, out.ports);
      }
      if (s.port.array < 0)
        continue;
      const int from = held(s.node);
      if (waits && s.port.array == SIGNAL) {
        last.push_back({from, s.port});
        if (!g.is(s.node))
          waiting[s.node] = 1;
      } else {
        stored(from, s.port);
      }
    }
    for (const auto &[from, port] : last)
      stored(from, port);
    if (!blocks.empty())
      read_again(out);
    return out.ports.size() < 65536 && registers(out);
  }

  struct Ends {
    uint16_t few;
    Range values;
  };
  /// Which of a table step's results are read.
  Ends ends_of(const std::vector<int> &out, int kind, int table) const {
    const int first = (kind & 3) == BACK ? sizes[4 * table] : sizes[4 * table + 1];
    Ends ends{0, {uint16_t(out.size() - first), 0}};
    for (int i = 0; i < int(out.size()); ++i) {
      if (out[i] < 0)
        continue;
      if (i < first)
        ends.few = uint16_t(i + 1);
      else
        ends.values.from = std::min(ends.values.from, uint16_t(i - first)),
        ends.values.to = uint16_t(i - first + 1);
    }
    return ends;
  }

  /// Whether names[k][s] is read by step s: a name, not the number of a port.
  bool read(const Program &out, size_t s, int k) const {
    const int op = out.steps[s].op;
    return op != ROWS && names[k][s] >= 0 && !(op == LOAD && k == 1) && !(op == STORE && k == 2) &&
           !(op == SINCOS && k == 3) && !(op == TAKE && k > 1);
  }

  /// Beside the many rows of a table reading an array costs nothing, while registers decide
  /// how many voxels a card's block of threads has.  So what was read is read again
  /// where it is needed long after; not once a signal is stored, which may be done in the
  /// memory of the unknowns.
  void read_again(Program &out) {
    constexpr int LONG = 8; // steps
    const std::vector<Step> all = std::move(out.steps);
    std::vector<int> old[4];
    for (int k = 0; k < 4; ++k)
      old[k] = std::move(names[k]), names[k].clear();
    out.steps.clear();
    struct Read {
      Step how;
      int from[3], name, at;
    };
    std::unordered_map<int, Read> held; // by the first name
    int now = 0;
    bool stored = false;
    for (size_t s = 0; s < all.size(); ++s) {
      out.steps.push_back(all[s]); // so that `read` knows it
      for (int k = 0; k < 4; ++k)
        names[k].push_back(old[k][s]);
      const size_t here = out.steps.size() - 1;
      int of[4] = {names[0][here], names[1][here], names[2][here], names[3][here]};
      std::vector<Read> again;
      for (int k = 1; k < 4; ++k) {
        const auto found = read(out, here, k) ? held.find(of[k]) : held.end();
        if (found == held.end())
          continue;
        Read &r = found->second;
        if (now - r.at > LONG && (!stored || r.how.op == TAKE)) {
          r.name = next++, block_of.push_back(-1);
          again.push_back(r);
        }
        of[k] = r.name, r.at = now;
      }
      out.steps.pop_back();
      for (int k = 0; k < 4; ++k)
        names[k].pop_back();
      for (const Read &r : again) {
        out.steps.push_back(r.how), names[0].push_back(r.name);
        for (int k = 0; k < 3; ++k)
          names[k + 1].push_back(r.from[k]);
      }
      out.steps.push_back(all[s]);
      for (int k = 0; k < 4; ++k)
        names[k].push_back(of[k]);
      if (all[s].op == LOAD || all[s].op == TAKE)
        held[of[0]] = {all[s], {of[1], of[2], of[3]}, of[0], now};
      stored |= all[s].op == STORE && out.ports[old[2][s]].array == SIGNAL;
      now += all[s].op == ROWS ? LONG + 1 : 1;
    }
  }

  /// A register for every name from its first step to its last.
  bool registers(Program &out) {
    std::vector<int> last(next, -1), at(next, -1), free;
    for (size_t s = 0; s < out.steps.size(); ++s)
      for (int k = 1; k < 4; ++k)
        if (read(out, s, k))
          last[names[k][s]] = int(s);
    for (size_t s = 0; s < out.steps.size(); ++s)
      if (out.steps[s].op == ROWS)
        for (int name : blocks[names[1][s]])
          last[name] = std::max(last[name], int(s));
    std::vector<int> begins(blocks.size(), -1); // the first register of a block
    // Registers that follow each other: the first free ones, or the last with new ones.
    const auto together = [&](int b) {
      const int size = int(blocks[b].size());
      std::sort(free.begin(), free.end());
      size_t from = 0, i = 0;
      for (; i < free.size() && int(i - from) < size; ++i)
        if (i > from && free[i] != free[i - 1] + 1)
          from = i;
      if (int(i - from) < size && (free.empty() || free.back() + 1 != out.registers))
        from = i;
      begins[b] = from < i ? free[from] : out.registers;
      out.registers = std::max(out.registers, begins[b] + size);
      free.erase(free.begin() + from, free.begin() + i);
      for (int k = 0; k < size; ++k)
        if (blocks[b][k] >= 0)
          at[blocks[b][k]] = begins[b] + k;
    };
    const auto taken = [&](int name) {
      if (block_of[name] >= 0) {
        if (begins[block_of[name]] < 0)
          together(block_of[name]);
        return uint16_t(at[name]);
      }
      if (free.empty())
        free.push_back(out.registers++);
      at[name] = free.back(), free.pop_back();
      return uint16_t(at[name]);
    };
    for (size_t s = 0; s < out.steps.size(); ++s) {
      Step &q = out.steps[s];
      if (q.op == ROWS) {
        const int in = names[1][s], to = names[0][s];
        const auto leave = [&] {
          for (int name : blocks[in])
            if (last[name] == int(s))
              free.push_back(at[name]), last[name] = -1;
        };
        q.a = uint16_t(laid_at.count(in) ? laid_at.at(in) : begins[in]);
        if (blocks[to].size() <= size_t(LATE))
          leave();
        together(to);
        q.to = uint16_t(begins[to]);
        q.b = uint16_t(names[2][s]), q.c = uint16_t(names[3][s]);
        const std::vector<int> &out_of = blocks[to];
        const Ends ends = ends_of(out_of, q.c, names[2][s]);
        q.few = ends.few;
        std::memcpy(&q.k, &ends.values, sizeof q.k);
        leave();
        for (size_t k = 0; k < blocks[to].size(); ++k)
          if (blocks[to][k] < 0)
            free.push_back(begins[to] + int(k));
        continue;
      }
      uint16_t *const to[4] = {&q.to, &q.a, &q.b, &q.c};
      for (int k = 1; k < 4; ++k)
        if (names[k][s] >= 0)
          *to[k] = read(out, s, k) ? uint16_t(at[names[k][s]]) : uint16_t(names[k][s]);
      for (int k = 1; k < 4; ++k)
        if (read(out, s, k) && last[names[k][s]] == int(s))
          free.push_back(at[names[k][s]]), last[names[k][s]] = -1;
      if (q.op != STORE)
        q.to = taken(names[0][s]);
      if (q.op == SINCOS)
        q.c = taken(names[3][s]);
    }
    return out.registers < 65536;
  }
};

} // namespace mrlang_formula

#endif
