// A step of a solver as a list of operations on numbered arrays, and what is
// done with such a list before it runs: its gradient, fewer passes, and a place
// in memory for every array.
//
// A block (src/mrlang/_blocks.py) says once what its step does.  Every operation
// has a transpose, so the backward pass is not written by hand for each solver:
// `Transpose` lists them from last to first, and the step keeps only the arrays
// that they read.  An operator is a handle, `what`: what it is made of is not
// known here, only the few facts in `What`.
//
// Nothing here includes Python, MLIR or CUDA headers: runtime/python/list.h is
// what Python calls.

#ifndef MRLANG_COMMON_LIST_H
#define MRLANG_COMMON_LIST_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include "differences.h"
#include "ops.h"
#include "schedule.h"

namespace mrlang::list {

using namespace mrlang_solvers; // the kinds of operations

/// A proximal step that PyTorch runs: in a list to look at only.
constexpr int32_t PROX = -1;
/// SOLVE, `Op::terms`: the residual at the start is known.
constexpr int32_t READY = 3;
/// The same: the start is in host memory, see `cg`.
constexpr int32_t APART = 2;
/// `Node::part` of LIFT: its first sources are an image, a field, or both.
constexpr int IMAGE = 1, FIELD = 2;
constexpr int NONE = -1;
/// `Node::across` of an operation that says nothing: every axis.
constexpr uint32_t EVERY = ~uint32_t(0);

using Shape = std::vector<int64_t>;

inline int64_t entries(const Shape &shape) {
  // Empty tensors have no entries, regardless of the order of their axes.
  // Check all extents first, so that a zero cannot hide a negative extent.
  bool empty = false;
  for (int64_t s : shape) {
    if (s < 0)
      throw std::invalid_argument("a shape has a negative extent");
    empty |= s == 0;
  }
  if (empty)
    return 0;
  int64_t n = 1;
  for (int64_t s : shape) {
    if (n > std::numeric_limits<int64_t>::max() / s)
      throw std::overflow_error("a shape's entry count does not fit int64_t");
    n *= s;
  }
  return n;
}

inline int64_t half_entries(const Shape &shape) {
  const int64_t n = entries(shape);
  return n / 2 + n % 2;
}

/// A number times scalars of the step, by their numbers.
struct Coefficient {
  double factor = 1;
  std::vector<int> scalars;

  bool one() const { return factor == 1 && scalars.empty(); }
  bool operator==(const Coefficient &o) const { return factor == o.factor && scalars == o.scalars; }
  double value(const std::vector<double> &values) const {
    double v = factor;
    for (int k : scalars)
      v *= values[k];
    return v;
  }
};

inline Coefficient operator*(const Coefficient &a, const Coefficient &b) {
  Coefficient c{a.factor * b.factor, a.scalars};
  c.scalars.insert(c.scalars.end(), b.scalars.begin(), b.scalars.end());
  return c;
}

struct Term {
  Coefficient c;
  int v = NONE; // the array

  bool operator==(const Term &o) const { return v == o.v && c == o.c; }
};
using Terms = std::vector<Term>;

inline Terms operator*(const Coefficient &c, const Terms &terms) {
  Terms out;
  for (const Term &t : terms)
    out.push_back({c * t.c, t.v});
  return out;
}

inline void append(Terms &to, const Terms &more) { to.insert(to.end(), more.begin(), more.end()); }

/// The arrays of a sum, each once: a pass reads it once, whatever its factors.
inline std::vector<int> arrays(const Terms &terms, std::vector<int> met = {}) {
  for (const Term &t : terms)
    if (std::find(met.begin(), met.end(), t.v) == met.end())
      met.push_back(t.v);
  return met;
}

/// What a solve starts from: nothing it knows, a residual that is formed, or
/// one with e = b - K x0 in the place of b (`Node::e`, `Node::b`).
enum class Known : int32_t { Nothing, Residual, Both };

struct Node {
  int32_t kind = SUM;
  int out = NONE;
  Terms source;
  int dual = NONE; // SHRINK: what the threshold took.  SOLVE: the last residual
  int what = NONE; // the operator, the layout, or the linear system
  bool adjoint = false;
  Coefficient t = {};   // the threshold, or a solve's rho
  int point = NONE;     // TANGENT, MASK, BACK: the array where, and
  bool lifted = false;  // whether that is the shrinkage's result
  bool rest = false;    // TANGENT: what that is applied to less its result
  int learned = NONE;   // DOT, TANGENT, BACK: the scalar whose gradient has
  double by = 0;        // the operation's number times this
  Terms second = {};    // SUM with a `dual`: what that is the sum of
  int start = NONE;     // SOLVE.  STEP: an array near the result, for who can use one
  bool started = false; // the same once its start is copied
  Known known = Known::Nothing;
  int e = NONE, b = NONE;
  // LIFT: IMAGE, FIELD or both.  DROP: whether it is the field's.  SWEEP:
  // whether it goes back.  DIVERGE: as DROP.  TANGENT: which of the layouts of `what`.
  int part = 0;
  // A bit for each axis of the image, the first the lowest: whether an entry of
  // the result depends on others along it.  The transpose has the same.
  uint32_t across = EVERY;
  std::array<int, 3> room{NONE, NONE, NONE}; // SOLVE: r, p, q.  SETTLE: an image.  STEP and
                                             // BACK: what they work in
  // A shrinkage that is formed where it is read (`Thin`): its FACTORS, for a sum
  // of it and its w, which then is every term beyond a LIFT's own.
  int factors = NONE;
  int64_t each = 0;  // ... which are so far apart from one direction to the next
  int shrunk = NONE; // ... and the `what` of the shrinkage
  int beside = NONE; // SETTLE: the image.  DIVERGE: the field
  // In which turns it runs, see `When`.  One that is AHEAD of them may write into an
  // input, which then has its value.
  int when = ALWAYS;

  template <class F> void reads(F f) const {
    for (const Terms *terms : {&source, &second})
      for (const Term &t : *terms)
        f(t.v);
    for (int v : {point, start, e, b, factors, beside})
      if (v != NONE)
        f(v);
  }
  template <class F> void writes(F f) const {
    for (int v : {out, dual, room[0], room[1], room[2]})
      if (v != NONE)
        f(v);
  }
  bool makes(int v) const { return v != NONE && (v == out || v == dual); }
};
using Nodes = std::vector<Node>;

/// A proximal step that is a function of C++, or its derivative
inline bool proximal(const Node &n) { return n.kind == STEP || n.kind == BACK; }
inline Node sum(int out, Terms source) { return {SUM, out, std::move(source)}; }

/// The facts about a `Node::what`.
struct What {
  Shape image, result;            // LIFT, DROP, SWEEP: what goes in and comes out
  int axes = 0;                   // and a field's directions
  bool plain = false;             // LIFT of a gradient alone
  bool back = false;              // its adjoint is the operator
  const Grid *grid = nullptr;     //
  const Layout *first = nullptr;  // SHRINK, and
  const Layout *second = nullptr; // of the entries from `split` on, with
  int64_t split = 0;              // `ratio` times the threshold
  double ratio = 0;               //
  const void *point = nullptr;    // ... or the derivative at this array, and for those
  const void *beyond = nullptr;   // from `split` on at the other
  double unit = 0;                // They are `Halved`, of this unit, or 0,
  double further = 0;             // and of that
  /// How many factors have room in an entry of an array.
  int64_t numbers() const { return point || first->pairs ? 1 : 2; }
  int identities = 0;             // SOLVE: the G that are the identity, and
  std::vector<int> terms;         // the other G^H G, as `what`
  double tol = 0;                 // ... of the right-hand side, and
  double drop = 0;                // of the residual at its start
  int64_t iters = 0;              //
  bool apart = false;             // ... a few places at a time (parts.h), with p, q of their own
  int real = NONE;                // ... and drops what its solutions never have, see `solve`
  Shape room, behind;             // STEP and BACK: of the array they work in, or empty
  uint32_t across = EVERY;        // see `Node::across`, for all operations with it
};

// --- fewer passes -------------------------------------------------------------------

/// The same list with fewer passes: a sum that only one other operation reads
/// becomes part of the sum that goes into that, and what nobody reads goes.
class Simplified {
  Nodes nodes;
  std::vector<char> keep;
  std::vector<int> uses;
  std::vector<int> maker; // by array: the node of the kind looked for, or NONE

  void drop(int i) { nodes.erase(nodes.begin() + i); }
  bool inner(int v) const { return maker[v] != NONE && uses[v] == 1 && !keep[v]; }
  template <class F> void makers(F wanted) {
    std::fill(maker.begin(), maker.end(), int(NONE));
    for (int i = 0; i < int(nodes.size()); ++i)
      if (nodes[i].out != NONE && nodes[i].when == ALWAYS && wanted(nodes[i]))
        maker[nodes[i].out] = i;
  }
  /// Term k of node i becomes the terms of the node that makes it.
  void join(int i, int k) {
    Terms &to = nodes[i].source;
    const int from = maker[to[k].v];
    const Terms own = to[k].c * nodes[from].source;
    to.erase(to.begin() + k);
    to.insert(to.begin() + k, own.begin(), own.end());
    drop(from);
  }

  bool idle() {
    auto read = [&](int v) { return v != NONE && (uses[v] || keep[v]); };
    const auto end = std::remove_if(nodes.begin(), nodes.end(), [&](const Node &n) {
      return n.kind != DOT && n.kind != SQUARE && n.learned == NONE && !read(n.out) &&
             !read(n.dual);
    });
    const bool some = end != nodes.end();
    nodes.erase(end, nodes.end());
    return some;
  }

  static bool alone(const Node &n) {
    return n.kind == LIFT &&
           int(n.source.size()) == bool(n.part & IMAGE) + bool(n.part & FIELD);
  }

  /// The one lift among the terms that `lifts` can take, or their end.
  Terms::const_iterator lift(const Terms &terms) const {
    auto made = [&](const Term &t) { return maker[t.v] != NONE; };
    const auto at = std::find_if(terms.begin(), terms.end(), made);
    const bool takes = terms.size() <= 3 && std::count_if(terms.begin(), terms.end(), made) == 1;
    return takes && inner(at->v) ? at : terms.end();
  }

  /// What a derivative is applied to is a sum of its own where a lift is part of it: as
  /// one pass with that, see below.  Only where that takes it, or `sums` joins it again.
  bool splits(std::vector<Shape> &shapes) {
    makers(alone);
    for (int i = 0; i < int(nodes.size()); ++i) {
      const Terms &source = nodes[i].source;
      if ((nodes[i].kind != TANGENT && nodes[i].kind != MASK) || nodes[i].when != ALWAYS ||
          source.size() < 2 || lift(source) == source.end())
        continue;
      const int whole = int(shapes.size());
      shapes.push_back(Shape(shapes[nodes[i].out]));
      keep.push_back(0);
      uses.push_back(0);
      maker.push_back(NONE);
      Node own = sum(whole, std::exchange(nodes[i].source, {{{}, whole}}));
      nodes.insert(nodes.begin() + i, std::move(own));
      return true;
    }
    return false;
  }

  /// A combination with (grad x + v, E v) is one pass with it.
  bool lifts() {
    makers(alone);
    for (int i = 0; i < int(nodes.size()); ++i) {
      Node &n = nodes[i];
      if (n.kind != SUM)
        continue;
      const auto at = lift(n.source);
      if (at == n.source.end())
        continue;
      const int from = maker[at->v];
      Terms source = at->c * nodes[from].source;
      n.source.erase(at);
      append(source, n.source);
      n.source = std::move(source);
      n.kind = LIFT;
      n.what = nodes[from].what;
      n.part = nodes[from].part;
      n.across = nodes[from].across;
      drop(from);
      return true;
    }
    return false;
  }

  bool sums() {
    makers([](const Node &n) { return n.kind == SUM; });
    for (int i = 0; i < int(nodes.size()); ++i) {
      const int kind = nodes[i].kind;
      if (nodes[i].when != ALWAYS)
        continue;
      if (kind != SUM && kind != SHRINK && kind != TANGENT && kind != MASK && kind != SOLVE &&
          kind != PROX && kind != SWEEP && kind != STEP && kind != BACK)
        continue;
      const Terms &source = nodes[i].source;
      for (int k = 0; k < int(source.size()); ++k) {
        if (!inner(source[k].v))
          continue;
        const Terms &own = nodes[maker[source[k].v]].source;
        Terms others = source;
        others.erase(others.begin() + k);
        if (source.size() + own.size() - 1 <= std::size_t(TERMS) ||
            (kind == SUM && arrays(own, arrays(others)).size() <= std::size_t(TERMS))) {
          join(i, k);
          return true;
        }
      }
    }
    return false;
  }

public:
  Simplified(Nodes given, const std::vector<int> &kept, std::vector<Shape> &shapes)
      : nodes(std::move(given)), keep(shapes.size()), uses(shapes.size()), maker(shapes.size()) {
    for (int v : kept)
      keep[v] = 1;
    do {
      std::fill(uses.begin(), uses.end(), 0);
      for (const Node &n : nodes)
        n.reads([&](int v) { ++uses[v]; });
    } while (idle() || splits(shapes) || lifts() || sums());
  }
  Nodes &&result() { return std::move(nodes); }
};

inline Nodes simplified(Nodes nodes, const std::vector<int> &keep, std::vector<Shape> &shapes) {
  return Simplified(std::move(nodes), keep, shapes).result();
}

/// The same list with shrinkages that are formed where they are read, of the w that
/// they are made of and a factor an entry (`Shared` in common/differences.h): their
/// arrays and those of the sums with w, before the adjoint of the differences, are
/// most of what a step of ADMM would hold.
class Thin {
  Nodes nodes;
  std::vector<Shape> &shapes;
  const std::vector<char> &keep;
  const std::vector<What> &whats;
  std::vector<int> uses;

  /// How far apart the factors of the directions are, or NONE if this is not a
  /// shrinkage of finite differences: `n` entries each, of `d` directions, and then
  /// of the strains.
  static int64_t apart(const What &w, int64_t n, int64_t whole) {
    if (!w.first)
      return NONE;
    const int64_t own = w.second ? w.split : whole, d = own / n;
    // Entry i has one size for all directions: those k n further on are joint with it.
    auto shared = [&](const Layout &l, int64_t count) {
      auto there = [&](int64_t at) {
        for (int64_t i = 0; i < l.joint[0] && i * l.joint_stride[0] <= at; ++i) {
          const int64_t rest = at - i * l.joint_stride[0], step = l.joint_stride[1];
          if (rest == 0 || (step > 0 && rest % step == 0 && rest / step < l.joint[1]))
            return true;
          if (l.joint_stride[0] <= 0)
            break;
        }
        return false;
      };
      for (int64_t k = 1; k < count; ++k)
        if (!there(k * n))
          return false;
      return true;
    };
    if (d * n != own)
      return NONE;
    if (shared(*w.first, d) && (!w.second || shared(*w.second, (whole - own) / n)))
      return 0;
    return w.second ? int64_t(NONE) : n;
  }
  const What *facts(const Node &n) const {
    return n.what != NONE && whats[n.what].grid ? &whats[n.what] : nullptr;
  }
  void count() {
    uses.assign(shapes.size(), 0);
    for (const Node &n : nodes)
      n.reads([&](int v) { ++uses[v]; });
  }
  /// The only reader of `v`, or NONE
  int reader(int v) const {
    if (keep[v] || uses[v] != 1)
      return NONE;
    for (int i = 0; i < int(nodes.size()); ++i) {
      bool here = false;
      nodes[i].reads([&](int u) { here |= u == v; });
      if (here)
        return i;
    }
    return NONE;
  }
  bool alone(int i, int kind, int v) const {
    const Node &n = nodes[i];
    return n.kind == kind && n.source.size() == 1 && n.source[0].v == v && n.source[0].c.one();
  }
  static bool minus(const Term &t) { return t.c.scalars.empty() && t.c.factor == -1; }

  /// Node i, which reads z and w after its `own` first terms, by the factors f.
  bool rewrite(int i, int z, int w, int f, int64_t each, int shrunk) {
    Node &n = nodes[i];
    const int own = n.kind == LIFT ? bool(n.part & IMAGE) + bool(n.part & FIELD) : 0;
    if ((n.kind != LIFT && n.kind != SUM) || int(n.source.size()) != own + 2)
      return false;
    if (n.source[own].v == w)
      std::swap(n.source[own], n.source[own + 1]);
    if (n.source[own].v != z || n.source[own + 1].v != w)
      return false;
    for (int k = 0; k < own; ++k)
      if (n.source[k].v == z || n.source[k].v == w)
        return false;
    Terms two{{n.source[own].c, w}, {n.source[own + 1].c, w}};
    const int next = reader(n.out);
    const What *what = next == NONE ? nullptr : facts(nodes[next]);
    // G^H of it: no array for the sum
    const bool field = n.kind == LIFT && n.part == FIELD && minus(n.source[0]);
    // Or v + E^H of the strains, for a field that is not beside it
    if (what && alone(next, DROP, n.out) && (!nodes[next].part || n.kind == SUM) &&
        (n.kind == SUM || (field && facts(n) && *facts(n)->grid == *what->grid))) {
      Node &to = nodes[next];
      to.kind = DIVERGE;
      to.source = std::move(two);
      to.factors = f, to.each = each, to.shrunk = shrunk;
      to.beside = field ? n.source[0].v : NONE;
      nodes.erase(nodes.begin() + i);
      return true;
    }
    if (n.kind != LIFT || !facts(n))
      return false;
    // The sweep of a field, which then moves in its own memory
    if (what && own == 2 && minus(n.source[0]) && minus(n.source[1]) && alone(next, DROP, n.out) &&
        nodes[next].part) {
      const int sweep = reader(nodes[next].out);
      const int last =
          sweep != NONE && alone(sweep, SWEEP, nodes[next].out) ? reader(nodes[sweep].out) : NONE;
      const int v = n.source[1].v;
      if (last != NONE && nodes[last].kind == SUM && nodes[last].source.size() == 2) {
        const Terms &s = nodes[last].source;
        const bool first = s[0].v == v;
        if (s[0].c.one() && s[1].c.one() && s[first ? 0 : 1].v == v) {
          Node to = nodes[sweep];
          to.kind = SETTLE;
          to.out = nodes[last].out;
          to.beside = n.source[0].v;
          to.point = v;
          to.source = std::move(two);
          to.factors = f, to.each = each, to.shrunk = shrunk;
          nodes[last] = std::move(to);
          for (int k : {sweep, next, i}) // each is behind the one after it here
            nodes.erase(nodes.begin() + k);
          return true;
        }
      }
    }
    n.source.resize(own);
    append(n.source, two);
    n.factors = f, n.each = each, n.shrunk = shrunk;
    return true;
  }

  /// Differences of an image and at once their adjoint: one pass over it
  bool curve(int i) {
    const Node &n = nodes[i];
    const What *what = facts(n);
    if (n.kind != LIFT || n.part != IMAGE || n.source.size() != 1 || !what)
      return false;
    const int next = reader(n.out);
    const What *back = next == NONE ? nullptr : facts(nodes[next]);
    if (!back || !alone(next, DROP, n.out) || nodes[next].part || !(*back->grid == *what->grid))
      return false;
    nodes[next].kind = CURVE;
    nodes[next].source = n.source;
    nodes.erase(nodes.begin() + i);
    return true;
  }

  bool thin(int i) {
    const Node s = nodes[i];
    const int z = s.out, w = s.source.empty() ? NONE : s.source[0].v;
    if (s.dual != NONE || keep[z] || !alone(i, SHRINK, w) || !uses[z])
      return false;
    // The differences are those of its readers.
    int64_t n = 0;
    for (const Node &r : nodes)
      if (const What *what = facts(r); what && what->result == shapes[z])
        n = entries(what->image);
    if (!n)
      return false;
    const int64_t whole = entries(shapes[z]), each = apart(whats[s.what], n, whole);
    if (each == NONE || shapes[z][0] * n != whole)
      return false;
    const Nodes before = nodes;
    const int64_t numbers = each ? whole : n, own = whats[s.what].numbers();
    const int64_t room = (numbers + own - 1) / own * (whats[s.what].second ? 2 : 1);
    const int f = int(shapes.size());
    nodes[i].kind = FACTORS;
    nodes[i].out = f;
    nodes[i].each = each;
    shapes.push_back({room});
    for (;;) {
      count();
      if (!uses[z])
        return true;
      int k = 0;
      bool here = false;
      for (; k < int(nodes.size()) && !here; ++k)
        nodes[k].reads([&](int v) { here |= v == z; });
      if (!rewrite(k - 1, z, w, f, each, s.what))
        break;
    }
    nodes = before;
    shapes.pop_back();
    count();
    return false;
  }

public:
  Thin(Nodes given, std::vector<Shape> &sizes, const std::vector<char> &kept,
       const std::vector<What> &facts)
      : nodes(std::move(given)), shapes(sizes), keep(kept), whats(facts) {
    count();
    for (int i = 0; i < int(nodes.size()); ++i)
      if (nodes[i].kind == SHRINK)
        thin(i);
    count();
    for (int i = 0; i < int(nodes.size()); ++i)
      if (curve(i))
        count();
  }
  Nodes &&result() { return std::move(nodes); }

  /// Kernels of finite differences as passes, which take other terms.
  static bool passes(Nodes &nodes, const std::vector<What> &whats) {
    bool any = false, some = false;
    for (const Node &n : nodes)
      some |= n.kind == SHRINK;
    for (Node &n : nodes) {
      if (!some || n.kind != RUN || !whats[n.what].grid)
        continue;
      const bool back = whats[n.what].back != n.adjoint;
      n.kind = back ? DROP : LIFT;
      n.part = back ? 0 : IMAGE;
      any = true;
    }
    return any;
  }
};

/// The list with as few passes and arrays as there can be.
inline Nodes thinned(Nodes nodes, const std::vector<int> &kept, std::vector<Shape> &shapes,
                     const std::vector<What> &whats) {
  auto lean = [&](Nodes from) {
    // More arrays may come, none of which is kept.
    std::vector<char> keep(shapes.size() + from.size());
    for (int v : kept)
      keep[v] = 1;
    return Thin(simplified(std::move(from), kept, shapes), shapes, keep, whats);
  };
  Nodes other = nodes;
  if (Thin::passes(other, whats)) {
    // Never more passes than with the kernels, and there are some in every precision.
    Nodes made = lean(std::move(other)).result(), with = lean(nodes).result();
    return made.size() <= with.size() ? made : with;
  }
  return lean(std::move(nodes)).result();
}

// --- a list that runs ---------------------------------------------------------------

using Flags = std::vector<char>;

/// A list of operations as the loops have them, in which every array it makes
/// has a place in memory for as long as somebody reads it.
class Compiled {
public:
  /// Of an input: it is in halves, and its memory is this list's once it is unpacked.
  static constexpr char HALVED = 2;
  /// ... or in halves of one unit, that of `layer`, and its memory is this list's.
  static constexpr char ROUGH = 3;
  Nodes steps;
  std::vector<Shape> shapes; // of the arrays
  std::vector<int> inputs, outputs;
  std::vector<char> spent;      // by array: an input whose memory is this list's
  std::vector<char> ours;       // ... or would be, but that it is in halves and only read
  std::vector<int> light;       // the inputs that may be `Stored` in halves, by number
  std::vector<int> first, last; // by array: the steps that make and last read it
  std::vector<Shape> cells;     // the places
  std::vector<int> cell;        // by array: its place
  // By place: whether it lies over the memory of so many others, from which on.  Those
  // are a solve's, and hold nothing meanwhile.
  struct Over {
    int first = NONE, count = 0;
  };
  std::vector<Over> over;
  std::vector<char> lent;       // by place: whether something lies over it
  std::vector<int> idle;        // inputs that a solve does not need: they may wait elsewhere
  int solve = NONE;             // the step that is one
  std::vector<Op> ops;
  Layer layer{};
  std::vector<char> halves; // by array: whether it is in half precision, see `rough`
  bool series = false;      // each turn adds a term, see `Step::adjoint`

  Compiled(Nodes nodes, std::vector<Shape> sizes, std::vector<int> given, std::vector<int> made,
           const std::vector<char> &lent, const std::vector<What> &whats, int learned,
           const std::vector<int> &state = {}, bool many = false, bool image = false,
           bool card = false)
      : shapes(std::move(sizes)), inputs(std::move(given)), outputs(std::move(made)),
        gradient(learned) {
    nodes = thinned(std::move(nodes), outputs, shapes, whats);
    std::vector<char> back(shapes.size());
    for (std::size_t i = 0; i < std::min(lent.size(), inputs.size()); ++i)
      back[inputs[i]] = lent[i];
    std::vector<int> there; // in halves of one unit
    for (int v = 0; v < int(back.size()); ++v)
      if (back[v] == ROUGH)
        there.push_back(v);
    for (int v : outputs)
      back[v] = 0;
    for (Node &n : nodes)
      lower(n, whats, many);
    readable();
    ours = back;
    ours.resize(shapes.size());
    for (std::size_t i = 0; i < inputs.size(); ++i)
      if (char &own = back[inputs[i]]; own == HALVED)
        own = std::find(light.begin(), light.end(), int(i)) == light.end();
    spent = std::move(back);
    spent.resize(shapes.size());
    for (int i = 0; i < int(steps.size()); ++i)
      if (steps[i].kind == SOLVE) {
        if (solve != NONE)
          throw std::invalid_argument("a step has at most one linear solve");
        solve = i;
      }
    if (solve != NONE)
      again();
    if (image)
      later();
    spent.resize(shapes.size());
    whole = shapes;
    halves.assign(shapes.size(), 0);
    rough(state, whats);
    for (int v : there)
      if (spent[v] && dropped(v, whats))
        halve(v, whats);
    pairs(false); // first, as another one may take a sum from these
    if (card)
      pairs(true);
    place();
    wait();
    write(whats);
  }
  Compiled(const Compiled &) = delete; // `ops` has addresses of `numbers`

  /// For the next runs: which of the inputs are `Stored`, of those that are `light`.
  void pack(const Flags &which) {
    for (int i : light)
      for (std::size_t k = 0; k < steps.size(); ++k)
        if (steps[k].point == inputs[i])
          ops[k].stored = which[i] ? entries(shapes[inputs[i]]) : 0;
  }

  /// Memory beside the inputs, in arrays as large as the first.
  double vectors() const {
    std::vector<char> own(cells.size(), 1);
    for (int v : inputs)
      own[cell[v]] = 0;
    double n = 0;
    for (std::size_t k = 0; k < cells.size(); ++k)
      n += own[k] ? double(entries(cells[k])) : 0;
    std::map<int, double> most; // of what lies over others
    for (std::size_t k = 0; k < over.size(); ++k)
      if (over[k].count) {
        const double all = double(entries(cells[k]));
        n -= all;
        double &more = most[over[k].first];
        more = std::max(more, all - over[k].count * double(entries(cells[over[k].first])));
      }
    for (const auto &[k, more] : most)
      n += std::max(more, 0.0);
    return n / double(std::max<int64_t>(entries(shapes[0]), 1));
  }

  /// The coefficients for these values of the scalars.  The solve's rho, or 0.
  /// The solve may stop at the tolerance `loose`, if its own is tighter.
  double set(const std::vector<double> &values, double loose = 0) {
    layer.tol = std::max(tolerance, loose);
    double rho = 0;
    for (std::size_t i = 0; i < steps.size(); ++i) {
      const Node &s = steps[i];
      Op &o = ops[i];
      if (s.kind == SUM) {
        const std::vector<int> all = arrays(s.second, arrays(s.source));
        auto summed = [&](const Terms &terms, double *c) {
          std::fill_n(c, TERMS, 0.0);
          for (const Term &t : terms)
            c[std::find(all.begin(), all.end(), t.v) - all.begin()] += t.c.value(values);
        };
        summed(s.source, o.c);
        summed(s.second, o.d);
        continue;
      }
      for (std::size_t k = 0; k < s.source.size(); ++k)
        o.c[slot(s, int(k))] = s.source[k].c.value(values);
      if (s.kind == SHRINK || s.kind == TANGENT || s.kind == FACTORS || s.kind == LEAP ||
          proximal(s)) {
        o.t = s.t.value(values);
        o.lift = s.lifted ? o.t : 0;
      } else if (s.kind == SOLVE) {
        rho = s.t.value(values);
        o.c[0] = rho;
        o.c[1] = rho * identities;
      }
    }
    return rho;
  }

  /// Makes this a list that runs again and again: output i of one turn is what the
  /// next reads as the input `state[i]`.  `compared`: which of them are compared with
  /// the last turn's, to stop when they move no more or to mix them.
  void repeat(const std::vector<int> &state, const std::vector<char> &compared) {
    const int count = int(cells.size());
    std::vector<int> after(count, NONE); // where the memory of a place is needed next
    from.assign(count, NONE);
    for (std::size_t i = 0; i < state.size(); ++i) {
      const int to = cell[state[i]], at = cell[outputs[i]];
      if (cells[to] != cells[at])
        throw std::invalid_argument("an array changes its shape from turn to turn");
      from[to] = at;
      after[at] = to;
      if (compared[i])
        moved.push_back({at, to, entries(cells[at])});
    }
    // A place whose array moved on gets the one that was free at the end of the row.
    for (int k = 0; k < count; ++k) {
      if (from[k] != NONE)
        continue;
      int at = k;
      while (after[at] != NONE)
        at = after[at];
      from[k] = at;
    }
  }
  /// The next run has `count` turns with these values of the scalars, the last of
  /// which are repeated.
  /// `loose` is for the first.  Where the list measures itself, `beside` is the
  /// square of the norm of what else belongs to the whole.  `mixing`, or null: for the
  /// arrays that are compared.
  void turns(std::vector<std::vector<double>> each, int64_t count, double still, double loose,
             double beside, Mixing *mixing) {
    if (mixing && mixing->count != int(moved.size()))
      throw std::invalid_argument("not the arrays that are mixed");
    if (each.empty() || count < 1)
      throw std::invalid_argument("no turns");
    values = std::move(each);
    schedule.reset();
    cleared.clear();
    layer.begin = nullptr;
    layer.cleared_count = layer.ahead = layer.forms = layer.shifts = 0;
    set(values[0], loose);
    layer.turns = count;
    layer.next = [](void *list, int64_t turn) {
      return static_cast<Compiled *>(list)->next(turn + 1);
    };
    layer.context = this;
    layer.still = still;
    layer.mixing = mixing;
    fixed = beside;
    layer.moved = moved.data();
    layer.moved_count = int64_t(moved.size());
  }

  /// Makes this a solver, whose scalars are those of `by`: its first inputs are the image
  /// and the `others` of its state, then b.
  void solves(Schedule *by, bool started, int others) {
    begins(by, started);
    for (int k = 1; k <= others; ++k)
      cleared.push_back({cell[inputs[k]], entries(shapes[inputs[k]])});
    layer.cleared = cleared.data();
    layer.cleared_count = others;
    layer.given = cell[inputs[others + 1]];
    layer.shown = cell[outputs[0]];
    for (const Op &o : ops)
      if (o.kind == RUN)
        layer.start = o.in[0];
  }
  /// Makes this ADMM: its first inputs are the image and the rest of its state, `state`
  /// in all, and input `given` is b.  From `Start::Goes` it goes on from a state that is
  /// there.
  enum class Start : int32_t { Zero, Image, Goes };
  void solves(Rows *by, Start start, int state, int data) {
    begins(by, start != Start::Zero);
    for (int k = start == Start::Zero ? 0 : 1; k < state; ++k)
      cleared.push_back({cell[inputs[k]], entries(shapes[inputs[k]])});
    layer.cleared = cleared.data();
    layer.cleared_count = int64_t(cleared.size());
    layer.given = cell[inputs[data]];
    layer.shown = cell[outputs[0]];
    layer.ahead = start == Start::Image;
    layer.forms = start != Start::Goes;
    if (start == Start::Goes) {
      layer.begin(this, 0, 0, 0, 0);
      layer.begin = nullptr;
    }
  }
  const Rows *rows() const { return dynamic_cast<const Rows *>(schedule.get()); }

  /// Makes this one linear solve, whose tolerance is looked at every `check` steps.  Its
  /// last input is b, and one before that its start; `apart`: that is in host memory.
  void solves(double lam, int64_t check, bool started, bool apart) {
    begins(new Once(lam), started);
    exact = true;
    layer.check = check;
    layer.given = cell[inputs.back()];
    if (started && apart)
      ops[solve].terms = APART;
  }

private:
  void begins(Schedule *by, bool started) {
    schedule.reset(by);
    cleared.clear();
    values.clear();
    layer.mixing = nullptr;
    layer.context = this;
    layer.next = [](void *list, int64_t turn) {
      return static_cast<Compiled *>(list)->next(turn + 1);
    };
    layer.begin = [](void *list, int64_t count, double step, double shrink, double tol) {
      auto &own = *static_cast<Compiled *>(list);
      own.layer.turns = own.schedule->begin(count, step, shrink);
      own.layer.still = tol;
      own.tolerance = own.exact ? tol : own.tolerance;
      own.layer.unit = 0; // arrays in halves start as zero
      own.follow(own.layer.started && own.layer.ahead ? -1 : 0);
    };
    layer.started = started;
    layer.start = NONE;
  }

public:
  /// The places that hold nothing while operation `i` runs.
  std::vector<int> unused(int i) const {
    std::vector<int> found;
    for (int k = 0; k < int(cells.size()); ++k)
      if (std::all_of(busy[k].begin(), busy[k].end(),
                      [&](const Span &s) { return i < s.from || s.to < i; }))
        found.push_back(k);
    return found;
  }

  /// The place that has the same array as the one a proximal step `i` works in, or
  /// NONE: a prior that only reads what it is given can read it there.
  int original(int i) const {
    const Node &made = steps[i - 1]; // see `lower`
    if (made.kind != SUM || made.out != steps[i].out || made.source.size() != 1 ||
        !made.source[0].c.one())
      return NONE;
    const int v = made.source[0].v;
    return last[v] >= i && !halves[v] && cell[v] != cell[made.out] ? cell[v] : NONE;
  }

  /// The gradients of the learned scalars, after a run.
  const std::vector<double> &gradients() {
    std::fill(gradient.begin(), gradient.end(), 0.0);
    for (std::size_t i = 0; i < steps.size(); ++i)
      if (steps[i].learned != NONE)
        gradient[steps[i].learned] += steps[i].by * numbers[i];
    return gradient;
  }

private:
  std::vector<Shape> whole; // the arrays' shapes, also of those in halves
  std::vector<double> numbers, gradient;
  std::unique_ptr<Schedule> schedule; // of a solver, and
  std::vector<Cleared> cleared;       // see `Layer`
  bool exact = false;                 // whether its tolerance is that of the solve
  int identities = 0;    // of the linear system, and
  double tolerance = 0;  // when it stops
  double fixed = 0;      // see `turns`
  std::vector<int> from; // of a repeated list, by place: whose memory it has next
  std::vector<Moved> moved;
  std::vector<std::vector<double>> values;
  struct Span {
    int from, to;
  };
  std::vector<std::vector<Span>> busy; // by place: from which operation to which

  void follow(int64_t turn) {
    set(schedule->row(turn));
    if (const Rows *all = rows())
      layer.shifts = all->shifts(turn);
  }

  /// Whether the turns are over: where the list says itself how far one went, by
  /// the squares of two norms, of what moved and of the whole.
  bool next(int64_t turn) {
    if (turn < int64_t(values.size()))
      set(values[turn]);
    bool still = false;
    if (schedule) {
      still = turn > 0 && schedule->over(turn - 1, gradients(), layer.still);
      if (!still && turn < layer.turns)
        follow(turn);
    } else if (layer.mixing && series) {
      // The solves of a turn need a tenth of what the last one was off by.
      const Mixing &m = *layer.mixing;
      layer.tol =
          std::max(tolerance, m.whole > 0 ? std::min(0.1 * std::sqrt(m.far / m.whole), 0.01) : 0);
    } else if (gradient.size() == 2 && layer.still > 0) {
      const double far = gradients()[0], whole = gradient[1] + fixed;
      still = far <= layer.still * layer.still * whole;
      if (series)
        layer.tol = std::max(tolerance, enough(layer.still, far, whole));
    }
    std::vector<void *> old(layer.buffers, layer.buffers + from.size());
    for (std::size_t k = 0; k < from.size(); ++k)
      layer.buffers[k] = old[from[k]];
    return still;
  }
  /// The tolerance of a solve for the next term of a sum that is wanted to `tol`: a
  /// tenth of what that allows, and none so loose that the terms would not get
  /// smaller as they should.
  static double enough(double tol, double term, double whole) {
    return term > 0 ? std::min(0.1 * tol * std::sqrt(whole / term), 0.01) : 0;
  }

  /// The inputs that nothing reads but the derivatives of shrinkages taken there.
  void readable() {
    std::vector<int> others(shapes.size()), points(shapes.size());
    for (const Node &n : steps) {
      n.reads([&](int v) { ++others[v]; });
      if (n.kind == TANGENT)
        ++points[n.point];
    }
    for (std::size_t i = 0; i < inputs.size(); ++i)
      if (const int v = inputs[i]; points[v] && points[v] == others[v] &&
                                   std::find(outputs.begin(), outputs.end(), v) == outputs.end())
        light.push_back(int(i));
  }

  /// The one array of a split goes from turn to turn in half precision where only
  /// passes with its factors read it (common/halves.h): output i is the input
  /// `state[i]`.
  void rough(const std::vector<int> &state, const std::vector<What> &whats) {
    for (std::size_t i = 0; i < state.size(); ++i) {
      const int from = state[i], to = outputs[i];
      bool made = false, fits = spent[from] && from != to;
      for (const Node &n : steps) {
        const bool own = n.kind == FACTORS || n.factors != NONE;
        for (const Term &t : n.source)
          fits = fits && (t.v != to && (t.v != from || own));
        for (int v : {n.point, n.start, n.e, n.b, n.beside})
          fits = fits && v != from && v != to;
        if (n.out == to) {
          made = n.kind == LIFT && n.factors != NONE && n.source.back().v == from;
          fits = fits && made;
        }
      }
      std::vector<int> all{from, to};
      if (!fits || !made)
        all = derived(from, to, whats);
      for (int v : all)
        halve(v, whats);
    }
  }
  /// The array goes in halves; DROP reads it so.
  void halve(int v, const std::vector<What> &whats) {
    halves[v] = 1;
    shapes[v] = {half_entries(shapes[v])};
    for (Node &n : steps)
      if (diverges(n, whats) && n.source[0].v == v) {
        n.kind = DROP;
        n.adjoint = false;
      }
  }
  /// Whether it is the G^H of finite differences, which a program does otherwise.
  static bool diverges(const Node &n, const std::vector<What> &whats) {
    if (n.kind != RUN || n.source.size() != 1 || !n.source[0].c.one())
      return false;
    const What &w = whats[n.what];
    return w.grid && w.plain && !w.grid->pairs && w.back != n.adjoint;
  }
  /// Whether only passes read it that can in halves, but for step `but`.
  bool dropped(int v, const std::vector<What> &whats, std::size_t but = ~std::size_t(0)) const {
    for (std::size_t i = 0; i < steps.size(); ++i)
      if (i != but && reads_any(steps[i], v) && steps[i].kind != DROP && !diverges(steps[i], whats))
        return false;
    return true;
  }
  /// The same in the transpose of such a step, whose duals only DROP reads, and a lift that
  /// adds to them and goes with the derivatives of the shrinkages behind it as one pass
  /// (`derived` in layers.h): the arrays from one to the other, or none.
  std::vector<int> derived(int from, int to, const std::vector<What> &whats) const {
    if (!spent[from] || from == to || std::count(outputs.begin(), outputs.end(), from))
      return {};
    std::size_t at = steps.size();
    for (std::size_t i = 0; i < steps.size(); ++i) {
      const Node &n = steps[i];
      if (n.kind == LIFT && n.source.back().v == from)
        at = i;
    }
    if (at == steps.size() || !dropped(from, whats, at))
      return {};
    const Node &lift = steps[at];
    const What &g = whats[lift.what];
    const bool field = lift.part & FIELD;
    if (lift.when != ALWAYS || lift.factors != NONE || !(lift.part & IMAGE) || field == g.plain ||
        g.grid->pairs || lift.source.size() != 2u + field)
      return {};
    std::vector<int> all{from, lift.out};
    const int64_t n = entries(g.image), rank = g.grid->rank;
    int part = 0;
    for (std::size_t i = at + 1; i < steps.size() && part < 1 + field; ++i) {
      const Node &next = steps[i];
      if (next.when != ALWAYS || next.dual != NONE || next.learned != NONE)
        return {};
      if (next.kind == SUM) {
        if (next.source.size() != 1 || !next.source[0].c.one() || next.source[0].v != all.back())
          return {};
        all.push_back(next.out);
        continue;
      }
      if (next.kind != TANGENT || next.out != all.back() || next.part != part)
        return {};
      const What &w = whats[next.what];
      const int64_t count = part ? rank * (rank + 1) / 2 : rank;
      if (bool(w.second) != field || (field && w.split != n * rank) ||
          !mrlang_solvers::Tangent<mrlang_solvers::cx *>::fits(part ? *w.second : *w.first, n,
                                                               int(count)))
        return {};
      ++part;
    }
    if (part != 1 + field || all.back() != to)
      return {};
    for (std::size_t k = 1; k < all.size(); ++k) // nobody else sees one on the way
      for (std::size_t i = 0; i < steps.size(); ++i)
        if (all[k] != to && reads_any(steps[i], all[k]) && (i <= at || i > at + 4))
          return {};
        else if (all[k] == to && reads_any(steps[i], to))
          return {};
    return all;
  }
  static bool reads_any(const Node &n, int v) {
    bool found = false;
    n.reads([&](int r) { found |= r == v; });
    return found;
  }

  int extra(int like) {
    shapes.push_back(Shape(shapes[like]));
    return int(shapes.size()) - 1;
  }

  /// The first terms of a sum that is too long go into one of their own.
  void shorten(Node &n, int like) {
    for (;;) {
      std::vector<int> some = arrays(n.source);
      if (some.size() <= std::size_t(TERMS))
        return;
      some.resize(TERMS);
      const auto end = std::stable_partition(n.source.begin(), n.source.end(), [&](const Term &t) {
        return std::count(some.begin(), some.end(), t.v) > 0;
      });
      steps.push_back(sum(extra(like), Terms(n.source.begin(), end)));
      n.source.erase(n.source.begin() + 1, end);
      n.source[0] = {{}, steps.back().out};
    }
  }

  /// An operation as the loops have it: a derivative and a solve work in place on
  /// a sum that is formed first.
  void lower(Node n, const std::vector<What> &whats, bool many) {
    if (n.kind == SUM) {
      shorten(n, n.out);
    } else if ((n.kind == TANGENT || n.kind == MASK || n.kind == SHRINK || n.kind == SOLVE ||
                n.kind == SWEEP || proximal(n)) &&
               n.source.size() > std::size_t(TERMS)) {
      Node whole = sum(extra(n.out), std::move(n.source));
      n.source = {{{}, whole.out}};
      shorten(whole, n.out);
      steps.push_back(std::move(whole));
    }
    if (n.kind == TANGENT || n.kind == MASK || n.kind == SWEEP || proximal(n)) {
      if (n.when == ALWAYS)
        steps.push_back(sum(n.out, std::move(n.source)));
      n.source.clear();
      if (proximal(n)) {
        const What &w = whats[n.what];
        if (const Shape &room = n.kind == STEP ? w.room : w.behind; !room.empty()) {
          n.room[0] = int(shapes.size());
          shapes.push_back(room);
        }
      }
    } else if (n.kind == SETTLE) {
      steps.push_back(sum(n.out, {{{}, n.point}}));
      n.point = NONE;
      n.room[0] = extra(n.beside);
    } else if (n.kind == SOLVE) {
      for (int k = 0; k < (whats[n.what].apart ? 1 : 3); ++k)
        n.room[k] = extra(n.out);
      if (n.dual != NONE)
        n.room[0] = n.dual;
      // The right side by itself, as its norm is what the tolerance is of: then
      // nobody needs e beside the residual made of it.
      const auto e =
          std::find_if(n.source.begin(), n.source.end(), [&](const Term &t) { return t.v == n.e; });
      if (n.known == Known::Both && e != n.source.end()) {
        Terms whole = n.source;
        for (Term &t : whole)
          t.v = t.v == n.e ? n.b : t.v;
        n.known = Known::Residual;
        n.e = n.b = NONE;
        if (whats[n.what].tol > 0) {
          Node norm;
          norm.kind = NORM;
          norm.source = whole;
          norm.across = 0;
          norm.when = many ? KNOWN : ALWAYS;
          steps.push_back(std::move(norm));
        }
        if (many) {
          steps.push_back(sum(n.room[0], std::move(n.source)));
          steps.back().when = KNOWN;
          steps.push_back(sum(n.room[0], std::move(whole)));
          steps.back().when = ANEW;
          n.source.clear();
          n.part = 1;
        }
      }
      if (!n.source.empty())
        steps.push_back(sum(n.room[0], std::move(n.source)));
      steps.push_back(sum(n.out, n.start == NONE ? Terms{} : Terms{{{}, n.start}}));
      n.source.clear();
      n.started = n.start != NONE;
      n.start = NONE;
    }
    steps.push_back(std::move(n));
  }

  /// What is made before the solve and read behind it is made again there, where that
  /// is a pass or two over arrays that are held anyway: a solve needs the memory for
  /// longer than all the passes take together.
  void again() {
    const int count = int(shapes.size()), end = int(steps.size());
    std::vector<int> made(count, NONE), writers(count), until(count, NONE), since(count, end);
    for (int i = 0; i < end; ++i) {
      steps[i].reads([&](int v) {
        until[v] = i;
        since[v] = i < solve ? since[v] : std::min(since[v], i);
      });
      steps[i].writes([&](int v) {
        made[v] = i;
        ++writers[v];
      });
    }
    std::vector<char> kept(count), some(count);
    for (const auto *all : {&inputs, &outputs})
      for (int v : *all)
        kept[v] = !spent[v];
    auto pass = [](const Node &n) {
      return n.when == ALWAYS && n.dual == NONE && n.learned == NONE &&
             (n.kind == SUM || n.kind == SHRINK || n.kind == CLAMP || n.kind == FACTORS ||
              n.kind == DIVERGE);
    };
    for (int v = 0; v < count; ++v)
      some[v] = made[v] != NONE && made[v] < solve && until[v] > solve && writers[v] == 1 &&
                !kept[v] && pass(steps[made[v]]);
    steps[solve].reads([&](int v) { some[v] = 0; });
    // What it is made of is there, or is made again too.
    for (bool fewer = true; fewer;) {
      fewer = false;
      for (int v = 0; v < count; ++v) {
        if (!some[v])
          continue;
        steps[made[v]].reads([&](int u) {
          const bool changed = made[u] != NONE && made[u] >= made[v];
          if (some[u] || (!changed && (kept[u] || until[u] > solve)))
            return;
          some[v] = 0;
          fewer = true;
        });
      }
    }
    std::vector<int> fresh(count, NONE);
    auto renamed = [&](Node &n) {
      auto to = [&](int &v) { v = v != NONE && fresh[v] != NONE ? fresh[v] : v; };
      for (Term &t : n.source)
        to(t.v);
      for (int *v : {&n.point, &n.start, &n.e, &n.b, &n.factors, &n.beside})
        to(*v);
    };
    Nodes more;
    for (int i = 0; i < solve; ++i) {
      const int v = steps[i].out;
      if (v == NONE || !some[v])
        continue;
      Node n = steps[i];
      renamed(n);
      n.out = fresh[v] = extra(v);
      more.push_back(std::move(n));
    }
    for (int i = solve + 1; i < end; ++i)
      renamed(steps[i]);
    steps.insert(steps.begin() + solve + 1, more.begin(), more.end());
  }

  /// Nobody looks at more than the image in the end: what is behind the last solve and
  /// does not change it is left out.
  void later() {
    std::vector<char> needed(shapes.size());
    needed[outputs[0]] = 1;
    for (int i = int(steps.size()) - 1; i > solve; --i) {
      bool some = false;
      steps[i].writes([&](int v) { some |= needed[v]; });
      if (some)
        steps[i].reads([&](int v) { needed[v] = 1; });
      else if (steps[i].when == ALWAYS)
        steps[i].when = LATER;
    }
  }

  /// Two sums over the same arrays, or one of them and the result of the first, are one
  /// pass with two results: an image and the extrapolation from the last one, say.  Not
  /// where a product takes the first into its last store (`passing`).  Without `always` only
  /// where one after the other they need an array more: that is all a processor gains, whose
  /// passes share their trips through the cache already (runtime/cpu/sweep.h).
  void pairs(bool always) {
    for (std::size_t i = 0; i < steps.size(); ++i) {
      if (!plain(steps[i]) || takes(i))
        continue;
      for (std::size_t j = i + 1; j < steps.size(); ++j)
        if (plain(steps[j]) && joins(i, j, always)) {
          Node &one = steps[i];
          one.second = through(one, steps[j].source);
          one.dual = steps[j].out;
          steps.erase(steps.begin() + j);
          solve -= solve > int(j); // it is one place further ahead
          break;
        }
    }
  }
  static bool plain(const Node &n) {
    return n.kind == SUM && n.dual == NONE && arrays(n.source).size() > 1 &&
           (n.when == ALWAYS || n.when == LATER);
  }
  /// A sum behind `one`, of what that is made of instead of its result.
  static Terms through(const Node &one, const Terms &next) {
    Terms all;
    for (const Term &t : next)
      append(all, t.v == one.out ? t.c * one.source : Terms{t});
    return all;
  }
  /// Whether the sum j may be made with the sum i, in no more memory; or, unless `always`,
  /// in less: j reads all that i does, and nobody reads two of these after it.
  bool joins(std::size_t i, std::size_t j, bool always) const {
    const Node &one = steps[i], &two = steps[j];
    if (shapes[one.out] != shapes[two.out] || (one.when != ALWAYS && one.when != two.when))
      return false;
    const std::vector<int> first = arrays(one.source), second = arrays(through(one, two.source));
    const bool shared = std::any_of(second.begin(), second.end(), [&](int v) {
      return std::count(first.begin(), first.end(), v) > 0;
    });
    if (!shared || arrays(two.source, first).size() > std::size_t(TERMS) + (reads(two, one.out)))
      return false;
    // What lies between them neither changes what it reads nor knows its result.
    std::vector<int> free = arrays(two.source); // what nobody reads but it, from there on
    auto drop = [&](int v) { free.erase(std::remove(free.begin(), free.end(), v), free.end()); };
    bool fits = true;
    for (std::size_t k = i + 1; k < steps.size(); ++k) {
      if (k == j)
        continue;
      if (k < j) {
        steps[k].writes([&](int v) { fits = fits && v != two.out && !reads(two, v); });
        steps[k].reads([&](int v) { fits = fits && v != two.out; });
      }
      steps[k].reads(drop);
    }
    for (int v : outputs)
      drop(v);
    for (int v : inputs)
      if (!spent[v])
        drop(v);
    const auto stays = [&](int v) { return !std::count(second.begin(), second.end(), v); };
    if (!always && (std::any_of(first.begin(), first.end(), stays) || free.size() < 2))
      return false;
    // The first result alone may not be one that only the second was made of.
    return fits && !std::count(free.begin(), free.end(), one.out) && (j == i + 1 || !free.empty());
  }
  static bool reads(const Node &n, int v) {
    return std::any_of(n.source.begin(), n.source.end(), [&](const Term &t) { return t.v == v; });
  }

  /// Whether the sum i has a term that a product makes for it alone.
  bool takes(std::size_t i) const {
    for (const Term &t : steps[i].source) {
      int readers = 0, makers = 0;
      for (const Node &n : steps) {
        n.reads([&](int v) { readers += v == t.v; });
        makers += n.kind == RUN && n.out == t.v;
      }
      if (makers && readers == 1 && !std::count(outputs.begin(), outputs.end(), t.v))
        return true;
    }
    return false;
  }

  /// The place of every array: those that are read for the last time leave
  /// theirs to the next of the same shape, a sum's already to its result.
  /// Conjugate gradients have the first four, or two if taken apart.
  void place() {
    const int count = int(shapes.size()), end = int(steps.size());
    first.assign(count, NONE);
    last.assign(count, NONE);
    std::vector<int> order; // as they are met
    std::vector<char> met(count);
    auto meet = [&](int v) {
      if (!met[v])
        order.push_back(v);
      met[v] = 1;
    };
    for (int i = 0; i < end; ++i) {
      auto seen = [&](int v) {
        if (!met[v])
          first[v] = i;
        meet(v);
        last[v] = i;
      };
      steps[i].reads(seen);
      steps[i].writes(seen);
    }
    for (const auto *all : {&inputs, &outputs})
      for (int v : *all)
        if (!spent[v])
          last[v] = end;

    cell.assign(count, NONE);
    auto occupy = [&](int v, int k, Span span) {
      if (k == int(cells.size())) {
        cells.push_back(shapes[v]);
        busy.emplace_back();
      }
      busy[k].push_back(span);
      cell[v] = k;
    };
    std::vector<char> state(count); // what a turn hands to the next
    for (int v : outputs)
      state[v] = 1;
    /// The first place that `v` may have, or a new one.  What stays gets one of those
    /// that came in: then a solve's are free for what a prior works in.
    auto found = [&](int v, auto fits, const Terms &near) {
      auto free = [&](int k) {
        return cells[k] == shapes[v] && std::all_of(busy[k].begin(), busy[k].end(), fits);
      };
      // The one that has it in the next turn first.
      const auto at = std::find(outputs.begin(), outputs.end(), v) - outputs.begin();
      if (at < std::ptrdiff_t(std::min(outputs.size(), inputs.size())))
        if (const int own = cell[inputs[at]]; own != NONE && free(own))
          return own;
      if (state[v])
        for (int u : inputs)
          if (cell[u] != NONE && free(cell[u]))
            return cell[u];
      for (const Term &t : near)
        if (cell[t.v] != NONE && free(cell[t.v]))
          return cell[t.v];
      int k = 0;
      while (k < int(cells.size()) && !free(k))
        ++k;
      return k;
    };

    if (solve != NONE) {
      const Node &s = steps[solve];
      for (int v : {s.out, s.room[0], s.room[1], s.room[2]})
        if (v != NONE)
          occupy(v, int(cells.size()), {first[v], last[v]});
    }
    for (int v : inputs) {
      // One that nobody reads has a place too, not that of another input.  One
      // that is spent lends its memory to a vector of the solve, whose first value
      // may be a sum with it.
      const int to = last[v] == NONE ? 0 : last[v];
      first[v] = -1;
      meet(v);
      auto fits = [&](const Span &s) {
        return to < s.from || (to == s.from && steps[s.from].kind == SUM);
      };
      // First the memory of the sum that reads it last: that may have nothing to do.
      const Node *reader = last[v] >= 0 && last[v] < end ? &steps[last[v]] : nullptr;
      const Terms near = reader && reader->kind == SUM ? Terms{{{}, reader->out}} : Terms{};
      occupy(v, spent[v] ? found(v, fits, near) : int(cells.size()), {-1, to});
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return first[a] < first[b]; });
    // What a prior works in comes last where it is no image: whoever has the arrays of a
    // solver knows their numbers, whether or not it begins with a prior.
    std::vector<char> room(count);
    for (const Node &s : steps)
      if (proximal(s) && s.room[0] != NONE && s.out != NONE)
        room[s.room[0]] = shapes[s.room[0]] != shapes[s.out];
    std::stable_partition(order.begin(), order.end(), [&](int v) { return !room[v]; });
    std::vector<int> above(count, NONE); // by array: what a prior works in, over p and q
    for (int v : order) {
      if (cell[v] != NONE)
        continue;
      const int start = first[v], to = last[v], kind = steps[start].kind;
      if (room[v] && solve != NONE && steps[solve].room[2] != NONE) {
        // p and q hold nothing beside the solve.
        const int p = cell[steps[solve].room[1]];
        bool idle = true;
        for (int k : {p, p + 1}) {
          for (const Span &s : busy[k])
            idle &= s.to < start || to < s.from;
          for (const auto *all : {&inputs, &outputs})
            for (int u : *all)
              idle &= cell[u] != k;
        }
        if (idle) {
          occupy(v, int(cells.size()), {start, to});
          busy[p].push_back({start, to});
          busy[p + 1].push_back({start, to});
          above[v] = p;
          continue;
        }
      }
      const bool inside = kind == SUM || kind == SHRINK || kind == LIFT || kind == LEAP;
      auto fits = [&](const Span &s) {
        return s.to < start || to < s.from || (inside && s.from < s.to && s.to == start);
      };
      occupy(v, found(v, fits, steps[start].source), {start, to});
    }
    over.assign(cells.size(), {});
    for (int v = 0; v < count; ++v)
      if (above[v] != NONE)
        over[cell[v]] = {above[v], 2};
    below();
  }

  /// An array that a solve does not need lies over q, or p, or over both.  Passes that
  /// wait for each other must not find two arrays of different sizes there: what else has
  /// that place does so on the other side of the solve.
  void below() {
    if (solve == NONE || steps[solve].room[2] == NONE)
      return;
    std::vector<char> fixed(cells.size());
    for (const auto *all : {&inputs, &outputs})
      for (int v : *all)
        fixed[cell[v]] = 1;
    steps[solve].writes([&](int v) { fixed[cell[v]] = 1; });
    const int p = cell[steps[solve].room[1]], q = cell[steps[solve].room[2]];
    // Where the uses of a place are: before the solve 1, behind it 2, both 3
    auto sides = [&](int c) {
      int found = 0;
      for (const Span &s : busy[c])
        found |= s.to < solve ? 1 : s.from > solve ? 2 : s.from == s.to ? 0 : 4;
      return found;
    };
    auto lies = [&](int first, int number) {
      int there = 0;
      for (int c = first; c < first + number; ++c)
        there |= lent[c] ? 4 : sides(c);
      for (const auto *all : {&inputs, &outputs}) // these change places
        for (int v : *all)
          there |= cell[v] >= first && cell[v] < first + number ? 4 : 0;
      for (int k = 0; k < int(cells.size()); ++k) {
        const int own = sides(k);
        const bool fits = number == 2 || entries(cells[k]) <= entries(cells[first]);
        if (fixed[k] || over[k].count || k == p || k == q || !own || own + there > 3 ||
            (own & there) || !fits)
          continue;
        over[k] = {first, number};
        for (int c = first; c < first + number; ++c)
          lent[c] = 1;
        layer.shares = std::max(layer.shares, there ? 2 : 1);
        return;
      }
    };
    lent.assign(cells.size(), 0);
    for (std::size_t k = 0; k < cells.size(); ++k)
      for (int c = 0; c < over[k].count; ++c)
        lent[over[k].first + c] = 1;
    lies(q, 1);
    lies(p, 1);
    if (q == p + 1)
      lies(p, 2);
  }

  /// What a solve does not need may wait for its end in host memory.
  void wait() {
    if (solve == NONE)
      return;
    std::vector<char> later(shapes.size());
    for (int i = solve + 1; i < int(steps.size()); ++i)
      steps[i].reads([&](int v) { later[v] = 1; });
    steps[solve].reads([&](int v) { later[v] = 0; });
    for (int v : inputs)
      if (ours[v] && later[v])
        idle.push_back(v);
  }

  /// How far behind step i the one is that alone needs the array it makes, one term
  /// of a sum or the gradient of LEAP, or 0.  What is measured may read it before.
  int passing(std::size_t i) const {
    std::size_t next = i + 1;
    while (next < steps.size() && steps[next].kind == SQUARE)
      ++next;
    if (next == steps.size() || last[steps[i].out] != int(next))
      return 0;
    const Terms &s = steps[next].source;
    if (steps[next].kind == LEAP)
      return s[2].v == steps[i].out ? int(next - i) : 0;
    const bool once = s.size() > 1 && std::count_if(s.begin(), s.end(), [&](const Term &t) {
                                        return t.v == steps[i].out;
                                      }) == 1;
    return steps[next].kind == SUM && steps[next].dual == NONE && once ? int(next - i) : 0;
  }

  /// Where source k stands in an `Op`.
  static int slot(const Node &n, int k) {
    if (n.kind != LIFT)
      return k;
    const int own = bool(n.part & IMAGE) + bool(n.part & FIELD);
    return k >= own ? 2 + k - own : n.part == FIELD ? 1 : k;
  }

  void write(const std::vector<What> &whats) {
    ops.assign(std::max<std::size_t>(steps.size(), 1), Op{});
    numbers.assign(steps.size(), 0.0);
    auto at = [&](int v) { return v == NONE ? NONE : cell[v]; };
    for (std::size_t i = 0; i < steps.size(); ++i) {
      const Node &s = steps[i];
      Op &o = ops[i];
      o.kind = s.kind;
      o.when = s.when;
      o.terms = int32_t(s.source.size());
      if (s.kind == LIFT) {
        o.terms -= bool(s.part & IMAGE) + bool(s.part & FIELD);
        o.in[0] = o.in[1] = NONE;
        for (int k = 0; k < bool(s.part & IMAGE) + bool(s.part & FIELD); ++k)
          o.last |= (last[s.source[k].v] == int(i)) << slot(s, k);
      }
      if (s.kind == SUM) {
        const std::vector<int> all = arrays(s.second, arrays(s.source));
        o.terms = int32_t(all.size());
        for (std::size_t k = 0; k < all.size(); ++k) {
          o.in[k] = cell[all[k]];
          o.last |= (last[all[k]] == int(i)) << k;
        }
      }
      for (std::size_t k = 0; k < (s.kind == SUM ? 0 : s.source.size()); ++k)
        o.in[slot(s, int(k))] = cell[s.source[k].v];
      if (s.point != NONE)
        o.in[0] = cell[s.point];
      o.out = at(s.out);
      o.dual = at(s.dual);
      o.size = entries(whole[s.out != NONE ? s.out : s.source[0].v]);
      if (s.learned != NONE)
        o.result = &numbers[i];
      o.factors = at(s.factors);
      o.half = (s.kind == FACTORS || s.factors != NONE || s.kind == LIFT || s.kind == DROP) &&
               halves[s.source.back().v];
      if (const int from = s.kind == SHRINK || s.kind == FACTORS ? s.what : s.shrunk;
          from != NONE) {
        o.point = whats[from].point;
        o.beyond = whats[from].beyond;
        o.unit = whats[from].unit;
        o.further = whats[from].further;
      }
      if (s.kind == SETTLE || s.kind == DIVERGE) {
        o.in[0] = at(s.beside);
        o.in[1] = cell[s.source[0].v];
        o.dual = at(s.room[0]);
      }
      if (s.kind == SHRINK || s.kind == TANGENT) {
        const What &w = whats[s.what];
        const bool second = s.kind == TANGENT && s.part;
        o.layout = second ? w.second : w.first;
        o.split = second || (s.kind == SHRINK && w.second) ? w.split : 0;
        if (s.kind == TANGENT) { // its own entries
          o.part = s.rest;
          o.size = second ? o.size - w.split : w.second ? w.split : o.size;
        }
        if (s.kind == SHRINK && w.second) {
          o.second = w.second;
          o.ratio = w.ratio;
        } else if (s.kind == SHRINK) {
          o.rank = int32_t(shapes[s.out].size());
          o.shape = shapes[s.out].data();
        }
      } else if (s.kind == RUN) {
        o.part = passing(i);
      } else if (proximal(s)) {
        o.dual = at(s.room[0]);
        if (s.room[0] != NONE) {
          o.over = over[cell[s.room[0]]].first;
          o.lies = over[cell[s.room[0]]].count;
        }
        if (s.kind == STEP)
          o.in[0] = at(s.start);
      } else if (s.kind == FACTORS) {
        const What &w = whats[s.what];
        const Shape &all = whole[s.source[0].v];
        o.layout = w.first;
        o.second = w.second;
        o.split = w.split;
        o.ratio = w.ratio;
        o.terms = int32_t(all[0]);
        o.size = entries(all) / all[0];
        o.part = s.each != 0;
      } else if (s.kind == LIFT || s.kind == DROP || s.kind == SWEEP || s.kind == SETTLE ||
                 s.kind == CURVE || s.kind == DIVERGE) {
        const What &w = whats[s.what];
        o.split = s.each;
        o.grid = w.grid;
        o.size = entries(w.image);
        o.part = s.kind == LIFT ? w.plain : s.part;
      } else if (s.kind == SOLVE) {
        o.terms = s.started;
        if (s.known != Known::Nothing) {
          o.terms = READY;
          o.in[0] = at(s.e);
          o.in[1] = at(s.b);
        }
        identities = whats[s.what].identities;
        tolerance = whats[s.what].tol;
        layer.iters = whats[s.what].iters;
        layer.drop = whats[s.what].drop;
        o.part = s.part;
      }
    }
    layer.ops = ops.data();
    layer.count = int64_t(steps.size());
    layer.check = 1;
  }
};

// --- a step and its transpose -------------------------------------------------------

/// What a step keeps for its transpose: an array it has, or a sum of them that
/// it forms for nothing else.
struct Kept {
  int v = NONE;
  std::vector<std::pair<double, int>> terms = {};

  bool operator==(const Kept &o) const { return v == o.v && terms == o.terms; }
  int like() const { return v == NONE ? terms[0].second : v; }
};

/// The operations of a step, on arrays by number: those that none of them makes
/// come from outside.
class Step {
public:
  Nodes nodes;
  std::vector<Shape> shapes;
  std::vector<What> whats;
  std::vector<int> inputs, outputs;
  std::vector<int> learned; // by scalar: its place among the learned ones, or NONE
  int constant = NONE;      // an array that every step has
  int count = 0;            // of the learned scalars
  int measured = 0;         // of the numbers it returns, see `measure`
  bool card = false;        // its lists run on one, see `Compiled::pairs`
  bool results = false;     // see `result`

  int array(Shape shape) {
    entries(shape); // validate before the descriptor enters the list
    shapes.push_back(std::move(shape));
    return int(shapes.size()) - 1;
  }

  static Node square(int v, int k) {
    Node n;
    n.kind = DOT;
    n.source = {{{}, v}, {{}, v}};
    n.learned = k;
    n.by = 1;
    n.across = 0;
    return n;
  }
  /// Number k gets |v|^2 added.  Of a step without a gradient.
  void measure(int v, int k) {
    nodes.push_back(square(v, k));
    measured = std::max(measured, k + 1);
  }

  /// The list is complete.
  void finish(std::vector<int> made, const Flags &learns, int always, bool there = false) {
    outputs = std::move(made);
    card = there;
    constant = always;
    for (Node &n : nodes)
      if (n.what != NONE && whats[n.what].across != EVERY)
        n.across = whats[n.what].across;
    learned.assign(learns.size(), NONE);
    count = 0;
    for (std::size_t k = 0; k < learns.size(); ++k)
      if (learns[k])
        learned[k] = count++;
    std::vector<char> own(shapes.size());
    for (const Node &n : nodes)
      if (n.when != AHEAD)
        n.writes([&](int v) { own[v] = 1; });
    inputs.clear();
    for (int v = 0; v < int(shapes.size()); ++v)
      if (!own[v])
        inputs.push_back(v);
  }

  // Loop over an opaque transition whose scratch cannot be kept across
  // evaluations (e.g. relinearization before an inner solver). The final
  // transition can be a different list or a recorded step. At most one
  // previous carry is live while its successor is evaluated.
  template <class Carry, class Transition>
  static Carry recurrence(int64_t steps, Carry state, Transition apply) {
    if (steps < 0)
      throw std::invalid_argument("negative recurrence length");
    for (int64_t left = steps; left && state; --left)
      state = apply(state, left == 1);
    return state;
  }

  // Execute callbacks for stages that still need a framework object
  // (autograd graphs, custom priors, I/O). A final full-width slab
  // starts early. Its predecessor commits only a prefix, so the cores
  // partition the original axis in forward, tangent and reverse runs.
  template <typename Visit>
  static bool visitParts(int64_t count, int64_t width, int64_t copies,
                         bool reuseMaps, Visit visit) {
    if (count < 1 || width < 1 || width > count || copies < 0)
      throw std::invalid_argument("invalid split execution extent");
    const int64_t last = count - width;
    for (int64_t i = 0; i < (reuseMaps ? 1 : copies); ++i) {
      for (int64_t start = 0;;) {
        const int64_t owned = start == last ? width : std::min(width, last - start);
        for (int64_t j = 0; j < (reuseMaps ? copies : 1); ++j)
          if (!visit(start, owned, reuseMaps ? j : i))
            return false;
        if (start == last || copies == 0)
          break;
        start += owned;
      }
    }
    return true;
  }

  // Input frames per I/O, independent solve width, free-axis block
  // width and padding, and how many arrays of one place can be live.
  static Shape seriesLayout(const Shape &image, int64_t memory, int threads) {
    if (image.size() != 4 || !entries(image) || threads < 1 || memory < 0 ||
        entries(image) > std::numeric_limits<int64_t>::max() / 8)
      throw std::invalid_argument("invalid series layout");
    const int64_t bytes = 8 * entries(image), n = image[1];
    const int64_t frame = bytes / image[0], place = bytes / n;
    const int64_t room = std::max<int64_t>(1, memory / place);
    const int64_t width = std::min<int64_t>(8, n);
    return {std::clamp<int64_t>((32 << 20) / frame, 1, image[0]),
            std::min({n, int64_t(4) * threads, std::max<int64_t>(1, room / 6)}),
            width, ((n - 1) / width + 1) * width, room};
  }

  // The list applies momentum at the start of the next row. A shifted
  // block writes that carry before releasing the current row instead.
  static std::vector<double> carries(int64_t count, const std::vector<double> &pqr) {
    if (pqr.size() != 3 || count < 0)
      throw std::invalid_argument("invalid FISTA carry");
    Fista plan({{1.}, {1.}, 1, false}, pqr, 0);
    plan.begin(0, 0., 0.);
    plan.row(0);
    std::vector<double> weights(count);
    for (int64_t i = 0; i < count; ++i) {
      weights[i] = -plan.row(i + 1)[4];
      if (!std::isfinite(weights[i]))
        throw std::invalid_argument("invalid FISTA momentum");
    }
    return weights;
  }

  // A non-overlapping shifted partition in each iteration. A padded
  // position consumes the input of its real owner at that iteration,
  // even when that owner has already advanced or left the live window.
  struct Wavefront {
    int64_t n, width, wide;
    Shape shifts;

    struct Peak {
      int64_t places = 0, arrays = 0;
    };

    template <class Visit> Peak walk(int64_t first, int64_t last, Visit visit) const {
      if (width < 1 || width > n || wide < n || wide - n >= width || wide % width ||
          first < 0 || last <= first || uint64_t(last) > shifts.size() ||
          wide > std::numeric_limits<int64_t>::max() / 8 ||
          (wide - n && last - first > std::numeric_limits<int64_t>::max() / 8 / (wide - n)))
        throw std::invalid_argument("invalid wavefront extent");
      Shape done(n, first - 1), block, real;
      std::vector<std::vector<bool>> left(last - first, std::vector<bool>(wide / width, true));
      int64_t held = 0, saved = 0;
      Peak peak;
      auto count = [&]() {
        peak.places = std::max(peak.places, held);
        peak.arrays = std::max(peak.arrays, 3 * held + saved + 3 * width);
      };
      for (int64_t start = 0; start < n; start += width) {
        real.clear();
        for (int64_t p = start; p < std::min(n, start + width); ++p) {
          done[p] = first;
          real.push_back(p);
          ++held;
        }
        count();
        if (!visit(0, first, real))
          return {};
        bool progress = true;
        while (progress) {
          progress = false;
          for (int64_t i = first; i < last; ++i) {
            auto &pending = left[i - first];
            const int64_t shift = shifts[i] % wide;
            // With two very wide blocks, padding can straddle both.
            // If each needs the other's input, stage the second before
            // projecting either. Its real part contains the end of the
            // axis. No cyclic pair exists with three or more blocks.
            const int64_t s = (shift % width + width) % width, pad = wide - n;
            if (wide == 2 * width && s < pad && width - s < pad) {
              if (!pending[0] || !std::all_of(done.begin(), done.end(),
                                              [i](int64_t d) { return d == i; }))
                continue;
              Shape other;
              block.clear();
              for (int64_t j = 0; j < width; ++j) {
                block.push_back((wide - s + j) % wide);
                other.push_back(width - s + j);
              }
              if (!visit(3, i, other))
                return {};
              // One staged block, and all periodic sources before copies.
              saved += width + pad;
              count();
              saved -= width + pad;
              for (const auto *part : {&block, &other}) {
                if (!visit(1, i, *part))
                  return {};
                real.clear();
                for (int64_t p : *part)
                  if (p < n) {
                    done[p] = i + 1;
                    real.push_back(p);
                  }
                if (i + 1 == last) {
                  held -= int64_t(real.size());
                  if (!visit(2, i, real))
                    return {};
                }
              }
              pending[0] = pending[1] = false;
              progress = true;
              continue;
            }
            for (int64_t k = 0; k < wide / width; ++k) {
              if (!pending[k])
                continue;
              const int64_t begin = (k * width + wide - shift) % wide;
              bool ready = true;
              real.clear();
              block.clear();
              for (int64_t j = 0; j < width; ++j) {
                int64_t p = (begin + j) % wide;
                block.push_back(p);
                if (p < n) {
                  real.push_back(p);
                  ready &= done[p] == i;
                } else {
                  // An owner inside this block publishes before padding.
                  const int64_t owner = p - n;
                  ready &= (owner + wide - begin) % wide < width || done[owner] > i;
                }
                if (!ready)
                  break;
              }
              if (!ready)
                continue;
              pending[k] = false;
              progress = true;
              for (int64_t p : real) {
                done[p] = i + 1;
                saved += p < wide - n;
              }
              count();
              saved -= width - int64_t(real.size());
              if (!visit(1, i, block))
                return {};
              if (i + 1 == last) {
                held -= int64_t(real.size());
                if (!visit(2, i, real))
                  return {};
              }
            }
          }
        }
      }
      if (held || saved)
        throw std::logic_error("incomplete wavefront");
      return peak;
    }

    std::vector<Shape> passes(int64_t room) const {
      std::vector<Shape> ranges;
      const int64_t count = int64_t(shifts.size());
      for (int64_t first = 0; first < count;) {
        int64_t last = first + 1; // one iteration is the minimum working set
        while (last < count &&
               walk(first, last + 1, [](int, int64_t, const Shape &) { return true; }).arrays <= room)
          ++last;
        ranges.push_back({first, last});
        first = last;
      }
      return ranges;
    }
  };

  /// Apply a permutation and a split to a freshly finished image-only list before
  /// repeated() assigns storage.  The caller binds the operator and proximal handles
  /// on the returned tile.  As in Parts, the place comes first, before any padding.
  /// No change on refusal.  Unknown dependencies and global reductions stay whole.
  struct Tile {
    Shape image, shape, stride, near;
  };
  // A frame view can join several axes. Validate once before building
  // either the carry descriptors or a specialized list. The caller has
  // checked that entries(shape) is positive and fits in an int64_t.
  static bool dense_frames(const Shape &shape, const Shape &stride) {
    if (stride.size() != shape.size())
      return false;
    std::vector<std::size_t> axes;
    for (std::size_t i = 0; i < shape.size(); ++i) {
      if (stride[i] < 0)
        return false;
      if (shape[i] > 1)
        axes.push_back(i);
    }
    std::sort(axes.begin(), axes.end(), [&](auto a, auto b) { return stride[a] < stride[b]; });
    int64_t expected = 1;
    for (const auto i : axes) {
      if (stride[i] != expected)
        return false;
      expected *= shape[i];
    }
    return true;
  }

  // Identify the original image axes of an independent frame and, when
  // legal, expand an operator's grouped axes back to the image layout.
  // The view is supplied in operator order with its frame axis first.
  struct Frames {
    Shape axes, image, stride;
    int at = 0;
  };
  static Frames separate(const Shape &image, const Shape &shape, const Shape &stride, int at) {
    if (shape.empty() || at < 0 || size_t(at) >= shape.size() || shape[0] < 2 ||
        !entries(image) || entries(shape) != entries(image) || !dense_frames(shape, stride))
      return {};
    Frames f{{}, shape, stride, at};
    const int64_t step = stride[0], end = step * shape[0];
    Shape rest;
    int64_t remaining = entries(image), count = 1;
    for (size_t i = 0; i < image.size(); ++i) {
      remaining /= image[i];
      if (image[i] > 1 && remaining >= step && remaining < end) {
        if (!f.axes.empty() && f.axes.back() + 1 != int64_t(i))
          return {};
        f.axes.push_back(i);
        count *= image[i];
      } else {
        rest.push_back(image[i]);
      }
    }
    if (count != shape[0])
      return {};
    if (std::equal(rest.begin(), rest.end(), shape.begin() + 1, shape.end()) ||
        !std::is_sorted(stride.rbegin(), stride.rend() - 1))
      return f;

    // A reshape may split a group, but may not move the frame axis
    // through one. Match all suffix boundaries, ignoring singleton axes.
    Shape suffix(rest.size() + 1, 1);
    for (size_t i = rest.size(); i; --i)
      suffix[i - 1] = suffix[i] * rest[i - 1];
    int64_t joined = 1, cut = 1;
    for (size_t i = shape.size() - 1; i; --i) {
      joined *= shape[i];
      if (std::find(suffix.begin(), suffix.end(), joined) == suffix.end())
        return f;
      if (i > size_t(at))
        cut = joined;
    }
    auto where = std::find(suffix.rbegin() + 1, suffix.rend(), cut);
    if (where == suffix.rend())
      return f;
    f.at = int(suffix.rend() - where - 1);
    f.image = {count};
    f.image.insert(f.image.end(), rest.begin(), rest.end());
    f.stride = {step};
    for (size_t i = 0; i < rest.size(); ++i)
      f.stride.push_back(suffix[i + 1] * (suffix[i] > step ? count : 1));
    return dense_frames(f.image, f.stride) ? f : Frames{};
  }

  // The frame loop and a list specialized to its batch must use the same
  // copy geometry. Only combine axes contiguous in both address spaces.
  using CarryAxis = std::array<int64_t, 3>;
  static std::vector<CarryAxis> carry_axes(const Shape &shape, const Shape &stride,
                                          const Shape &near) {
    std::vector<CarryAxis> beside;
    for (std::size_t i = 1; i < shape.size(); ++i) {
      if (shape[i] == 1)
        continue;
      const int64_t far = stride[i], few = near[i];
      if (far <= 0 || far > std::numeric_limits<int64_t>::max() / shape[i])
        return {};
      if (!beside.empty() && beside.back()[1] == shape[i] * far &&
          beside.back()[2] == shape[i] * few) {
        beside.back() = {beside.back()[0] * shape[i], far, few};
      } else {
        beside.push_back({shape[i], far, few});
      }
    }
    if (beside.size() > 3)
      return {};
    if (beside.empty())
      beside.push_back({1, 1, 1});
    if (beside.size() == 1) {
      const CarryAxis one{1, 0, 0};
      beside.insert(beside.front()[1] == 1 ? beside.begin() : beside.end(), one);
    }
    return beside;
  }

  /// The loop over frames has four indices. Collapse adjacent dimensions
  /// whenever both the image and the frame operator see them as one. In the
  /// result image still has all frames, while near describes just the batch.
  static Tile frames(const Shape &shape, const Shape &stride, int at, int64_t size) {
    if (shape.size() < 2 || shape.size() != stride.size() || at < 0 ||
        at >= int(shape.size()) || !entries(shape) || size <= 0 || size > shape[0] ||
        !dense_frames(shape, stride))
      return {};
    Shape part(shape.begin() + 1, shape.end());
    part.insert(part.begin() + at, size);
    Shape near(part.size());
    int64_t n = 1;
    for (int i = int(part.size()) - 1; i >= 0; --i) {
      near[i] = n;
      n *= part[i];
    }
    const int64_t own = near[at];
    near.erase(near.begin() + at);
    near.insert(near.begin(), own);
    const auto beside = carry_axes(shape, stride, near);
    if (beside.empty())
      return {};
    Tile t{{shape[0]}, {}, {stride[0]}, {own}};
    for (auto [extent, far, few] : beside) {
      t.image.push_back(extent);
      t.stride.push_back(far);
      t.near.push_back(few);
    }
    return t;
  }

  // Apply one coordinate system to the frame loop, the prior and the
  // gradient terms. Keep operator order for uncoupled solves. Equal
  // lengths alone are not proof that a prior sees its original axes.
  struct Local {
    Tile tile;
    Shape order, local, part;
  };
  static Local local_frames(const Shape &image, const Shape &axes, const Shape &shape,
                            const Shape &stride, int at, int64_t size, bool coupled,
                            const Shape &reads) {
    if (axes.empty() || !entries(image) || entries(shape) != entries(image))
      return {};
    Local p;
    p.tile = frames(shape, stride, at, size);
    if (p.tile.image.empty())
      return {};
    // Check axis provenance even for caller-supplied descriptors.
    // Two frame axes of the same length need not own the same samples.
    if (separate(image, shape, stride, at).axes != axes)
      return {};
    p.order = axes;
    p.local.resize(image.size(), -1);
    for (auto axis : axes)
      p.local[axis] = -2;
    int64_t next = 0, last = std::numeric_limits<int64_t>::max();
    for (size_t i = 0; i < image.size(); ++i) {
      if (p.local[i] == -2)
        continue;
      p.order.push_back(i);
      if (coupled) {
        size_t k = size_t(next + 1);
        if (k >= shape.size() || shape[k] != image[i])
          return {};
        if (image[i] > 1) {
          if (stride[k] >= last)
            return {};
          last = stride[k];
        }
      }
      p.local[i] = next + (size > 1 && next >= at);
      ++next;
    }
    if (coupled && size_t(next + 1) != shape.size())
      return {};
    for (auto axis : reads)
      if (axis < 0 || size_t(axis) >= image.size() || p.local[axis] < 0)
        return {};
    p.part.assign(shape.begin() + 1, shape.end());
    if (size > 1)
      p.part.insert(p.part.begin() + at, size);
    return p;
  }

  Tile by_places(const std::vector<int> &order, int64_t size, Shape strides = {},
                 int at = 0, bool local_solve = false) {
    // Card-specific pairing runs later in Compiled, on the local shapes.
    if (shapes.empty() || outputs.empty() || measured || count || !kept.empty())
      return {};
    const Shape &whole = shapes.front();
    const int rank = int(order.size());
    if (!rank || rank > 4 || order.size() != whole.size() || size <= 0 || !entries(whole))
      return {};
    uint32_t seen = 0;
    for (int a : order) {
      if (a < 0 || a >= rank || (seen & (1u << a)))
        return {};
      seen |= 1u << a;
    }
    const int along = order.front();
    const bool frames = !strides.empty();
    if (size > whole[along] || at < 0 || at >= rank || (frames && rank < 2))
      return {};
    if (frames && !dense_frames(whole, strides))
      return {};
    for (const Shape &s : shapes) {
      // Finite differences stack directions in front of the image. Keep
      // that leading axis as the gradient handle has it on the part.
      if (s != whole && !(local_solve && s.size() == whole.size() + 1 && s.front() > 0 &&
                          std::equal(whole.begin(), whole.end(), s.begin() + 1)))
        return {};
    }
    for (const Node &n : nodes) {
      // A solve inside an iteration is legal only with explicitly local residuals
      // and reductions (the ADMM runner selected independent solves before tracing).
      const bool single = nodes.size() == 1 && n.known == Known::Nothing;
      if (n.kind != RUN && n.kind != SUM && n.kind != LEAP && n.kind != STEP &&
          !(n.kind == SOLVE && (single || local_solve)) &&
          !(local_solve && (n.kind == SHRINK || n.kind == CLAMP || n.kind == LIFT)))
        return {};
      if (n.kind != SUM && n.kind != LEAP) {
        if (n.what < 0 || n.what >= int(whats.size()) || whats[n.what].across != n.across)
          return {};
      }
      if ((n.across & ~seen) || (size != whole[along] && ((n.across >> along) & 1)))
        return {};
    }
    for (const What &w : whats) {
      if (w.apart || w.real != NONE || w.second || w.point || w.beyond)
        return {};
      if (!local_solve && (w.first || !w.room.empty() || !w.behind.empty() ||
                           !w.image.empty() || !w.result.empty() || !w.terms.empty()))
        return {};
      for (int k : w.terms)
        if (k < 0 || k >= int(whats.size()))
          return {};
    }

    // Both products fit because array() checked the full shape and the tile is smaller.
    Tile t{Shape(rank), Shape(4, 1), Shape(4), Shape(4)};
    if (!frames) {
      strides.resize(rank);
      int64_t far = 1;
      for (int i = rank - 1; i >= 0; --i) {
        strides[i] = far;
        far *= whole[i];
      }
    }
    // Carries enumerate the parts first. In the solver itself a batch of frames
    // returns to its operator's axis, and a single frame loses the axis.
    const bool drop = frames && size == 1;
    auto batched = [&](int i) { return i == 0 ? at : i - int(i <= at); };
    auto axis = [&](int i) { return drop ? i - 1 : batched(i); };
    Shape local(rank);
    int64_t near = 1;
    for (int i = 0; i < rank; ++i) {
      const int j = i ? i + 4 - rank : 0;
      t.shape[j] = i ? whole[order[i]] : size;
      t.stride[j] = strides[order[i]];
      t.image[batched(i)] = t.shape[j];
    }
    for (int i = rank - 1; i >= 0; --i) {
      local[i] = near;
      near *= t.image[i];
    }
    for (int i = 0; i < rank; ++i)
      t.near[i ? i + 4 - rank : 0] = local[batched(i)];
    if (frames) {
      // Preserve the operator rank and dependencies in t.image. Only
      // the four-index gather/scatter descriptor may lose dimensions.
      const auto beside = carry_axes(t.shape, t.stride, t.near);
      if (beside.empty())
        return {};
      for (size_t i = 1; i < 4; ++i) {
        const size_t j = i + beside.size();
        const auto axis = j < 4 ? CarryAxis{1, 0, 0} : beside[j - 4];
        t.shape[i] = axis[0];
        t.stride[i] = axis[1];
        t.near[i] = axis[2];
      }
    }
    if (drop)
      t.image.erase(t.image.begin() + at);
    for (const What &w : whats) {
      if (w.image.empty() && w.result.empty())
        continue;
      if (!w.plain || !w.grid || w.image != t.image || w.axes <= 0 ||
          w.result.size() != t.image.size() + 1 || w.result.front() != w.axes ||
          !std::equal(t.image.begin(), t.image.end(), w.result.begin() + 1))
        return {};
    }
    auto moved = [&](uint32_t mask) {
      uint32_t result = 0;
      for (int i = int(drop); i < rank; ++i)
        if ((mask >> order[i]) & 1)
          result |= 1u << axis(i);
      return result;
    };
    for (Node &n : nodes)
      n.across = moved(n.across);
    for (What &w : whats)
      if (w.across != EVERY)
        w.across = moved(w.across);
    for (Shape &s : shapes) {
      // The batched or squeezed frame axis may have changed the rank.
      s.resize(s.size() - rank);
      s.insert(s.end(), t.image.begin(), t.image.end());
    }
    return t;
  }

  /// The shrinkage whose result is kept in the place of the input v that it reads, or null.
  /// An input is there anyway and nothing has to be made for it, but in halves its result
  /// is far closer to the derivative: rounding v moves entries over the threshold, and the
  /// zeros of a result are exact.  With `results`, for a step whose gradient is taken many
  /// times: that is one more pass.
  const Node *result(int v) const {
    if (!results || count || std::find(inputs.begin(), inputs.end(), v) == inputs.end())
      return nullptr;
    const Node *found = nullptr;
    for (const Node &n : nodes) {
      if (n.source.empty() || n.source[0].v != v || (n.kind != SHRINK && n.kind != CLAMP && !proximal(n)))
        continue;
      if (found || n.kind != SHRINK || n.what == NONE || whats[n.what].point)
        return nullptr;
      found = &n;
    }
    return found;
  }

  /// The step itself, of whose outputs somebody `reads` these.  It also returns what it
  /// keeps, `saved`; the inputs that are `lent` lose their values.
  Compiled *forward(const std::vector<Kept> &saved, const Flags &lent, const Flags &reads) const {
    Nodes all = nodes;
    std::vector<Shape> sizes = shapes;
    std::vector<int> made;
    for (std::size_t i = 0; i < outputs.size(); ++i)
      if (reads.at(i))
        made.push_back(outputs[i]);
    for (const Kept &k : saved) {
      int v = k.v;
      if (v == NONE) {
        v = int(sizes.size());
        sizes.push_back(Shape(sizes[k.like()]));
        Terms terms;
        int at = 0; // behind the last operation that makes one of them
        for (const auto &[c, w] : k.terms) {
          terms.push_back({{c, {}}, w});
          for (int i = at; i < int(all.size()); ++i)
            if (all[i].makes(w))
              at = i + 1;
        }
        all.insert(all.begin() + at, sum(v, std::move(terms)));
      } else if (const Node *n = result(v)) { // last, over v where nobody has that
        Node last = *n;
        v = int(sizes.size());
        sizes.push_back(Shape(sizes[k.v]));
        last.out = v;
        last.dual = NONE;
        all.push_back(std::move(last));
      }
      made.push_back(v);
    }
    return new Compiled(std::move(all), std::move(sizes), inputs, std::move(made), lent, whats,
                        measured, {}, false, false, card);
  }

  /// The step again and again: output i is the input `state[i]` of the next one.
  /// It writes into the memory of these, but not if it is `tested` whether they
  /// still move, unless the step measures that itself.  `mixed`: none, or which are
  /// mixed with those of the last turns.
  /// `rough`: nobody looks at the splits in the end, and there are few turns.
  /// `image`: nobody looks at more than the first output.
  Compiled *repeated(const std::vector<int> &state, bool tested, const Flags &mixed, bool rough,
                     bool image = false) const {
    const Flags all(state.size(), tested && !measured);
    return repeated(nodes, shapes, inputs, outputs, state, mixed.empty() ? all : mixed, whats,
                    measured, rough, image, card);
  }
  static Compiled *repeated(Nodes all, std::vector<Shape> sizes, std::vector<int> inputs,
                            std::vector<int> made, const std::vector<int> &state,
                            const Flags &compared, const std::vector<What> &whats, int measured,
                            bool rough = false, bool image = false, bool card = false) {
    Flags lent(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      const auto at = std::find(state.begin(), state.end(), inputs[i]);
      lent[i] = at != state.end() && !compared[at - state.begin()];
    }
    for (std::size_t i = 0; i < made.size(); ++i) {
      // Each has an array of its own to hand on: not what comes in from outside in
      // every turn, nor what an output before this one is.
      const int v = made[i];
      const bool outside =
          std::count(inputs.begin(), inputs.end(), v) && !std::count(state.begin(), state.end(), v);
      if (!outside && !std::count(made.begin(), made.begin() + i, v))
        continue;
      made[i] = int(sizes.size());
      sizes.push_back(Shape(sizes[v]));
      all.push_back(sum(made[i], {{{}, v}}));
    }
    auto *list =
        new Compiled(std::move(all), std::move(sizes), std::move(inputs), std::move(made), lent,
                     whats, measured, rough ? state : std::vector<int>{}, true, image, card);
    try {
      list->repeat(state, compared);
    } catch (...) {
      delete list;
      throw;
    }
    return list;
  }

  /// What the transpose reads, for the inputs that `needs` a gradient.
  const std::vector<Kept> &saved(const Flags &needs);

  struct Backward {
    Compiled *list;
    std::vector<int> wants;  // of `saved(needs)`, by place
    std::vector<int> places; // by input that needs one: its gradient's output, or NONE
  };
  /// The list that turns the gradients of the outputs, where `given`, into those
  /// of the inputs that `needs` them and of the learned scalars.  Its inputs are
  /// what it wants of the step, of which with `fresh` it may use the memory,
  /// and those gradients, of which `lent` lose their values.  `packed`, by array of
  /// `saved(needs)`: those that are there in halves (`Stored`).  Where only passes that
  /// read them so have them, they stay so if that takes less memory: see `light`.  A
  /// gradient that `lent` says is `Compiled::ROUGH` may be in halves, see `rough` there.
  /// `some`: the inputs whose gradients anybody reads, all that need one or fewer; those
  /// of the learned scalars are not made then.
  Backward backward(const Flags &needs, const Flags &some, const Flags &given, const Flags &lent,
                    bool fresh, const Flags &packed);

  /// The transpose again and again, for a step that is at its fixed point: the sum of
  /// (J^T)^k d.  A turn takes d to J^T d and adds that, so d gets smaller, and a
  /// linear solve in the step needs fewer digits of it each time.  `some` are the
  /// inputs of the step that d belongs to, among those that `needs` a gradient, and
  /// `outputs[after[i]]` is what the step makes of the i-th of them.  Its inputs are
  /// what it wants of the step, then d, in the order of the step's outputs, then the
  /// sums, in the order of its inputs.
  /// `first`, by input, unless empty: a turn takes v to g + J^T v instead, for the g of
  /// those inputs that have one, which are the last inputs in the place of the sums.  That
  /// holds v alone, not d and the sum, but does not know how large d is.  `mixed`: for
  /// Anderson acceleration.  `rough`: the v of duals start as zero and are in halves where
  /// that can be, see `Compiled::rough`.
  Backward adjoint(const Flags &needs, const Flags &some, const std::vector<int> &after,
                   const Flags &first, bool mixed, bool rough);

  /// The list that turns changes of the inputs that `moved` into those of the outputs,
  /// at the learned scalars as they are.  Its inputs are what it wants of the step, then
  /// those changes, of which `lent` lose their values; `places` are by output.
  Backward tangent(const Flags &needs, const Flags &moved, const Flags &lent);

private:
  friend class Derivative;
  friend class Transpose;
  using Sum = std::vector<std::pair<int, double>>; // arrays with their factors, sorted
  std::vector<int> wanted(const Flags &needs, const std::vector<Kept> &held);
  std::map<Flags, std::vector<Kept>> kept;
  std::map<Flags, std::set<Sum>> mixed; // see `Transpose::pair`
  std::map<Flags, std::map<std::pair<int, int>, int>> firsts; // see `Transpose::dot`
};

/// What the transpose of a step and its derivative have in common: operations on
/// arrays of their own, and those of the step where they are taken.
class Derivative {
protected:
  Step &step;

  explicit Derivative(Step &of) : step(of) {}

  int fresh(const Shape &shape) {
    shapes.push_back(Shape(shape));
    return int(shapes.size()) - 1;
  }
  /// An array of the step, or a sum of them, by its number here
  int old(const Kept &k) {
    for (std::size_t i = 0; i < held.size(); ++i)
      if (held[i] == k)
        return at[i];
    held.push_back(k);
    at.push_back(fresh(step.shapes[k.like()]));
    return at.back();
  }

  /// A sum of arrays that are formed: maybe one there is already.
  int total(const Terms &terms, const Shape &shape) {
    if (terms.size() == 1 && terms[0].c.one())
      return terms[0].v;
    const int out = fresh(shape);
    nodes.push_back(sum(out, terms));
    return out;
  }

  /// One operation on one array, whose result is like array v of the step.
  Node &apply(const Node &n, int32_t kind, int v, Terms source) {
    Node made;
    made.kind = kind;
    made.source = std::move(source);
    made.out = fresh(step.shapes[v]);
    made.what = n.what;
    made.across = n.across;
    nodes.push_back(std::move(made));
    return nodes.back();
  }

  /// The derivative of a shrinkage or a clamping, its own transpose, applied to a sum.
  /// `learned(back)` is told of what may have the threshold's gradient.  With `rest`
  /// the sum less that, which needs no array beside the sum's.
  template <class F> int shrunk(const Node &n, Terms pull, F learned, bool rest = false) {
    const int w = n.source[0].v;
    // An input is kept anyway; otherwise the result is, not another array.
    const bool given = std::find(step.inputs.begin(), step.inputs.end(), w) != step.inputs.end();
    const bool lifted = !given || step.result(w);
    const int parts = n.kind == SHRINK && step.whats[n.what].second ? 2 : 1;
    for (int part = 0; part < parts; ++part) { // one after the other in its array
      Node &back = apply(n, n.kind == SHRINK ? TANGENT : MASK, n.out, std::move(pull));
      const int out = back.out;
      back.part = part;
      back.lifted = lifted;
      back.rest = rest;
      if (n.kind == SHRINK) {
        back.t = Coefficient{part ? step.whats[n.what].ratio : 1, {}} * n.t;
        learned(back);
      }
      const int point = old({given ? w : n.out});
      nodes.back().point = point;
      pull = {{{}, out}};
    }
    return pull[0].v;
  }

  /// A solve with the system of `n` for another right-hand side.
  int solved(const Node &n, Terms given) {
    // The solutions are real images, and nothing in the system acts on an imaginary
    // part: what a right-hand side has of one is no part of theirs, and the solve would
    // not end.
    if (const int real = step.whats[n.what].real; real != NONE) {
      const int from = total(given, step.shapes[n.out]);
      Node &part = apply(n, RUN, n.out, {{{}, from}});
      part.what = real;
      given = {{{}, part.out}};
    }
    Node &back = apply(n, SOLVE, n.out, std::move(given));
    back.t = n.t;
    return back.out;
  }

public:
  Nodes nodes;
  std::vector<Shape> shapes;
  std::vector<Kept> held; // arrays of the step, or sums of them, and
  std::vector<int> at;    // their numbers here
  std::vector<int> incoming, outputs, places;
};

class Transpose : public Derivative {
  const Flags &needs;
  std::vector<char> moving; // the values that depend on something learned
  std::vector<Terms> to;    // the gradient of each array, as a sum not formed yet

  // The gradient of scalar k is a sum of c Re <a, v> over arrays v of the step.
  // Those with the same a need only the sum of their c v.
  struct Dot {
    int a, k;
    int first; // of the operations that share it
    std::vector<std::pair<double, int>> terms;
  };
  std::vector<Dot> dots;

  // Results of a lift, many images each, that are not formed: the operator and
  // what goes in, the image or the field.  A sum is one such result.
  struct Lift {
    int what = NONE;
    bool field = false;
    int v = NONE;
    uint32_t across = EVERY;
  };
  std::vector<Lift> lifts; // by array
  struct Joined {
    int what;
    std::vector<std::pair<Coefficient, Lift>> own;
    std::array<int, 2> made; // the image and the field
  };
  std::vector<Joined> joined;

  bool lifted(int v) const { return v < int(lifts.size()) && lifts[v].what != NONE; }

  const bool scalars; // whether the learned scalars get their gradients
  bool moves(const Coefficient &c) const {
    return scalars && std::any_of(c.scalars.begin(), c.scalars.end(),
                                  [&](int k) { return step.learned[k] != NONE; });
  }
  void add(int v, const Terms &terms) {
    if (moving[v])
      append(to[v], terms);
  }
  /// The inner product of `a` with v, for the operation of the step that makes `of`.
  /// Operations share one where they share `a` with gradients of all outputs, which
  /// is seen first.  Without some of them more may share it, but the step has not
  /// kept the sum of their arrays.
  void dot(int of, int a, const Coefficient &c, int v, double factor = 1) {
    const int k = step.learned[c.scalars[0]];
    auto &firsts = step.firsts[needs];
    const auto first = firsts.find({of, k});
    auto same = [&](const Dot &d) {
      return d.a == a && d.k == k && (first == firsts.end() || d.first == first->second);
    };
    auto d = std::find_if(dots.begin(), dots.end(), same);
    if (d == dots.end())
      d = dots.insert(d, {a, k, first == firsts.end() ? of : first->second, {}});
    firsts.insert({{of, k}, d->first});
    d->terms.push_back({factor * c.factor, v});
  }

  /// The terms, with those of `lifts` as one array, formed now.
  Terms joint(const Terms &terms) {
    std::vector<int> whats;
    Terms rest;
    for (const Term &t : terms)
      if (!lifted(t.v))
        rest.push_back(t);
      else if (std::find(whats.begin(), whats.end(), lifts[t.v].what) == whats.end())
        whats.push_back(lifts[t.v].what);
    for (int what : whats) {
      Joined all{what, {}, {NONE, NONE}};
      for (const Term &t : terms)
        if (lifted(t.v) && lifts[t.v].what == what)
          all.own.push_back({t.c, lifts[t.v]});
      // The lift is linear: what all have in common is a factor of its result
      Coefficient size;
      if (all.own.size() == 1)
        size = std::exchange(all.own[0].first, {});
      else if (const double first = all.own[0].first.factor; first != 0) {
        size.factor = first;
        for (auto &[c, lift] : all.own)
          c.factor /= first;
      }
      auto same = [&](const Joined &j) {
        return j.what == what && std::equal(j.own.begin(), j.own.end(), all.own.begin(),
                                            all.own.end(), [](const auto &a, const auto &b) {
                                              return a.first == b.first &&
                                                     a.second.field == b.second.field &&
                                                     a.second.v == b.second.v;
                                            });
      };
      const What &w = step.whats[what];
      auto known = std::find_if(joined.begin(), joined.end(), same);
      if (known == joined.end()) {
        for (int field : {0, 1}) {
          Terms some;
          for (const auto &[c, lift] : all.own)
            if (lift.field == bool(field))
              some.push_back({c, lift.v});
          Shape shape = w.image;
          if (field)
            shape.insert(shape.begin(), w.axes);
          if (!some.empty())
            all.made[field] = total(some, shape);
        }
        known = joined.insert(joined.end(), std::move(all));
      }
      Node n;
      n.kind = LIFT;
      n.what = what;
      n.across = known->own[0].second.across;
      for (int field : {0, 1})
        if (known->made[field] != NONE) {
          n.source.push_back({size, known->made[field]});
          n.part |= field ? FIELD : IMAGE;
        }
      n.out = fresh(w.result);
      rest.insert(rest.begin(), {{}, n.out});
      nodes.push_back(std::move(n));
    }
    return rest;
  }
  int formed(const Terms &terms, const Shape &shape) { return total(joint(terms), shape); }

  /// The transpose of `n`, a lift of the sum: its result is one of `lifts`.
  void unformed(const Node &n, bool field, const Terms &terms) {
    const int v = n.source[0].v, out = fresh(step.shapes[v]); // never formed as it is
    Terms all = joint(terms);
    Coefficient factor;
    if (all.size() == 1)
      factor = std::exchange(all[0].c, {});
    const int from = total(all, step.shapes[n.out]);
    lifts.resize(shapes.size());
    lifts[out] = {n.what, field, from, n.across};
    add(v, {{factor, out}});
  }

  void operation(const Node &n, Terms terms, const Terms &duals);
  void shrinkage(const Node &n, Terms pull, const Terms &duals);
  void solve(const Node &n, const Terms &terms);
  void pair();

public:
  Transpose(Step &of, const Flags &wanted, const Flags &given, bool learned = true)
      : Derivative(of), needs(wanted), scalars(learned) {
    const std::size_t arrays = step.shapes.size();
    moving.assign(arrays, 0);
    to.resize(arrays);
    for (std::size_t i = 0; i < step.inputs.size(); ++i)
      moving[step.inputs[i]] = needs[i];
    for (const Node &n : step.nodes) {
      const bool inside = std::any_of(n.source.begin(), n.source.end(),
                                      [&](const Term &t) { return moving[t.v] || moves(t.c); }) ||
                          (n.b != NONE && moving[n.b]) || moves(n.t);
      if (inside)
        for (int v : {n.out, n.dual})
          if (v != NONE)
            moving[v] = 1;
    }
    for (std::size_t i = 0; i < step.outputs.size(); ++i)
      if (given[i]) {
        incoming.push_back(fresh(step.shapes[step.outputs[i]]));
        add(step.outputs[i], {{{}, incoming.back()}});
      }
    for (auto n = step.nodes.rbegin(); n != step.nodes.rend(); ++n) {
      Terms terms = std::exchange(to[n->out], {}), duals;
      if (n->dual != NONE)
        duals = std::exchange(to[n->dual], {});
      if (!terms.empty() || !duals.empty())
        operation(*n, std::move(terms), duals);
    }
    if (scalars)
      pair();
    for (std::size_t i = 0; i < step.inputs.size(); ++i) {
      const int v = step.inputs[i];
      if (!needs[i])
        continue;
      if (to[v].empty()) {
        places.push_back(NONE);
        continue;
      }
      const int made = formed(to[v], step.shapes[v]);
      places.push_back(int(outputs.size()));
      outputs.push_back(made);
    }
  }
};

inline void Transpose::operation(const Node &n, Terms terms, const Terms &duals) {
  const Shape &shape = step.shapes[n.out];
  switch (n.kind) {
  case SUM: {
    if (std::any_of(n.source.begin(), n.source.end(), [&](const Term &t) { return moves(t.c); })) {
      const int a = formed(terms, shape);
      terms = {{{}, a}};
      for (const Term &t : n.source)
        if (moves(t.c))
          dot(n.out, a, t.c, t.v);
    }
    for (const Term &t : n.source)
      add(t.v, t.c * terms);
    break;
  }
  case RUN: {
    const int v = n.source[0].v;
    if (!moving[v])
      break;
    if (const What &w = step.whats[n.what]; w.back && w.grid && !n.adjoint) {
      unformed(n, false, terms);
      break;
    }
    Coefficient factor;
    if (terms.size() == 1) // A^H (c v) = c A^H v
      factor = std::exchange(terms[0].c, {});
    const int from = formed(terms, shape);
    Node &back = apply(n, RUN, v, {{{}, from}});
    back.adjoint = !n.adjoint;
    add(v, {{factor, back.out}});
    break;
  }
  case SHRINK:
  case CLAMP:
    shrinkage(n, std::move(terms), duals);
    break;
  case STEP: {
    const int w = n.source[0].v, from = formed(terms, shape);
    Node &back = apply(n, BACK, n.out, {{{}, from}});
    const int out = back.out;
    back.t = n.t;
    if (moves(n.t)) {
      back.by = n.t.factor;
      back.learned = step.learned[n.t.scalars[0]];
    }
    const int point = old({w});
    nodes.back().point = point;
    add(w, {{{}, out}});
    break;
  }
  case DROP: {
    const int v = n.source[0].v;
    if (!moving[v])
      break;
    unformed(n, n.part, terms);
    break;
  }
  case LIFT:
  case SWEEP: {
    const int from = formed(terms, shape);
    for (std::size_t k = 0; k < n.source.size(); ++k) {
      const int v = n.source[k].v;
      if (!moving[v])
        continue;
      Node &back = apply(n, n.kind == LIFT ? DROP : SWEEP, v, {{{}, from}});
      back.part = n.kind == SWEEP ? !n.part : k == 1 || n.part == FIELD;
      add(v, {{{}, back.out}});
    }
    break;
  }
  case SOLVE:
    if (!terms.empty()) // none from the residual it ends with
      solve(n, terms);
    break;
  default:
    throw std::invalid_argument("an operation without a transpose");
  }
}

inline void Transpose::shrinkage(const Node &n, Terms pull, const Terms &duals) {
  const int w = n.source[0].v;
  const Coefficient minus{-1, {}};
  append(pull, minus * duals); // the dual is w less the result
  add(w, duals);
  // Of u = (w less the result) the gradient is that of w less its derivative: one array.
  Terms rest = to[w];
  const bool dual = n.kind == SHRINK && std::all_of(pull.begin(), pull.end(), [&](const Term &t) {
    const auto at = std::find_if(rest.begin(), rest.end(), [&](const Term &r) {
      return r.v == t.v && r.c.factor == -t.c.factor && r.c.scalars == t.c.scalars;
    });
    if (at != rest.end())
      rest.erase(at);
    else
      return false;
    return true;
  });
  const auto learned = [&](Node &back) {
    if (moves(n.t)) {
      back.by = dual ? -back.t.factor : back.t.factor;
      back.learned = step.learned[n.t.scalars[0]];
    }
  };
  if (dual)
    to[w] = std::move(rest);
  const int out = shrunk(n, joint(dual ? minus * pull : pull), learned, dual);
  add(w, {{{}, out}});
}

inline void Transpose::solve(const Node &n, const Terms &terms) {
  // Formed ahead, as a lift's result may be among them
  const bool real = step.whats[n.what].real != NONE;
  const int out = solved(n, real ? Terms{{{}, formed(terms, step.shapes[n.out])}} : terms);
  add(n.source[0].v, {{{}, out}});
  if (n.b != NONE) // the source has e in the place of b
    add(n.b, {{{}, out}});
  if (!moves(n.t))
    return;
  // K moves with rho: -Re <w, sum_j G_j^H G_j x>
  const What &w = step.whats[n.what];
  if (w.identities)
    dot(n.out, out, n.t, n.out, -double(w.identities));
  for (int term : w.terms) {
    const int x = old({n.out});
    Node &image = apply(n, RUN, n.out, {{{}, x}});
    image.what = term;
    Node pair;
    pair.kind = DOT;
    pair.source = {{{}, out}, {{}, image.out}};
    pair.by = -n.t.factor;
    pair.learned = step.learned[n.t.scalars[0]];
    pair.across = 0;
    nodes.push_back(std::move(pair));
  }
}

/// The inner products `dots`, behind what makes the array they share.  Where the
/// step keeps fewer arrays that way, a scalar's are one, with a sum that the step
/// forms.
inline void Transpose::pair() {
  std::vector<Step::Sum> sums;
  for (const Dot &d : dots) {
    std::map<int, double> all;
    for (const auto &[c, v] : d.terms)
      all[v] += c;
    sums.emplace_back(all.begin(), all.end());
  }
  auto known = step.mixed.find(needs);
  if (known == step.mixed.end()) { // the first is for all outputs: the others follow it
    std::set<int> free{step.constant}, every, alone;
    for (const Kept &k : held)
      if (k.v != NONE)
        free.insert(k.v);
    std::set<Step::Sum> mixed;
    std::map<Step::Sum, std::set<int>> apart;
    for (const auto &s : sums)
      for (const auto &[v, c] : s)
        if (!free.count(v))
          apart[s].insert(v);
    for (const auto &[s, vs] : apart) {
      every.insert(vs.begin(), vs.end());
      if (vs.size() > 1)
        mixed.insert(s);
      else
        alone.insert(vs.begin(), vs.end());
    }
    if (mixed.size() + alone.size() >= every.size())
      mixed.clear();
    known = step.mixed.emplace(needs, std::move(mixed)).first;
  }
  for (std::size_t i = 0; i < dots.size(); ++i) {
    std::vector<std::pair<double, int>> pairs;
    if (known->second.count(sums[i])) {
      Kept whole;
      for (const auto &[v, c] : sums[i])
        whole.terms.push_back({c, v});
      pairs.push_back({1.0, old(whole)});
    } else {
      for (const auto &[v, c] : sums[i])
        pairs.push_back({c, old({v})});
    }
    auto behind = nodes.begin();
    for (auto n = nodes.begin(); n != nodes.end(); ++n)
      if (n->out == dots[i].a)
        behind = n + 1;
    Nodes own;
    for (const auto &[c, v] : pairs) {
      Node n;
      n.kind = DOT;
      n.source = {{{}, dots[i].a}, {{}, v}};
      n.by = c;
      n.learned = dots[i].k;
      n.across = 0;
      own.insert(own.begin(), std::move(n));
    }
    nodes.insert(behind, own.begin(), own.end());
  }
}

/// The derivative of a step along changes of some inputs.  It is taken at arrays that
/// the transpose keeps, too: it reads none that has no part in an output.
class Tangent : public Derivative {
  std::vector<int> d; // the change of each array, or NONE

  void operation(const Node &n);

public:
  Tangent(Step &of, const Flags &moved) : Derivative(of), d(of.shapes.size(), NONE) {
    std::vector<char> matters(step.shapes.size());
    for (int v : step.outputs)
      matters[v] = 1;
    for (auto n = step.nodes.rbegin(); n != step.nodes.rend(); ++n)
      // The residual that a solve ends with has no derivative.
      if (matters[n->out] || (n->kind != SOLVE && n->dual != NONE && matters[n->dual])) {
        for (const Term &t : n->source)
          matters[t.v] = 1;
        if (n->b != NONE)
          matters[n->b] = 1;
      } else {
        matters[n->out] = 2; // nobody reads it
      }
    for (std::size_t i = 0; i < step.inputs.size(); ++i)
      if (moved[i])
        incoming.push_back(d[step.inputs[i]] = fresh(step.shapes[step.inputs[i]]));
    for (const Node &n : step.nodes)
      if (matters[n.out] != 2)
        operation(n);
    for (int v : step.outputs) {
      places.push_back(d[v] == NONE ? int(NONE) : int(outputs.size()));
      if (d[v] != NONE)
        outputs.push_back(d[v]);
    }
  }
};

inline void Tangent::operation(const Node &n) {
  const Shape &shape = step.shapes[n.out];
  Terms terms;
  int part = 0; // of a lift: which of the image and the field change
  for (std::size_t k = 0; k < n.source.size(); ++k)
    if (const int v = d[n.source[k].v]; v != NONE) {
      terms.push_back({n.source[k].c, v});
      part |= k == 1 || n.part == FIELD ? FIELD : IMAGE;
    }
  if (n.b != NONE && d[n.b] != NONE) // the source has e in the place of b
    terms.push_back({{}, d[n.b]});
  if (terms.empty())
    return;
  switch (n.kind) {
  case SUM:
    d[n.out] = total(terms, shape);
    return;
  case RUN:
  case DROP:
  case SWEEP:
  case LIFT: {
    Node &same = apply(n, n.kind, n.out, std::move(terms));
    same.adjoint = n.adjoint;
    same.part = n.kind == LIFT ? part : n.part;
    d[n.out] = same.out;
    return;
  }
  case SHRINK:
  case CLAMP:
    d[n.out] = shrunk(n, terms, [](Node &) {});
    if (n.dual != NONE) { // w less the result
      terms.push_back({{-1, {}}, d[n.out]});
      d[n.dual] = total(terms, step.shapes[n.dual]);
    }
    return;
  case STEP: {
    Node &back = apply(n, BACK, n.out, std::move(terms));
    back.t = n.t;
    d[n.out] = back.out;
    const int point = old({n.source[0].v});
    nodes.back().point = point;
    return;
  }
  case SOLVE:
    d[n.out] = solved(n, std::move(terms));
    return;
  default:
    throw std::invalid_argument("an operation without a derivative");
  }
}

inline const std::vector<Kept> &Step::saved(const Flags &needs) {
  auto known = kept.find(needs);
  if (known == kept.end())
    known = kept.emplace(needs, Transpose(*this, needs, Flags(outputs.size(), 1)).held).first;
  return known->second;
}

/// Where these are in `saved(needs)`.
inline std::vector<int> Step::wanted(const Flags &needs, const std::vector<Kept> &held) {
  const std::vector<Kept> &all = saved(needs);
  std::vector<int> out;
  for (const Kept &k : held) {
    const auto at = std::find(all.begin(), all.end(), k);
    if (at == all.end())
      throw std::logic_error("a gradient reads what its step did not keep");
    out.push_back(int(at - all.begin()));
  }
  return out;
}

inline Step::Backward Step::backward(const Flags &needs, const Flags &some, const Flags &given,
                                     const Flags &lent, bool fresh, const Flags &packed) {
  saved(needs); // first, as it decides which sums are kept
  Transpose t(*this, some, given, some == needs);
  Backward out{nullptr, wanted(needs, t.held), t.places};
  std::vector<int> from = t.at;
  from.insert(from.end(), t.incoming.begin(), t.incoming.end());
  auto made = [&](bool open) {
    Flags own(t.held.size(), fresh);
    for (std::size_t i = 0; i < own.size(); ++i)
      if (fresh && !open && packed[out.wants[i]])
        own[i] = Compiled::HALVED;
    own.insert(own.end(), lent.begin(), lent.end());
    return std::make_unique<Compiled>(t.nodes, t.shapes, from, t.outputs, own, whats, count,
                                      std::vector<int>{}, false, false, card);
  };
  auto list = made(false);
  double halves = 0; // what they take less than the arrays, in images
  for (int i : list->light)
    if (i < int(out.wants.size()) && packed[out.wants[i]])
      halves += 0.5 * double(entries(t.shapes[from[i]])) / double(entries(t.shapes[0]));
  if (fresh && halves > 0)
    if (auto other = made(true); other->vectors() + halves < list->vectors()) {
      other->light.clear();
      list = std::move(other);
    }
  out.list = list.release();
  return out;
}

inline Step::Backward Step::tangent(const Flags &needs, const Flags &moved, const Flags &lent) {
  Tangent t(*this, moved);
  Backward out{nullptr, wanted(needs, t.held), t.places};
  std::vector<int> from = t.at;
  from.insert(from.end(), t.incoming.begin(), t.incoming.end());
  Flags own(t.held.size()); // read again for the next change
  own.insert(own.end(), lent.begin(), lent.end());
  out.list = new Compiled(std::move(t.nodes), std::move(t.shapes), std::move(from),
                          std::move(t.outputs), own, whats, 0, {}, false, false, card);
  return out;
}

inline Step::Backward Step::adjoint(const Flags &needs, const Flags &some,
                                    const std::vector<int> &after, const Flags &first,
                                    bool mixed, bool rough) {
  Flags given(outputs.size());
  for (int i : after)
    given.at(i) = 1;
  Transpose t(*this, some, given, false);
  Backward out{nullptr, wanted(needs, t.held), t.places};
  const bool terms = first.empty();
  if (!terms && first.size() != after.size())
    throw std::invalid_argument("not a flag for every array");
  if (after.size() != t.places.size() || t.incoming.size() != after.size() ||
      std::count(t.places.begin(), t.places.end(), int(NONE)))
    throw std::invalid_argument("not every array has a gradient of its own");
  std::vector<int> place(outputs.size(), NONE); // by output: which of `incoming` it is
  for (std::size_t i = 0, k = 0; i < outputs.size(); ++i)
    if (given[i])
      place[i] = t.incoming[k++];
  std::vector<int> from = t.at, made, state, sums, wholes;
  from.insert(from.end(), t.incoming.begin(), t.incoming.end());
  auto like = [&](int v) {
    t.shapes.push_back(Shape(t.shapes[v]));
    return int(t.shapes.size()) - 1;
  };
  // By input of the step: its gradient, and where that goes in again
  for (std::size_t i = 0; i < after.size(); ++i) {
    const int d = t.outputs[t.places[i]];
    made.push_back(d);
    state.push_back(place[after[i]]);
    if (!terms && !first[i]) {
      wholes.push_back(d);
      continue;
    }
    sums.push_back(like(d));
    wholes.push_back(like(d));
    if (!terms) {
      t.nodes.push_back(sum(wholes.back(), {{{}, sums.back()}, {{}, d}}));
      continue;
    }
    t.nodes.push_back(sum(wholes.back(), {{{}, sums.back()}, {{}, d}}));
    t.nodes.push_back(square(d, 0));
    t.nodes.push_back(square(wholes.back(), 1));
  }
  from.insert(from.end(), sums.begin(), sums.end());
  if (!terms) {
    made = wholes;
  } else {
    made.insert(made.end(), wholes.begin(), wholes.end());
    state.insert(state.end(), sums.begin(), sums.end());
  }
  const Flags compared(state.size(), mixed);
  out.list = repeated(std::move(t.nodes), std::move(t.shapes), std::move(from), std::move(made),
                      state, compared, whats, terms ? 2 : 0, rough, false, card);
  out.list->series = terms || mixed;
  return out;
}

} // namespace mrlang::list

#endif
