/// The passes of a product that nobody wrote a kernel for.
///
/// A product of weights, matrices across images, transforms and zero-fills is taken
/// apart into passes along one axis of one image each, the weights next to a transform
/// read where it reads and writes.  Nothing here knows an encoding: the images (a coil
/// of a coefficient of a segment) and what reads which are a graph, and the parts of it
/// that hang together nowhere but in the input and the output are done one after the
/// other in the same memory.  So coils, slices and frames need no rule each.
///
/// - `Factor`: what the caller says about a factor, in the order of application.
/// - `plan`: the passes, or none where a factor is not one of these.
/// - runtime/cuda/lines/any.cuh runs them, on a card and on a processor.
///
/// A zero-fill or a crop is no step: every array is kept where it is both not zero and
/// needed later (`Window`), and weights are read from there on.
#ifndef MRLANG_COMPOSE_H
#define MRLANG_COMPOSE_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace mrlang {
namespace compose {

using Triple = std::array<int64_t, 3>;

/// A factor as the caller hands it over: whole numbers, one record after the other.
///
/// Operators beside each other are one factor, TERMS, with `type` many products after it,
/// each closed by an END.  They have to be alike but for their weights.
struct Factor {
  enum Kind : int64_t { WEIGHTS, MATRIX, TRANSFORM, RESIZE, REAL, VIEW, ORDER, SCALE, TERMS, END, ROLL, GATHER, RAMP };
  enum Flag : int64_t { CENTRED = 1, CORNER = 2, PACKED = 4, BLENDED = 8, CHANGES = 16, GATHERS = 32, EXPANDED = 64, FIRST = 128, CALLED = 256 };

  int64_t kind, adjoint, flags;
  int64_t type; ///< `Number` of the weights; how far a roll goes
  const char *data;
  int64_t in_rank, in[8], out_rank, out[8]; ///< of the factor itself, not of its adjoint
  int64_t strides[10]; ///< of the weights, in entries: along the output's axes; of a
                       ///< matrix along its rows, its columns, then the axes behind it
  int64_t axis;        ///< of a matrix; how many entries of the first axis become real, or are
                       ///< the only ones with these weights (FIRST); of
                       ///< terms: that of the input they share out, -1: all read all of it
  int64_t axes[8];     ///< of a transform: 1 for those it has; of an order: the order; of
                       ///< terms: the first one as `axis` for the output, -1: they add up;
                       ///< of a matrix that is kept where it is not zero: the address of a
                       ///< table of int32, whose strides are then those behind the matrix,
                       ///< and the length of a line for a table of runs, else 0 (`Mix`)
  double value[2];     ///< of a scale
  // EXPANDED: weights that are made where they are used, from a few complex numbers `data` for
  // each entry of the axes in front of the places: those times a matrix along each of the last
  // three axes, such as a coil's map from the centre of its spectrum.  `axes`: the addresses of
  // the matrices, 0 for an axis along which all places are alike, then their columns; `strides`
  // in front of the places as ever, along the places not zero where there is a matrix (`Kernel`).
  // BLENDED: the matrix of a place is a sum over some that are given, times weights of the
  // place, and is made where it is used.  `axes`: the address of the weights, 0, how many
  // matrices, entries from one to the next, entries from the weights of one to those of
  // the next (0: a real field, whose cubic between the four nearest matrices the weights
  // are), and the weights' `Number`; `strides` behind the matrix: those of the weights;
  // `value`: the field at the first matrix, and matrices in one of its units.
  // GATHER reads the first `type` axes from `axis` on at the places a table names, one for
  // each entry of the same axes of the output, -1 for none.  Its adjoint adds up what
  // came from a place, so the table is given the other way about too.  `data`: the
  // places; `strides`: the addresses of the places that are read, of where the entries
  // of each begin in a list, and of that list, how many places those are, the most
  // entries of one, and the length of the list, and, 0 where it was not made, that of where
  // the entries of each place of the grid begin, with none at those that are not read.
  // Then, or 0: the address of a list of the entries that no place is read for, so many (the
  // number behind it) for each place, -1 for none.
  // With CALLED no table says so but a function, which reads samples between the places and
  // spreads them: `data` is what it is asked with (`MrlangSamples`).  The axes are all from
  // `axis` on, and the samples a list along the last one.
  // RAMP: on the spectrum of every line along `axis`, exp(-2 pi i f (moved + lo c_lo + hi c_hi) / n)
  // with the three numbers of row `type` of a table that each run is given (`Phase`), and
  // `strides[0]` rows on for the next image of the axis in front of the grid.
  // With CHANGES that axis is a pair, an image and how it changes where the numbers do by row
  // `axes[0]`: a matrix of two images that follows from the place.  With GATHERS the pair is
  // two images whose real inner product is differentiated by the numbers: the sums are added
  // to row `axes[0]` of another table.
};
static_assert(sizeof(Factor) == 44 * 8, "the caller counts 44 words to a factor");

/// How weights are stored and read; a conjugate is one more.  Squares are of real numbers
/// as they are stored.
enum Number : unsigned {
  COMPLEX = 0, REALS = 2, BF16 = 3, PAIRS = 4, REAL_PART = 6, AS_IT_IS = 7, SQUARES = 8, BF16_SQUARES = 9, PHASES = 10,
  MADE = 12, ///< complex, from a `Kernel`
  REAL_FIRST = 14, COMPLEX_FIRST = 16 ///< of a group's first images alone (`Weight::first`)
};
/// Such weights count in the bits of an address from this one on.
constexpr int COUNTED = 56;
inline bool counts(unsigned number) { return number == REAL_PART || number / 2 * 2 == COMPLEX; }
inline unsigned first_kind(unsigned number) { return number == REAL_PART ? unsigned(REAL_FIRST) : COMPLEX_FIRST + number % 2; }
inline int64_t bytes_of(unsigned number) {
  return number == PHASES ? 0 : number / 2 * 2 == COMPLEX || number / 2 * 2 == COMPLEX_FIRST || number / 2 * 2 == MADE ? 8 : number == BF16 || number == BF16_SQUARES ? 2 : 4;
}
inline unsigned conjugate(unsigned n) {
  const unsigned kind = n / 2 * 2;
  return kind == COMPLEX || kind == PAIRS || kind == MADE ? n ^ 1u : n;
}

/// Weights that follow from their place and are kept nowhere (`Factor::RAMP`): what moves a
/// line by a number of places that is its own.  A shear, five of which turn a volume, is a
/// transform, these and the transform back.
struct Phase {
  int64_t row = -1; ///< of the table of numbers
  int axis = 0;
  Triple of{}, from{}; ///< the whole grid, and where the first place is on it
  float sign = 1;
  int64_t other = -1; ///< of a pair of images: the row of the change, or
  bool gathers = false; ///< that of the sums
  bool operator==(const Phase &o) const {
    return other == o.other && gathers == o.gathers && row == o.row && axis == o.axis && of == o.of && from == o.from && sign == o.sign;
  }
  /// The two axes that `lo` and `hi` count along.
  int lo() const { return axis == 2 ? 1 : 2; }
  int hi() const { return axis == 0 ? 1 : 0; }
};

/// What makes weights (`Factor::EXPANDED`): that of place (z, y, x) is the sum over (k, j, i) of
/// by[0](z, k) by[1](y, j) by[2](x, i) data(k, j, i), all complex, rows and entries one behind
/// the other.
struct Kernel {
  std::array<const char *, 3> by{}; ///< null: one entry, the same at all places
  Triple m{1, 1, 1};                ///< entries along each axis
  Triple of{};                      ///< places along each axis
  Triple from{};                    ///< the first one
  bool operator==(const Kernel &o) const { return by == o.by && m == o.m && of == o.of && from == o.from; }
};

/// Weights that are told with every run have their number, from 1 on, in the bits of an address
/// from this one on, where no array lies: where they are to each other nobody knows before.
constexpr int TOLD = 58;
inline int64_t told_as(int64_t at) { return at >> TOLD; }
inline int64_t told_as(const void *at) { return told_as(int64_t(reinterpret_cast<intptr_t>(at))); }

/// Weights of one image; those of the next of a group lie `step` bytes on.
struct Weight {
  const char *data = nullptr;
  Triple s{};
  int64_t step = 0;
  unsigned number = COMPLEX;
  int64_t first = 0; ///< of a group only so many images, the first ones, have them; 0: all
  Phase phase;   ///< of PHASES, whose steps only say that every place has its own
  Kernel kernel; ///< of MADE, whose steps say the same
  int half = -1; ///< of MADE: the array of the part where it lies made along two axes (`Limits::halves`)
  bool lays = false; ///< and its pass is the first of the part that needs it
  bool made() const { return number / 2 * 2 == MADE; }
  /// So many places further on along an axis.
  void on(int d, int64_t places) {
    if (made())
      kernel.from[size_t(d)] += s[size_t(d)] ? places : 0;
    else
      data += places * s[size_t(d)] * bytes_of(number);
    phase.from[size_t(d)] += places;
  }
};

/// The weights with which some matrices make that of a place (`Factor::BLENDED`).
struct Blend {
  const char *data = nullptr; ///< null: the matrices are there themselves
  int64_t count = 0, matrix = 0; ///< how many matrices, and bytes from one to the next
  int64_t next = 0;              ///< bytes from the weights of one to those of the next; 0: a field
  unsigned number = REALS;
  float first = 0, by = 1;
  bool same(const Blend &o) const { // but for where they lie
    return (nullptr == data) == (nullptr == o.data) && count == o.count && matrix == o.matrix &&
           next == o.next && number == o.number && first == o.first && by == o.by;
  }
};

struct Matrix {
  const char *data = nullptr;
  int64_t row = 0, column = 0; ///< bytes
  Triple s{};
  unsigned number = COMPLEX;
  bool packed = false;
  const int32_t *kept = nullptr; ///< the entry of a place, below zero for none; `s` is of this
  int64_t line = 0, begin = 0;   ///< of a table of runs: a line's length, where the pass begins
  double share = 1;              ///< of the places of the whole grid, those that have an entry
  Blend blend;                   ///< `s` is of its weights
  Phase phase;                   ///< of PHASES: that of a pair
  /// So many places further on along an axis.
  void on(int d, int64_t places) {
    data += places * s[size_t(d)] * bytes_of(number);
    phase.from[size_t(d)] += places;
  }
};

/// The table of a `Factor::GATHER`, over axes `begin` to `end`.
struct Table {
  const int32_t *place = nullptr, *reached = nullptr, *start = nullptr, *entries = nullptr;
  int64_t many = 0; ///< places that are read
  int64_t most = 0, all = 0; ///< entries of one place, and of all
  int begin = 0, end = 0;
  const int32_t *whole = nullptr; ///< like `start`, of every place of the grid; null: not made
  const int32_t *others = nullptr; ///< entries that no place is read for, shared out among the
  int64_t each = 0;                ///< places, so many for each; -1: none
  const char *called = nullptr;    ///< in place of all others: what reads and spreads
  bool operator==(const Table &o) const {
    return called == o.called && place == o.place && reached == o.reached && start == o.start && entries == o.entries &&
           many == o.many && begin == o.begin && end == o.end;
  }
};

/// A row of a matrix that is the same at every place, such as a basis at one shot: an image is
/// loaded as the sum of `many`, `step` apart from `Place::image` on, or added to that many as it
/// is stored.
struct Row {
  const char *data = nullptr;
  int64_t many = 0, step = 0; ///< none: 0
  int64_t next = 0;           ///< bytes from one entry to the next
  unsigned number = COMPLEX;
  bool operator==(const Row &o) const {
    return data == o.data && many == o.many && step == o.step && next == o.next && number == o.number;
  }
};

/// Where a pass reads or writes: `image` of an array, the next of a group `step` on.
struct Place {
  enum { INPUT = -1, OUTPUT = -2 };
  int array = INPUT;
  int64_t image = 0, step = 0;
  bool adds = false;
  std::vector<Weight> weights; ///< in the order they are applied
  Row row;                     ///< of the input or the output, beyond the weights
  /// Of a transform that adds up the samples of its places as it loads, or takes them back to
  /// the samples as it stores: the extents of what the table is about, and that.
  Table table;
  Triple grid{}, samples{};
  bool fills = false; ///< as it stores: and zeros to the samples that no place goes to
};

struct Pass {
  /// SIDE and TURN take a volume there and back in three trips through the memory: SIDE has
  /// the transform along the last axis and a part of that along the second, TURN the one
  /// along the first, the other part of the second, what lies in the middle, and both back.
  /// FOLD is a pick that adds up and the one back by the same table: the sum of a place
  /// need not be stored.
  /// ROUND is a transform, a few weights and its adjoint, from any array to any.
  /// CALL has a function read samples off the grid of `table.called`, or spread them.
  enum Kind { LINE, INNER, MATRIX, COPY, PICK, SIDE, TURN, FOLD, ROUND, CALL };
  Kind kind = COPY;
  int axis = 0;
  bool forward = true, centred = false;
  int64_t length = 0;             ///< of the transform
  int64_t from = 0, to = 0;       ///< where the input begins along the axis, and the output
  Triple in{}, out{};             ///< the extents that are read and written
  Triple first{}, then{};         ///< of a copy: where they begin
  Table table;                    ///< of a pick or a fold; `forward`: its samples are read, else added
  bool listed = false;            ///< of a pick that reads: sample by sample as they are listed, not
                                  ///< place by place with the samples of each (`by_samples`)
  Triple grid{}, samples{};       ///< the extents of what its table is about
  bool more = false;              ///< the image it writes to is that of the pass before
  int64_t count = 1;              ///< images of a group
  int64_t rows = 0;               ///< of the matrices, where there are two
  std::array<int64_t, 2> cut{};   ///< of a side and a turn: the two factors of the second axis
  Place load, store;
  std::vector<Weight> middle;
  std::vector<Matrix> matrices;
  float scale[2] = {1, 0};
};

/// The images of the output that a pass writes.
template <class What> void written_by(const Pass &p, const What &what) {
  if (p.store.array == Place::OUTPUT)
    for (int64_t c = 0; c < (p.matrices.size() == 1 && p.kind == Pass::MATRIX ? p.rows : p.count); ++c)
      for (int64_t k = 0; k < std::max<int64_t>(p.store.row.many, 1); ++k)
        what(p.store.image + c * p.store.step + k * p.store.row.step);
}

/// Of a kernel for the places `n` that is taken along all axes but `axis`: its samples there, and
/// one place along those that it does not vary with.
inline Triple half_of(const Kernel &kernel, Triple n, int axis) {
  for (size_t d = 0; d < 2; ++d)
    n[d] = int(d) == axis ? kernel.m[d] : kernel.by[d] ? n[d] : 1;
  return n;
}

/// Whether weights are made where they are used: some of these, of a side, or of a pass.
inline bool holds_made(const std::vector<Weight> &w) {
  return std::any_of(w.begin(), w.end(), [](const Weight &v) { return v.made(); });
}
inline bool holds_made(const Place &at) { return holds_made(at.weights); }
inline bool makes(const Pass &p) {
  return holds_made(p.load) || holds_made(p.middle) || holds_made(p.store);
}

struct Array {
  Triple box{};
  int64_t images = 0, offset = 0; ///< entries from the beginning of the working memory
  int64_t size() const { return images * box[0] * box[1] * box[2]; }
};

/// A part of the graph: its passes in order, and the arrays between them.
struct Part {
  std::vector<Pass> passes;
  std::vector<Array> arrays;
};

struct Plan {
  bool good = false;
  const char *why = "";
  int axes = 0;                 ///< how many of the last axes are places
  std::vector<Part> parts;
  int64_t work = 0;             ///< entries of working memory, of the largest part
  int lodged = -1;              ///< an array that can lie in the output, unless that is added to,
  int lent = -1;                ///< or in the input, if nobody needs that any more
  int64_t beside = 0;           ///< and the working memory that is left then
  Triple input{}, output{};     ///< the extents of an image
  int64_t reads = 0, writes = 0; ///< entries from where an image begins to what is used of it
  int64_t inputs = 0, outputs = 0;
  bool clears = false;          ///< the output is zero in places that no pass writes
};

/// What a pass may hold, asked of the kernels.
struct Limits {
  int64_t most = 16;   ///< images that a matrix holds at once: those it reads or those it makes
  int64_t weights = 4; ///< beside a transform or a matrix, on each side
  bool (*length)(int64_t length, int axis) = nullptr;
  bool (*mixes)(int64_t length, int64_t count, int axis) = nullptr; ///< a group in an innermost pass
  std::array<int64_t, 2> (*cut)(const Triple &) = nullptr; ///< how the second axis of a volume
                                                           ///< is shared out, zeros: not at all
  bool phases = false; ///< weights that follow from their place anywhere, else only by
                       ///< themselves between a transform and its adjoint, as many as there are
  bool rows = false; ///< whether any transform has a row where it loads and stores, else only
                     ///< those between which are phases that follow from their place
  bool tables = false; ///< whether a transform takes a table where it loads and stores
  bool holes = false;  ///< also one that does not read every place of the grid: not by the rules
  bool made = false;   ///< weights that are made where they are used (`Kernel`)
  bool halves = false; ///< those only beside a transform along an outer axis, on one side and one of
                       ///< them, made along the two other axes beforehand into an array of the part:
                       ///< that is samples of the kernel in place of the length.  Not by the rules
  bool groups = false; ///< a group with its matrix there and back along an outer axis too: not by the rules
  bool listed = false; ///< whether a pick can go sample by sample (`by_samples`): not by the rules
  bool orders = false; ///< transforms in a row in other orders: along the two outer axes, and the one along
                       ///< the last axis beside the image: not by the rules
  bool firsts = true;  ///< a group with its matrix also has weights of its first images alone; else
                       ///< those are put on in a pass before or behind it, one image at a time
  bool calls = false;  ///< whether samples are read and spread by a function
};

namespace detail {

struct Token {
  enum Kind { POINT, MIX, LINE, SHIFT, REAL, MOVE, SCALE, ROLL, PICK };
  Kind kind = SCALE;
  int64_t before = 1, after = 1; ///< images
  Triple shift{};                ///< a place of the input is this much further on in the output
  bool wider = false, narrower = false; ///< an image read by several, several into one
  // weights and matrices
  const char *data = nullptr;
  unsigned number = COMPLEX;
  Triple s{};
  std::vector<int64_t> lead, steps; ///< the images' axes and the weights' strides along them
  int64_t outer = 1, inner = 1, to = 1, from = 1, row = 0, column = 0;
  bool packed = false;
  const int32_t *kept = nullptr;
  int64_t line = 0;
  Blend blend;
  std::vector<int64_t> moved; ///< which image of the input an image of the output is
  int axis = 0;
  int64_t length = 0;
  int64_t reals = -1; ///< so many images, the first ones, become real or have the weights; -1: all
  Table table;
  Phase phase;
  Kernel kernel;
  Triple rolled{};   ///< how far every place goes round
  bool forward = true, centred = false;
  /// Of terms beside each other: each its own, for as many images, one after the other.
  std::vector<Token> terms;

  bool alike(const Token &o) const {
    return kind == o.kind && before == o.before && after == o.after && shift == o.shift &&
           wider == o.wider && narrower == o.narrower && number == o.number && s == o.s &&
           outer == o.outer && inner == o.inner && to == o.to && from == o.from &&
           row == o.row && column == o.column && packed == o.packed && line == o.line &&
           (nullptr == kept) == (nullptr == o.kept) && blend.same(o.blend) && axis == o.axis &&
           length == o.length && forward == o.forward && centred == o.centred &&
           table.begin == o.table.begin && table.end == o.table.end && kernel == o.kernel;
  }
  /// Whether places go elsewhere along an axis, for any term.
  bool turns(int d) const {
    return rolled[d] != 0 || (kind == PICK && table.begin <= d && d < table.end) || std::any_of(terms.begin(), terms.end(), [&](const Token &t) { return t.turns(d); });
  }
  /// Whether a function takes its samples.
  bool called() const {
    return table.called || std::any_of(terms.begin(), terms.end(), [](const Token &t) { return t.called(); });
  }
  /// Whether a transform along an axis of `n` places can go before it as well as behind it:
  /// it does the same at every place, mixes none and leaves the numbers complex.
  bool even(int d, int64_t n) const {
    if (kind == REAL || shift[d] != 0 || turns(d) || (kind == LINE && (axis == d || !terms.empty())))
      return false;
    if (n > 1 && (kind == POINT || kind == MIX) && (s[d] != 0 || (line != 0 && d == 2)))
      return false;
    return std::all_of(terms.begin(), terms.end(), [&](const Token &t) { return t.even(d, n); });
  }
  /// Whether only the first images, not none and not all, become real or have the weights.
  bool partial() const {
    return terms.empty() ? reals > 0 && reals < before
                         : std::any_of(terms.begin(), terms.end(), [](const Token &t) { return t.partial(); });
  }
  /// The term that has the `k`-th of `count` things, and which of its own that is.
  const Token &term(int64_t &k, int64_t count) const {
    const Token *t = this;
    while (!t->terms.empty()) {
      count /= int64_t(t->terms.size());
      t = &t->terms[size_t(k / count)];
      k %= count;
    }
    return *t;
  }
};

/// A product: its tokens, the grid before each and after the last, and its factor.
struct Chain {
  std::vector<Token> tokens;
  std::vector<Triple> grid;
  std::array<float, 2> factor{1, 0};

  /// Whether it does nothing but turn places round, and that as one token.
  bool rolls() const {
    return std::all_of(tokens.begin(), tokens.end(), [](const Token &t) {
      return t.terms.empty() && (t.kind == Token::ROLL || (t.kind == Token::MOVE && t.moved.empty() &&
                                                           t.before == t.after));
    });
  }
  void roll() {
    Token all = tokens[0];
    all.kind = Token::ROLL;
    all.rolled = {};
    for (const Token &t : tokens)
      for (int d = 0; d < 3; ++d)
        all.rolled[d] = (all.rolled[d] + t.rolled[d]) % grid[0][d];
    tokens = {all};
    grid.resize(2);
  }
};

struct Window {
  Triple lo{}, n{};
};

inline int64_t product(const int64_t *n, int64_t count) {
  int64_t all = 1;
  for (int64_t i = 0; i < count; ++i)
    all *= n[i];
  return all;
}

/// Where in memory the weights of image `j` begin, in entries.
inline int64_t offset_of(const Token &t, int64_t j) {
  int64_t at = 0;
  for (size_t d = t.lead.size(); d-- > 0; j /= t.lead[d])
    at += j % t.lead[d] * t.steps[d];
  return at;
}

/// The image of the input that image `j` of the output comes from, where there is one.
inline int64_t back(const Token &t, int64_t j) {
  if (!t.terms.empty()) {
    const int64_t count = int64_t(t.terms.size()), some = t.after / count, q = j / some;
    return q * (t.before / count) + back(t.terms[size_t(q)], j % some);
  }
  return t.kind == Token::MOVE && !t.moved.empty() ? t.moved[j] : j % t.before;
}
/// The other way about.
inline int64_t on(const Token &t, int64_t i) {
  if (!t.terms.empty()) {
    const int64_t count = int64_t(t.terms.size()), some = t.before / count, q = i / some;
    return q * (t.after / count) + on(t.terms[size_t(q)], i % some);
  }
  if (t.kind == Token::MOVE && !t.moved.empty())
    return std::find(t.moved.begin(), t.moved.end(), i) - t.moved.begin();
  return i % t.after;
}

/// The two axes that end `behind` and `behind` + 1 places before the last one, as one, where
/// `f` does not tell them apart: it does nothing along either, or to every entry of both the
/// same.  Says whether it was.
inline bool as_one(Factor *f, int64_t behind) {
  const int64_t i = f->in_rank - behind - 2, o = f->out_rank - behind - 2;
  const bool matrix = Factor::MATRIX == f->kind;
  if (Factor::SCALE == f->kind || Factor::END == f->kind)
    return true;
  if (i < 0 || o < 0 || f->in[i] != f->out[o] || f->in[i + 1] != f->out[o + 1])
    return false;
  const auto drop = [](int64_t *v, int64_t rank, int64_t at) {
    std::copy(v + at + 1, v + rank, v + at);
    v[rank - 1] = 0;
  };
  switch (f->kind) {
  case Factor::WEIGHTS:
  case Factor::MATRIX: {
    if ((f->flags & (Factor::EXPANDED | Factor::BLENDED | Factor::CHANGES | Factor::GATHERS)) ||
        (matrix && f->axes[0]) || ((f->flags & Factor::FIRST) && o < 1) || (matrix && (i <= f->axis || i != o)))
      return false;
    const int64_t at = matrix ? 1 + i - f->axis : o; // the strides of a matrix: rows, columns, behind
    const bool inner = f->out[o + 1] > 1;
    if (inner && f->out[o] > 1 && f->strides[at] != f->strides[at + 1] * f->out[o + 1])
      return false;
    drop(f->strides, 10, at + !inner);
    break;
  }
  case Factor::TRANSFORM:
    if (f->axes[i] || f->axes[i + 1])
      return false;
    drop(f->axes, 8, i);
    break;
  case Factor::REAL:
    if (i < 1)
      return false;
    break;
  case Factor::RESIZE:
    break;
  default:
    return false;
  }
  f->in[i + 1] *= f->in[i], f->out[o + 1] *= f->out[o];
  drop(f->in, f->in_rank--, i);
  drop(f->out, f->out_rank--, o);
  return true;
}

/// A pass before its images are told apart: `core` between what is loaded with and what
/// is stored with, as places in the list of tokens.  A transform may have a pick just before
/// its core and one just behind it.
struct Draft {
  Pass::Kind kind;
  size_t load, core, end, store;
  bool falls = false, rises = false;
};

struct Maker {
  Limits limits;
  Plan plan;
  std::vector<Token> tokens;
  std::vector<Triple> grid;    // before each token, and after the last
  std::vector<Window> window;  // likewise
  std::vector<Draft> drafts;
  int dims = 0;
  bool trips = true; ///< three through a volume where they can be
  bool cancel = true; ///< a transform and its adjoint that nothing keeps apart
  bool join = true; ///< the innermost transform and its adjoint in one pass
  bool crossed = false; ///< transforms along the two outer axes the other way round (`other_first`)
  bool inward = false; ///< that along the last axis next to the image (`rows_by_image`)

  explicit Maker(const Limits &l) : limits(l) {}
  bool no(const char *why) {
    plan.why = why;
    return false;
  }

  /// The factors as tokens on grids of three axes.
  bool read(const Factor *f, int64_t count) {
    int64_t least = 8;
    const int asked = dims;
    auto up = [&](int64_t d) { dims = int(std::max<int64_t>(dims, d)); };
    for (int64_t k = 0; k < count; ++k) {
      if (f[k].kind == Factor::END)
        continue;
      least = std::min({least, f[k].in_rank, f[k].out_rank});
      if (f[k].kind == Factor::MATRIX) // without a transform the axes behind it are the grid
        least = std::min(least, std::max<int64_t>(f[k].in_rank - f[k].axis - 1, 1));
      if (f[k].kind == Factor::TRANSFORM)
        for (int64_t a = 0; a < f[k].in_rank; ++a)
          if (f[k].axes[a])
            up(f[k].in_rank - a);
      if (f[k].kind == Factor::RESIZE)
        for (int64_t a = 0; a < f[k].in_rank; ++a)
          if (f[k].in[a] != f[k].out[a])
            up(f[k].in_rank - a);
      if (f[k].kind == Factor::GATHER)
        up(f[k].in_rank - f[k].axis);
      if (f[k].kind == Factor::RAMP) // its numbers are about three axes
        up(3);
      if (f[k].kind == Factor::WEIGHTS && (f[k].flags & Factor::EXPANDED)) // its matrices are along them
        for (int d = 0; d < 3; ++d)
          if (f[k].axes[d])
            up(3 - d);
    }
    if (dims == 0)
      dims = int(std::min<int64_t>(3, least));
    if (dims > 3) { // images behind what is transformed, such as the last axes, are one axis
      for (int64_t behind = 0; behind + 1 < dims; ++behind) {
        std::vector<Factor> fewer(f, f + count);
        if (std::all_of(fewer.begin(), fewer.end(), [&](Factor &one) { return as_one(&one, behind); })) {
          dims = asked;
          return read(fewer.data(), count);
        }
      }
      return no("transforms along more than three axes");
    }
    Chain all;
    if (count < 1)
      return no("nothing to do");
    const Factor *const last = f + count;
    if (!chain(f, last, start(f, last), &all))
      return false;
    tokens = std::move(all.tokens);
    grid = std::move(all.grid);
    factor = all.factor;
    for (size_t k = tokens.size(); k-- > 0 && tokens.size() > 1;) // where nothing moves
      if (tokens[k].kind == Token::MOVE && tokens[k].moved.empty() && tokens[k].terms.empty() &&
          tokens[k].before == tokens[k].after && grid[k] == grid[k + 1]) {
        tokens.erase(tokens.begin() + std::ptrdiff_t(k));
        grid.erase(grid.begin() + std::ptrdiff_t(k));
      }
    if (crossed && !other_first())
      return no("no two transforms in a row along the outer axes");
    if (inward && !rows_by_image())
      return no("no transform along the last axis in a row with another");
    cancel = cancel && cancelled();
    sampled();
    if (limits.tables)
      outer_first();
    return true;
  }

  /// A transform and its adjoint with nothing between them that differs along their axis,
  /// such as a pattern that is alike along the readout, are nothing.
  bool cancelled() {
    const size_t before = tokens.size();
    for (size_t k = 0; k < tokens.size(); ++k) {
      if (tokens[k].kind != Token::LINE)
        continue;
      const int d = tokens[k].axis;
      const int64_t n = tokens[k].length;
      size_t j = k + 1;
      while (j < tokens.size() && tokens[j].even(d, n) && grid[j + 1][d] == n)
        ++j;
      if (j == tokens.size() || tokens[j].kind != Token::LINE || tokens[j].axis != d ||
          tokens[j].length != n || tokens[j].forward == tokens[k].forward ||
          tokens[j].centred != tokens[k].centred)
        continue;
      // A pair of images has its matrix between a transform and the one back, alone.
      const auto pairs = [&](size_t i) { return tokens[i].kind == Token::MIX && tokens[i].number == PHASES; };
      if ((k > 0 && pairs(k - 1)) || (j + 1 < tokens.size() && pairs(j + 1)))
        continue;
      if (tokens.size() == 2) { // nothing is left but the images as they are
        tokens[k].kind = Token::SCALE;
        tokens.pop_back();
        grid.pop_back();
        break;
      }
      for (const size_t gone : {j, k}) {
        tokens.erase(tokens.begin() + std::ptrdiff_t(gone));
        grid.erase(grid.begin() + std::ptrdiff_t(gone));
      }
      k = size_t(-1); // what was around them may be a pair now
    }
    return tokens.size() < before;
  }

  /// Transforms along an axis that samples are not picked from, on the side of the samples
  /// where those are fewer than the places of the grid.
  void sampled() {
    for (bool again = true; again;) {
      again = false;
      for (size_t k = 0; k + 1 < tokens.size(); ++k) {
        const bool forward = tokens[k].kind == Token::LINE;
        const Token &line = tokens[forward ? k : k + 1], &pick = tokens[forward ? k + 1 : k];
        if (line.kind != Token::LINE || pick.kind != Token::PICK || pick.forward != forward ||
            pick.turns(line.axis))
          continue;
        const Triple &samples = grid[forward ? k + 2 : k], &places = grid[forward ? k : k + 2];
        if (product(samples.data(), 3) >= product(places.data(), 3))
          continue;
        const Triple between = samples;
        std::swap(tokens[k], tokens[k + 1]);
        grid[k + 1] = between;
        again = true;
      }
    }
  }

  /// Transforms in a row along the first and the second axis change places, all such pairs of a
  /// product: each does the same at every place of the other's axis, so nothing changes but
  /// which of them has the weights on the image's side in its pass.  That pass goes through
  /// the most arrays, and along the first axis the places of a line lie a plane apart, each in
  /// a page of the memory of its own, along the second a row.  False where there is no pair.
  bool other_first() {
    bool some = false;
    for (size_t k = 0; k + 1 < tokens.size(); ++k) {
      const Token &a = tokens[k], &b = tokens[k + 1];
      if (a.kind != Token::LINE || b.kind != Token::LINE || a.axis + b.axis != 1 ||
          !a.even(b.axis, b.length) || !b.even(a.axis, a.length))
        continue;
      std::swap(tokens[k], tokens[k + 1]);
      some = true;
      ++k;
    }
    return some;
  }

  /// Of transforms in a row, the one along the last axis goes to the end where the image is, so
  /// its pass has the weights there.  Lines of which each number needs much arithmetic (19 and 23
  /// in their length) hide the reading of the maps.  A40, 9 coils, A^H: 152^3 took 5.4 ms so and
  /// 6.1 with the maps in the pass along the first axis; 192^3 8.1 and 7.6.
  bool rows_by_image() {
    const auto passes = [&](size_t k) { // the one there and the next change places
      const Token &a = tokens[k], &b = tokens[k + 1];
      return a.kind == Token::LINE && b.kind == Token::LINE && a.forward == b.forward && a.axis != b.axis &&
             a.even(b.axis, b.length) && b.even(a.axis, a.length);
    };
    bool some = false;
    for (size_t k = 0; k + 1 < tokens.size(); ++k) // away from the samples, which lie behind a forward one
      if (passes(k) && !tokens[k].forward && tokens[k].axis == 2)
        std::swap(tokens[k], tokens[k + 1]), some = true;
    for (size_t k = tokens.size(); k-- > 1;)
      if (passes(k - 1) && tokens[k].forward && tokens[k].axis == 2)
        std::swap(tokens[k - 1], tokens[k]), some = true;
    return some;
  }

  /// Of transforms in a row beside a pick, one along an outer axis comes next to it: there it
  /// can have the pick in its own pass.
  void outer_first() {
    const auto line = [&](size_t k, bool last) {
      return k < tokens.size() && tokens[k].kind == Token::LINE && (tokens[k].axis == 2) == last;
    };
    const auto pick = [&](size_t k, bool forward) {
      return k < tokens.size() && tokens[k].kind == Token::PICK && tokens[k].forward == forward;
    };
    for (size_t k = 0; k + 2 < tokens.size(); ++k) {
      if (pick(k, false) && line(k + 1, true) && line(k + 2, false) && !pick(k + 3, true) &&
          tokens[k + 1].even(tokens[k + 2].axis, grid[k + 1][size_t(tokens[k + 2].axis)]))
        std::swap(tokens[k + 1], tokens[k + 2]);
      if (pick(k + 2, true) && line(k + 1, true) && line(k, false) && !(k > 0 && pick(k - 1, false)) &&
          tokens[k + 1].even(tokens[k].axis, grid[k + 1][size_t(tokens[k].axis)]))
        std::swap(tokens[k], tokens[k + 1]);
    }
  }

  /// The axes a transform may have, of a shape or of strides.
  Triple grid_of(const int64_t *n, int64_t rank) const {
    Triple g{1, 1, 1};
    for (int64_t d = std::max<int64_t>(0, dims - rank); d < dims; ++d)
      g[size_t(3 - dims + d)] = n[rank - dims + d];
    return g;
  }

  /// A shape whose last axes are those of `grid`, some of them in one or one of them as
  /// several: made the same, with the `strides` along them.  Axes up to `kept` stay as
  /// they are.
  bool apart(int64_t *n, int64_t *rank, int64_t *strides, const Triple &grid, int64_t kept) const {
    int64_t at = *rank - 1;
    for (int d = 2; d >= 3 - dims; --d) {
      if (grid[d] == 1 && (at <= kept || n[at] != 1)) {
        if (*rank == 8)
          return false;
        for (int64_t k = (*rank)++; k > at + 1; --k) {
          n[k] = n[k - 1];
          if (strides)
            strides[k] = strides[k - 1];
        }
        n[at + 1] = 1;
        if (strides)
          strides[at + 1] = 0;
        continue;
      }
      while (at - 1 > kept && n[at] < grid[d] && grid[d] % n[at] == 0) {
        int64_t *const s = strides;
        if (s && n[at] > 1 && n[at - 1] > 1 && s[at - 1] != s[at] * n[at])
          return false;
        if (s)
          s[at - 1] = n[at] > 1 ? s[at] : s[at - 1];
        n[at - 1] *= n[at];
        for (int64_t k = at; k + 1 < *rank; ++k) {
          n[k] = n[k + 1];
          if (s)
            s[k] = s[k + 1];
        }
        --*rank, --at;
      }
      if (at <= kept)
        return false;
      if (n[at] == grid[d]) {
        --at;
        continue;
      }
      if (grid[d] == 0 || n[at] % grid[d] != 0 || *rank == 8)
        return false;
      for (int64_t k = (*rank)++; k > at; --k) {
        n[k] = n[k - 1];
        if (strides)
          strides[k] = strides[k - 1];
      }
      n[at] /= grid[d];
      n[at + 1] = grid[d];
      if (strides)
        strides[at] = strides[at + 1] * grid[d];
    }
    return true;
  }
  bool apart(Factor *g, const Triple &grid) const {
    switch (g->kind) {
    case Factor::WEIGHTS: {
      const int64_t first = g->in[0];
      return apart(g->out, &g->out_rank, g->strides, grid, -1) &&
             apart(g->in, &g->in_rank, nullptr, grid, -1) && !((g->flags & Factor::FIRST) && g->in[0] != first);
    }
    case Factor::MATRIX:
      return apart(g->out, &g->out_rank, nullptr, grid, g->axis) &&
             apart(g->in, &g->in_rank, g->strides + 1 - g->axis, grid, g->axis);
    case Factor::REAL:
    case Factor::SCALE: {
      const int64_t first = g->in[0];
      const bool some = g->kind == Factor::REAL && g->axis != first; // counted along it
      return apart(g->out, &g->out_rank, nullptr, grid, -1) &&
             apart(g->in, &g->in_rank, nullptr, grid, -1) && !(some && g->in[0] != first);
    }
    case Factor::TERMS:
      return apart(g->in, &g->in_rank, nullptr, grid, g->axis); // `terms` does the other side
    default:
      return widened(g, grid);
    }
  }

  /// Whether the axes along which something happens lie before the grid.
  bool before(const Factor &g, int64_t lead) const {
    bool any = false;
    for (int64_t a = 0; a < lead; ++a)
      any = any || (g.kind == Factor::TRANSFORM && g.axes[a]) ||
            (g.kind == Factor::RESIZE && g.in[a] != g.out[a]) || (g.kind == Factor::GATHER && g.axis == a);
    return any;
  }

  /// A factor on fewer axes than the grid, which has one entry along the first of its own:
  /// the same with those axes.
  bool widened(Factor *g, const Triple &grid) const {
    const Factor given = *g;
    for (int more = 1; more < dims && grid[2 - dims + more] == 1; ++more) {
      const int64_t behind = dims - more, rank = std::min(given.in_rank, given.out_rank);
      if (rank < behind || std::max(given.in_rank, given.out_rank) + more > 8)
        continue;
      *g = given;
      const int64_t at = given.in_rank - behind; // where they go in
      const auto insert = [&](int64_t *n, int64_t &rank) {
        std::copy_backward(n + rank - behind, n + rank, n + rank + more);
        std::fill_n(n + rank - behind, more, 1);
        rank += more;
      };
      insert(g->in, g->in_rank);
      insert(g->out, g->out_rank);
      if (g->kind == Factor::ORDER) {
        for (int64_t a = 0; a < g->in_rank; ++a) {
          const int64_t from = a < at ? a : a - more;
          const bool made = a >= at && a < at + more;
          g->axes[a] = made ? a : given.axes[from] + (given.axes[from] >= at ? more : 0);
        }
      } else if (g->kind == Factor::TRANSFORM) {
        std::copy_backward(g->axes + at, g->axes + given.in_rank, g->axes + g->in_rank);
        std::fill_n(g->axes + at, more, 0);
      } else if (g->axis >= at) {
        g->axis += more;
      }
      const bool adjoint = g->adjoint != 0;
      if (grid == (adjoint ? grid_of(g->out, g->out_rank) : grid_of(g->in, g->in_rank)))
        return true;
    }
    return false;
  }

  /// The grid a product is on: that of its first transform.
  Triple start(const Factor *f, const Factor *last) const {
    const Factor *one = f;
    for (const Factor *k = last; k-- != f;)
      if (k->kind != Factor::END && k->kind != Factor::VIEW && k->kind != Factor::TERMS)
        one = k;
    for (const Factor *k = last; k-- != f;)
      if (k->kind == Factor::TRANSFORM || k->kind == Factor::RESIZE || k->kind == Factor::GATHER)
        one = k;
    return one->adjoint ? grid_of(one->out, one->out_rank) : grid_of(one->in, one->in_rank);
  }

  /// An order with the axes of one entry left where they are, if there is one at both ends:
  /// they are all alike, and one that seems to cross the grid does nothing.
  static void ones(Factor *g) {
    bool used[8] = {};
    for (int pass = 0; pass < 2; ++pass)
      for (int64_t d = 0; d < g->out_rank; ++d) {
        if (g->out[d] != 1 || (g->in[d] == 1) != (pass == 0))
          continue;
        int64_t a = pass == 0 ? d : 0;
        while (used[a] || g->in[a] != 1)
          ++a;
        used[a] = true;
        g->axes[d] = a;
      }
  }

  /// Whether an order moves none but axes of one entry, so that all stays where it is.
  static bool still(const Factor &g) {
    int64_t before = -1;
    for (int64_t d = 0; d < g.out_rank; ++d)
      if (g.out[d] != 1) {
        if (g.axes[d] < before)
          return false;
        before = g.axes[d];
      }
    return true;
  }

  /// One product, up to where it ends; `f` goes on behind it.
  bool chain(const Factor *&f, const Factor *last, const Triple &from, Chain *all) {
    std::vector<Token> &tokens = all->tokens;
    std::vector<Triple> &grid = all->grid;
    std::array<float, 2> &factor = all->factor;
    if (f == last || f->kind == Factor::END)
      return no("nothing to do");
    grid.push_back(from);
    for (; f != last && f->kind != Factor::END; ++f) {
      Factor g = *f;
      const bool adjoint = g.adjoint != 0;
      if (g.kind == Factor::ORDER && still(g))
        g.kind = Factor::VIEW;
      if (g.kind == Factor::VIEW) { // nothing moves, and the axes stay those of the grid
        const int64_t size = product(grid.back().data(), 3), all = product(g.in, g.in_rank);
        if (size == 0 || all % size != 0)
          return no(all ? "the spatial axes are taken apart" : "an empty array");
        Token t;
        t.kind = Token::MOVE;
        t.before = t.after = all / size;
        tokens.push_back(t);
        grid.push_back(Triple(grid.back()));
        continue;
      }
      if (g.kind == Factor::TERMS) {
        if ((g.in_rank < dims || grid.back() != grid_of(g.in, g.in_rank)) && !apart(&g, grid.back()))
          return no("the spatial axes are taken apart");
        if (!terms(g, f, last, all))
          return false;
        continue;
      }
      // A matrix from or to a single image may end in the grid with the axis it is along.
      const bool along = g.kind == Factor::MATRIX && g.axis >= g.in_rank - dims;
      if ((std::min(g.in_rank, g.out_rank) < dims || along ||
           grid.back() != (adjoint ? grid_of(g.out, g.out_rank) : grid_of(g.in, g.in_rank))) &&
          !apart(&g, grid.back()))
        return no("the spatial axes are taken apart");
      const int64_t li = g.in_rank - dims, lo = g.out_rank - dims;
      Token t;
      const int64_t inputs = product(g.in, li), outputs = product(g.out, lo);
      t.before = adjoint ? outputs : inputs;
      t.after = adjoint ? inputs : outputs;
      const Triple gi = grid_of(g.in, g.in_rank), go = grid_of(g.out, g.out_rank);
      const Triple &next = adjoint ? gi : go;
      if (grid.back() != (adjoint ? go : gi) || before(g, li))
        return no("the spatial axes are taken apart");
      switch (g.kind) {
      case Factor::WEIGHTS:
        t.kind = Token::POINT;
        t.wider = t.after > t.before;
        t.narrower = t.after < t.before;
        t.data = g.data;
        t.number = adjoint ? conjugate(unsigned(g.type)) : unsigned(g.type);
        t.lead.assign(g.out, g.out + lo);
        t.steps.assign(g.strides, g.strides + lo);
        t.s = grid_of(g.strides, g.out_rank);
        for (int d = 0; d < 3; ++d)
          if (go[d] == 1)
            t.s[d] = 0;
        if (g.flags & Factor::FIRST) {
          if (li < 1 || t.wider || t.narrower)
            return no("weights of a part of an image");
          t.reals = g.axis * product(g.in + 1, li - 1);
        }
        if (g.flags & Factor::EXPANDED) {
          if (!limits.made)
            return no("weights that are made where they are used");
          t.number = adjoint ? MADE + 1 : MADE;
          for (int d = 0; d < 3; ++d) {
            t.kernel.by[size_t(d)] = reinterpret_cast<const char *>(g.axes[d]);
            t.kernel.m[size_t(d)] = g.axes[3 + d];
            t.kernel.of[size_t(d)] = go[d];
            // A matrix has a row for each place of the axis it was given for.
            if (g.axes[d] && (f->out_rank < 3 - d || f->out[f->out_rank - 3 + d] != go[d]))
              return no("the spatial axes are taken apart");
            t.s[size_t(d)] = g.axes[d] != 0;
          }
        }
        break;
      case Factor::MATRIX: {
        if (g.axis >= li)
          return no("a matrix along a spatial axis");
        t.kind = Token::MIX;
        t.data = g.data;
        t.packed = g.flags & Factor::PACKED;
        if (g.flags & Factor::BLENDED) {
          Blend &b = t.blend;
          b.data = reinterpret_cast<const char *>(g.axes[0]);
          b.count = g.axes[2];
          b.matrix = g.axes[3] * bytes_of(unsigned(g.type));
          b.number = unsigned(g.axes[5]);
          b.next = g.axes[4] * bytes_of(b.number);
          b.first = float(g.value[0]);
          b.by = float(g.value[1]);
          if (b.next == 0 && b.count < 4)
            return no("a cubic between fewer than four matrices");
        } else {
          t.kept = reinterpret_cast<const int32_t *>(g.axes[0]);
          t.line = g.axes[1];
        }
        if (t.line != 0 && t.line != go[2])
          return no("the spatial axes are taken apart");
        t.outer = product(g.in, g.axis);
        t.inner = product(g.in + g.axis + 1, li - g.axis - 1);
        t.to = adjoint ? g.in[g.axis] : g.out[g.axis];
        t.from = adjoint ? g.out[g.axis] : g.in[g.axis];
        const int64_t size = bytes_of(unsigned(g.type));
        t.row = size * g.strides[adjoint ? 1 : 0];
        t.column = size * g.strides[adjoint ? 0 : 1];
        t.number = adjoint ? conjugate(unsigned(g.type)) : unsigned(g.type);
        const int64_t behind = g.in_rank - g.axis - 1;
        t.lead.assign(g.in + g.axis + 1, g.in + li);
        t.steps.assign(g.strides + 2, g.strides + 2 + behind - dims);
        t.s = grid_of(g.strides + 2, behind);
        for (int d = 0; d < 3; ++d)
          if (go[d] == 1)
            t.s[d] = 0;
        break;
      }
      case Factor::TRANSFORM: {
        std::vector<int> axes;
        for (int d = 0; d < dims; ++d)
          if (g.axes[g.in_rank - dims + d])
            axes.push_back(3 - dims + d);
        if (adjoint) // the innermost axis next to what lies between a pair
          std::reverse(axes.begin(), axes.end());
        t.kind = Token::LINE;
        t.forward = !adjoint;
        t.centred = g.flags & Factor::CENTRED;
        // Over axes of length 1 alone nothing happens, but a product may be only that.
        if (std::all_of(axes.begin(), axes.end(), [&](int a) { return gi[a] == 1; })) {
          t.kind = Token::MOVE;
          break;
        }
        for (int a : axes) {
          t.axis = a;
          t.length = gi[a];
          if (t.length == 1) // the identity, a single slice's
            continue;
          if (t.centred && (t.length & 1))
            return no("a centred transform of odd length");
          if (limits.length && !limits.length(t.length, a))
            return no("a length that the transform does not take");
          tokens.push_back(t);
          grid.push_back(gi);
        }
        continue;
      }
      case Factor::RESIZE:
        t.kind = Token::SHIFT;
        for (int d = 0; d < 3; ++d) {
          const int64_t by = g.flags & Factor::CORNER ? 0 : go[d] / 2 - gi[d] / 2;
          t.shift[d] = adjoint ? -by : by;
        }
        break;
      case Factor::RAMP:
        t.kind = Token::MOVE;
        if (go[size_t(g.axis - li + 3 - dims)] == 1) // no frequency but zero
          break;
        t.kind = Token::POINT;
        t.number = PHASES;
        t.phase = {g.type, int(g.axis - li) + 3 - dims, go, {}, adjoint ? -1.f : 1.f};
        t.lead.assign(g.out, g.out + lo);
        t.steps.assign(size_t(lo), 0);
        if (lo > 0)
          t.steps[size_t(lo - 1)] = g.strides[0];
        for (int d = 0; d < 3; ++d)
          t.s[d] = go[d] > 1;
        if (g.flags & (Factor::CHANGES | Factor::GATHERS)) {
          if (adjoint || lo < 1 || g.out[lo - 1] != 2)
            return no("a pair of images the other way about");
          t.kind = Token::MIX;
          t.phase.other = g.axes[0];
          t.phase.gathers = g.flags & Factor::GATHERS;
          t.outer = t.before / 2;
          t.from = t.to = 2;
          t.lead.clear();
          t.steps.clear();
        }
        break;
      case Factor::REAL:
        t.kind = Token::REAL;
        if (g.axis != g.in[0] && li < 1)
          return no("a part of an image that becomes real");
        t.reals = g.axis == g.in[0] ? t.before : g.axis * product(g.in + 1, li - 1);
        break;
      case Factor::GATHER: {
        t.kind = Token::PICK;
        t.forward = !adjoint;
        const auto at = [](int64_t address) {
          return reinterpret_cast<const int32_t *>(uintptr_t(address));
        };
        const int first = int(g.axis - li) + 3 - dims;
        if (g.flags & Factor::CALLED) {
          if (!limits.calls)
            return no("samples off the grid");
          t.table.begin = first;
          t.table.end = 3;
          t.table.called = g.data;
          break;
        }
        t.table = {reinterpret_cast<const int32_t *>(g.data), at(g.strides[0]), at(g.strides[1]),
                   at(g.strides[2]), g.strides[3], g.strides[4], g.strides[5], first, first + int(g.type),
                   at(g.strides[6]), at(g.strides[7]), g.strides[8]};
        break;
      }
      case Factor::ROLL: {
        const int64_t n = g.in[g.axis], by = ((adjoint ? -g.type : g.type) % n + n) % n;
        if (g.axis >= li) {
          t.kind = Token::ROLL;
          t.rolled[g.axis - li + 3 - dims] = by;
          break;
        }
        const int64_t behind = product(g.in + g.axis + 1, li - g.axis - 1);
        t.kind = Token::MOVE;
        t.moved.resize(size_t(t.after));
        for (int64_t j = 0; j < t.after; ++j) {
          const int64_t a = j / behind % n;
          t.moved[size_t(j)] = j + ((a - by + n) % n - a) * behind;
        }
        break;
      }
      case Factor::ORDER: {
        t.kind = Token::MOVE;
        if (adjoint)
          return no("an order that is turned over");
        ones(&g);
        for (int d = 0; d < dims; ++d)
          if (g.axes[g.in_rank - dims + d] != g.in_rank - dims + d)
            return no("the spatial axes are taken apart");
        std::vector<int64_t> stride(size_t(li), 1);
        for (int64_t d = li - 2; d >= 0; --d)
          stride[d] = stride[d + 1] * g.in[d + 1];
        t.moved.resize(size_t(t.after));
        for (int64_t j = 0; j < t.after; ++j) {
          int64_t rest = j, at = 0;
          for (int64_t d = lo - 1; d >= 0; rest /= g.out[d--])
            at += rest % g.out[d] * stride[g.axes[d]];
          t.moved[j] = at;
        }
        break;
      }
      case Factor::SCALE: {
        t.kind = Token::SCALE;
        const std::array<float, 2> v{float(g.value[0]), float(adjoint ? -g.value[1] : g.value[1])};
        const float re = factor[0] * v[0] - factor[1] * v[1];
        factor[1] = factor[0] * v[1] + factor[1] * v[0];
        factor[0] = re;
        break;
      }
      default:
        return no("a factor of a kind of its own");
      }
      if (t.before == 0 || t.after == 0)
        return no("an empty array");
      tokens.push_back(std::move(t));
      grid.push_back(next);
    }
    return true;
  }
  std::array<float, 2> factor{1, 0};

  /// Products beside each other as one, over the images of all of them.
  bool terms(Factor &g, const Factor *&f, const Factor *last, Chain *all) {
    const int64_t count = g.type;
    std::vector<Chain> each(static_cast<size_t>(count));
    for (Chain &c : each)
      if (++f == last || !chain(f, last, all->grid.back(), &c))
        return no(*plan.why ? plan.why : "nothing to do");
    // Only moved, each its own way: a roll for each, of nothing where it stays.
    if (std::all_of(each.begin(), each.end(), [](const Chain &c) { return c.rolls(); }))
      for (Chain &c : each)
        c.roll();
    const Chain &one = each[0];
    for (const Chain &c : each) {
      bool same = c.tokens.size() == one.tokens.size() && c.grid == one.grid && c.factor == one.factor;
      for (size_t k = 0; same && k < c.tokens.size(); ++k)
        same = c.tokens[k].alike(one.tokens[k]);
      if (!same)
        return no("terms that are not alike");
    }
    const Triple &end = one.grid.back();
    if ((g.out_rank < dims || end != grid_of(g.out, g.out_rank)) &&
        !apart(g.out, &g.out_rank, nullptr, end, g.axes[0]))
      return no("the spatial axes are taken apart");
    // Where the images of the terms lie among those of the whole, and back.
    const auto shared = [&](const int64_t *n, int64_t rank, int64_t axis, bool in) {
      const int64_t lead = rank - dims, images = product(n, lead);
      Token t;
      t.kind = Token::MOVE;
      if (axis < 0) {
        (in ? t.wider : t.narrower) = count > 1;
        t.before = in ? images : images * count;
        t.after = in ? images * count : images;
      } else if (axis >= lead || n[axis] % count != 0) {
        return no("the spatial axes are taken apart");
      } else {
        const int64_t front = product(n, axis), of = n[axis] / count;
        const int64_t behind = product(n + axis + 1, lead - axis - 1);
        t.before = t.after = images;
        t.moved.resize(size_t(images));
        for (int64_t k = 0; k < images; ++k) { // place k of the whole
          const int64_t b = k % behind, a = k / behind % n[axis], h = k / behind / n[axis];
          const int64_t own = ((a / of * front + h) * of + a % of) * behind + b;
          t.moved[size_t(in ? own : k)] = in ? k : own;
        }
      }
      all->tokens.push_back(std::move(t));
      return true;
    };
    if (all->grid.back() != one.grid[0] || !shared(g.in, g.in_rank, g.axis, true) ||
        all->tokens.back().after != count * one.tokens[0].before)
      return no("terms that are not alike");
    for (size_t k = 0; k < one.tokens.size(); ++k) {
      Token t = one.tokens[k];
      t.before *= count;
      t.after *= count;
      t.outer *= count;
      t.reals *= count;
      if (t.kind == Token::POINT || t.kind == Token::MIX || t.kind == Token::MOVE || t.kind == Token::REAL ||
          t.kind == Token::ROLL || t.kind == Token::PICK) {
        t.terms.clear();
        for (const Chain &c : each)
          t.terms.push_back(c.tokens[k]);
      }
      all->grid.push_back(one.grid[k]);
      all->tokens.push_back(std::move(t));
    }
    all->grid.push_back(one.grid.back());
    const std::array<float, 2> v = one.factor, w = all->factor;
    all->factor = {w[0] * v[0] - w[1] * v[1], w[0] * v[1] + w[1] * v[0]};
    const int64_t made = all->tokens.back().after;
    if (!shared(g.out, g.out_rank, g.axes[0], false) || all->tokens.back().before != made)
      return no("terms that are not alike");
    all->grid.push_back(one.grid.back());
    return true;
  }

  /// Every array where it is not zero and needed.
  bool windows() {
    const size_t n = tokens.size();
    window.resize(n + 1);
    std::vector<Window> needed(n + 1);
    const auto whole = [&](size_t k) { return Window{{0, 0, 0}, grid[k]}; };
    const auto meet = [](const Window &a, const Window &b) {
      Window w;
      for (int d = 0; d < 3; ++d) {
        w.lo[d] = std::max(a.lo[d], b.lo[d]);
        w.n[d] = std::min(a.lo[d] + a.n[d], b.lo[d] + b.n[d]) - w.lo[d];
      }
      return w;
    };
    const auto moved = [](Window w, const Triple &by, int sign) {
      for (int d = 0; d < 3; ++d)
        w.lo[d] += sign * by[d];
      return w;
    };
    needed[n] = whole(n);
    for (size_t k = n; k-- > 0;) {
      needed[k] = meet(moved(needed[k + 1], tokens[k].shift, -1), whole(k));
      if (tokens[k].kind == Token::LINE)
        needed[k].lo[tokens[k].axis] = 0, needed[k].n[tokens[k].axis] = tokens[k].length;
      for (int d = 0; d < 3; ++d)
        if (tokens[k].turns(d))
          needed[k].lo[d] = 0, needed[k].n[d] = grid[k][d];
    }
    window[0] = whole(0);
    for (size_t k = 0; k < n; ++k) {
      window[k + 1] = meet(moved(window[k], tokens[k].shift, 1), whole(k + 1));
      if (tokens[k].kind == Token::LINE)
        window[k + 1].lo[tokens[k].axis] = 0, window[k + 1].n[tokens[k].axis] = tokens[k].length;
      for (int d = 0; d < 3; ++d)
        if (tokens[k].turns(d) && window[k].n[d] != grid[k][d])
          return no("a part of an image that goes round");
      for (int d = 0; d < 3; ++d)
        if (tokens[k].turns(d))
          window[k + 1].lo[d] = 0, window[k + 1].n[d] = grid[k + 1][d];
    }
    for (size_t k = 0; k <= n; ++k) {
      window[k] = meet(window[k], needed[k]);
      if (*std::min_element(window[k].n.begin(), window[k].n.end()) <= 0)
        return no("an empty array");
      if (k > 0 && tokens[k - 1].kind == Token::PICK && window[k].n != tokens_whole(k))
        return no("a part of the samples");
    }
    return true;
  }
  /// The window behind a pick, whole along the axes of its table.
  Triple tokens_whole(size_t k) const {
    Triple n = window[k].n;
    for (int d = 0; d < 3; ++d)
      if (tokens[k - 1].turns(d))
        n[d] = grid[k][d];
    return n;
  }

  bool alone(size_t from, size_t to) const { // every image by itself
    for (size_t k = from; k < to; ++k)
      if (tokens[k].wider || tokens[k].narrower || tokens[k].kind == Token::MIX ||
          tokens[k].kind == Token::LINE || tokens[k].kind == Token::MOVE ||
          tokens[k].kind == Token::ROLL || tokens[k].kind == Token::PICK)
        return false;
    return true;
  }
  /// Whether a pass has transforms on both sides of what it does, in place.
  static bool inside(Pass::Kind k) { return k == Pass::INNER || k == Pass::TURN; }
  static bool picks(Pass::Kind k) { return k == Pass::PICK || k == Pass::FOLD; }
  /// Whether token `to` takes samples back to where token `from` added them up, with
  /// nothing but a few weights between them.
  bool folds(size_t from, size_t to) const {
    const Token &a = tokens[from], &b = tokens[to];
    if (!join || a.kind != Token::PICK || b.kind != Token::PICK || a.forward || !b.forward ||
        a.called() || b.called() ||
        !alone(from + 1, to) || weights(from + 1, to) > limits.weights)
      return false;
    const auto same = [](const Window &v, const Window &w) { return v.lo == w.lo && v.n == w.n; };
    bool ok = grid[from] == grid[to + 1] && same(window[from], window[to + 1]);
    for (size_t k = from + 1; ok && k < to; ++k)
      ok = same(window[k], window[k + 1]) && grid[k] == grid[k + 1];
    for (int64_t j = 0; ok && j < images_at(from); ++j) {
      int64_t u = j, v = j;
      ok = a.term(u, a.before).table == b.term(v, b.before).table;
    }
    return ok;
  }
  /// Whether transform `to` takes back what transform `from` did, with nothing but a few
  /// weights between them.
  bool turns_back(size_t from, size_t to, bool pair = false) const {
    const Token &a = tokens[from], &b = tokens[to];
    if (!join || a.kind != Token::LINE || b.kind != Token::LINE || a.axis != b.axis ||
        !a.forward || b.forward || a.centred != b.centred || a.length != b.length ||
        !(pair || alone(from + 1, to)) || weights(from + 1, to) > limits.weights)
      return false;
    bool whole = true; // nothing is cropped or filled between them
    for (size_t k = from + 1; k <= to; ++k)
      whole = whole && window[k].lo == window[from + 1].lo && window[k].n == window[from + 1].n;
    return whole && window[from + 1].n[a.axis] == a.length;
  }
  /// Whether a pass that begins with token `core` takes weights where it loads, or where it
  /// `stores`.  Those of a function lie at its samples.
  bool holds(Pass::Kind k, size_t core, bool stores) const {
    return k == Pass::LINE || k == Pass::MATRIX || picks(k) || k == Pass::SIDE || k == Pass::ROUND ||
           (k == Pass::CALL && tokens[core].forward == stores);
  }
  bool plain(size_t k) const {
    return tokens[k].kind != Token::MIX && tokens[k].kind != Token::LINE &&
           tokens[k].kind != Token::ROLL && tokens[k].kind != Token::PICK;
  }
  size_t next_core(size_t k) const {
    while (k < tokens.size() && plain(k))
      ++k;
    return k;
  }

  /// Whether a pass with a matrix may have what lies between tokens `begin` and `end`.
  bool grouped_by(size_t begin, size_t end) const {
    for (size_t k = begin; k < end; ++k)
      if (!limits.firsts && tokens[k].partial())
        return false;
    return true;
  }

  /// Which token goes into which pass.
  bool draft() {
    const size_t n = tokens.size();
    struct Core {
      Pass::Kind kind;
      size_t begin, end;
      bool falls = false, rises = false;
    };
    std::vector<Core> cores;
    for (size_t k = next_core(0); k < n;) {
      const Token &t = tokens[k];
      size_t end = k + 1;
      if (t.kind == Token::LINE) {
        cores.push_back({Pass::LINE, k, end});
      } else if (t.kind == Token::ROLL) {
        cores.push_back({Pass::COPY, k, end});
      } else if (t.kind == Token::PICK) {
        const size_t other = next_core(end);
        const bool back = other < n && folds(k, other);
        end = back ? other + 1 : end;
        cores.push_back({back ? Pass::FOLD : t.called() ? Pass::CALL : Pass::PICK, k, end});
      } else {
        // A matrix, then what lies along its rows, then one back.
        const size_t other = next_core(end);
        if (!t.packed && t.from <= limits.most && other < n && tokens[other].kind == Token::MIX && !tokens[other].packed &&
            (nullptr == t.blend.data) == (nullptr == tokens[other].blend.data) &&
            alone(end, other) && grouped_by(end, other) && weights(end, other) <= limits.weights &&
            tokens[other].from == t.to && tokens[other].to == t.from &&
            tokens[other].outer == t.outer && tokens[other].inner == t.inner)
          end = other + 1;
        // One alone takes the images one after the other on its long side, the frames of a
        // basis, and where both are long its rows a part at a time.  A pair and a packed one
        // hold what they read and write.
        if (t.packed && t.from > limits.most)
          return no("a matrix across too many images");
        cores.push_back({Pass::MATRIX, k, end});
      }
      k = next_core(end);
    }
    // The innermost transform, what is between it and its adjoint, and that.
    std::vector<Core> joined;
    for (size_t i = 0; i < cores.size(); ++i) {
      const bool matrix = i + 2 < cores.size() && cores[i + 1].kind == Pass::MATRIX;
      const size_t j = i + 1 + matrix;
      const auto &a = tokens[cores[i].begin];
      // Not in place, but from where a matrix reads, or to where one writes: `rowed`.
      const bool beside = limits.rows && !matrix && ((i == 1 && in_front(cores[0].begin, cores[0].end)) ||
                                      (j + 2 == cores.size() && behind(cores[j + 1].begin, cores[j + 1].end)));
      if (join && !beside && i > 0 && j + 1 < cores.size() && cores[i].kind == Pass::LINE &&
          cores[j].kind == Pass::LINE) {
        const auto &b = tokens[cores[j].begin];
        const Window &w = window[cores[i].begin], &v = window[cores[j].end];
        const int64_t images = matrix ? tokens[cores[i + 1].begin].from : 1;
        // The matrix of a place is made in a pass of its own, once for all coils.
        const bool made = matrix && (tokens[cores[i + 1].begin].blend.data ||
                                     tokens[cores[i + 1].begin].number == PHASES);
        // Along an outer axis a group with a matrix, in place as well: one alone is a ROUND.
        const auto plain = [&](size_t k) { return tokens[k].kind != Token::MIX || !tokens[k].kept; };
        const bool outer = limits.groups && images > 1 && a.axis == b.axis && plain(cores[i + 1].begin) &&
                           plain(cores[i + 1].end - 1);
        const size_t along = size_t(a.axis);
        const bool same = !made && ((a.axis == 2 && b.axis == 2) || outer) && a.forward && !b.forward &&
                          a.centred == b.centred && a.length == b.length && w.n == v.n &&
                          w.lo[along] == 0 && v.lo[along] == 0;
        const bool kept = !matrix || tokens[cores[i + 1].end - 1].to == images;
        const bool apart = matrix ? grouped_by(cores[i].end, cores[j].begin) && alone(cores[i].end, cores[i + 1].begin) &&
                                        alone(cores[i + 1].end, cores[j].begin)
                                  : alone(cores[i].end, cores[j].begin);
        bool phased = false; // which only a ROUND has, if not all may
        for (size_t k = cores[i].end; !limits.phases && k < cores[j].begin; ++k)
          phased = phased || tokens[k].number == PHASES;
        const bool ends = !phased && !any(cores[i - 1].end, cores[i].begin, &Token::wider) &&
                          !any(cores[j].end, cores[j + 1].begin, &Token::narrower);
        const size_t second = matrix ? cores[i + 1].end : cores[j].begin;
        const size_t middle = matrix ? cores[i + 1].begin : second;
        const bool few = weights(cores[i].end, middle) <= limits.weights &&
                         weights(second, cores[j].begin) <= limits.weights;
        bool whole = true; // nothing is cropped or filled where the transform is
        for (size_t k = cores[i].end; k <= cores[j].begin; ++k)
          whole = whole && window[k].n[along] == a.length;
        if (same && kept && apart && ends && few && whole &&
            (images == 1 || !limits.mixes || limits.mixes(a.length, images, a.axis))) {
          joined.push_back({Pass::INNER, cores[i].begin, cores[j].end});
          i = j;
          continue;
        }
      }
      joined.push_back(cores[i]);
    }
    // A pair of images whose matrix follows from the place, only there.
    for (size_t i = 0; i + 2 < joined.size(); ++i) {
      const Core &a = joined[i], &m = joined[i + 1], &b = joined[i + 2];
      if (a.kind == Pass::LINE && m.kind == Pass::MATRIX && b.kind == Pass::LINE &&
          m.end == m.begin + 1 && tokens[m.begin].number == PHASES && a.end == m.begin &&
          m.end == b.begin && turns_back(a.begin, b.begin, true)) {
        joined[i] = {Pass::ROUND, a.begin, b.end};
        joined.erase(joined.begin() + std::ptrdiff_t(i + 1), joined.begin() + std::ptrdiff_t(i + 3));
      }
    }
    // The same along another axis, from any array to any.
    for (size_t i = 0; i + 1 < joined.size(); ++i)
      if (joined[i].kind == Pass::LINE && joined[i + 1].kind == Pass::LINE &&
          turns_back(joined[i].begin, joined[i + 1].begin)) {
        joined[i] = {Pass::ROUND, joined[i].begin, joined[i + 1].end};
        joined.erase(joined.begin() + std::ptrdiff_t(i + 1));
      }
    // The second axis needs no trips of its own where its length has two factors that go
    // beside the others: an innermost transform between two whole ones on either side.
    for (size_t i = 2; trips && limits.cut && i + 2 < joined.size(); ++i) {
      const Core *const c = &joined[i - 2];
      const Token &a = tokens[c[0].begin];
      bool good = c[2].kind == Pass::INNER;
      for (size_t k = c[2].begin; good && k < c[2].end; ++k)
        good = tokens[k].kind != Token::MIX;
      for (const int k : {0, 1, 3, 4}) {
        const Token &t = tokens[c[k].begin];
        good = good && c[k].kind == Pass::LINE && t.forward == (k < 2) && t.centred == a.centred &&
               t.axis == (k == 0 || k == 4 ? 0 : 1);
      }
      for (int k = 0; good && k < 4; ++k)
        good = c[k].end == c[k + 1].begin;
      good = good && tokens[c[2].begin].centred == a.centred;
      const Triple n = grid[c[0].begin];
      for (size_t k = c[0].begin; good && k <= c[4].end; ++k)
        good = window[k].n == n && window[k].lo == Triple{} && grid[k] == n;
      if (!good || limits.cut(n)[0] == 0)
        continue;
      const Core made[] = {{Pass::SIDE, c[0].begin, c[1].end}, {Pass::TURN, c[2].begin, c[2].end},
                           {Pass::SIDE, c[3].begin, c[4].end}};
      const auto at = joined.begin() + (i - 2);
      joined.insert(joined.erase(at, at + 5), made, made + 3);
    }
    // Samples are added up where a transform along an outer axis loads, and go back to their
    // places where it stores.  One that goes there and back has both or none, one alone the
    // first if it could have both: fewer kernels.
    const auto near = [&](size_t i, Pass::Kind kind, bool forward) {
      return i < joined.size() && joined[i].kind == kind && every(joined[i].begin) &&
             tokens[joined[i].begin].forward == forward;
    };
    for (size_t i = 0; limits.tables && join && i < joined.size(); ++i) {
      if ((joined[i].kind != Pass::LINE && joined[i].kind != Pass::ROUND) ||
          tokens[joined[i].begin].axis == 2)
        continue;
      bool falls = i > 0 && near(i - 1, Pass::PICK, false) && joined[i - 1].end == joined[i].begin;
      bool rises = near(i + 1, Pass::PICK, true) && joined[i].end == joined[i + 1].begin;
      if (joined[i].kind == Pass::ROUND)
        falls = rises = falls && rises;
      rises = rises && (joined[i].kind == Pass::ROUND || !falls);
      if (rises) {
        const size_t next = i + 2 < joined.size() ? joined[i + 2].begin : n;
        rises = pays(joined[i + 1].begin, joined[i + 1].end, next, falls ? 2 : 1);
        falls = falls && rises;
      }
      if (rises) {
        joined[i].end = joined[i + 1].end;
        joined[i].rises = true;
        joined.erase(joined.begin() + std::ptrdiff_t(i + 1));
      }
      if (falls) {
        joined[i].begin = joined[i - 1].begin;
        joined[i].falls = true;
        joined.erase(joined.begin() + std::ptrdiff_t(i - 1));
        --i;
      }
    }
    // What lies between two of them.  The one before can store sums over images, the one
    // after load an image several times, both with a few weights; copies do the rest.
    size_t at = 0;
    for (size_t i = 0; i <= joined.size(); ++i) {
      const bool before = i > 0, after = i < joined.size();
      const size_t from = before ? joined[i - 1].end : 0, to = after ? joined[i].begin : n;
      size_t p = from, q = to; // up to p the one before may, from q on the one after
      if (before && holds(joined[i - 1].kind, joined[i - 1].begin, true))
        p = reach(from, to, &Token::wider);
      while (before && joined[i - 1].kind == Pass::MATRIX && !grouped_by(from, p))
        --p;
      while (after && holds(joined[i].kind, joined[i].begin, false) && q > from && !tokens[q - 1].narrower &&
             weights(q - 1, to) <= limits.weights &&
             (joined[i].kind != Pass::MATRIX || grouped_by(q - 1, q)))
        --q;
      p = std::min(p, q);
      if (before) {
        const Core &c = joined[i - 1];
        drafts.push_back({c.kind, at, c.begin + c.falls, c.end - c.rises, p, c.falls, c.rises});
        at = p;
      }
      for (bool some = !before && !after; p < q || some; some = false) {
        const size_t core = reach(p, q, &Token::narrower);
        at = reach(core, q, &Token::wider);
        drafts.push_back({Pass::COPY, p, core, core, at});
        p = at;
      }
    }
    rowed();
    return true;
  }
  /// Whether a matrix is the same at every place, from or to so few images that a pass holds them.
  bool constant(size_t k) const {
    const Token &t = tokens[k];
    return t.kind == Token::MIX && t.terms.empty() && !t.packed && !t.kept && !t.line && !t.blend.data &&
           t.number != PHASES && t.s == Triple{} && std::max(t.from, t.to) <= limits.most &&
           std::all_of(t.steps.begin(), t.steps.end(), [](int64_t s) { return s == 0; });
  }
  /// Whether tokens `begin` to `end` are a matrix with one row, the first of all.
  bool in_front(size_t begin, size_t end) const {
    return begin == 0 && end == 1 && constant(0) && tokens[0].to == 1;
  }
  /// Whether they are one with a single column, the last of all.
  bool behind(size_t begin, size_t end) const {
    return end == tokens.size() && begin + 1 == end && constant(begin) && tokens[begin].from == 1;
  }
  /// A matrix with one row in front of all else is read by the transform after it, and one with
  /// one column behind all else is written by the one before: a trip through the memory less.
  void rowed() {
    // Between the two every image stays one: the matrix read an image for several of its own,
    // or stored a sum of several, and the transform does neither.
    const auto same = [&](size_t begin, size_t end) {
      return !any(begin, end, &Token::wider) && !any(begin, end, &Token::narrower);
    };
    const auto takes = [&](const Draft &d) {
      bool phased = false, others = false;
      for (size_t k = d.core + 1; k + 1 < d.end; ++k)
        if (weighs(k) || tokens[k].kind == Token::MIX)
          (tokens[k].kind != Token::REAL && tokens[k].number == PHASES ? phased : others) = true;
      phased = phased && !others;
      return (d.kind == Pass::LINE || d.kind == Pass::ROUND) && !d.falls && !d.rises &&
             (limits.rows || phased);
    };
    if (drafts.size() > 1) {
      const Draft m = drafts[0];
      Draft &d = drafts[1];
      if (in_front(m.core, m.end) && m.load == m.core && takes(d) && same(m.end, d.core) &&
          weights(m.end, d.core) <= limits.weights) {
        d.load = m.load;
        drafts.erase(drafts.begin());
      }
    }
    if (drafts.size() > 1) {
      const Draft m = drafts.back();
      Draft &d = drafts[drafts.size() - 2];
      if (behind(m.core, m.end) && m.end == m.store && takes(d) && same(d.end, m.core) &&
          weights(d.end, m.core) <= limits.weights) {
        d.store = m.store;
        drafts.pop_back();
      }
    }
  }
  /// Whether a transform had better take samples back to their places itself, between tokens
  /// `begin` and `end`, with the next pass from `next` on.  It saves writing and reading them
  /// for each image, twice (`folds`) where it also adds them up as it loads.  But then every
  /// image is added to the sum by itself, where a pass over all of them writes it once: read
  /// and written once more for each.  Such a sum is in the card's cache, so it counts half
  /// (A40, 8 coils: two places a sample pay, four are level or up to 23 % slower, 24 take
  /// twice the time).  Loading one image for many costs nothing: their blocks run together.
  bool pays(size_t begin, size_t end, size_t next, int64_t folds) const {
    const int64_t images = images_at(end);
    int64_t sums = images;
    for (size_t k = end; k <= next; ++k)
      sums = std::min(sums, images_at(k));
    return (images - sums) * product(&grid[end][0], 3) <=
           2 * folds * images * product(&grid[begin][0], 3);
  }
  /// Whether a pick has samples at every place of its grid, for all images, or tells of every
  /// place whether it has.
  bool every(size_t k) const {
    const Triple &places = tokens[k].forward ? grid[k] : grid[k + 1];
    bool ok = true;
    for (int64_t j = 0; ok && j < images_at(k); ++j) {
      int64_t image = j;
      const Table &t = tokens[k].term(image, tokens[k].before).table;
      ok = t.many == product(&places[size_t(t.begin)], t.end - t.begin) || (limits.holes && t.whole);
    }
    return ok;
  }
  /// How far one side of a pass gets from `from` on: up to a token that is `what`, or one
  /// weight too many.
  size_t reach(size_t from, size_t to, bool Token::*what) const {
    size_t k = from;
    while (k < to && !(tokens[k].*what) && weights(from, k + 1) <= limits.weights)
      ++k;
    return k;
  }
  int64_t weights(size_t from, size_t to) const {
    int64_t all = 0;
    for (size_t k = from; k < to; ++k)
      all += weighs(k);
    return all;
  }
  bool any(size_t from, size_t to, bool Token::*what) const {
    for (size_t k = from; k < to; ++k)
      if (tokens[k].*what)
        return true;
    return false;
  }

  int64_t images_at(size_t k) const {
    return k < tokens.size() ? tokens[k].before : tokens.back().after;
  }

  Weight weight(size_t k, int64_t image) const {
    const Token &t = tokens[k].term(image, std::max(tokens[k].before, tokens[k].after));
    Weight w;
    w.number = t.reals >= 0 && image >= t.reals ? AS_IT_IS : t.kind == Token::REAL ? REAL_PART : t.number;
    if (w.number == REAL_PART || w.number == AS_IT_IS)
      return w;
    const int64_t at = offset_of(t, image);
    w.data = t.data + at * bytes_of(t.number);
    w.s = t.s;
    w.phase = t.phase;
    w.kernel = t.kernel;
    if (t.number == PHASES)
      w.phase.row += at;
    for (int d = 0; d < 3; ++d)
      w.on(d, window[k + 1].lo[d]);
    return w;
  }
  bool weighs(size_t k) const {
    return tokens[k].kind == Token::POINT || tokens[k].kind == Token::REAL;
  }

  /// Of the `many` images that a row of a matrix makes image `j` of, or a column takes it to,
  /// the first one.
  static int64_t first(const Token &t, int64_t many, int64_t j, Row *row) {
    *row = {t.data, many, t.inner, many == t.from ? t.column : t.row, t.number};
    return j / t.inner * many * t.inner + j % t.inner;
  }

  /// What image `j` of the array before token `to` is loaded with from that before `from`.
  int64_t loads(size_t from, size_t to, int64_t j, std::vector<Weight> *w, Row *row = nullptr) const {
    for (size_t k = to; k-- > from;) {
      if (weighs(k))
        w->push_back(weight(k, j));
      j = tokens[k].kind == Token::MIX ? first(tokens[k], tokens[k].from, j, row) : back(tokens[k], j);
    }
    std::reverse(w->begin(), w->end());
    return j;
  }
  int64_t stores(size_t from, size_t to, int64_t j, std::vector<Weight> *w, Row *row = nullptr) const {
    for (size_t k = from; k < to; ++k) {
      if (weighs(k))
        w->push_back(weight(k, j));
      j = tokens[k].kind == Token::MIX ? first(tokens[k], tokens[k].to, j, row) : on(tokens[k], j);
    }
    return j;
  }

  /// The weights of a group from those of each of its images; false where they do not lie
  /// one as far from the next as the other.  Some may be of the first images alone.
  static bool grouped(const std::vector<std::vector<Weight>> &each, std::vector<Weight> *out) {
    *out = each[0];
    for (size_t k = 0; k < out->size(); ++k)
      for (size_t c = 1; c < each.size(); ++c) {
        if (each[c][k].number == AS_IT_IS && each[0][k].number != AS_IT_IS) {
          if ((*out)[k].first == 0)
            (*out)[k].first = int64_t(c);
          continue;
        }
        if ((*out)[k].first != 0)
          return false;
        const int64_t step = each[c][k].data - each[c - 1][k].data;
        if (each[c][k].number != each[0][k].number || !(each[c][k].phase == each[0][k].phase) ||
            told_as(each[c][k].data) != told_as(each[0][k].data))
          return false;
        if (c == 1)
          (*out)[k].step = step;
        else if (step != (*out)[k].step)
          return false;
      }
    return std::all_of(out->begin(), out->end(), [&](const Weight &w) {
      return w.first == 0 || (counts(w.number) && w.step == 0 && each.size() < 128);
    });
  }
  static bool grouped(const std::vector<int64_t> &each, Place *p) {
    p->image = each[0];
    p->step = each.size() > 1 ? each[1] - each[0] : 0;
    for (size_t c = 1; c < each.size(); ++c)
      if (each[c] - each[c - 1] != p->step)
        return false;
    return true;
  }

  Matrix matrix(size_t k, int64_t outer, int64_t inner) const {
    const Token &t = tokens[k].term(outer, tokens[k].outer);
    Matrix m;
    int64_t at = offset_of(t, inner);
    for (int d = 0; d < 3; ++d)
      at += window[k].lo[d] * t.s[d];
    m.blend = t.blend;
    if (t.blend.data) {
      m.data = t.data;
      m.blend.data += at * bytes_of(t.blend.number);
    } else {
      m.data = t.data + (t.kept ? 0 : at * bytes_of(t.number));
    }
    m.kept = t.kept ? t.kept + at : nullptr;
    m.line = t.line;
    m.begin = t.line ? window[k].lo[2] : 0;
    if (t.kept) { // a packed one's rows lie as far apart as there are entries
      double places = t.line ? double(t.line) : 1;
      for (size_t a = 0; a < t.lead.size(); ++a)
        places *= t.steps[a] ? double(t.lead[a]) : 1;
      for (int d = 0; d < 3; ++d)
        places *= t.s[size_t(d)] ? double(grid[k][size_t(d)]) : 1;
      m.share = std::min(1.0, double(std::abs(t.row)) / bytes_of(t.number) / places);
    }
    m.row = t.row;
    m.column = t.column;
    m.s = t.s;
    m.number = t.number;
    m.packed = t.packed;
    m.phase = t.phase;
    for (int d = 0; d < 3; ++d)
      m.phase.from[size_t(d)] += window[k].lo[d];
    return m;
  }

  /// The table of a pick at one side of a transform.
  void gathers(size_t k, int64_t image, Place *side) const {
    const Token &t = tokens[k].term(image, tokens[k].before);
    side->table = t.table;
    side->grid = t.forward ? grid[k] : grid[k + 1];
    side->samples = t.forward ? grid[k + 1] : grid[k];
  }

  /// Whether weights that follow from their place stand where the kernels have them.
  bool placed(const Pass &p) const {
    const auto none = [](const std::vector<Weight> &w) {
      return std::none_of(w.begin(), w.end(), [](const Weight &v) { return v.number == PHASES; });
    };
    for (const Matrix &m : p.matrices)
      if (m.number == PHASES && (p.kind != Pass::ROUND || p.axis != m.phase.axis || !p.middle.empty()))
        return false;
    if (limits.phases)
      return true;
    const auto moves = [&](const Weight &v) { return v.number == PHASES && v.phase.axis == p.axis; };
    return none(p.load.weights) && none(p.store.weights) &&
           (none(p.middle) || (std::all_of(p.middle.begin(), p.middle.end(), moves) && p.count == 1 && p.kind == Pass::ROUND));
  }

  /// Whether weights that are made stand where a pass can finish them (`Limits::halves`).
  bool finishes(const Pass &p) const {
    if (!limits.halves || !makes(p))
      return true;
    const auto many = [](const std::vector<Weight> &w) {
      return std::count_if(w.begin(), w.end(), [](const Weight &v) { return v.made(); });
    };
    // The image has its places in their order, so it is what a transform reads or its adjoint writes.
    const Place &at = p.forward ? p.load : p.store;
    return dims > 1 && holds_made(at) && p.kind == Pass::LINE && p.axis != 2 && many(p.load.weights) + many(p.store.weights) == 1 &&
           none_of(p.load) && none_of(p.store) &&
           std::none_of(at.weights.begin(), at.weights.end(), [](const Weight &v) { return v.number == REAL_PART; });
  }
  static bool none_of(const Place &at) { return at.table.many == 0 && at.row.many == 0; }

  /// The passes of a draft, each over one image or one group; `load.image` and
  /// `store.image` count over all images.
  bool passes(const Draft &d, std::vector<Pass> *all) const {
    Pass p;
    p.kind = d.kind;
    p.in = window[d.core].n;
    p.out = window[d.end].n;
    size_t mix = d.core;
    if (d.kind == Pass::SIDE || d.kind == Pass::TURN) {
      const Triple &n = grid[d.core];
      p.axis = d.kind == Pass::SIDE ? 2 : 0; // whose lines are whole
      p.cut = limits.cut(n);
      p.forward = tokens[d.core].forward;
      p.centred = tokens[d.core].centred;
      p.length = d.kind == Pass::SIDE ? n[1] * n[2] : n[0];
    } else if (d.kind == Pass::LINE || d.kind == Pass::INNER || d.kind == Pass::ROUND) {
      const Token &t = tokens[d.core];
      p.axis = t.axis;
      p.forward = t.forward;
      p.centred = t.centred;
      p.length = t.length;
      p.from = window[d.core].lo[t.axis];
      p.to = window[d.end].lo[t.axis];
      ++mix;
    }
    while (d.kind != Pass::LINE && d.kind != Pass::SIDE && mix < d.end && tokens[mix].kind != Token::MIX)
      ++mix;
    if (d.kind == Pass::COPY && d.end > d.core) { // places that go round: a copy of each box
      for (int64_t j = 0; j < images_at(d.core); ++j) {
        int64_t image = j;
        const Triple &by = tokens[d.core].term(image, tokens[d.core].before).rolled;
        bool more = false;
        for (int box = 0; box < 8; ++box) {
          Pass q = p;
          bool some = true;
          for (int a = 0; a < 3; ++a) {
            const bool round = box >> a & 1; // the last `by` places come first
            const int64_t n = grid[d.core][a], size = round ? by[a] : n - by[a];
            const int64_t from = round ? n - by[a] : 0, to = round ? 0 : by[a];
            const Window &read = window[d.core], &kept = window[d.end];
            const int64_t begin = std::max(to, kept.lo[a]);
            const int64_t end = std::min(to + size, kept.lo[a] + kept.n[a]);
            q.first[a] = begin - to + from - read.lo[a];
            q.then[a] = begin - kept.lo[a];
            q.in[a] = q.out[a] = end - begin;
            some = some && size > 0 && end > begin;
          }
          if (!some)
            continue;
          q.load.image = q.store.image = j;
          q.more = more;
          more = true;
          all->push_back(std::move(q));
        }
      }
      return true;
    }
    if (d.kind == Pass::LINE || d.kind == Pass::SIDE || d.kind == Pass::COPY || mix >= d.end) {
      const int64_t n = images_at(d.core);
      for (int64_t j = 0; j < n; ++j) {
        Pass q = p;
        const size_t from = d.core - d.falls, to = d.end + d.rises;
        q.load.image = loads(d.load, from, j, &q.load.weights, &q.load.row);
        if (d.falls)
          gathers(from, j, &q.load);
        if (d.rises)
          gathers(d.end, j, &q.store);
        if (inside(d.kind) || d.kind == Pass::FOLD || d.kind == Pass::ROUND)
          stores(d.core + 1, d.end - 1, j, &q.middle);
        if (picks(d.kind) || d.kind == Pass::CALL) {
          int64_t image = j;
          const Token &t = tokens[d.core].term(image, tokens[d.core].before);
          q.table = t.table;
          q.forward = t.forward;
          q.grid = t.forward ? grid[d.core] : grid[d.core + 1];
          q.samples = t.forward ? grid[d.end] : grid[d.core];
        }
        q.store.image = stores(to, d.store, j, &q.store.weights, &q.store.row);
        all->push_back(std::move(q));
      }
      return true;
    }
    const Token &a = tokens[mix];
    size_t other = mix + 1;
    while (other < d.end && tokens[other].kind != Token::MIX)
      ++other;
    const bool pair = other < d.end;
    const size_t ends = pair ? other + 1 : mix + 1; // behind the last matrix
    const size_t end = d.kind == Pass::INNER ? d.end - 1 : d.end;
    if (d.kind == Pass::INNER && !pair && a.from != a.to)
      return false;
    for (int64_t o = 0; o < a.outer; ++o)
      for (int64_t i = 0; i < a.inner; ++i) {
        const auto at = [&](int64_t k, int64_t many) { return (o * many + k) * a.inner + i; };
        Pass q = p;
        q.count = a.from;
        q.rows = a.to;
        std::vector<int64_t> images;
        std::vector<std::vector<Weight>> before, here, behind;
        for (int64_t k = 0; k < a.from; ++k) {
          before.emplace_back();
          // An innermost pass reads in place: these lie behind its transform.
          images.push_back(loads(d.load, mix, at(k, a.from), &before.back(), &q.load.row));
        }
        if (!grouped(images, &q.load) || !grouped(before, &q.load.weights))
          return false;
        if (pair) {
          for (int64_t k = 0; k < a.to; ++k) {
            here.emplace_back();
            stores(mix + 1, other, at(k, a.to), &here.back());
          }
          if (!grouped(here, &q.middle))
            return false;
        }
        images.clear();
        const int64_t many = pair ? a.from : a.to;
        for (int64_t k = 0; k < many; ++k) {
          behind.emplace_back();
          const int64_t j = stores(ends, end, at(k, many), &behind.back());
          images.push_back(d.kind == Pass::INNER ? j : stores(d.end, d.store, j, &behind.back(), &q.store.row));
        }
        if (!grouped(images, &q.store) || !grouped(behind, &q.store.weights))
          return false;
        q.matrices.push_back(matrix(mix, o, i));
        if (pair)
          q.matrices.push_back(matrix(other, o, i));
        all->push_back(std::move(q));
      }
    return true;
  }

  /// The same real weight twice, as an operator and its adjoint bring it, is read once.
  static void squared(std::vector<Weight> *all) {
    for (size_t k = 0; k < all->size(); ++k)
      for (size_t j = k + 1; j < all->size(); ++j) {
        Weight &a = (*all)[k];
        const Weight &b = (*all)[j];
        if ((a.number != REALS && a.number != BF16) || a.number != b.number || a.data != b.data ||
            a.s != b.s || a.step != b.step || a.first != b.first)
          continue;
        a.number = a.number == REALS ? SQUARES : BF16_SQUARES;
        all->erase(all->begin() + std::ptrdiff_t(j));
        break;
      }
  }

  static int64_t top(std::vector<int64_t> &up, int64_t k) {
    while (up[k] != k)
      k = up[k] = up[up[k]];
    return k;
  }

  bool parts() {
    const size_t steps = drafts.size();
    std::vector<std::vector<Pass>> all(steps);
    for (size_t s = 0; s < steps; ++s)
      if (!passes(drafts[s], &all[s]))
        return no("images that do not lie at equal distances");
    for (const std::vector<Pass> &step : all)
      if (!std::all_of(step.begin(), step.end(), [&](const Pass &p) { return placed(p); }))
        return no("phases that follow from the place, beside other weights");
    for (const std::vector<Pass> &step : all)
      if (!std::all_of(step.begin(), step.end(), [&](const Pass &p) { return finishes(p); }))
        return no("weights that are made where they are used");
    for (std::vector<Pass> &step : all)
      for (Pass &p : step)
        for (std::vector<Weight> *w : {&p.load.weights, &p.middle, &p.store.weights})
          squared(w);
    // The images between the passes, numbered: those of array s begin at first[s].
    std::vector<int64_t> first(steps, 0);
    int64_t nodes = 0;
    for (size_t s = 0; s + 1 < steps; ++s) {
      first[s] = nodes;
      nodes += images_at(drafts[s].store);
    }
    const auto many_out = [](const Pass &p) {
      return p.matrices.size() == 1 && p.kind == Pass::MATRIX ? p.rows : p.count;
    };
    std::vector<int64_t> up(static_cast<size_t>(nodes));
    std::iota(up.begin(), up.end(), 0);
    // Of every pass the first image it touches; -1: none but input and output.
    const auto touched = [&](size_t s, const Pass &p, auto f) {
      if (s > 0)
        for (int64_t c = 0; c < p.count; ++c)
          f(first[s - 1] + p.load.image + c * p.load.step);
      if (s + 1 < steps)
        for (int64_t c = 0; c < many_out(p); ++c)
          f(first[s] + p.store.image + c * p.store.step);
    };
    for (size_t s = 0; s < steps; ++s)
      for (const Pass &p : all[s]) {
        int64_t with = -1;
        touched(s, p, [&](int64_t node) {
          if (with >= 0)
            up[top(up, node)] = top(up, with);
          with = node;
        });
      }
    // The parts in the order of their first pass; the images of each array of a part
    // in the order they have.
    std::vector<int64_t> part_of(size_t(nodes), -1), place(static_cast<size_t>(nodes));
    std::vector<std::vector<int64_t>> images; // of a part: how many an array has
    for (size_t s = 0; s < steps; ++s)
      for (const Pass &p : all[s]) {
        int64_t node = -1, part;
        touched(s, p, [&](int64_t k) { node = node < 0 ? k : node; });
        if (node < 0) {
          part = int64_t(plan.parts.size());
          plan.parts.emplace_back();
          images.emplace_back(steps, 0);
        } else {
          int64_t &known = part_of[top(up, node)];
          if (known < 0) {
            known = int64_t(plan.parts.size());
            plan.parts.emplace_back();
            images.emplace_back(steps, 0);
          }
          part = known;
        }
        owner.push_back(part);
      }
    for (size_t s = 0; s + 1 < steps; ++s)
      for (int64_t k = 0; k < images_at(drafts[s].store); ++k)
        place[first[s] + k] = images[part_of[top(up, first[s] + k)]][s]++;

    const size_t count = plan.parts.size();
    std::vector<char> written(size_t(images_at(tokens.size())), 0), begun(size_t(nodes), 0);
    // Whether an array of a part takes the place of the one before, and the array it is in.
    std::vector<std::vector<char>> stays(count, std::vector<char>(steps, 1));
    std::vector<int64_t> readers(size_t(nodes), 0), writers(size_t(nodes), 0);
    size_t which = 0;
    for (size_t s = 0; s < steps; ++s)
      for (Pass &p : all[s]) {
        const int64_t part = owner[which++];
        bool same = s > 0 && s + 1 < steps && p.load.step == p.store.step && p.count == many_out(p) &&
                    p.first == p.then && !picks(p.kind) && p.kind != Pass::SIDE && p.kind != Pass::CALL &&
                    p.load.table == p.store.table && p.load.table.many == 0;
        // Long on both sides: a part of the rows is written, then all is read once more.
        if (p.matrices.size() == 1 && std::min(p.count, p.rows) > limits.most)
          same = false;
        if (s > 0) {
          for (int64_t c = 0; c < p.count; ++c)
            ++readers[first[s - 1] + p.load.image + c * p.load.step];
        }
        if (s + 1 < steps)
          for (int64_t c = 0; c < many_out(p); ++c)
            ++writers[first[s] + p.store.image + c * p.store.step];
        same = same && place[first[s - 1] + p.load.image] == place[first[s] + p.store.image];
        if (!same)
          stays[part][s] = 0;
      }
    which = 0;
    for (size_t s = 0; s < steps; ++s)
      for (Pass &p : all[s]) {
        const int64_t part = owner[which++];
        for (int64_t c = 0; s > 0 && c < p.count; ++c)
          if (readers[first[s - 1] + p.load.image + c * p.load.step] != 1)
            stays[part][s] = 0;
        for (int64_t c = 0; s + 1 < steps && c < many_out(p); ++c)
          if (writers[first[s] + p.store.image + c * p.store.step] != 1)
            stays[part][s] = 0;
      }
    for (size_t part = 0; part < count; ++part) {
      std::vector<Array> &arrays = plan.parts[part].arrays;
      std::vector<std::array<int64_t, 2>> lives;
      std::vector<int> index(steps, -1);
      for (size_t s = 0; s + 1 < steps; ++s) {
        const Triple &n = window[drafts[s].store].n;
        if (s > 0 && stays[part][s] && images[part][s] == images[part][s - 1]) {
          index[s] = index[s - 1];
        } else {
          if (inside(drafts[s].kind))
            return no("an innermost pass that is not in place");
          index[s] = int(arrays.size());
          arrays.push_back({{1, 1, 1}, images[part][s], 0});
          lives.push_back({int64_t(s), 0});
        }
        Array &a = arrays[index[s]];
        for (int d = 0; d < 3; ++d)
          a.box[d] = std::max(a.box[d], n[d]);
        lives[index[s]][1] = int64_t(s) + 1;
      }
      for (size_t s = 0; s + 1 < steps; ++s)
        if (inside(drafts[s].kind)) {
          const Triple &n = window[drafts[s].store].n, &box = arrays[index[s]].box;
          if (n[1] != box[1] || n[2] != box[2])
            return no("an innermost pass over rows that are apart");
        }
      if (limits.halves)
        halved(part, all, &arrays, &lives);
      // What the last pass reads where it writes it lies in the output, if that holds it.
      if (count == 1 && steps > 1 && all[steps - 1].size() == 1) {
        const Pass &p = all[steps - 1][0];
        const Array &a = arrays[size_t(index[steps - 2])];
        if (images_at(tokens.size()) == 1 && a.images == 1 && a.box == grid.back() && p.in == a.box && p.out == a.box &&
            p.first == p.then && p.count == 1 && p.rows <= 1 && p.load.table.many == 0 && p.store.table.many == 0 &&
            (p.kind == Pass::LINE || p.kind == Pass::ROUND || p.kind == Pass::MATRIX || p.kind == Pass::COPY))
          plan.lodged = index[steps - 2];
      }
      // What the first pass writes where it reads it, in the input.
      if (count == 1 && steps > 1 && all[0].size() == 1) {
        const Pass &p = all[0][0];
        const Array &a = arrays[size_t(index[0])];
        if (images_at(0) == 1 && a.images == 1 && a.box == grid.front() && p.in == a.box && p.out == a.box &&
            p.first == p.then && p.count == 1 && p.rows <= 1 && p.load.table.many == 0 && p.store.table.many == 0 &&
            (p.kind == Pass::LINE || p.kind == Pass::ROUND || p.kind == Pass::MATRIX || p.kind == Pass::COPY) &&
            (plan.lodged < 0 || plan.lodged == index[0]))
          plan.lent = index[0];
      }
      const int away = std::max(plan.lodged, plan.lent);
      // Each at the first place that no array has which lives while it does, that one last.
      std::vector<size_t> laid(arrays.size());
      std::iota(laid.begin(), laid.end(), size_t(0));
      if (away >= 0)
        std::rotate(laid.begin() + away, laid.begin() + away + 1, laid.end());
      for (size_t k = 0; k < laid.size(); ++k) {
        const size_t a = laid[k];
        int64_t at = 0;
        for (bool again = true; again;) {
          again = false;
          for (size_t before = 0; before < k; ++before) {
            const size_t b = laid[before];
            if (lives[b][1] >= lives[a][0] && lives[b][0] <= lives[a][1] &&
                at < arrays[b].offset + arrays[b].size() && arrays[b].offset < at + arrays[a].size())
              at = arrays[b].offset + arrays[b].size(), again = true;
          }
        }
        arrays[a].offset = at;
        plan.work = std::max(plan.work, at + arrays[a].size());
        if (int(a) != away)
          plan.beside = std::max(plan.beside, at + arrays[a].size());
      }
      bool adds = false; // what the first copy of an image does, the others do
      which = 0;
      for (size_t s = 0; s < steps; ++s)
        for (Pass &p : all[s])
          if (owner[which++] == int64_t(part)) {
            if (s > 0) {
              const int64_t k = first[s - 1] + p.load.image;
              p.load.step = p.count > 1 ? place[k + p.load.step] - place[k] : 0;
              p.load.array = index[s - 1];
              p.load.image = place[k];
            }
            if (s + 1 < steps) {
              const int64_t k = first[s] + p.store.image;
              p.store.adds = adds = p.more ? adds : begun[k] != 0;
              begun[k] = 1;
              p.store.step = many_out(p) > 1 ? place[k + p.store.step] - place[k] : 0;
              p.store.array = index[s];
              p.store.image = place[k];
            } else {
              p.store.array = Place::OUTPUT;
            }
            plan.parts[part].passes.push_back(std::move(p));
          }
    }
    // The output, in the order the parts are done.
    const Window &w = window.back();
    plan.clears = w.n != grid.back();
    bool adds = false;
    for (Part &part : plan.parts)
      for (Pass &p : part.passes)
        if (p.store.array == Place::OUTPUT && p.more)
          p.store.adds = adds;
        else if (p.store.array == Place::OUTPUT) {
          bool begun = false, same = true;
          written_by(p, [&](int64_t image) {
            char &there = written[size_t(image)];
            if (!begun)
              p.store.adds = adds = plan.clears || there;
            else if (p.store.step != 0 || p.store.row.many > 0)
              same = same && p.store.adds == (plan.clears || there);
            begun = true;
            there = 1;
          });
          if (!same)
            return no("sums and copies of images in turns");
        }
    return true;
  }
  std::vector<int64_t> owner;

  /// An array for every kernel that the passes of a part finish along one axis.  It lives from the
  /// first to the last of them, as an image between the passes does.
  void halved(size_t part, std::vector<std::vector<Pass>> &all, std::vector<Array> *arrays,
              std::vector<std::array<int64_t, 2>> *lives) const {
    struct Half {
      const char *data;
      Kernel kernel;
      int axis;
      Triple n;
      int array;
    };
    std::vector<Half> known;
    size_t which = 0;
    for (size_t s = 0; s < all.size(); ++s)
      for (Pass &p : all[s])
        if (owner[which++] == int64_t(part))
          for (Place *at : {&p.load, &p.store})
            for (Weight &w : at->weights) {
              if (!w.made())
                continue;
              const Triple &n = at == &p.load ? p.in : p.out;
              auto h = std::find_if(known.begin(), known.end(), [&](const Half &k) {
                return k.data == w.data && k.kernel == w.kernel && k.axis == p.axis && k.n == n;
              });
              if (h == known.end()) {
                h = known.insert(h, {w.data, w.kernel, p.axis, n, int(arrays->size())});
                arrays->push_back({half_of(w.kernel, n, p.axis), 1, 0});
                lives->push_back({int64_t(s), 0});
                w.lays = true;
              }
              w.half = h->array;
              (*lives)[size_t(h->array)][1] = int64_t(s);
            }
  }
};

} // namespace detail

namespace detail {

/// The factors read, `axes` at least of the last axes places, the others images.
inline bool read(Maker &m, const Factor *factors, int64_t count, int axes, bool cancel, bool crossed = false,
                 bool inward = false) {
  m.crossed = crossed, m.inward = inward;
  m.cancel = cancel;
  m.dims = axes;
  return m.read(factors, count) && m.windows();
}

/// The passes of factors that were read, with nothing left to choose.
inline Maker made(Maker m, bool trips, bool join) {
  m.trips = trips;
  m.join = join;
  m.plan.good = m.draft() && m.parts();
  if (!m.plan.good)
    m.plan.parts.clear();
  return m;
}

/// What a plan says beside its passes.
inline Plan finished(Maker &&m) {
  Plan &p = m.plan;
  if (!p.good)
    return std::move(p);
  p.axes = m.dims;
  p.input = m.grid.front();
  p.output = m.grid.back();
  const auto at = [](const Window &w, const Triple &n) {
    return (w.lo[0] * n[1] + w.lo[1]) * n[2] + w.lo[2];
  };
  p.reads = at(m.window.front(), p.input);
  p.writes = at(m.window.back(), p.output);
  p.inputs = m.images_at(0);
  p.outputs = m.images_at(m.tokens.size());
  // The transforms' scale and the constant sign of the centred ones, and any factor.
  for (Part &part : p.parts)
    for (Pass &pass : part.passes) {
      if (pass.kind == Pass::LINE) {
        pass.scale[0] = 1.f / std::sqrt(float(pass.length));
        if (pass.centred && (pass.length / 2) & 1)
          pass.scale[0] = -pass.scale[0];
      } else if (pass.kind == Pass::SIDE) { // the signs of the centred ones cancel
        pass.scale[0] = 1.f / std::sqrt(float(pass.length));
      } else if (Maker::inside(pass.kind) || pass.kind == Pass::ROUND) {
        pass.scale[0] = 1.f / float(pass.length);
      }
      if (pass.store.array == Place::OUTPUT) {
        const float re = pass.scale[0];
        pass.scale[0] = re * m.factor[0];
        pass.scale[1] = re * m.factor[1];
      }
    }
  return std::move(p);
}

inline size_t passes_of(const Plan &p) {
  size_t n = 0;
  for (const Part &part : p.parts)
    n += part.passes.size();
  return n;
}

/// The plan by the rules, of those that `plans` lists.  `axes`: as `read` has them.
inline Plan planned(const Factor *factors, int64_t count, const Limits &limits, int axes,
                    bool cancel = true) {
  Maker first(limits);
  if (!read(first, factors, count, axes, cancel))
    return first.plan;
  Maker m = made(first, true, true);
  const auto trips = [](const Draft &d) { return d.kind == Pass::SIDE; };
  if (std::any_of(m.drafts.begin(), m.drafts.end(), trips)) { // never for more memory
    Maker five = made(first, false, true);
    if (five.plan.good && (!m.plan.good || five.plan.work < m.plan.work))
      m = std::move(five);
  }
  if (!m.plan.good)
    m = made(first, true, false);
  // Three trips through a whole volume beat four without the transforms that cancel.
  if (m.plan.good && cancel && limits.cut) {
    Plan whole = planned(factors, count, limits, axes, false);
    if (whole.good && whole.work <= m.plan.work && passes_of(whole) < passes_of(m.plan))
      return whole;
  }
  return finished(std::move(m));
}

} // namespace detail

/// The passes of a product.  Where they keep nothing between them, axes in front that all
/// go through alike are places too: one pass over a volume, not one for every plane.
inline Plan plan(const Factor *factors, int64_t count, Limits limits) {
  limits.holes = limits.groups = false;
  limits.made = limits.made && !limits.halves;
  Plan p = detail::planned(factors, count, limits, 0);
  for (int axes = p.axes + 1; p.good && p.work == 0 && p.parts.size() > 1 && axes <= 3; ++axes) {
    Plan more = detail::planned(factors, count, limits, axes);
    if (more.good && more.work == 0 && more.parts.size() < p.parts.size())
      p = std::move(more);
  }
  return p;
}

/// What a plan is called: how many axes are places, then the passes of its parts in order,
/// each with its axis; `<` where samples are added up as it loads, `>` where they go back to
/// their places as it stores, `>0` where it writes the zeros between them too, `+` where it
/// loads a sum of images or adds to several, and `(1|2)` for that many weights before and behind it, `=`
/// for a matrix that stores where it loads; a pick is `read` where it goes sample by sample.  What repeats is counted.  Sizes, addresses and limits of a machine are not in it.
inline std::string name_of(const Plan &plan) {
  static const char *const kinds[] = {"line", "inner", "matrix", "copy", "pick",
                                      "side", "turn",  "fold",   "round", "call"};
  // The same one after the other, counted.
  const auto listed = [](const std::vector<std::string> &all, const char *between) {
    std::string to;
    for (size_t k = 0, next = 0; k < all.size(); k = next) {
      while (next < all.size() && all[next] == all[k])
        ++next;
      to += k > 0 ? between : "";
      to += next - k > 1 ? std::to_string(next - k) + "*" : "";
      to += all[k];
    }
    return to;
  };
  std::vector<std::string> parts;
  for (const Part &part : plan.parts) {
    std::vector<std::string> passes;
    for (const Pass &p : part.passes) {
      std::string one = p.load.table.many ? "<" : "";
      one += p.load.row.many ? "+" : "";
      one += p.listed ? "read" : kinds[p.kind];
      if (p.kind == Pass::LINE || p.kind == Pass::ROUND)
        one += std::to_string(p.axis);
      if (p.kind == Pass::INNER && p.axis != 2)
        one += std::to_string(p.axis);
      if (p.kind == Pass::MATRIX && p.load.array >= 0 && p.load.array == p.store.array)
        one += "=";
      one += p.store.row.many ? "+" : "";
      one += p.store.table.many ? p.store.fills ? ">0" : ">" : "";
      if (const size_t load = p.load.weights.size(), store = p.store.weights.size(); load + store > 0)
        one += "(" + std::to_string(load) + "|" + std::to_string(store) + ")";
      passes.push_back(std::move(one));
    }
    parts.push_back("[" + listed(passes, " ") + "]");
  }
  return std::to_string(plan.axes) + "d " + listed(parts, " ");
}

/// One of the ways through a product.
struct Candidate {
  enum State { ELIGIBLE, NOT_REPRESENTABLE, NOT_COMPILED };
  State state = ELIGIBLE;
  std::string name; ///< none where there is no plan: `plan.why` says why
  bool chosen = false; ///< by the rules of `plan`
  Plan plan;
};

/// Parts `first` to `first + items` that a card can do side by side: every pass of all of
/// them in one launch, then the next pass.  From one to the next each image and each pointer
/// goes on by as much as from the first to the second.
struct Group {
  int64_t first = 0, items = 1;
  int64_t times = 1; ///< so many of these one behind the other (`beside`)
  int64_t all() const { return items * times; }
};

namespace detail {

/// Whether two passes do the same, wherever they read and write.
inline bool like(const std::vector<Weight> &a, const std::vector<Weight> &c) {
  return std::equal(a.begin(), a.end(), c.begin(), c.end(), [](const Weight &u, const Weight &w) {
    return u.s == w.s && u.step == w.step && u.number == w.number && u.first == w.first && u.phase == w.phase && u.kernel == w.kernel && u.half == w.half;
  });
}

inline bool like(const Place &a, const Place &c) {
  return a.array == c.array && a.step == c.step && a.row == c.row && a.table == c.table && a.grid == c.grid &&
         a.samples == c.samples && a.fills == c.fills && like(a.weights, c.weights);
}

inline bool like(const Pass &a, const Pass &c) {
  return a.kind == c.kind && a.listed == c.listed && a.axis == c.axis && a.forward == c.forward && a.centred == c.centred &&
         a.length == c.length && a.from == c.from && a.to == c.to && a.cut == c.cut &&
         a.table == c.table && a.grid == c.grid && a.samples == c.samples && a.in == c.in &&
         a.out == c.out && a.first == c.first && a.then == c.then && a.count == c.count &&
         a.rows == c.rows && a.scale[0] == c.scale[0] && a.scale[1] == c.scale[1] &&
         like(a.middle, c.middle) && like(a.load, c.load) && like(a.store, c.store) &&
         std::equal(a.matrices.begin(), a.matrices.end(), c.matrices.begin(), c.matrices.end(),
                    [](const Matrix &u, const Matrix &w) {
                      return u.s == w.s && u.row == w.row && u.column == w.column &&
                             u.number == w.number && u.phase == w.phase && u.packed == w.packed && u.line == w.line &&
                             u.begin == w.begin && u.blend.same(w.blend);
                    });
}

/// Where a pass reads and writes, in images and bytes.
template <class What> void places_of(const Pass &p, const What &what) {
  const auto bytes = [&](const void *at) { what(int64_t(reinterpret_cast<intptr_t>(at))); };
  for (const Place *at : {&p.load, &p.store}) {
    what(at->image);
    for (const Weight &w : at->weights)
      bytes(w.data);
  }
  for (const Weight &w : p.middle)
    bytes(w.data);
  for (const Matrix &m : p.matrices)
    bytes(m.data), bytes(m.blend.data), bytes(m.kept);
}

/// Whether so many times these places add up to nothing, wherever the arrays will lie that a run
/// tells: each of those is there as often as it is taken away.
struct Times {
  int64_t n, place;
};
template <size_t N> bool balance(const std::array<Times, N> &all) {
  int64_t sum = 0;
  bool ok = true;
  for (const Times &one : all) {
    int64_t often = 0;
    for (const Times &other : all)
      often += told_as(other.place) == told_as(one.place) ? other.n : 0;
    ok = ok && often == 0;
    sum += one.n * (one.place & ((int64_t(1) << TOLD) - 1));
  }
  return ok && sum == 0;
}

/// Whether `c` is `a` but for that, and lies `i` times as far on as `b`.
inline bool goes_on(const Pass &a, const Pass &b, const Pass &c, int64_t i) {
  if (!like(a, b) || !like(a, c))
    return false;
  std::array<std::vector<int64_t>, 3> at;
  const Pass *const all[] = {&a, &b, &c};
  for (size_t k = 0; k < 3; ++k)
    places_of(*all[k], [&](int64_t place) { at[k].push_back(place); });
  bool ok = true;
  for (size_t k = 0; ok && k < at[0].size(); ++k)
    ok = balance<3>({{{1, at[2][k]}, {-i, at[1][k]}, {i - 1, at[0][k]}}});
  return ok;
}

/// Whether `d` lies as far on from `c` as `b` from `a`, all alike.
inline bool even(const Pass &a, const Pass &b, const Pass &c, const Pass &d) {
  if (!like(a, b) || !like(a, c) || !like(a, d))
    return false;
  std::array<std::vector<int64_t>, 4> at;
  const Pass *const all[] = {&a, &b, &c, &d};
  for (size_t i = 0; i < 4; ++i)
    places_of(*all[i], [&](int64_t place) { at[i].push_back(place); });
  bool ok = true;
  for (size_t j = 0; ok && j < at[0].size(); ++j)
    ok = balance<4>({{{1, at[1][j]}, {-1, at[0][j]}, {-1, at[3][j]}, {1, at[2][j]}}});
  return ok;
}

/// Whether a part's arrays are those of another one.
inline bool alike(const Part &a, const Part &b) {
  bool ok = a.passes.size() == b.passes.size() && a.arrays.size() == b.arrays.size();
  for (size_t k = 0; ok && k < a.arrays.size(); ++k)
    ok = a.arrays[k].box == b.arrays[k].box && a.arrays[k].images == b.arrays[k].images &&
         a.arrays[k].offset == b.arrays[k].offset;
  return ok;
}

/// Whether `n` parts can go pass by pass.  In a launch they write to images of their own or
/// all to the same one, and nothing that was added to is written anew.
inline bool side_by_side(const Plan &plan, int64_t first, int64_t n) {
  std::vector<int64_t> by((size_t)plan.outputs, -1); // the launch and part that wrote last
  std::vector<char> added((size_t)plan.outputs, 0);
  const std::vector<Pass> &like = plan.parts[first].passes;
  bool ok = true;
  for (size_t k = 0; ok && k < like.size(); ++k) {
    const bool one = n > 1 && plan.parts[first + 1].passes[k].store.image == like[k].store.image;
    ok = !one || like[k].store.array != Place::OUTPUT || !Maker::inside(like[k].kind);
    for (int64_t i = 0; ok && i < n; ++i) {
      const Pass &p = plan.parts[first + i].passes[k];
      const int64_t now = (int64_t)k * n + i;
      ok = i == 0 || p.store.adds || !one || p.store.array != Place::OUTPUT;
      written_by(p, [&](int64_t image) {
        const int64_t was = by[image];
        if (was >= (int64_t)k * n && was != now && !one)
          ok = false;
        if (!p.store.adds && added[image])
          ok = false;
        added[image] |= p.store.adds;
        by[image] = now;
      });
      // `Many` has one answer for all but the first.
      ok = ok && (i < 2 || p.store.adds == plan.parts[first + 1].passes[k].store.adds);
    }
  }
  return ok;
}

} // namespace detail

/// All parts in groups of up to `most`.
inline std::vector<Group> groups(const Plan &plan, int64_t most) {
  std::vector<Group> out;
  const int64_t all = (int64_t)plan.parts.size();
  for (int64_t first = 0; first < all;) {
    int64_t n = 1;
    const auto next = [&](int64_t i) {
      const Part &a = plan.parts[first], &b = plan.parts[first + 1], &c = plan.parts[first + i];
      bool ok = detail::alike(a, c);
      for (size_t k = 0; ok && k < a.passes.size(); ++k)
        ok = detail::goes_on(a.passes[k], b.passes[k], c.passes[k], i);
      return ok;
    };
    while (n < most && first + n < all && next(n))
      ++n;
    while (n > 1 && !detail::side_by_side(plan, first, n))
      n /= 2;
    out.push_back({first, n});
    first += n;
  }
  return out;
}

namespace detail {

/// A transform along an outer axis with an image in and one out, which a card may do for two
/// kinds of neighbours at once (`beside`, `crossed`).
inline bool strided(const Pass &p) {
  return p.kind == Pass::LINE && p.axis != 2 && p.count == 1 && p.matrices.empty() && !p.load.row.many &&
         !p.store.row.many;
}

} // namespace detail

namespace detail {

/// Whether a pass of groups `beside` each other, or of parts and passes that all write to images
/// of their own, is one launch; `next` is the same of the second part.  Other kernels know
/// neighbours of one kind, as does the pass that writes zeros where no sample is taken.
inline bool doubled(const Pass &p, const Pass &next) {
  return strided(p) && (p.store.table.many == 0 || p.store.fills ||
                        (p.store.array == Place::OUTPUT && p.store.image == next.store.image));
}
inline bool doubled(const Plan &plan, const Group &g, size_t k) {
  return g.items > 1 && doubled(plan.parts[size_t(g.first)].passes[k], plan.parts[size_t(g.first) + 1].passes[k]);
}

} // namespace detail

/// Groups that go on from each other by as much, up to `most` parts, are one: the transforms along
/// an outer axis of all of them in one launch (`doubled`), and any other pass a group at a time.
/// Where the parts of a group add up in one image, as the slices of a shot do for each coil, they
/// wait for each other in a block, and a launch of one group is as small as one part.  Where each
/// keeps its image, as before a pick, blocks of the coils that load one slice run at the same time
/// and it comes from the card's memory once.  Legal as no two groups write to the same image, and
/// each may go pass by pass alone.
inline std::vector<Group> beside(const Plan &plan, const std::vector<Group> &groups, int64_t most) {
  std::vector<Group> out;
  const auto part = [&](int64_t i) -> const Part & { return plan.parts[size_t(i)]; };
  const auto gains = [&](const Group &g) {
    bool some = false;
    for (size_t k = 0; k < part(g.first).passes.size(); ++k)
      some = some || detail::doubled(plan, g, k);
    return some && plan.lodged < 0 && plan.lent < 0;
  };
  // Whether a group writes to images that `by` has not yet, which then has them.
  const auto apart = [&](const Group &h, std::vector<char> &by) {
    bool ok = true;
    for (const bool looks : {true, false})
      for (int64_t i = 0; ok && i < h.items; ++i)
        for (const Pass &p : part(h.first + i).passes)
          written_by(p, [&](int64_t image) {
            if (looks)
              ok = ok && !by[size_t(image)];
            else
              by[size_t(image)] = 1;
          });
    return ok;
  };
  for (size_t at = 0; at < groups.size();) {
    Group g = groups[at++];
    const auto goes_on = [&](const Group &h) {
      const int64_t second = g.first + g.items;
      if (h.first != g.first + g.times * g.items || h.items != g.items)
        return false;
      const Part &a = part(g.first), &b = part(g.first + 1), &c = part(second), &d = part(h.first), &e = part(h.first + 1);
      if (!detail::alike(a, d))
        return false;
      for (size_t k = 0; k < a.passes.size(); ++k) {
        const Pass &one = a.passes[k], &two = b.passes[k];
        if (!detail::goes_on(one, c.passes[k], d.passes[k], g.times) || !detail::even(one, two, d.passes[k], e.passes[k]) ||
            d.passes[k].store.adds != one.store.adds || e.passes[k].store.adds != two.store.adds)
          return false;
      }
      return true;
    };
    std::vector<char> by(gains(g) ? size_t(plan.outputs) : 0, 0);
    if (!by.empty())
      apart(g, by);
    while (!by.empty() && at < groups.size() && (g.times + 1) * g.items <= most && goes_on(groups[at]) && apart(groups[at], by))
      ++g.times, ++at;
    out.push_back(g);
  }
  return out;
}

/// How many passes of a part from the `k`-th on, up to `most`, do the same to one image after the
/// other: a card may do them in one launch, and is empty for most of a launch of one small image.
/// From one to the next each image and each pointer goes on by as much.  None reads or writes what
/// another one writes, but that all may add to one image: of the output, or any for a pick or a
/// transform along an outer axis.
inline int64_t alongside(const Plan &plan, const Part &part, size_t k, int64_t most) {
  const Pass &a = part.passes[k];
  const int64_t left = std::min<int64_t>(most, int64_t(part.passes.size() - k));
  if (left < 2 || a.kind == Pass::CALL)
    return 1;
  const Pass &b = part.passes[k + 1];
  const bool one = a.store.image == b.store.image && a.store.array == b.store.array &&
                   (a.store.array == Place::OUTPUT || detail::Maker::picks(a.kind) || detail::strided(a));
  // An array may lie in the output, or in the input.
  if ((one && (detail::Maker::inside(a.kind) || !b.store.adds)) ||
      (a.store.array == Place::OUTPUT && a.load.array >= 0 && a.load.array == plan.lodged) ||
      (a.load.array == Place::INPUT && a.store.array >= 0 && a.store.array == plan.lent))
    return 1;
  // Which entries of the working memory an image is, the input before and the output behind them.
  const auto images = [&](const Place &at, int64_t count, const auto &what) {
    for (int64_t c = 0; c < (at.step ? count : 1); ++c)
      for (int64_t r = 0; r < std::max<int64_t>(at.row.many, 1); ++r) {
        const int64_t image = at.image + c * at.step + r * at.row.step;
        if (at.array < 0) {
          what(at.array, image, image + 1);
          continue;
        }
        const Array &all = part.arrays[size_t(at.array)];
        const int64_t size = all.box[0] * all.box[1] * all.box[2];
        what(0, all.offset + image * size, all.offset + (image + 1) * size);
      }
  };
  struct Piece {
    int where;
    int64_t begin, end;
    bool meets(const Piece &o) const { return where == o.where && begin < o.end && o.begin < end; }
  };
  std::vector<Piece> read, written;
  int64_t n = 0;
  for (; n < left; ++n) {
    const Pass &p = part.passes[k + size_t(n)];
    if (n > 0 && (!detail::goes_on(a, b, p, n) || p.store.adds != b.store.adds))
      break;
    std::vector<Piece> in, out;
    const int64_t made = p.matrices.size() == 1 ? p.rows : p.count;
    images(p.load, p.count, [&](int where, int64_t begin, int64_t end) { in.push_back({where, begin, end}); });
    images(p.store, made, [&](int where, int64_t begin, int64_t end) { out.push_back({where, begin, end}); });
    const auto met = [](const std::vector<Piece> &some, const std::vector<Piece> &others) {
      for (const Piece &u : some)
        for (const Piece &v : others)
          if (u.meets(v))
            return true;
      return false;
    };
    if (met(in, written) || met(out, read) || (!one && met(out, written)))
      break;
    read.insert(read.end(), in.begin(), in.end());
    written.insert(written.end(), out.begin(), out.end());
  }
  return std::max<int64_t>(n, 1);
}

/// How one launch may do the `n` like passes from the `k`-th on (`alongside`) of all parts of a
/// group: those of a PART add up in one image and the parts write to others, or the passes write to
/// others and ACROSS the parts they add up.  What adds up waits within a block, the rest is side by
/// side.  EACH: all write to images of their own.  APART: none of these, a launch for each part.
enum class Crossed { APART, PART, ACROSS, EACH };
inline Crossed crossed(const Plan &plan, const Group &g, size_t k, int64_t n) {
  if (n < 2 || g.items < 2)
    return Crossed::APART;
  const Part &one = plan.parts[size_t(g.first)], &two = plan.parts[size_t(g.first) + 1];
  const Pass &a = one.passes[k], &b = one.passes[k + 1], &c = two.passes[k], &d = two.passes[k + 1];
  if (!detail::strided(a) || !detail::even(a, b, c, d) || alongside(plan, two, k, n) < n)
    return Crossed::APART;
  const bool output = a.store.array == Place::OUTPUT;
  const bool passes = a.store.image == b.store.image, parts = output && a.store.image == c.store.image;
  if (passes && !parts && b.store.adds && d.store.adds && a.store.adds == c.store.adds)
    return Crossed::PART;
  if (!passes && parts && c.store.adds && d.store.adds && a.store.adds == b.store.adds)
    return Crossed::ACROSS;
  if (passes || parts || !detail::doubled(a, b) || b.store.adds != a.store.adds || c.store.adds != a.store.adds ||
      d.store.adds != a.store.adds)
    return Crossed::APART;
  std::vector<int64_t> images;
  for (int64_t i = 0; output && i < g.items * n; ++i)
    images.push_back(a.store.image + i / n * (c.store.image - a.store.image) + i % n * (b.store.image - a.store.image));
  std::sort(images.begin(), images.end());
  return std::adjacent_find(images.begin(), images.end()) == images.end() ? Crossed::EACH : Crossed::APART;
}

/// Launches for the passes `k` to `k + n` of each part of a group by itself (`Crossed::APART`), by
/// `what(part, first, many)`: parts that are alike may go on evenly for less far.
template <class What> void by_parts(const Plan &plan, const Group &g, size_t k, int64_t n, const What &what) {
  for (int64_t i = 0; i < g.items; ++i) {
    const Part &part = plan.parts[size_t(g.first + i)];
    for (int64_t at = 0; at < n;) {
      const int64_t many = alongside(plan, part, k + size_t(at), n - at);
      what(part, k + size_t(at), many);
      at += many;
    }
  }
}

/// The launches of a card for these groups, with like passes of a part in one or not.
inline int64_t launches(const Plan &plan, const std::vector<Group> &groups, bool together = false) {
  int64_t all = 0;
  for (const Group &g : groups) {
    const Part &part = plan.parts[size_t(g.first)];
    for (size_t k = 0; k < part.passes.size();) {
      const int64_t n = together ? alongside(plan, part, k, 1 << 15) : 1;
      if (n > 1 && crossed(plan, g, k, n) == Crossed::APART)
        by_parts(plan, g, k, n, [&](const Part &, size_t, int64_t) { ++all; });
      else
        all += n > 1 || detail::doubled(plan, g, k) ? 1 : g.times;
      k += size_t(n);
    }
  }
  return all;
}

/// Parts that take flat images through a transform along an outer axis, the innermost one with
/// its adjoint and the way back: all of `items` images times `coils` that add up in each.  A
/// card may then do the three passes of a plane in one launch, and keep what lies between them
/// in its cache (runtime/cuda/lines/plane.cuh).  Legal for any two axes, whichever is the third:
/// its places are the planes.  Where that is the last one, the inner transform is a ROUND.
struct Planes {
  int64_t items = 0, coils = 0;
  int64_t item = 0, coil = 0; ///< from a part to that of the next image, and of the next coil
  int64_t first = 0;
  int row = 2;               ///< the axis of the inner transform
  /// The one that no transform goes along, and whose places are the planes.
  int across(int outer) const { return 3 - outer - row; }
};

namespace detail {

/// Whether from one image to the next, and from one coil to the next, everything goes on by as
/// much, and only the first coil of an image writes it anew.
inline bool even(const Plan &plan, const Planes &p) {
  const auto part = [&](int64_t c, int64_t i) -> const Part & {
    return plan.parts[size_t(p.first + c * p.coil + i * p.item)];
  };
  const auto places = [](const Part &part, std::vector<int64_t> *to) {
    to->clear();
    for (const Pass &pass : part.passes)
      places_of(pass, [&](int64_t place) { to->push_back(place); });
  };
  std::array<std::vector<int64_t>, 4> at;
  places(part(0, 0), &at[0]);
  places(part(0, p.items > 1 ? 1 : 0), &at[1]);
  places(part(p.coils > 1 ? 1 : 0, 0), &at[2]);
  for (int64_t c = 0; c < p.coils; ++c)
    for (int64_t i = 0; i < p.items; ++i) {
      const Part &a = part(0, 0), &b = part(c, i);
      if (!alike(a, b) || b.passes.back().store.adds != (c > 0))
        return false;
      for (size_t k = 0; k < a.passes.size(); ++k)
        if (!like(a.passes[k], b.passes[k]))
          return false;
      places(b, &at[3]);
      for (size_t k = 0; k < at[0].size(); ++k)
        if (!balance<4>({{{1, at[3][k]}, {-i, at[1][k]}, {-c, at[2][k]}, {i + c - 1, at[0][k]}}}))
          return false;
    }
  return true;
}

} // namespace detail

/// All parts as such, or none: as many images at once as go on evenly, such as the slices of
/// one frame where all frames have the same maps.
inline std::vector<Planes> planes(const Plan &plan) {
  const auto &parts = plan.parts;
  const int64_t all = int64_t(parts.size());
  if (all < 1 || parts[0].passes.size() != 3)
    return {};
  const Pass &to = parts[0].passes[0], &row = parts[0].passes[1], &from = parts[0].passes[2];
  const int a = to.axis, r = row.axis;
  const bool inner = row.kind == Pass::INNER || (row.kind == Pass::ROUND && r != 2 && r != a &&
                                                 row.load.row.many == 0 && row.store.row.many == 0);
  if (to.kind != Pass::LINE || from.kind != Pass::LINE || !inner || a == 2 ||
      from.axis != a || !to.forward || from.forward || to.length != from.length ||
      to.centred != from.centred || row.count != 1 || !row.matrices.empty() ||
      to.load.array != Place::INPUT || from.store.array != Place::OUTPUT ||
      to.load.table.many != 0 || from.store.table.many != 0 || to.load.row.many != 0 ||
      from.store.row.many != 0 || makes(to) || makes(from))
    return {};
  // All of k-space lies between them, and a plane begins and ends with the same rows.
  const int s = 3 - a - r;
  if (to.to != 0 || from.from != 0 || to.out != row.in || row.in != from.in || row.in[a] != to.length ||
      to.in[s] != from.out[s] || to.in[r] != from.out[r] || row.in != row.out || row.from != 0 || row.to != 0)
    return {};
  // What lies between the transforms is put on in the k-space of the rows: so it is the same
  // along them where a row is still, or again, an image.
  for (const Part &part : parts)
    if (part.passes.size() == 3)
      for (const auto *some : {&part.passes[0].store.weights, &part.passes[1].load.weights,
                               &part.passes[1].store.weights, &part.passes[2].load.weights})
        for (const Weight &w : *some)
          if (w.s[r] != 0)
            return {};
  if (std::any_of(row.middle.begin(), row.middle.end(), [](const Weight &w) { return w.number == PHASES; }))
    return {}; // a kernel of their own has these
  const auto image = [&](int64_t k) {
    const auto &passes = parts[size_t(k)].passes;
    return passes.size() == 3 ? passes[2].store.image : -1;
  };
  const auto source = [&](int64_t k) { return parts[size_t(k)].passes[0].load.image; };
  const bool coils_first = all > 1 && image(1) == image(0);
  int64_t run = 1;
  while (run < all && (image(run) == image(0)) == coils_first)
    ++run;
  if (all % run != 0)
    return {};
  Planes p = coils_first ? Planes{all / run, run, run, 1} : Planes{run, all / run, 1, run};
  p.row = r;
  const int64_t items = p.items;
  // The coils of an image read one and write one, and none of another one writes that.
  for (int64_t i = 0; i < items; ++i)
    for (int64_t c = 0; c < p.coils; ++c)
      if (image(i * p.item + c * p.coil) != image(i * p.item) ||
          source(i * p.item + c * p.coil) != source(i * p.item) ||
          (i > 0 && image(i * p.item) <= image((i - 1) * p.item)))
        return {};
  while (p.items > 1 && !detail::even(plan, p))
    do
      --p.items;
    while (items % p.items != 0);
  std::vector<Planes> out;
  for (p.first = 0; p.first < items * p.item; p.first += p.items * p.item) {
    if (!detail::even(plan, p))
      return {};
    out.push_back(p);
  }
  return out;
}

/// Some places of axes that no pass mixes: all passes can do these before the next, in
/// arrays that hold no more than them.
struct Strip {
  Triple lo{}, n{}, of{}; ///< the first, how many, and of how many; none: all places
  bool whole = false;     ///< its places lie in arrays of all places, not in some of its own
  bool has(int d) const { return n[size_t(d)] > 0; }
  bool any() const { return has(0) || has(1) || has(2); }
  /// Of so many entries of the arrays, those that a strip holds.
  int64_t held(int64_t entries) const {
    for (int d = 0; d < 3 && !whole; ++d)
      entries = has(d) ? entries / of[size_t(d)] * n[size_t(d)] : entries;
    return entries;
  }
};

namespace detail {

/// Whether a pass takes each place of `axis` by itself, as many as `is` allows.
template <class Is> bool unmixed(const Pass &p, int axis, const Is &is) {
  if (Maker::picks(p.kind) && p.table.begin <= axis && axis < p.table.end)
    // Along the first axis of its table a part of the short grid is a part of the list, whose
    // samples lie all over the long one: weights would be made there for each part.
    return p.kind == Pass::PICK && !makes(p) && p.table.begin == axis && is((p.forward ? p.in : p.out)[axis]) &&
           (p.forward ? p.store.array == Place::OUTPUT : p.load.array == Place::INPUT);
  bool ok = p.kind != Pass::SIDE && p.kind != Pass::TURN && p.kind != Pass::CALL && p.first[axis] == 0 && p.then[axis] == 0 &&
            ((p.kind != Pass::LINE && p.kind != Pass::ROUND) || p.axis != axis) && (p.kind != Pass::INNER || axis != 2);
  for (const Place *side : {&p.load, &p.store})
    ok = ok && (side->table.many == 0 || axis < side->table.begin || side->table.end <= axis);
  for (const Matrix &m : p.matrices)
    ok = ok && !m.kept && !m.line && !m.blend.data;
  return ok && is(p.in[axis]) && is(p.out[axis]);
}

/// How far `axis` goes in the arrays between the passes, 0 where some pass mixes it.
inline int64_t unmixed(const Plan &plan, int axis) {
  int64_t n = 0;
  bool ok = true;
  const auto is = [&](int64_t m) { return (n = n ? n : m) == m; };
  for (const Part &part : plan.parts) {
    for (const Array &a : part.arrays)
      ok = ok && is(a.box[axis]);
    for (const Pass &p : part.passes)
      ok = ok && unmixed(p, axis, is);
  }
  return ok ? n : 0;
}

} // namespace detail

namespace detail {

/// A pass over `n` places of axis `d` from `lo` on.
inline void cut(Pass &p, int d, int64_t lo, int64_t n, bool whole) {
  if (Maker::picks(p.kind) && p.table.begin <= d && d < p.table.end) {
    Table &t = p.table;
    int64_t behind = 1;
    for (int k = d + 1; k < t.end; ++k)
      behind *= p.grid[k];
    const int32_t *const end = t.reached + t.many;
    const int32_t *const from = std::lower_bound(t.reached, end, lo * behind);
    const int32_t *const to = std::lower_bound(from, end, (lo + n) * behind);
    t.start += from - t.reached;
    t.reached = from;
    t.many = to - from;
    // Its places are those of the whole grid, whose first ones an array does not have.
    (p.forward ? p.in : p.out)[d] = n;
    (p.forward ? p.first : p.then)[d] = (p.forward ? p.load : p.store).array >= 0 ? -lo : 0;
    return;
  }
  const auto on = [&](std::vector<Weight> &weights) {
    for (Weight &w : weights)
      if (w.data || w.number == PHASES)
        w.on(d, lo);
  };
  on(p.load.weights);
  on(p.middle);
  on(p.store.weights);
  for (Matrix &m : p.matrices)
    m.on(d, lo);
  p.in[d] = p.out[d] = n;
  p.first[d] = whole || p.load.array < 0 ? lo : 0;
  p.then[d] = whole || p.store.array < 0 ? lo : 0;
}

} // namespace detail

/// A pass over the places of a strip.
inline Pass cut(Pass p, const Strip &strip) {
  for (int d = 0; d < 3; ++d)
    if (strip.has(d))
      detail::cut(p, d, strip.lo[d], strip.n[d], strip.whole);
  return p;
}

/// Passes `begin` to `end` of a part that take each of `n` places of `axis` by themselves: some
/// places may go through all of them before the next ones.  `n` 0: one pass, all places.
struct Stage {
  size_t begin = 0, end = 0;
  int axis = 0;
  int64_t n = 0;
};

/// The passes of a part in the stages that take the least trips through the memory.  A stage is
/// one trip; along the last axis, whose places lie in pieces of a row, one and a half.
/// `along` says whether `n` places of an axis can be shared out at all.
/// Arrays that share memory, one after the other, are not in one stage: the places of a thread
/// may be done with the first while others still need it.
template <class Along> std::vector<Stage> stages(const Part &part, const Along &along) {
  constexpr size_t longest = 256; // a product of thousands of passes is not compared all with all
  const size_t passes = part.passes.size();
  std::vector<Stage> best(passes + 1);                 // the one that ends there
  std::vector<double> trips(passes + 1, double(passes) + 1);
  trips[0] = 0;
  const auto take = [&](const Stage &s, double cost) {
    if (trips[s.begin] + cost < trips[s.end]) {
      trips[s.end] = trips[s.begin] + cost;
      best[s.end] = s;
    }
  };
  for (size_t at = 0; at < passes; ++at) {
    take({at, at + 1, 0, 0}, 1);
    for (int axis = 0; axis < 3; ++axis) {
      int64_t n = 0;
      const auto is = [&](int64_t m) { return (n = n ? n : m) == m; };
      std::vector<int> used;
      const auto apart = [&](int array) {
        const Array &a = part.arrays[size_t(array)];
        for (int other : used) {
          const Array &b = part.arrays[size_t(other)];
          if (other != array && a.offset < b.offset + b.size() && b.offset < a.offset + a.size())
            return false;
        }
        if (std::find(used.begin(), used.end(), array) == used.end())
          used.push_back(array);
        return true;
      };
      for (size_t k = at; k < std::min(passes, at + longest); ++k) {
        const Pass &p = part.passes[k];
        // An innermost pass goes over rows that lie one behind the other.
        bool ok = !detail::Maker::picks(p.kind) && (p.kind != Pass::INNER || axis == 0) && detail::unmixed(p, axis, is);
        for (const Place *side : {&p.load, &p.store})
          ok = ok && (side->array < 0 || (is(part.arrays[size_t(side->array)].box[size_t(axis)]) && apart(side->array)));
        if (!ok)
          break;
        if (k > at && along(axis, n))
          take({at, k + 1, axis, n}, axis == 2 ? 1.5 : 1);
      }
    }
  }
  std::vector<Stage> out;
  for (size_t end = passes; end > 0; end = best[end].begin)
    out.insert(out.begin(), best[end]);
  return out;
}

/// Bytes of images that the passes read and write; what is added to is read as well.  `within`:
/// what the passes keep between them stays in a cache, and does not count.
inline int64_t moved(const Plan &plan, bool within = false) {
  const auto size = [](const Triple &n) { return n[0] * n[1] * n[2]; };
  const auto through = [&](const Place &side, Triple n) { // the samples, where there is a table
    for (int d = side.table.begin; d < side.table.end; ++d)
      n[size_t(d)] = side.samples[size_t(d)];
    return size(n);
  };
  int64_t values = 0;
  for (const Part &part : plan.parts)
    for (const Pass &p : part.passes) {
      const int64_t made = p.matrices.size() == 1 ? p.rows : p.count;
      const auto images = [](const Place &side) { return std::max<int64_t>(side.row.many, 1); };
      const auto counts = [&](const Place &side) { return !within || side.array < 0 ? 1 : 0; };
      values += counts(p.load) * p.count * images(p.load) * through(p.load, p.in) +
                counts(p.store) * (p.store.adds ? 2 : 1) * (p.store.step ? made : 1) * images(p.store) *
                    through(p.store, p.out);
    }
  return 8 * values;
}

namespace detail {

/// Whether two plans of one product do the same.
inline bool same(const Plan &a, const Plan &b) {
  bool ok = a.good == b.good && a.parts.size() == b.parts.size() && a.work == b.work &&
            a.clears == b.clears && a.axes == b.axes;
  std::vector<int64_t> at[2];
  for (size_t k = 0; ok && k < a.parts.size(); ++k) {
    const Part &u = a.parts[k], &v = b.parts[k];
    ok = alike(u, v);
    for (size_t i = 0; ok && i < u.passes.size(); ++i) {
      const Pass &p = u.passes[i], &q = v.passes[i];
      at[0].clear(), at[1].clear();
      places_of(p, [&](int64_t place) { at[0].push_back(place); });
      places_of(q, [&](int64_t place) { at[1].push_back(place); });
      ok = like(p, q) && p.store.adds == q.store.adds && p.more == q.more && at[0] == at[1];
    }
  }
  return ok;
}

} // namespace detail

/// Two factors for the second axis of a volume, as near to each other as they come: what
/// `Limits::cut` may say where kernels are no question.
inline std::array<int64_t, 2> any_cut(const Triple &n) {
  int64_t least = 1;
  for (int64_t k = 2; k * k <= n[1]; ++k)
    least = n[1] % k == 0 ? k : least;
  return least > 1 ? std::array<int64_t, 2>{n[1] / least, least} : std::array<int64_t, 2>{};
}

/// Whether the transforms that take their places back to samples of the output may write the
/// zeros between those too, which are a launch before each of them else; they do so then.
/// Legal where all places of the table have a sample, so that each zero has a place that
/// writes it, and where nobody else writes to that image.
inline bool fill(Plan *plan) {
  std::vector<int64_t> writes(size_t(plan->outputs), 0);
  for (const Part &part : plan->parts)
    for (const Pass &p : part.passes)
      written_by(p, [&](int64_t image) { ++writes[size_t(image)]; });
  bool some = false;
  for (Part &part : plan->parts)
    for (Pass &p : part.passes) {
      const Table &t = p.store.table;
      if (p.kind != Pass::LINE || p.store.array != Place::OUTPUT || !t.others || t.each < 1 ||
          p.store.adds || p.store.row.many > 0)
        continue;
      int64_t places = 1;
      bool all = p.to == 0;
      for (int d = t.begin; d < t.end; ++d) {
        places *= p.store.grid[size_t(d)];
        all = all && p.out[size_t(d)] == p.store.grid[size_t(d)];
      }
      written_by(p, [&](int64_t image) { all = all && writes[size_t(image)] == 1; });
      p.store.fills = all && t.many == places;
      some = some || p.store.fills;
    }
  return some;
}

/// The picks that read go sample by sample: each looks up its place, sums up the images that
/// add up in it, and is written once, zeros where it has no place.  The other order goes place by
/// place with a list of the samples of each, which reads a place once for all its samples, but a
/// place with many keeps its thread while others wait, and samples of no place need a launch of
/// zeros.  Legal wherever the place of each sample is known: no two samples are one.
inline bool by_samples(Plan *plan) {
  bool some = false;
  for (Part &part : plan->parts)
    for (Pass &p : part.passes)
      if (p.kind == Pass::PICK && p.forward && p.table.place && p.load.row.many == 0 && p.store.row.many == 0)
        some = p.listed = true;
  return some;
}

/// Every way through a product that the planner knows, each once, the one that `plan` takes
/// first.  They differ in what `plan` settles by rules: three trips through a volume or five,
/// transforms that cancel, passes joined, samples added up beside a transform, zeros between
/// samples written with them (`fill`), samples read as they are listed (`by_samples`), the order of transforms in a
/// row (`Limits::orders`), and axes in front as places or as images.  All of them give the same image.  Those behind them, not
/// eligible, are as good but for one of the `limits`: they lack a kernel, and `plan.why` says
/// which.  Where there is no way at all, one candidate with the reason.
/// For looking at and for comparing, not for every plan that is made; `lacking` false leaves
/// out those that have no kernel, which takes a tenth of the time.
inline std::vector<Candidate> plans(const Factor *factors, int64_t count, const Limits &limits, bool lacking = true) {
  std::vector<Candidate> all;
  const auto once = [&](Plan &&p, const char *lacks) {
    for (const Candidate &c : all)
      if (detail::same(c.plan, p) || (lacks && c.name == name_of(p))) // how an axis is cut
        return;                                                      // is no other way
    Candidate c;
    c.state = lacks ? Candidate::NOT_COMPILED : Candidate::ELIGIBLE;
    c.name = name_of(p);
    c.plan = std::move(p);
    c.plan.why = lacks ? lacks : "";
    all.push_back(std::move(c));
  };
  const auto add = [&](Plan &&p, const char *lacks) {
    Plan filled = p, listed = p;
    once(std::move(p), lacks);
    const bool fills = fill(&filled);
    Plan both = filled;
    if (fills)
      once(std::move(filled), lacks);
    if (limits.listed && by_samples(&listed)) {
      once(std::move(listed), lacks);
      if (fills && by_samples(&both))
        once(std::move(both), lacks);
    }
  };
  // Axes in front that the rules took as places may be images too: a volume plane by plane, which
  // keeps less memory between passes and lets threads share it out.  Not row by row: a plane is
  // small already, and a slab has 65,536 rows, each a part to list.  On a card (which takes tables)
  // not at all where nothing is kept: that is as many bytes in more launches.
  int least = 0;
  const auto ways = [&](const Limits &l, const char *lacks) {
    for (int axes = least; axes <= 3; ++axes)
      for (const int how : {0, 1, 2, 3, 4, 5, 6, 7}) {
        const bool cancel = how % 2 == 0, crossed = how / 2 % 2 != 0, inward = how / 4 != 0;
        detail::Maker m(l);
        if (((crossed || inward) && !l.orders) || (crossed && axes == 2) ||
            !detail::read(m, factors, count, axes, cancel, crossed, inward))
          continue;
        const bool some = l.tables && l.holes && std::any_of(m.tokens.begin(), m.tokens.end(), [](const detail::Token &t) {
          return t.table.whole || std::any_of(t.terms.begin(), t.terms.end(), [](const detail::Token &u) { return u.table.whole; });
        });
        const bool mixed = std::any_of(m.tokens.begin(), m.tokens.end(), [](const detail::Token &t) {
          return t.kind == detail::Token::MIX && t.from > 1;
        });
        // Tables beside a transform, those with a sample at every place, or none.
        for (const int tables : {2, 1, 0})
          for (const bool join : {true, false})
            for (const bool trips : {true, false}) {
              if ((tables == 2 && !some) || (!tables && !l.tables) || (!trips && !l.cut))
                continue;
              detail::Maker one = m;
              one.limits.tables = tables > 0 && l.tables;
              one.limits.holes = tables == 2;
              for (const bool groups : {false, true}) {
                if (groups && (!l.groups || !join || !mixed))
                  continue;
                detail::Maker way = one;
                way.limits.groups = groups;
                if (Plan p = detail::finished(detail::made(std::move(way), trips, join)); p.good)
                  add(std::move(p), lacks);
              }
            }
      }
  };
  Plan first = plan(factors, count, limits);
  const bool good = first.good;
  const char *const why = first.why;
  if (good) {
    least = limits.tables && first.work == 0 ? first.axes : std::min(first.axes, 2);
    add(std::move(first), nullptr);
    all[0].chosen = true;
  }
  if (good || limits.halves) // which the rules do not take
    ways(limits, nullptr);
  if (!lacking)
    return all;
  const int64_t many = int64_t(1) << 40;
  Limits none{many, many, nullptr, nullptr, any_cut, true, true, true, true, true};
  none.calls = true;
  Limits l = limits;
  l.most = none.most;
  ways(l, "a matrix across too many images");
  l = limits, l.weights = none.weights;
  ways(l, "too many weights beside a transform or a matrix");
  l = limits, l.length = none.length;
  ways(l, "a length that the transform does not take");
  l = limits, l.mixes = none.mixes;
  ways(l, "a matrix too large for an innermost pass");
  l = limits, l.cut = none.cut;
  ways(l, "three trips through a volume");
  l = limits, l.phases = none.phases;
  ways(l, "phases that follow from the place, beside other weights");
  l = limits, l.made = none.made, l.halves = false;
  ways(l, "weights that are made where they are used");
  l = limits, l.rows = none.rows;
  ways(l, "a row of a matrix beside a transform");
  l = limits, l.tables = none.tables;
  ways(l, "samples added up beside a transform");
  l = limits, l.calls = none.calls;
  ways(l, "samples off the grid");
  if (all.empty())
    ways(none, "several kernels");
  if (all.empty()) {
    all.emplace_back();
    all[0].state = Candidate::NOT_REPRESENTABLE;
    all[0].plan.why = why;
  }
  return all;
}

/// The way of that name, not good where the product has none that can run, or two.  Nothing
/// takes its place.
inline Plan plan(const Factor *factors, int64_t count, const Limits &limits, const std::string &name) {
  Plan one;
  one.why = "no plan of that name";
  std::vector<Candidate> all = plans(factors, count, limits, false);
  // The rest takes most of the time, and only says why a name has no kernel.
  if (std::none_of(all.begin(), all.end(), [&](const Candidate &c) { return c.name == name; }))
    all = plans(factors, count, limits);
  for (Candidate &c : all) {
    if (c.name != name || c.state == Candidate::NOT_REPRESENTABLE)
      continue;
    if (c.state == Candidate::NOT_COMPILED) {
      one.why = one.good ? one.why : c.plan.why;
    } else if (one.good) {
      one = {};
      one.why = "several plans of that name";
      break;
    } else {
      one = std::move(c.plan);
    }
  }
  return one;
}

} // namespace compose
} // namespace mrlang

#endif
