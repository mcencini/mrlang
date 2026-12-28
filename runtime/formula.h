// A signal equation that the user wrote, as steps that work on many voxels at a time.
//
// Python reads the equation once (src/mrlang/_equation.py) and hands over what it does to
// one voxel: nodes, each an operation on nodes before it.  From these, `Graph` simplifies,
// `Writer` writes the signal, the product of its derivative with a change of the unknowns
// or that of the adjoint, one contrast after the other so that few numbers are alive at a
// time, and `Program` holds the steps with their registers.  The kernels
// (cpu/formula.cpp, cuda/formula.cu) run any program: nothing is compiled for an equation.

#ifndef MRLANG_FORMULA_H
#define MRLANG_FORMULA_H

#include <cmath>
#include <cstdint>
#include <cstring>

namespace mrlang_formula {

/// Nodes as Python writes them, in the order of `OPERATIONS` there.
enum Op : int32_t {
  CONST, // value
  LOAD,  // of array a: item b, part c (the imaginary part is 1)
  ADD,
  SUB,
  MUL,
  DIV,
  MAX,
  MIN,
  ATAN2, // of a (y) and b (x)
  POW,
  LESS, // 1 where a < b, else 0
  EQUAL,
  SELECT, // a where c is not 0, else b
  EXP,
  LOG,
  SQRT,
  SIN,
  COS,
  TANH,
  ERF,
  ABS,
  FLOOR,
  ROWS, // of table a, the numbers from `lists[b]` on: sums over its rows (`Table`)
  PART, // number b of the node a, which is ROWS
  // Only steps from here on.
  STORE,  // register a to port b
  MULK,   // a k
  ADDK,   // a + k
  KSUB,   // k - a
  KDIV,   // k / a
  FMA,    // a b + c
  FMAK,   // a k + c
  SINCOS, // to = sin a, c = cos a
  FNMA,   // c - a b
};

struct Node {
  int32_t op, a, b, c;
  double value;
};

/// The arrays of a run; the known maps follow them.
enum Name : int32_t {
  UNKNOWNS,   // x, item: the unknown
  CHANGES,    // d, as x
  IMAGES,     // v, item: the contrast
  SIGNAL,     // y, as v
  GRADIENT,   // J^H v, as x
  DERIVATIVE, // J, item: contrast * unknowns + unknown
  KNOWN,
};

/// What a program computes; several at once share their work.
enum What : int32_t {
  GIVES_SIGNAL = 1,  // F(x)
  GIVES_PRODUCT = 2, // J d
  GIVES_ADJOINT = 4, // Re(J^H v)
  GIVES_MATRIX = 8,  // J
  GIVES_NORMAL = 16, // Re(J^H J d), with no image on the way
};

/// Sums over the rows f of a table, as regressions with kernels and small networks have
/// them, which would be too many nodes one by one:
///
///   y[p] = sum_f weight[f, p] shape(sum_d turns[f, d] x[d] + shift[f])
struct Table {
  const float *turns, *shift, *weight;
  int64_t turns_row, turns_input, weight_row, weight_output; // distances
  int32_t rows, inputs, outputs, shape;
};
static_assert(sizeof(Table) == 72);

enum Shape : int32_t { COSINE, HYPERBOLIC, EXPONENTIAL, POSITIVE }; // COSINE: of turns

/// What a step with a table computes, from registers that follow each other to such.
enum Kind : int32_t {
  VALUES = 0, // x -> y
  FORTH = 1,  // x, dx -> dy
  BACK = 2,   // x, and what y is weighted with -> what x is
  ALSO = 4,   // and y behind these: the angles are the same
};

/// Results of a step with a table up to this many are written after all has been read, so
/// they may be put where what it takes was.
constexpr int LATE = 32;

/// With a table, `few` of what comes first are needed, and of the values behind them those
/// from the lower half of k's bits to the upper one.
struct Step {
  uint16_t op, to, a, b, c, few;
  float k;
};

/// Those values, of a step's k.
struct Range {
  uint16_t from, to;
};
static_assert(sizeof(Step) == 16);

struct Port {
  int32_t array, item, part;
};

/// Where the numbers of an array lie; distances in floats.
struct Array {
  float *data;
  int64_t item, part, strides[4];
  int64_t adds; // what is stored is added to what is there
};

struct Task {
  int64_t n[4]; // voxels
  Array arrays[KNOWN];
  const Array *known;
  const Array *apart; // for every contrast an array of its own, or null
  const Table *tables;

  const Array &of(const Port &p) const {
    if (apart && (p.array == IMAGES || p.array == SIGNAL))
      return apart[p.item]; // whose `item` is 0
    return p.array < KNOWN ? arrays[p.array] : known[p.array - KNOWN];
  }
};

} // namespace mrlang_formula

#endif
