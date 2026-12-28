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
  // Only steps from here on.
  STORE,  // register a to port b
  MULK,   // a k
  ADDK,   // a + k
  KSUB,   // k - a
  KDIV,   // k / a
  FMA,    // a b + c
  FMAK,   // a k + c
  SINCOS, // to = sin a, c = cos a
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

struct Step {
  uint16_t op, to, a, b, c, unused;
  float k;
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
};

} // namespace mrlang_formula

#endif
