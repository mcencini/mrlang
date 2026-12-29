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

#ifdef __CUDACC__
#define MRLANG_BOTH __host__ __device__
#else
#define MRLANG_BOTH
#endif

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
  TAKE,   // number c of the row of table b that a names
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

enum Shape : int32_t {
  COSINE, // of turns
  HYPERBOLIC,
  EXPONENTIAL,
  POSITIVE,
  // And no sums, with nothing but VALUES, which jump: they have no derivative.
  TAKEN, // the numbers of row x[0], `turns`
  // Which row d of `turns` has the largest |<d, x>|, the first of equal ones, and 0 where x is
  // zero or no number (cones.h).  `turns_row`: 1: every row is looked at, -1: only those that
  // may win, 0: whichever is faster.
  NEAREST,         // of real numbers
  NEAREST_PAIRED,  // real rows, and x the real parts and then the imaginary ones
  NEAREST_COMPLEX, // rows of such parts, too
  // The same for images in double precision, which the step reads where they lie, and with
  // `turns` of such numbers.
  WIDE,
};

/// One of NEAREST without its precision.
MRLANG_BOTH constexpr int narrow(int shape) {
  return shape < WIDE ? shape : shape - WIDE + NEAREST;
}

/// The row of a table that a register names, from the end where that is below 0.
#ifdef __CUDACC__
__host__ __device__
#endif
inline int32_t row_of(const Table &q, float x) {
  x = x < 0.f ? x + float(q.rows) : x;
  return x > 0.f ? int32_t(x < float(q.rows - 1) ? x : float(q.rows - 1)) : 0;
}

/// What a step with a table computes, from registers that follow each other to such.
enum Kind : int32_t {
  VALUES = 0, // x -> y
  FORTH = 1,  // x, dx -> dy
  BACK = 2,   // x, and what y is weighted with -> what x is
  ALSO = 4,   // and y behind these: the angles are the same
  LAID = 8,   // VALUES of what the ports from the first input's on have
};

/// Results of a step with a table up to this many are written after all has been read, so
/// they may be put where what it takes was.
constexpr int LATE = 32;

/// Numbers a signal may have for a card's kernel of its own that looks for its row.
constexpr int WRITTEN = 12;

/// With a table, `few` of what comes first are needed, and of the values behind them those
/// from the lower half of k's bits to the upper one.
struct Step {
  uint16_t op, to, a, b, c, few;
  float k;
};

/// Steps of a card done at once: as many as AT_ONCE that follow each other, of one of these
/// kinds, where none reads what another one gives.
constexpr int AT_ONCE = 4;
enum Alike : int32_t { ALONE, PRODUCTS, READINGS, WRITINGS, TAKINGS };
inline Alike alike(int op) {
  switch (op) {
  case ADD: case SUB: case MUL: case FMA: case FNMA:
  case MULK: case ADDK: case KSUB: case FMAK:
    return PRODUCTS; // +-x y + z, all of them
  case LOAD: return READINGS;
  case STORE: return WRITINGS;
  case TAKE: return TAKINGS;
  default: return ALONE;
  }
}

/// How many of the `left` steps from q on are done at once.
inline int at_once(const Step *q, int64_t left) {
  const Alike kind = alike(q->op);
  int n = 1;
  for (; kind != ALONE && n < AT_ONCE && n < left && alike(q[n].op) == kind; ++n) {
    const Step &one = q[n];
    const bool b = one.op != MULK && one.op != ADDK && one.op != KSUB && one.op != FMAK &&
                       one.op != TAKE,
               c = one.op == FMA || one.op == FMAK || one.op == FNMA;
    bool free = true;
    for (int i = 0; i < n && kind != WRITINGS; ++i) {
      const uint16_t to = q[i].to;
      free = free && one.to != to &&
             (kind == READINGS || (one.a != to && !(b && one.b == to) && !(c && one.c == to)));
    }
    if (!free)
      break;
  }
  return n;
}

/// Those values, of a step's k.
struct Range {
  uint16_t from, to;
};
static_assert(sizeof(Step) == 16);

/// Bytes of shared memory a block of a card may ask for.
constexpr int TILE = 48 << 10;
constexpr int SOME = 16;    // rows of a table at a time
constexpr int BLOCK = 1024; // numbers of a table in shared memory
constexpr int STAGE = BLOCK - LATE; // without what is read behind the last row, and not used

/// Numbers of a row, which are read four at a time.
MRLANG_BOTH inline int padded(int count) { return (count + 3) / 4 * 4; }

/// How many sums a kernel keeps in a thread's registers.  Each is a kernel of its own: a
/// thread has the registers of a kernel's largest branch, and they decide how many
/// threads are on a processor of the card.  A program takes the first that serves its steps.
enum Room { FEW, EIGHT, SIXTEEN, MANY, ANY };

/// `stage` becomes the numbers of the table that a block then holds, at least.
inline Room room_for(int D, int P, const Step &s, int &stage) {
  const int kind = s.c & 3, first = kind == BACK ? D : P;
  Range values;
  std::memcpy(&values, &s.k, sizeof values);
  const bool also = s.c & ALSO, more = also && values.from / 4 != (values.to - 1) / 4;
  const int columns = 1 + D + padded(first) + (kind == BACK ? P + (also ? 4 : 0) : 0);
  const bool few = s.c == VALUES && first <= 4 && 2 * SOME * columns <= STAGE;
  if (more || first > 24 || SOME * columns > STAGE)
    return stage = BLOCK, ANY;
  const int held = STAGE / columns / SOME * SOME * columns + LATE;
  stage = stage > held ? stage : held;
  if (few)
    return FEW;
  return first <= 8 ? EIGHT : first <= 16 ? SIXTEEN : MANY;
}

/// Blocks that a processor of the card is to have room for, of a kernel with a table: its
/// threads get no more registers than leave it.  Each is as many as spill nothing in the
/// loops over the rows, or as the shared memory allows.
MRLANG_BOTH constexpr int together(int room) {
  return room == FEW ? 8 : room == EIGHT || room == SIXTEEN ? 6 : 4;
}

/// How many voxels a card works on at a time, in units of 128 (64 threads with two), beside
/// `stage` numbers of a table for each of these: a processor of it has about 100 KB for the
/// registers of programs.  Less than two are one that has more or fewer threads.
inline double blocks_of(int registers, int stage, int room) {
  const double fit = 25600. / (128. * registers + stage), most = together(room);
  return fit < 2. ? fit : fit < most ? double(int(fit)) : most;
}

struct Port {
  int32_t array, item, part;
};

/// Where the numbers of an array lie; distances in floats, of double numbers too.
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
